"""Command line entrypoint for standalone RECAP."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from recap.aggregate import aggregate_scores
from recap.audit import audit_samples
from recap.gsrbench import GSRBENCH_CONFIGS, GSRBENCH_GROUPS, prepare_gsrbench
from recap.images import validate_probe_images
from recap.io import read_json, read_jsonl, write_json, write_jsonl
from recap.probes import PROBE_MODES, QUESTION_TEMPLATES, build_probe_dataset
from recap.prompt_robustness import (
    DEFAULT_ROBUSTNESS_RISKS,
    prompt_robustness_latex,
    prompt_robustness_to_csv_rows,
    summarize_prompt_robustness,
)
from recap.recap_ablation import DEFAULT_RISKS as DEFAULT_RECAP_ABLATION_RISKS
from recap.recap_ablation import ablate_recap_probe_scores
from recap.recap_analysis import (
    LOW_COST_VARIANTS,
    bootstrap_ci_to_csv_rows,
    coverage_curves_to_csv_rows,
    extract_recap_case_studies,
    filter_recap_probes,
    low_cost_equivalence_to_csv_rows,
    recap_bootstrap_ci,
    recap_cost_utility,
    recap_coverage_curves,
    recap_low_cost_equivalence,
    write_case_jsonl,
    write_csv,
)
from recap.reporting import compact_metrics
from recap.relations import RELATION_FAMILIES, normalize_relation
from recap.vsr import prepare_vsr
from recap.whatsup import WHATUP_CONFIGS, WHATUP_GROUPS, prepare_whatsup


def _csv_items(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _named_paths(values: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        name = name.strip()
        if not name or name in out:
            raise ValueError(f"Invalid or duplicate run name: {name!r}")
        out[name] = Path(path.strip())
    return out


def _parse_relations(value: str) -> set[str] | None:
    items = {normalize_relation(item) for item in _csv_items(value)}
    items.discard("")
    return items or None


def _parse_relation_families(value: str) -> set[str] | None:
    items = {item.lower().replace("-", "_").strip() for item in _csv_items(value)}
    unknown = sorted(item for item in items if item not in RELATION_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown relation families {unknown}. Use one of: {sorted(RELATION_FAMILIES)}")
    return items or None


def _arg_or_env(value: str | None, env_name: str) -> str | None:
    value = str(value or "").strip()
    if value:
        return value
    env_value = os.environ.get(env_name, "").strip()
    return env_value or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone RECAP experiment pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_vsr = subparsers.add_parser("prepare-vsr", help="Download/process VSR and convert it to RECAP canonical JSONL.")
    p_vsr.add_argument("--split", default="test")
    p_vsr.add_argument("--dataset-path", default="random", help="HF dataset path or shortcut: random, zeroshot.")
    p_vsr.add_argument("--metadata-file", default="", help="Local VSR metadata file (.jsonl/.json/.csv/.parquet), bypassing Hugging Face.")
    p_vsr.add_argument("--coco-root", default="", help="Local COCO root containing train2017/val2017 images.")
    p_vsr.add_argument("--image-dir", default="", help="Optional directory to copy/download selected VSR images into.")
    p_vsr.add_argument("--output", required=True)
    p_vsr.add_argument("--cache-dir", default=None)
    p_vsr.add_argument("--hf-endpoint", default="", help="HF Hub endpoint, for example https://hf-mirror.com.")
    p_vsr.add_argument("--local-files-only", action="store_true", help="Use Hugging Face local cache only; do not attempt network access.")
    p_vsr.add_argument("--metadata-only", action="store_true", help="Do not copy/download images; write image filenames or URLs only.")
    p_vsr.add_argument("--allow-missing-images", action="store_true", help="Allow unresolved VSR image paths; useful only for non-visual debugging.")
    p_vsr.add_argument("--keep-non-left-right", action="store_true", help="Keep all spatial relations for controls; default keeps only left/right.")
    p_vsr.add_argument("--relations", default="", help="Comma-separated normalized relations to keep, for example above,below,inside,contains.")
    p_vsr.add_argument("--relation-families", default="", help=f"Comma-separated relation families to keep. Choices: {','.join(sorted(RELATION_FAMILIES))}.")
    p_vsr.add_argument("--limit", type=int, default=None)

    whatsup_choices = sorted([*WHATUP_CONFIGS, *WHATUP_GROUPS])
    p_whatsup = subparsers.add_parser("prepare-whatsup", help="Download/process WhatsUp/What'sUp and convert it to RECAP canonical JSONL.")
    p_whatsup.add_argument("--dataset", default="controlled_a", choices=whatsup_choices)
    p_whatsup.add_argument("--root-dir", default="data/whatsup", help="Directory for WhatsUp metadata and image archives.")
    p_whatsup.add_argument("--metadata-file", default="", help="Local metadata JSON for one concrete WhatsUp dataset.")
    p_whatsup.add_argument("--image-root", default="", help="Optional directory containing extracted images.")
    p_whatsup.add_argument("--coco-root", default="", help="Existing COCO 2017 root or val2017 directory for COCO QA splits.")
    p_whatsup.add_argument("--gqa-root", default="", help="Existing Visual Genome/GQA image root or vg_images directory for VG QA splits.")
    p_whatsup.add_argument("--output", required=True)
    p_whatsup.add_argument("--download", action="store_true", help="Download required metadata/images with gdown before processing.")
    p_whatsup.add_argument("--no-extract", action="store_true", help="Do not extract downloaded archives.")
    p_whatsup.add_argument("--metadata-only", action="store_true", help="Do not require local images; write image paths from metadata only.")
    p_whatsup.add_argument("--keep-non-left-right", action="store_true", help="Keep all parsed spatial relations for controls; default keeps only left/right.")
    p_whatsup.add_argument("--relations", default="", help="Comma-separated normalized relations to keep, for example above,below,inside,contains.")
    p_whatsup.add_argument("--relation-families", default="", help=f"Comma-separated relation families to keep. Choices: {','.join(sorted(RELATION_FAMILIES))}.")
    p_whatsup.add_argument("--positive-only", action="store_true", help="Keep only the first/correct caption option.")
    p_whatsup.add_argument("--limit", type=int, default=None)

    gsrbench_choices = sorted([*GSRBENCH_CONFIGS, *GSRBENCH_GROUPS])
    p_gsrbench = subparsers.add_parser(
        "prepare-gsrbench",
        help="Prepare the non-overlapping COCO/GQA two-object GSR-Bench extension.",
    )
    p_gsrbench.add_argument("--dataset", default="external_two_object", choices=gsrbench_choices)
    p_gsrbench.add_argument(
        "--root-dir",
        default="data/whatsup",
        help="Directory containing the official What'sUp/GSR-Bench metadata and image assets.",
    )
    p_gsrbench.add_argument("--metadata-file", default="", help="Local metadata JSON for one concrete split.")
    p_gsrbench.add_argument("--image-root", default="", help="Optional shared image directory for a single concrete split.")
    p_gsrbench.add_argument(
        "--coco-root",
        default="",
        help="Existing COCO 2017 root or val2017 directory; prevents downloading val2017.zip.",
    )
    p_gsrbench.add_argument(
        "--gqa-root",
        default="",
        help="Existing Visual Genome/GQA image root or vg_images directory.",
    )
    p_gsrbench.add_argument("--output", required=True)
    p_gsrbench.add_argument("--download", action="store_true", help="Download required official metadata/images with gdown.")
    p_gsrbench.add_argument("--no-extract", action="store_true")
    p_gsrbench.add_argument("--metadata-only", action="store_true")
    p_gsrbench.add_argument("--keep-non-left-right", action="store_true")
    p_gsrbench.add_argument("--relations", default="", help="Comma-separated normalized relations to keep.")
    p_gsrbench.add_argument(
        "--relation-families",
        default="",
        help=f"Comma-separated relation families to keep. Choices: {','.join(sorted(RELATION_FAMILIES))}.",
    )
    p_gsrbench.add_argument("--limit", type=int, default=None, help="Optional row limit per source split.")

    p_build = subparsers.add_parser("build-probes", help="Expand canonical samples into RECAP probes.")
    p_build.add_argument("--input", required=True)
    p_build.add_argument("--output", required=True)
    p_build.add_argument("--keep-non-left-right", action="store_true")
    p_build.add_argument("--probe-mode", default="full", choices=PROBE_MODES, help="Probe expansion set. profile_fast keeps the probes needed for the relation-profile detector.")
    p_build.add_argument("--question-template", default="canonical", choices=QUESTION_TEMPLATES)

    p_validate_images = subparsers.add_parser("validate-images", help="Check whether non-text-only RECAP probes can load their images.")
    p_validate_images.add_argument("--input", required=True, help="Canonical sample JSONL or probe JSONL.")
    p_validate_images.add_argument("--output", default="", help="Optional JSON report path.")
    p_validate_images.add_argument("--is-probes", action="store_true", help="Input is already a probe JSONL; otherwise probes are built first.")
    p_validate_images.add_argument("--keep-non-left-right", action="store_true")
    p_validate_images.add_argument("--probe-mode", default="full", choices=PROBE_MODES, help="Probe expansion set used when --is-probes is not set.")
    p_validate_images.add_argument("--question-template", default="canonical", choices=QUESTION_TEMPLATES)
    p_validate_images.add_argument("--examples", type=int, default=20)

    p_audit = subparsers.add_parser("audit-data", help="Summarize canonical relation/task distributions before running probes.")
    p_audit.add_argument("--input", required=True)
    p_audit.add_argument("--output", required=True)
    p_audit.add_argument("--examples", type=int, default=3)

    p_qwen = subparsers.add_parser("score-qwen-direct", help="Score probes with a direct Qwen2.5/3-VL likelihood backend.")
    p_qwen.add_argument("--probes", required=True)
    p_qwen.add_argument("--output", required=True)
    p_qwen.add_argument("--pretrained", required=True)
    p_qwen.add_argument("--device", default="cuda")
    p_qwen.add_argument("--device-map", default="auto")
    p_qwen.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p_qwen.add_argument("--attn-implementation", default="")
    p_qwen.add_argument("--min-pixels", type=int, default=50176)
    p_qwen.add_argument("--max-pixels", type=int, default=50176)
    p_qwen.add_argument("--use-fast-processor", action="store_true")
    p_qwen.add_argument("--debug-forward", action="store_true")
    p_qwen.add_argument("--target-delimiter", default=" ")
    p_qwen.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")

    p_llava = subparsers.add_parser("score-llava-direct", help="Score probes with a direct LLaVA HF likelihood backend.")
    p_llava.add_argument("--probes", required=True)
    p_llava.add_argument("--output", required=True)
    p_llava.add_argument("--pretrained", required=True)
    p_llava.add_argument("--revision", default="main")
    p_llava.add_argument("--device", default="cuda")
    p_llava.add_argument("--device-map", default="auto")
    p_llava.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p_llava.add_argument("--trust-remote-code", action="store_true")
    p_llava.add_argument("--attn-implementation", default="")
    p_llava.add_argument("--chat-template", default="")
    p_llava.add_argument("--debug-forward", action="store_true")
    p_llava.add_argument("--target-delimiter", default=" ")
    p_llava.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")

    p_internvl = subparsers.add_parser("score-internvl-direct", help="Score probes with a direct InternVL HF likelihood backend.")
    p_internvl.add_argument("--probes", required=True)
    p_internvl.add_argument("--output", required=True)
    p_internvl.add_argument("--pretrained", required=True)
    p_internvl.add_argument("--revision", default="main")
    p_internvl.add_argument("--device", default="cuda")
    p_internvl.add_argument("--device-map", default="auto")
    p_internvl.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    p_internvl.add_argument("--trust-remote-code", action="store_true")
    p_internvl.add_argument("--low-cpu-mem-usage", action="store_true")
    p_internvl.add_argument("--attn-implementation", default="")
    p_internvl.add_argument("--min-patches", type=int, default=1)
    p_internvl.add_argument("--max-patches", type=int, default=12)
    p_internvl.add_argument("--debug-forward", action="store_true")
    p_internvl.add_argument("--target-delimiter", default=" ")
    p_internvl.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")

    p_aggregate = subparsers.add_parser("aggregate", help="Aggregate yes/no probe losses into RECAP metrics.")
    p_aggregate.add_argument("--scores", required=True)
    p_aggregate.add_argument("--output", required=True)
    p_aggregate.add_argument("--samples-output", default="")

    p_recap_ablation = subparsers.add_parser("recap-ablation", help="Run offline RECAP component ablations from probe scores.")
    p_recap_ablation.add_argument("--scores", required=True, help="Probe scores JSONL from a RECAP run.")
    p_recap_ablation.add_argument("--output", required=True, help="Compact ablation JSON output path.")
    p_recap_ablation.add_argument("--coverage", type=int, default=80)
    p_recap_ablation.add_argument(
        "--risks",
        default="",
        help=f"Comma-separated ablation rows. Default: {','.join(DEFAULT_RECAP_ABLATION_RISKS)}",
    )
    p_recap_ablation.add_argument("--include-auprc", action="store_true", help="Also report AUPRC columns.")
    p_recap_ablation.add_argument("--include-by-family", dest="include_by_family", action="store_true", default=True)
    p_recap_ablation.add_argument("--no-by-family", dest="include_by_family", action="store_false")
    p_recap_ablation.add_argument("--include-by-relation", action="store_true", help="Also include per-relation rows.")

    p_prompt_robustness = subparsers.add_parser(
        "prompt-robustness-summary",
        help="Summarize fixed-template RECAP runs without selecting the best prompt.",
    )
    p_prompt_robustness.add_argument(
        "--run",
        action="append",
        required=True,
        help="Template and run directory as NAME=PATH; pass once per fixed template.",
    )
    p_prompt_robustness.add_argument("--output", required=True)
    p_prompt_robustness.add_argument("--csv-output", default="")
    p_prompt_robustness.add_argument("--tex-output", default="")
    p_prompt_robustness.add_argument("--risks", default=",".join(DEFAULT_ROBUSTNESS_RISKS))

    p_recap_curves = subparsers.add_parser("recap-curves", help="Export risk-coverage curves from scored RECAP probes.")
    p_recap_curves.add_argument("--scores", required=True)
    p_recap_curves.add_argument("--output", required=True, help="JSON output path.")
    p_recap_curves.add_argument("--csv-output", default="", help="Optional flat CSV output path for plotting.")
    p_recap_curves.add_argument(
        "--risks",
        default="confidence,recap_evidence,rice_recap_selector,recap_img_pair,recap_anti_delta",
        help="Comma-separated risk names.",
    )
    p_recap_curves.add_argument("--min-coverage", type=int, default=10)
    p_recap_curves.add_argument("--max-coverage", type=int, default=100)
    p_recap_curves.add_argument("--step", type=int, default=5)

    p_recap_cost = subparsers.add_parser("recap-cost-utility", help="Export compute-utility metrics for low-cost RECAP variants.")
    p_recap_cost.add_argument("--scores", required=True)
    p_recap_cost.add_argument("--output", required=True)
    p_recap_cost.add_argument("--coverage", type=int, default=80)
    p_recap_cost.add_argument("--risks", default=",".join(LOW_COST_VARIANTS), help="Comma-separated risk names.")

    p_recap_bootstrap = subparsers.add_parser("recap-bootstrap-ci", help="Bootstrap confidence intervals from scored RECAP probes.")
    p_recap_bootstrap.add_argument("--scores", required=True)
    p_recap_bootstrap.add_argument("--output", required=True, help="JSON output path.")
    p_recap_bootstrap.add_argument("--csv-output", default="", help="Optional flat CSV output path.")
    p_recap_bootstrap.add_argument("--coverage", type=int, default=80)
    p_recap_bootstrap.add_argument("--risks", default=",".join(LOW_COST_VARIANTS), help="Comma-separated risk names.")
    p_recap_bootstrap.add_argument("--n-bootstrap", type=int, default=1000)
    p_recap_bootstrap.add_argument("--seed", type=int, default=13)
    p_recap_bootstrap.add_argument("--ci", type=float, default=0.95)

    p_low_cost_check = subparsers.add_parser("recap-low-cost-check", help="Verify low-cost RECAP variants from filtered probe subsets.")
    p_low_cost_check.add_argument("--scores", required=True)
    p_low_cost_check.add_argument("--output", required=True, help="JSON output path.")
    p_low_cost_check.add_argument("--csv-output", default="", help="Optional flat CSV output path.")
    p_low_cost_check.add_argument("--coverage", type=int, default=80)
    p_low_cost_check.add_argument("--variants", default=",".join(LOW_COST_VARIANTS), help="Comma-separated variant names.")
    p_low_cost_check.add_argument("--tolerance", type=float, default=1e-8)

    p_recap_cases = subparsers.add_parser("recap-case-studies", help="Extract qualitative RECAP case studies from scored probes.")
    p_recap_cases.add_argument("--scores", required=True)
    p_recap_cases.add_argument("--output", required=True, help="JSON output path.")
    p_recap_cases.add_argument("--jsonl-output", default="", help="Optional flattened JSONL case-study output path.")
    p_recap_cases.add_argument("--baseline", default="confidence")
    p_recap_cases.add_argument("--method", default="recap_evidence")
    p_recap_cases.add_argument("--coverage", type=int, default=80)
    p_recap_cases.add_argument("--examples", type=int, default=5)

    p_filter_recap = subparsers.add_parser("filter-recap-probes", help="Filter a full RECAP probe JSONL down to one low-cost variant.")
    p_filter_recap.add_argument("--input", required=True, help="Input probe JSONL.")
    p_filter_recap.add_argument("--output", required=True, help="Filtered probe JSONL.")
    p_filter_recap.add_argument(
        "--variant",
        required=True,
        choices=sorted(set(LOW_COST_VARIANTS) | {"selector_claim_delta", "selector_anti_delta", "selector_pair_delta", "selector_img_pair", "recap_text_pair"}),
    )

    p_compact = subparsers.add_parser("compact-metrics", help="Write a compact paper-table subset from a full metrics JSON.")
    p_compact.add_argument("--input", required=True)
    p_compact.add_argument("--output", required=True)
    p_compact.add_argument("--coverage", type=int, default=80)
    p_compact.add_argument("--risks", default="", help="Comma-separated risk prefixes. Default picks a main-table set.")
    p_compact.add_argument("--include-by-family", dest="include_by_family", action="store_true", default=True, help="Include main relation-family rows. This is the default.")
    p_compact.add_argument("--no-by-family", dest="include_by_family", action="store_false", help="Keep only overall rows.")
    p_compact.add_argument("--include-by-relation", action="store_true", help="Also include per-relation rows. Use only for debugging specific relations.")

    p_qwen_pilot = subparsers.add_parser("run-qwen-direct", help="Build probes, score with direct Qwen2.5/3-VL, and aggregate metrics.")
    p_qwen_pilot.add_argument("--input", required=True, help="Canonical RECAP JSONL.")
    p_qwen_pilot.add_argument("--work-dir", required=True)
    p_qwen_pilot.add_argument("--pretrained", required=True)
    p_qwen_pilot.add_argument("--device", default="cuda")
    p_qwen_pilot.add_argument("--device-map", default="auto")
    p_qwen_pilot.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p_qwen_pilot.add_argument("--attn-implementation", default="")
    p_qwen_pilot.add_argument("--min-pixels", type=int, default=50176)
    p_qwen_pilot.add_argument("--max-pixels", type=int, default=50176)
    p_qwen_pilot.add_argument("--use-fast-processor", action="store_true")
    p_qwen_pilot.add_argument("--debug-forward", action="store_true")
    p_qwen_pilot.add_argument("--target-delimiter", default=" ")
    p_qwen_pilot.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")
    p_qwen_pilot.add_argument("--keep-non-left-right", action="store_true", help="Build probes for all relations in the input instead of filtering to left/right.")
    p_qwen_pilot.add_argument("--probe-mode", default="full", choices=PROBE_MODES, help="Probe expansion set. Defaults to full for exact old behavior.")
    p_qwen_pilot.add_argument("--question-template", default="canonical", choices=QUESTION_TEMPLATES)
    p_qwen_pilot.add_argument("--limit", type=int, default=None, help="Optional sample limit for model smoke tests.")
    p_qwen_pilot.add_argument("--resume", action="store_true", help="Resume from incrementally checkpointed probe scores.")

    p_llava_pilot = subparsers.add_parser("run-llava-direct", help="Build probes, score with direct LLaVA HF, and aggregate metrics.")
    p_llava_pilot.add_argument("--input", required=True, help="Canonical RECAP JSONL.")
    p_llava_pilot.add_argument("--work-dir", required=True)
    p_llava_pilot.add_argument("--pretrained", required=True)
    p_llava_pilot.add_argument("--revision", default="main")
    p_llava_pilot.add_argument("--device", default="cuda")
    p_llava_pilot.add_argument("--device-map", default="auto")
    p_llava_pilot.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p_llava_pilot.add_argument("--trust-remote-code", action="store_true")
    p_llava_pilot.add_argument("--attn-implementation", default="")
    p_llava_pilot.add_argument("--chat-template", default="")
    p_llava_pilot.add_argument("--debug-forward", action="store_true")
    p_llava_pilot.add_argument("--target-delimiter", default=" ")
    p_llava_pilot.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")
    p_llava_pilot.add_argument("--keep-non-left-right", action="store_true", help="Build probes for all relations in the input instead of filtering to left/right.")
    p_llava_pilot.add_argument("--probe-mode", default="full", choices=PROBE_MODES, help="Probe expansion set. profile_fast is useful for slow HF backends.")
    p_llava_pilot.add_argument("--question-template", default="canonical", choices=QUESTION_TEMPLATES)
    p_llava_pilot.add_argument("--limit", type=int, default=None, help="Optional sample limit for model smoke tests.")
    p_llava_pilot.add_argument("--resume", action="store_true", help="Resume from incrementally checkpointed probe scores.")

    p_internvl_pilot = subparsers.add_parser("run-internvl-direct", help="Build probes, score with direct InternVL HF, and aggregate metrics.")
    p_internvl_pilot.add_argument("--input", required=True, help="Canonical RECAP JSONL.")
    p_internvl_pilot.add_argument("--work-dir", required=True)
    p_internvl_pilot.add_argument("--pretrained", required=True)
    p_internvl_pilot.add_argument("--revision", default="main")
    p_internvl_pilot.add_argument("--device", default="cuda")
    p_internvl_pilot.add_argument("--device-map", default="auto")
    p_internvl_pilot.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    p_internvl_pilot.add_argument("--trust-remote-code", action="store_true")
    p_internvl_pilot.add_argument("--low-cpu-mem-usage", action="store_true")
    p_internvl_pilot.add_argument("--attn-implementation", default="")
    p_internvl_pilot.add_argument("--min-patches", type=int, default=1)
    p_internvl_pilot.add_argument("--max-patches", type=int, default=12)
    p_internvl_pilot.add_argument("--debug-forward", action="store_true")
    p_internvl_pilot.add_argument("--target-delimiter", default=" ")
    p_internvl_pilot.add_argument("--allow-missing-images", action="store_true", help="Do not fail when a visual probe cannot load an image; useful only for debugging.")
    p_internvl_pilot.add_argument("--keep-non-left-right", action="store_true", help="Build probes for all relations in the input instead of filtering to left/right.")
    p_internvl_pilot.add_argument("--probe-mode", default="full", choices=PROBE_MODES, help="Probe expansion set. profile_fast is useful for slow HF backends.")
    p_internvl_pilot.add_argument("--question-template", default="canonical", choices=QUESTION_TEMPLATES)
    p_internvl_pilot.add_argument("--limit", type=int, default=None, help="Optional sample limit for model smoke tests.")

    args = parser.parse_args()

    if args.command == "prepare-vsr":
        canonical = prepare_vsr(
            split=args.split,
            dataset_path=args.dataset_path,
            metadata_file=args.metadata_file or None,
            coco_root=args.coco_root or None,
            output_image_dir=args.image_dir or None,
            download_images=not args.metadata_only,
            local_files_only=args.local_files_only,
            cache_dir=args.cache_dir,
            hf_endpoint=args.hf_endpoint or None,
            limit=args.limit,
            left_right_only=not args.keep_non_left_right and not args.relations and not args.relation_families,
            relations=_parse_relations(args.relations),
            relation_families=_parse_relation_families(args.relation_families),
            allow_missing_images=args.allow_missing_images or args.metadata_only,
        )
        write_jsonl(args.output, canonical)
        print(f"Wrote {len(canonical)} VSR canonical samples to {args.output}")
        return

    if args.command == "prepare-whatsup":
        canonical = prepare_whatsup(
            dataset=args.dataset,
            root_dir=args.root_dir,
            metadata_file=args.metadata_file or None,
            image_root=args.image_root or None,
            coco_root=_arg_or_env(args.coco_root, "COCO_ROOT"),
            gqa_root=_arg_or_env(args.gqa_root, "GQA_ROOT"),
            download=args.download,
            extract=not args.no_extract,
            metadata_only=args.metadata_only,
            left_right_only=not args.keep_non_left_right and not args.relations and not args.relation_families,
            relations=_parse_relations(args.relations),
            relation_families=_parse_relation_families(args.relation_families),
            positive_only=args.positive_only,
            limit=args.limit,
        )
        write_jsonl(args.output, canonical)
        print(f"Wrote {len(canonical)} WhatsUp canonical samples to {args.output}")
        return

    if args.command == "prepare-gsrbench":
        canonical = prepare_gsrbench(
            dataset=args.dataset,
            root_dir=args.root_dir,
            metadata_file=args.metadata_file or None,
            image_root=args.image_root or None,
            coco_root=_arg_or_env(args.coco_root, "COCO_ROOT"),
            gqa_root=_arg_or_env(args.gqa_root, "GQA_ROOT"),
            download=args.download,
            extract=not args.no_extract,
            metadata_only=args.metadata_only,
            left_right_only=not args.keep_non_left_right and not args.relations and not args.relation_families,
            relations=_parse_relations(args.relations),
            relation_families=_parse_relation_families(args.relation_families),
            limit=args.limit,
        )
        write_jsonl(args.output, canonical)
        print(f"Wrote {len(canonical)} GSR-Bench canonical samples to {args.output}")
        return

    if args.command == "build-probes":
        samples = read_jsonl(args.input)
        probes = build_probe_dataset(
            samples,
            require_left_right=not args.keep_non_left_right,
            probe_mode=args.probe_mode,
            question_template=args.question_template,
        )
        write_jsonl(args.output, probes)
        print(f"Wrote {len(probes)} probes from {len(samples)} samples to {args.output}")
        return

    if args.command == "validate-images":
        rows = read_jsonl(args.input)
        probes = rows if args.is_probes else build_probe_dataset(
            rows,
            require_left_right=not args.keep_non_left_right,
            probe_mode=args.probe_mode,
            question_template=args.question_template,
        )
        report = validate_probe_images(probes, limit_examples=args.examples)
        if args.output:
            write_json(args.output, report)
        print(report)
        if report["missing_visual_count"]:
            raise SystemExit(2)
        return

    if args.command == "audit-data":
        samples = read_jsonl(args.input)
        report = audit_samples(samples, examples_per_relation=args.examples)
        write_json(args.output, report)
        print(
            f"Audit rows={report['num_rows']} relations={report['relations']} "
            f"answers={report['answers']} choice_groups={report['choice_groups']['num_groups']}"
        )
        return

    if args.command == "score-qwen-direct":
        from recap.qwen_direct_backend import score_probes_with_qwen_direct

        probes = read_jsonl(args.probes)
        scores = score_probes_with_qwen_direct(
            probes,
            pretrained=args.pretrained,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
            target_delimiter=args.target_delimiter,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, scores)
        print(f"Wrote {len(scores)} Qwen direct scored probes to {args.output}")
        return

    if args.command == "score-llava-direct":
        from recap.llava_direct_backend import score_probes_with_llava_direct

        probes = read_jsonl(args.probes)
        scores = score_probes_with_llava_direct(
            probes,
            pretrained=args.pretrained,
            revision=args.revision,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation or None,
            chat_template=args.chat_template or None,
            target_delimiter=args.target_delimiter,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, scores)
        print(f"Wrote {len(scores)} LLaVA direct scored probes to {args.output}")
        return

    if args.command == "score-internvl-direct":
        from recap.internvl_direct_backend import score_probes_with_internvl_direct

        probes = read_jsonl(args.probes)
        scores = score_probes_with_internvl_direct(
            probes,
            pretrained=args.pretrained,
            revision=args.revision,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            attn_implementation=args.attn_implementation or None,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
            target_delimiter=args.target_delimiter,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, scores)
        print(f"Wrote {len(scores)} InternVL direct scored probes to {args.output}")
        return

    if args.command == "aggregate":
        scores = read_jsonl(args.scores)
        result = aggregate_scores(scores)
        write_json(args.output, result["metrics"])
        if args.samples_output:
            write_jsonl(args.samples_output, result["samples"])
        print(f"Wrote metrics for {len(result['samples'])} samples to {args.output}")
        return

    if args.command == "recap-ablation":
        scores = read_jsonl(args.scores)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()] if args.risks else None
        report = ablate_recap_probe_scores(
            scores,
            coverage=args.coverage,
            risks=risks,
            include_by_family=args.include_by_family,
            include_by_relation=args.include_by_relation,
            include_auprc=args.include_auprc,
        )
        write_json(args.output, report)
        print(f"Wrote RECAP ablation report for {int(report['overview']['num_samples'])} samples to {args.output}")
        return

    if args.command == "prompt-robustness-summary":
        run_dirs = _named_paths(args.run)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()]
        report = summarize_prompt_robustness(run_dirs, risks=risks)
        write_json(args.output, report)
        if args.csv_output:
            write_csv(args.csv_output, prompt_robustness_to_csv_rows(report))
        if args.tex_output:
            Path(args.tex_output).write_text(prompt_robustness_latex(report), encoding="utf-8")
        print(
            f"Wrote prompt robustness summary for {report['num_templates']} templates "
            f"and {report['num_samples']} samples to {args.output}"
        )
        return

    if args.command == "recap-curves":
        scores = read_jsonl(args.scores)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()] if args.risks else None
        report = recap_coverage_curves(
            scores,
            risks=risks,
            min_coverage=args.min_coverage,
            max_coverage=args.max_coverage,
            step=args.step,
        )
        write_json(args.output, report)
        if args.csv_output:
            write_csv(args.csv_output, coverage_curves_to_csv_rows(report))
        print(f"Wrote RECAP coverage curves for {int(report['overview']['num_samples'])} samples to {args.output}")
        return

    if args.command == "recap-cost-utility":
        scores = read_jsonl(args.scores)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()] if args.risks else None
        report = recap_cost_utility(scores, risks=risks, coverage=args.coverage)
        write_json(args.output, report)
        print(f"Wrote RECAP cost-utility report for {int(report['overview']['num_samples'])} samples to {args.output}")
        return

    if args.command == "recap-bootstrap-ci":
        scores = read_jsonl(args.scores)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()] if args.risks else None
        report = recap_bootstrap_ci(
            scores,
            risks=risks,
            coverage=args.coverage,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            ci=args.ci,
        )
        write_json(args.output, report)
        if args.csv_output:
            write_csv(args.csv_output, bootstrap_ci_to_csv_rows(report))
        print(f"Wrote RECAP bootstrap CI report for {int(report['overview']['num_samples'])} samples to {args.output}")
        return

    if args.command == "recap-low-cost-check":
        scores = read_jsonl(args.scores)
        variants = [item.strip() for item in args.variants.split(",") if item.strip()] if args.variants else None
        report = recap_low_cost_equivalence(
            scores,
            variants=variants,
            coverage=args.coverage,
            tolerance=args.tolerance,
        )
        write_json(args.output, report)
        if args.csv_output:
            write_csv(args.csv_output, low_cost_equivalence_to_csv_rows(report))
        print(f"Wrote RECAP low-cost equivalence report for {int(report['overview']['num_samples'])} samples to {args.output}")
        return

    if args.command == "recap-case-studies":
        scores = read_jsonl(args.scores)
        report = extract_recap_case_studies(
            scores,
            baseline=args.baseline,
            method=args.method,
            coverage=args.coverage,
            examples=args.examples,
        )
        write_json(args.output, report)
        if args.jsonl_output:
            write_case_jsonl(args.jsonl_output, report)
        print(f"Wrote RECAP case studies to {args.output}")
        return

    if args.command == "filter-recap-probes":
        probes = read_jsonl(args.input)
        filtered = filter_recap_probes(probes, variant=args.variant)
        write_jsonl(args.output, filtered)
        print(f"Wrote {len(filtered)} filtered probes from {len(probes)} input probes to {args.output}")
        return

    if args.command == "compact-metrics":
        metrics = read_json(args.input)
        risks = [item.strip() for item in args.risks.split(",") if item.strip()] if args.risks else None
        write_json(
            args.output,
            compact_metrics(
                metrics,
                risks=risks,
                coverage=args.coverage,
                include_by_family=args.include_by_family,
                include_by_relation=args.include_by_relation,
            ),
        )
        print(f"Wrote compact metrics to {args.output}")
        return

    if args.command == "run-qwen-direct":
        from recap.qwen_direct_backend import score_probes_with_qwen_direct

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        samples = read_jsonl(args.input)
        if args.limit is not None:
            samples = samples[: args.limit]
        probes = build_probe_dataset(
            samples,
            require_left_right=not args.keep_non_left_right,
            probe_mode=args.probe_mode,
            question_template=args.question_template,
        )
        probes_path = work_dir / "probes.jsonl"
        scores_path = work_dir / "probe_scores.jsonl"
        metrics_path = work_dir / "metrics.json"
        samples_path = work_dir / "sample_scores.jsonl"
        write_jsonl(probes_path, probes)
        existing_scores = read_jsonl(scores_path) if args.resume and scores_path.exists() else []
        completed = {(str(row.get("sample_id", "")), str(row.get("probe", ""))) for row in existing_scores}
        pending_probes = [
            probe
            for probe in probes
            if (str(probe.get("sample_id", "")), str(probe.get("probe", ""))) not in completed
        ]
        new_scores = []
        if pending_probes:
            checkpoint_mode = "a" if existing_scores else "w"
            with scores_path.open(checkpoint_mode, encoding="utf-8") as checkpoint:
                def checkpoint_score(record):
                    checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
                    checkpoint.flush()

                new_scores = score_probes_with_qwen_direct(
                    pending_probes,
                    pretrained=args.pretrained,
                    device=args.device,
                    device_map=args.device_map,
                    dtype=args.dtype,
                    attn_implementation=args.attn_implementation or None,
                    min_pixels=args.min_pixels,
                    max_pixels=args.max_pixels,
                    use_fast_processor=args.use_fast_processor,
                    target_delimiter=args.target_delimiter,
                    debug_forward=args.debug_forward,
                    strict_images=not args.allow_missing_images,
                    on_score=checkpoint_score,
                )
        scores = existing_scores + new_scores
        write_jsonl(scores_path, scores)
        result = aggregate_scores(scores)
        write_json(metrics_path, result["metrics"])
        write_jsonl(samples_path, result["samples"])
        print(
            f"Wrote {len(probes)} probes, {len(scores)} Qwen direct probe scores "
            f"({len(existing_scores)} resumed), and metrics to {work_dir}"
        )
        return

    if args.command == "run-llava-direct":
        from recap.llava_direct_backend import score_probes_with_llava_direct

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        samples = read_jsonl(args.input)
        if args.limit is not None:
            samples = samples[: args.limit]
        probes = build_probe_dataset(
            samples,
            require_left_right=not args.keep_non_left_right,
            probe_mode=args.probe_mode,
            question_template=args.question_template,
        )
        probes_path = work_dir / "probes.jsonl"
        scores_path = work_dir / "probe_scores.jsonl"
        metrics_path = work_dir / "metrics.json"
        samples_path = work_dir / "sample_scores.jsonl"
        write_jsonl(probes_path, probes)
        existing_scores = read_jsonl(scores_path) if args.resume and scores_path.exists() else []
        completed = {(str(row.get("sample_id", "")), str(row.get("probe", ""))) for row in existing_scores}
        pending_probes = [
            probe
            for probe in probes
            if (str(probe.get("sample_id", "")), str(probe.get("probe", ""))) not in completed
        ]
        new_scores = []
        if pending_probes:
            checkpoint_mode = "a" if existing_scores else "w"
            with scores_path.open(checkpoint_mode, encoding="utf-8") as checkpoint:
                def checkpoint_score(record):
                    checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
                    checkpoint.flush()

                new_scores = score_probes_with_llava_direct(
                    pending_probes,
                    pretrained=args.pretrained,
                    revision=args.revision,
                    device=args.device,
                    device_map=args.device_map,
                    dtype=args.dtype,
                    trust_remote_code=args.trust_remote_code,
                    attn_implementation=args.attn_implementation or None,
                    chat_template=args.chat_template or None,
                    target_delimiter=args.target_delimiter,
                    debug_forward=args.debug_forward,
                    strict_images=not args.allow_missing_images,
                    on_score=checkpoint_score,
                )
        scores = existing_scores + new_scores
        write_jsonl(scores_path, scores)
        result = aggregate_scores(scores)
        write_json(metrics_path, result["metrics"])
        write_jsonl(samples_path, result["samples"])
        print(
            f"Wrote {len(probes)} probes, {len(scores)} LLaVA direct probe scores "
            f"({len(existing_scores)} resumed), and metrics to {work_dir}"
        )
        return

    if args.command == "run-internvl-direct":
        from recap.internvl_direct_backend import score_probes_with_internvl_direct

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        samples = read_jsonl(args.input)
        if args.limit is not None:
            samples = samples[: args.limit]
        probes = build_probe_dataset(
            samples,
            require_left_right=not args.keep_non_left_right,
            probe_mode=args.probe_mode,
            question_template=args.question_template,
        )
        probes_path = work_dir / "probes.jsonl"
        scores_path = work_dir / "probe_scores.jsonl"
        metrics_path = work_dir / "metrics.json"
        samples_path = work_dir / "sample_scores.jsonl"
        write_jsonl(probes_path, probes)
        scores = score_probes_with_internvl_direct(
            probes,
            pretrained=args.pretrained,
            revision=args.revision,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            attn_implementation=args.attn_implementation or None,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
            target_delimiter=args.target_delimiter,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(scores_path, scores)
        result = aggregate_scores(scores)
        write_json(metrics_path, result["metrics"])
        write_jsonl(samples_path, result["samples"])
        print(f"Wrote {len(probes)} probes, {len(scores)} InternVL direct probe scores, and metrics to {work_dir}")
        return


if __name__ == "__main__":
    main()
