"""Build compact mechanism and AURC tables from cached sample scores."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from recap.io import read_jsonl
from recap.metrics import aurc, rank_norm, roc_auc
from recap.prompt_robustness import image_evidence_components


RUNS = (
    ("Qwen3-8B", "VSR", "qwen3_8b_recap_vsr_other_relations", True),
    ("Qwen3-8B", "What'sUp", "qwen3_8b_recap_whatsup_controlled_other_relations", True),
    ("InternVL-8B", "VSR", "internvl3_5_8b_hf_vsr_other_relations", False),
    ("InternVL-8B", "What'sUp", "internvl3_5_8b_hf_whatsup_controlled_other_relations", False),
    ("LLaVA-7B", "VSR", "llava15_7b_hf_vsr_other_relations", False),
    ("LLaVA-7B", "What'sUp", "llava15_7b_hf_whatsup_controlled_other_relations", False),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/paper_artifacts")
    args = parser.parse_args()
    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mechanism_rows: list[dict[str, Any]] = []
    aurc_rows: list[dict[str, Any]] = []
    for model, dataset, run_name, use_selector in RUNS:
        samples = read_jsonl(runs_root / run_name / "sample_scores.jsonl")
        risks = mechanism_risks(samples)
        errors = [float(sample["error"]) for sample in samples]
        hallucinations = [float(sample["hallucination"]) for sample in samples]
        confidence = [float(sample["confidence_risk"]) for sample in samples]
        selector = [
            max(conf_rank, img_rank)
            for conf_rank, img_rank in zip(rank_norm(confidence), rank_norm(risks["AC + support"]))
        ]

        for variant, scores in (("Confidence", confidence), *risks.items(), ("AC + confidence veto", selector)):
            mechanism_rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "variant": variant,
                    "hallucination_auroc": roc_auc(hallucinations, scores),
                }
            )

        policy = selector if use_selector else risks["AC + support"]
        aurc_rows.append(
            {
                "model": model,
                "dataset": dataset,
                "policy": "RECAP-Selector" if use_selector else "RECAP-Img",
                "confidence_aurc": aurc(errors, confidence),
                "policy_aurc": aurc(errors, policy),
            }
        )

    write_csv(output_dir / "core_mechanism_ablation.csv", mechanism_rows)
    write_csv(output_dir / "aurc_summary.csv", aurc_rows)


def mechanism_risks(samples: list[dict[str, Any]]) -> dict[str, list[float]]:
    risks = {
        "Claim only": [],
        "Symmetric pair": [],
        "AC claim+anti": [],
        "AC + support": [],
    }
    for sample in samples:
        claim, anti, support, has_contrast = image_evidence_components(sample)
        if claim is None or not has_contrast:
            for values in risks.values():
                values.append(0.0)
            continue
        predicted_yes = str(sample.get("direct_pred", "")).lower() == "yes"
        risks["Claim only"].append(-(claim if predicted_yes else -claim))
        symmetric_margin = claim - anti - support
        risks["Symmetric pair"].append(-(symmetric_margin if predicted_yes else -symmetric_margin))
        no_support_margin = claim - anti if predicted_yes else max(-claim, anti)
        risks["AC claim+anti"].append(-no_support_margin)
        full_margin = symmetric_margin if predicted_yes else max(-claim, anti, support)
        risks["AC + support"].append(-full_margin)
    return risks


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
