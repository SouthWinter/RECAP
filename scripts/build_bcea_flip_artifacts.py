"""Evaluate a BCEA-style horizontal-flip score on compatible left/right claims."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_problem_mitigation_artifacts import (  # noqa: E402
    is_calibration_sample,
    online_selector_scores,
    prepare_samples,
    quantile_threshold,
    threshold_metric_row,
)
from recap.io import read_jsonl, write_jsonl  # noqa: E402
from recap.metrics import average_precision, mean, roc_auc  # noqa: E402


RUNS = (
    (
        "VSR",
        "qwen3_8b_bcea_flip_vsr_left_right/probe_scores.jsonl",
        "qwen3_8b_recap_vcd_vsr_other_relations/probe_scores.jsonl",
    ),
    (
        "What'sUp",
        "qwen3_8b_bcea_flip_whatsup_left_right/probe_scores.jsonl",
        "qwen3_8b_recap_vcd_whatsup_controlled_other_relations/probe_scores.jsonl",
    ),
)

RISKS = (
    ("Confidence", "confidence_risk"),
    ("BCEA-Flip", "bcea_flip_risk"),
    ("RECAP-Img", "recap_answer_conditioned_img_ablation_risk"),
    ("RECAP-Selector", "__online_selector__"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/bcea_flip_artifacts")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_rows: list[dict[str, Any]] = []
    prevalence_rows: list[dict[str, Any]] = []
    for dataset, profile_relpath, recap_relpath in RUNS:
        profile_path = runs_root / profile_relpath
        profile = prepare_samples(load_profile_records(runs_root, profile_path))
        recap = {
            str(sample["sample_id"]): sample
            for sample in prepare_samples(read_jsonl(runs_root / recap_relpath))
            if sample["relation_family"] == "left_right"
        }
        samples = merge_recap_risk(profile, recap)
        prevalence_rows.append(
            {
                "dataset": dataset,
                "samples": len(samples),
                "direct_error_rate": mean([float(sample["error"]) for sample in samples]),
                "hallucination_prevalence": mean([float(sample["hallucination"]) for sample in samples]),
                "negative_claims": sum(bool(sample["target_is_negative"]) for sample in samples),
            }
        )
        split_rows.extend(evaluate_splits(dataset, samples))

    summary_rows = summarize(split_rows)
    write_csv(output_dir / "bcea_flip_multiseed.csv", split_rows)
    write_csv(output_dir / "bcea_flip_summary.csv", summary_rows)
    write_csv(output_dir / "bcea_flip_prevalence.csv", prevalence_rows)
    (output_dir / "bcea_flip_table.tex").write_text(latex_table(summary_rows), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "scope": "Qwen3-VL-8B left/right claims only",
                "baseline": (
                    "BCEA horizontal-flip evidence score adapted to the relation "
                    "asserted by the frozen yes/no answer"
                ),
                "protocol": "20 group/image-disjoint 20% calibration splits",
                "results": summary_rows,
                "prevalence": prevalence_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_profile_records(runs_root: Path, profile_path: Path) -> list[dict[str, Any]]:
    if profile_path.exists():
        return read_jsonl(profile_path)
    shard_paths = sorted(
        (runs_root / "qwen3_8b_bcea_flip_whatsup_shards").glob(
            "shard_*/probe_scores.jsonl"
        )
    )
    if not shard_paths:
        raise FileNotFoundError(profile_path)
    records = [record for path in shard_paths for record in read_jsonl(path)]
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(profile_path, records)
    return records


def merge_recap_risk(
    profile: list[dict[str, Any]], recap: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for sample in profile:
        other = recap.get(str(sample["sample_id"]))
        if other is None:
            raise ValueError(f"Missing RECAP sample for {sample['sample_id']}")
        for key in ("error", "hallucination", "direct_pred", "direct_target"):
            if sample[key] != other[key]:
                raise ValueError(f"Mismatched {key} for {sample['sample_id']}")
        sample["recap_answer_conditioned_img_ablation_risk"] = float(
            other["recap_answer_conditioned_img_ablation_risk"]
        )
        merged.append(sample)
    return merged


def evaluate_splits(dataset: str, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in range(20):
        calibration = [sample for sample in samples if is_calibration_sample(sample, seed=seed)]
        heldout = [sample for sample in samples if not is_calibration_sample(sample, seed=seed)]
        for label, risk_key in RISKS:
            if risk_key == "__online_selector__":
                calibration_scores = online_selector_scores(calibration, calibration)
                heldout_scores = online_selector_scores(heldout, calibration)
            else:
                calibration_scores = [float(sample[risk_key]) for sample in calibration]
                heldout_scores = [float(sample[risk_key]) for sample in heldout]
            threshold = quantile_threshold(calibration_scores, 0.8)
            operating = threshold_metric_row(heldout, heldout_scores, threshold)
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "risk": label,
                    "calibration_samples": len(calibration),
                    "heldout_samples": len(heldout),
                    "heldout_coverage": operating["coverage"],
                    "heldout_selective_accuracy": operating["selective_accuracy"],
                    "heldout_hallucination_fpr": operating["hallucination_fpr"],
                    "heldout_error_auroc": roc_auc(
                        [float(sample["error"]) for sample in heldout], heldout_scores
                    ),
                    "heldout_hallucination_auroc": roc_auc(
                        [float(sample["hallucination"]) for sample in heldout], heldout_scores
                    ),
                    "heldout_hallucination_auprc": average_precision(
                        [float(sample["hallucination"]) for sample in heldout], heldout_scores
                    ),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["risk"]))].append(row)
    out: list[dict[str, Any]] = []
    for dataset, _, _ in RUNS:
        for label, _ in RISKS:
            group = grouped[(dataset, label)]
            summary: dict[str, Any] = {"dataset": dataset, "risk": label, "splits": len(group)}
            for key in (
                "heldout_coverage",
                "heldout_selective_accuracy",
                "heldout_hallucination_fpr",
                "heldout_error_auroc",
                "heldout_hallucination_auroc",
                "heldout_hallucination_auprc",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                summary[f"{key}_mean"] = avg
                summary[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            out.append(summary)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_table(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["dataset"], row["risk"]): row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Data & Risk & Acc@80 & H-FPR@80 & Hall-AUC \\",
        r"\midrule",
    ]
    for dataset, _, _ in RUNS:
        for index, (label, _) in enumerate(RISKS):
            row = lookup[(dataset, label)]
            data_label = dataset if index == 0 else ""
            values = [
                100.0 * float(row["heldout_selective_accuracy_mean"]),
                100.0 * float(row["heldout_hallucination_fpr_mean"]),
                100.0 * float(row["heldout_hallucination_auroc_mean"]),
            ]
            lines.append(
                f"{data_label} & {label} & " + " & ".join(f"{value:.1f}" for value in values) + r" \\"
            )
        if dataset != RUNS[-1][0]:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Compatible left/right comparison on Qwen3-VL-8B over 20 "
                r"group/image-disjoint splits. BCEA-Flip adapts BCEA's horizontal-flip "
                r"score to the relation asserted by the frozen yes/no answer; it does not "
                r"reproduce BCEA's separate conformal certificate. Entries are held-out "
                r"means in percent.}"
            ),
            r"\label{tab:bcea-flip}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
