"""Evaluate a competitive anti-claim alternative for predicted-no auditing."""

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
    load_samples,
    quantile_threshold,
    threshold_metric_row,
)
from recap.metrics import mean, roc_auc  # noqa: E402


RUNS = (
    ("Qwen3-VL-8B", "VSR", "qwen3_8b_recap_vcd_vsr_other_relations"),
    ("Qwen3-VL-8B", "What'sUp", "qwen3_8b_recap_vcd_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "VSR", "internvl3_5_8b_hf_recap_vcd_vsr_other_relations"),
    (
        "InternVL3.5-8B",
        "What'sUp",
        "internvl3_5_8b_hf_recap_vcd_whatsup_controlled_other_relations",
    ),
    ("LLaVA-1.5-7B", "VSR", "llava15_7b_hf_recap_vcd_vsr_other_relations"),
    ("LLaVA-1.5-7B", "What'sUp", "llava15_7b_hf_recap_vcd_whatsup_controlled_other_relations"),
    ("Qwen3-VL-2B", "VSR", "qwen3_2b_recap_vsr_other_relations"),
    ("Qwen3-VL-2B", "What'sUp", "qwen3_2b_recap_whatsup_controlled_other_relations"),
    ("LLaVA-OneVision-7B", "VSR", "llava_onevision_7b_recap_vcd_vsr_other_relations"),
    (
        "LLaVA-OneVision-7B",
        "What'sUp",
        "llava_onevision_7b_recap_vcd_whatsup_controlled_other_relations",
    ),
)

ORIGINAL_KEY = "recap_answer_conditioned_img_ablation_risk"
COMPETITIVE_KEY = "competitive_no_risk"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/predicted_no_artifacts")
    args = parser.parse_args()

    root = Path(args.runs_root)
    output = Path(args.output_dir)
    split_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    for model, dataset, run_name in RUNS:
        samples = load_samples(root / run_name / "probe_scores.jsonl")
        add_competitive_no_risk(samples)
        split_rows.extend(evaluate_splits(model, dataset, samples))
        subset_rows.append(jointly_high_row(model, dataset, samples))

    summary_rows = summarize(split_rows)
    subset_model_rows = summarize_jointly_high(subset_rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "competitive_no_multiseed.csv", split_rows)
    write_csv(output / "competitive_no_summary.csv", summary_rows)
    write_csv(output / "jointly_high_predicted_no.csv", subset_rows)
    write_csv(output / "jointly_high_predicted_no_by_model.csv", subset_model_rows)
    (output / "competitive_no_table.tex").write_text(
        competitive_latex(summary_rows), encoding="utf-8"
    )
    (output / "jointly_high_predicted_no_table.tex").write_text(
        jointly_high_latex(subset_rows), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(
            {
                "alternative": (
                    "For predicted no, replace max(-claim, anti, support) with "
                    "max(-claim, anti-claim, support); predicted-yes risk is unchanged."
                ),
                "multiseed": summary_rows,
                "jointly_high": subset_rows,
                "jointly_high_by_model": subset_model_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def add_competitive_no_risk(samples: list[dict[str, Any]]) -> None:
    for sample in samples:
        if str(sample["direct_pred"]).lower() == "yes":
            sample[COMPETITIVE_KEY] = float(sample[ORIGINAL_KEY])
            continue
        claim, anti = image_claim_anti(sample)
        support = float(sample.get("recap_img_support_penalty", 0.0))
        competitive_margin = max(-claim, anti - claim, support)
        sample[COMPETITIVE_KEY] = -competitive_margin


def image_claim_anti(sample: dict[str, Any]) -> tuple[float, float]:
    claim = 0.0
    anti_values: list[float] = []
    for record in sample.get("recap_candidate_margins", {}).values():
        if not isinstance(record, dict):
            continue
        role = str(record.get("role", ""))
        value = float(record.get("img", 0.0))
        if role == "claim":
            claim = value
        elif role == "anti":
            anti_values.append(value)
    return claim, max(anti_values) if anti_values else 0.0


def evaluate_splits(
    model: str, dataset: str, samples: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in range(20):
        calibration = [sample for sample in samples if is_calibration_sample(sample, seed=seed)]
        heldout = [sample for sample in samples if not is_calibration_sample(sample, seed=seed)]
        for variant, key in (("Original", ORIGINAL_KEY), ("Competitive", COMPETITIVE_KEY)):
            calibration_scores = [float(sample[key]) for sample in calibration]
            heldout_scores = [float(sample[key]) for sample in heldout]
            threshold = quantile_threshold(calibration_scores, 0.8)
            operating = threshold_metric_row(heldout, heldout_scores, threshold)
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "seed": seed,
                    "variant": variant,
                    "coverage": operating["coverage"],
                    "selective_accuracy": operating["selective_accuracy"],
                    "hallucination_fpr": operating["hallucination_fpr"],
                    "error_auroc": roc_auc(
                        [float(sample["error"]) for sample in heldout], heldout_scores
                    ),
                    "hallucination_auroc": roc_auc(
                        [float(sample["hallucination"]) for sample in heldout], heldout_scores
                    ),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["dataset"]), str(row["variant"]))].append(row)
    summaries: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        values_by_variant: dict[str, dict[str, float]] = {}
        for variant in ("Original", "Competitive"):
            group = grouped[(model, dataset, variant)]
            values_by_variant[variant] = {
                key: mean([float(row[key]) for row in group])
                for key in (
                    "coverage",
                    "selective_accuracy",
                    "hallucination_fpr",
                    "error_auroc",
                    "hallucination_auroc",
                )
            }
        row: dict[str, Any] = {"model": model, "dataset": dataset}
        for key in values_by_variant["Original"]:
            row[f"original_{key}"] = values_by_variant["Original"][key]
            row[f"competitive_{key}"] = values_by_variant["Competitive"][key]
            row[f"delta_{key}"] = (
                values_by_variant["Competitive"][key] - values_by_variant["Original"][key]
            )
        summaries.append(row)
    return summaries


def jointly_high_row(
    model: str, dataset: str, samples: list[dict[str, Any]]
) -> dict[str, Any]:
    group = []
    for sample in samples:
        claim, anti = image_claim_anti(sample)
        if str(sample["direct_pred"]).lower() == "no" and claim > 0.0 and anti > 0.0:
            group.append(sample)
    row: dict[str, Any] = {
        "model": model,
        "dataset": dataset,
        "samples": len(samples),
        "jointly_high_predicted_no": len(group),
        "subset_share": len(group) / len(samples) if samples else 0.0,
        "subset_error_rate": mean([float(sample["error"]) for sample in group]),
    }
    for label, key in (("original", ORIGINAL_KEY), ("competitive", COMPETITIVE_KEY)):
        threshold = quantile_threshold([float(sample[key]) for sample in samples], 0.8)
        accepted = [sample for sample in group if float(sample[key]) <= threshold]
        row[f"{label}_accepted"] = len(accepted)
        row[f"{label}_accepted_share"] = len(accepted) / len(group) if group else 0.0
        row[f"{label}_accepted_error_rate"] = mean(
            [float(sample["error"]) for sample in accepted]
        )
    return row


def summarize_jointly_high(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(row)
    summaries: list[dict[str, Any]] = []
    for model, _, _ in RUNS[::2]:
        group = grouped[model]
        total_samples = sum(int(row["samples"]) for row in group)
        subset_count = sum(int(row["jointly_high_predicted_no"]) for row in group)
        subset_errors = sum(
            float(row["subset_error_rate"]) * int(row["jointly_high_predicted_no"])
            for row in group
        )
        out: dict[str, Any] = {
            "model": model,
            "samples": total_samples,
            "subset_count": subset_count,
            "subset_share": subset_count / total_samples if total_samples else 0.0,
            "subset_error_rate": subset_errors / subset_count if subset_count else 0.0,
        }
        for label in ("original", "competitive"):
            accepted = sum(int(row[f"{label}_accepted"]) for row in group)
            errors = sum(
                float(row[f"{label}_accepted_error_rate"]) * int(row[f"{label}_accepted"])
                for row in group
            )
            out[f"{label}_accepted"] = accepted
            out[f"{label}_accepted_share"] = accepted / subset_count if subset_count else 0.0
            out[f"{label}_accepted_error_rate"] = errors / accepted if accepted else 0.0
        summaries.append(out)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def competitive_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Data & $\Delta$Acc@80 & $\Delta$H-FPR@80 & $\Delta$Err-AUC & $\Delta$Hall-AUC \\",
        r"\midrule",
    ]
    for row in rows:
        values = [
            float(row["delta_selective_accuracy"]),
            float(row["delta_hallucination_fpr"]),
            float(row["delta_error_auroc"]),
            float(row["delta_hallucination_auroc"]),
        ]
        lines.append(
            f"{short_model(str(row['model']))} & {row['dataset']} & "
            + " & ".join(f"{100.0 * value:+.1f}" for value in values)
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Competitive predicted-no ablation over 20 held-out splits. "
                r"The alternative replaces the anti witness by anti-minus-claim evidence; "
                r"positive deltas favor the alternative except for H-FPR, where negative "
                r"is better. The mixed signs do not support replacing the fixed soft "
                r"disjunction. Entries are percentage-point changes.}"
            ),
            r"\label{tab:competitive-no}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def jointly_high_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Data & Subset $n$ & Error & Orig. kept/error & Comp. kept/error \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{short_model(str(row['model']))} & {row['dataset']} & "
            f"{int(row['jointly_high_predicted_no'])} & "
            f"{100.0 * float(row['subset_error_rate']):.1f} & "
            f"{100.0 * float(row['original_accepted_share']):.1f}/"
            f"{100.0 * float(row['original_accepted_error_rate']):.1f} & "
            f"{100.0 * float(row['competitive_accepted_share']):.1f}/"
            f"{100.0 * float(row['competitive_accepted_error_rate']):.1f}" + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Jointly positive claim/anti evidence among predicted-no "
                r"answers. Kept/error gives the subset fraction retained by pooled 80\% "
                r"selection and its retained error rate. This explicitly quantifies the "
                r"soft-disjunction blind spot.}"
            ),
            r"\label{tab:jointly-high-no}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def short_model(model: str) -> str:
    return {
        "Qwen3-VL-8B": "Qwen3-8B",
        "InternVL3.5-8B": "InternVL-8B",
        "LLaVA-1.5-7B": "LLaVA-7B",
        "Qwen3-VL-2B": "Qwen3-2B",
        "LLaVA-OneVision-7B": "OneVision-7B",
    }.get(model, model)


if __name__ == "__main__":
    main()
