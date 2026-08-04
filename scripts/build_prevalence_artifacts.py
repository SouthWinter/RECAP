"""Summarize hallucination prevalence and prevalence-sensitive ranking metrics."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_problem_mitigation_artifacts import RUNS, load_samples  # noqa: E402
from recap.metrics import average_precision  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/prevalence_artifacts")
    args = parser.parse_args()

    root = Path(args.runs_root)
    output = Path(args.output_dir)
    rows: list[dict[str, Any]] = []
    for model, dataset, run_name in RUNS:
        samples = load_samples(root / run_name / "probe_scores.jsonl")
        hall_labels = [float(sample["hallucination"]) for sample in samples]
        policy_key = (
            "selector_answer_conditioned_img"
            if model == "Qwen3-VL-8B"
            else "recap_answer_conditioned_img_ablation_risk"
        )
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "samples": len(samples),
                "errors": sum(float(sample["error"]) for sample in samples),
                "error_prevalence": sum(float(sample["error"]) for sample in samples) / len(samples),
                "hallucinations": sum(hall_labels),
                "hallucination_prevalence": sum(hall_labels) / len(samples),
                "negative_claims": sum(bool(sample["target_is_negative"]) for sample in samples),
                "direct_hallucination_fpr": (
                    sum(hall_labels)
                    / sum(bool(sample["target_is_negative"]) for sample in samples)
                ),
                "confidence_hallucination_auprc": average_precision(
                    hall_labels, [float(sample["confidence_risk"]) for sample in samples]
                ),
                "recap_policy_hallucination_auprc": average_precision(
                    hall_labels, [float(sample[policy_key]) for sample in samples]
                ),
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    with (output / "prevalence_auprc.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "prevalence_auprc_table.tex").write_text(latex(rows), encoding="utf-8")


def latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Data & Hall. $n$ & Prev. & Conf. AP & RECAP AP \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{short_model(str(row['model']))} & {row['dataset']} & "
            f"{int(row['hallucinations'])} & "
            f"{100.0 * float(row['hallucination_prevalence']):.1f} & "
            f"{100.0 * float(row['confidence_hallucination_auprc']):.1f} & "
            f"{100.0 * float(row['recap_policy_hallucination_auprc']):.1f}" + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Hallucination prevalence and average precision. A "
                r"hallucination is a false positive relation assertion; prevalence is "
                r"its fraction among all statements. RECAP uses the pre-specified pooled "
                r"policy mode for each model. Entries except counts are percentages.}"
            ),
            r"\label{tab:prevalence-auprc}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def short_model(model: str) -> str:
    return {
        "Qwen3-VL-8B": "Qwen3-8B",
        "InternVL3.5-8B": "InternVL-8B",
        "LLaVA-1.5-7B": "LLaVA-7B",
    }.get(model, model)


if __name__ == "__main__":
    main()
