"""Build paper artifacts for the offline answer-conditioned RECAP experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


RUNS = (
    ("Qwen3-8B", "VSR", "qwen3_8b_recap_vsr_other_relations"),
    ("Qwen3-8B", "What'sUp", "qwen3_8b_recap_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "VSR", "internvl3_5_8b_hf_vsr_other_relations"),
    ("InternVL3.5-8B", "What'sUp", "internvl3_5_8b_hf_whatsup_controlled_other_relations"),
    ("LLaVA-1.5-7B", "VSR", "llava15_7b_hf_vsr_other_relations"),
    ("LLaVA-1.5-7B", "What'sUp", "llava15_7b_hf_whatsup_controlled_other_relations"),
)

RISKS = (
    ("confidence", "Confidence"),
    ("recap_evidence", "RECAP-Full"),
    ("recap_no_claim_only", "No-ClaimOnly"),
    ("recap_answer_conditioned", "AnswerCond"),
    ("selector_answer_conditioned", "AnswerCond-Selector"),
)

METRICS = (
    ("selective_accuracy_80cov", "Acc@80$\\uparrow$"),
    ("hallucination_fpr_80cov", "H-FPR@80$\\downarrow$"),
    ("error_auroc", "Err-AUC$\\uparrow$"),
    ("hallucination_auroc", "Hall-AUC$\\uparrow$"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/paper_artifacts")
    args = parser.parse_args()
    runs_root = Path(str(args.runs_root).replace("\\", "/"))
    output_dir = Path(str(args.output_dir).replace("\\", "/"))
    output_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[tuple[str, str], dict[str, Any]] = {}
    for model, dataset, run_name in RUNS:
        path = runs_root / run_name / "answer_conditioned_ablation.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing answer-conditioned report: {path}")
        reports[(model, dataset)] = json.loads(path.read_text(encoding="utf-8"))

    rows = overall_rows(reports)
    write_csv(output_dir / "answer_conditioned_results.csv", rows)
    write_csv(output_dir / "answer_conditioned_by_answer.csv", by_answer_rows(reports))
    (output_dir / "answer_conditioned_table.tex").write_text(latex_table(rows), encoding="utf-8")
    print(f"Wrote answer-conditioned artifacts to {output_dir}")


def overall_rows(reports: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        report = reports[(model, dataset)]
        for risk, label in RISKS:
            row = {"model": model, "dataset": dataset, "risk": risk, "variant": label}
            row.update(report["risks"][risk])
            rows.append(row)
    return rows


def by_answer_rows(reports: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        report = reports[(model, dataset)]
        for answer in ("yes", "no"):
            group = report["by_direct_answer"].get(answer, {})
            for risk, label in RISKS:
                row = {
                    "model": model,
                    "dataset": dataset,
                    "direct_answer": answer,
                    "num_samples": group.get("overview", {}).get("num_samples", 0),
                    "risk": risk,
                    "variant": label,
                }
                row.update(group.get("risks", {}).get(risk, {}))
                rows.append(row)
    return rows


def latex_table(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["model"], row["dataset"], row["risk"]): row for row in rows}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Offline answer-conditioned RECAP analysis. No-ClaimOnly discards anti-relations; AnswerCond instead treats claim failure, anti evidence, and failed support relations as alternative witnesses for a predicted no. All entries are percentages.}",
        r"\label{tab:answer-conditioned}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        " & & \\multicolumn{4}{c}{VSR} & \\multicolumn{4}{c}{What'sUp} \\\\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        "Model & Variant & " + " & ".join(header for _, header in METRICS) + " & " + " & ".join(header for _, header in METRICS) + " \\\\",
        r"\midrule",
    ]
    models = ("Qwen3-8B", "InternVL3.5-8B", "LLaVA-1.5-7B")
    for model_index, model in enumerate(models):
        if model_index:
            lines.append(r"\midrule")
        for risk, label in RISKS:
            cells = [model, label]
            for dataset in ("VSR", "What'sUp"):
                row = lookup[(model, dataset, risk)]
                cells.extend(f"{100.0 * float(row[key]):.1f}" for key, _ in METRICS)
            lines.append(" & ".join(cells) + " \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
