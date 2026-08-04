"""Build the compact LLaVA-OneVision validation artifacts from cached scores."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from build_problem_mitigation_artifacts import (
    build_paired_clustered_bootstrap_rows,
    build_principled_policy_rows,
    is_calibration_sample,
    load_samples,
    metric_row,
    mode_scores,
    quantile_threshold,
    summarize_principled_policy_rows,
    threshold_metric_row,
)
from recap.metrics import mean, roc_auc


RUNS = (
    ("LLaVA-OneVision-7B", "VSR", "llava_onevision_7b_recap_vcd_vsr_other_relations"),
    (
        "LLaVA-OneVision-7B",
        "What'sUp",
        "llava_onevision_7b_recap_vcd_whatsup_controlled_other_relations",
    ),
)

EXPECTED_PROBES = {
    "VSR": 10_226,
    "What'sUp": 27_064,
}

RISKS = (
    ("Confidence", "confidence_risk"),
    ("VCD-Contrast", "vcd_visual_contrast_risk"),
    ("AnswerCond", "recap_answer_conditioned_img_ablation_risk"),
    ("AnswerCond-Selector", "selector_answer_conditioned_img"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument(
        "--output-dir",
        default="runs/rice_v5/onevision_validation_artifacts",
    )
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    bundles: dict[tuple[str, str], list[dict[str, Any]]] = {}
    score_paths: dict[str, Path] = {}

    for model, dataset, run_name in RUNS:
        score_path = runs_root / run_name / "probe_scores.jsonl"
        score_paths[dataset] = score_path
        count = count_nonempty_lines(score_path)
        expected = EXPECTED_PROBES[dataset]
        if count != expected:
            raise SystemExit(
                f"{dataset} cache is incomplete: {count}/{expected} probes at {score_path}"
            )
        bundles[(model, dataset)] = load_samples(score_path)

    metric_rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for variant, risk_key in RISKS:
            metric_rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "variant": variant,
                    "samples": len(samples),
                    **metric_row(samples, risk_key),
                }
            )

    policy_rows = build_principled_policy_rows(bundles, runs=RUNS)
    policy_summary = summarize_principled_policy_rows(policy_rows, runs=RUNS)
    deployment_summary = build_deployment_summary(bundles, policy_rows)
    bootstrap_rows = build_paired_clustered_bootstrap_rows(
        bundles,
        runs=RUNS,
        candidate_by_model={"LLaVA-OneVision-7B": "AnswerCond"},
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "onevision_metrics.csv", metric_rows)
    write_csv(output_dir / "onevision_principled_policy_multiseed.csv", policy_rows)
    write_csv(output_dir / "onevision_principled_policy_summary.csv", policy_summary)
    write_csv(output_dir / "onevision_heldout_deployment.csv", deployment_summary)
    write_csv(output_dir / "onevision_paired_bootstrap_gains.csv", bootstrap_rows)
    (output_dir / "onevision_validation_table.tex").write_text(
        validation_latex(metric_rows), encoding="utf-8"
    )
    (output_dir / "onevision_policy_table.tex").write_text(
        policy_latex(policy_summary), encoding="utf-8"
    )
    (output_dir / "onevision_heldout_deployment_table.tex").write_text(
        deployment_latex(deployment_summary), encoding="utf-8"
    )
    (output_dir / "onevision_bootstrap_table.tex").write_text(
        bootstrap_latex(bootstrap_rows), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "model": model,
                        "dataset": dataset,
                        "score_path": str(score_paths[dataset]),
                        "expected_probes": EXPECTED_PROBES[dataset],
                    }
                    for model, dataset, _ in RUNS
                ],
                "policy": (
                    "20 group-disjoint calibration splits; confidence veto only when "
                    "Bonferroni-adjusted group-bootstrap joint 95% bounds establish "
                    "direct H-FPR < 0.5 and confidence Hall-AUC > 0.5"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote OneVision validation artifacts to {output_dir}")


def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(value: Any) -> str:
    return f"{100.0 * float(value):.1f}"


def mean_std(row: dict[str, Any], key: str) -> str:
    return f"{pct(row[f'{key}_mean'])}({pct(row[f'{key}_std'])})"


def validation_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["dataset"], row["variant"]): row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Data & Risk & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & Err-AUC$\uparrow$ & Hall-AUC$\uparrow$ \\",
        r"\midrule",
    ]
    for dataset in ("VSR", "What'sUp"):
        for variant, _ in RISKS:
            row = lookup[(dataset, variant)]
            lines.append(
                " & ".join(
                    [
                        dataset,
                        variant,
                        pct(row["selective_accuracy_80cov"]),
                        pct(row["hallucination_fpr_80cov"]),
                        pct(row["error_auroc"]),
                        pct(row["hallucination_auroc"]),
                    ]
                )
                + r" \\"
            )
        if dataset == "VSR":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{LLaVA-OneVision-7B validation. All entries are percentages.}",
            r"\label{tab:onevision-validation}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def build_deployment_summary(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    policy_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    selected = {
        (str(row["dataset"]), int(row["seed"])): str(row["selected_mode"])
        for row in policy_rows
    }
    split_rows: list[dict[str, Any]] = []
    for _, dataset, _ in RUNS:
        samples = bundles[("LLaVA-OneVision-7B", dataset)]
        for seed in range(20):
            calibration = [
                dict(sample) for sample in samples if is_calibration_sample(sample, seed=seed)
            ]
            heldout = [
                dict(sample) for sample in samples if not is_calibration_sample(sample, seed=seed)
            ]
            mode = selected[(dataset, seed)]
            variants = (
                (
                    "Confidence",
                    [float(sample["confidence_risk"]) for sample in calibration],
                    [float(sample["confidence_risk"]) for sample in heldout],
                ),
                (
                    "VCD-Contrast",
                    [float(sample["vcd_visual_contrast_risk"]) for sample in calibration],
                    [float(sample["vcd_visual_contrast_risk"]) for sample in heldout],
                ),
                (
                    "RECAP",
                    mode_scores(calibration, calibration, mode),
                    mode_scores(heldout, calibration, mode),
                ),
            )
            for variant, calibration_scores, heldout_scores in variants:
                threshold = quantile_threshold(calibration_scores, 0.8)
                operating = threshold_metric_row(heldout, heldout_scores, threshold)
                split_rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "variant": variant,
                        "selected_mode": mode if variant == "RECAP" else "",
                        "coverage": operating["coverage"],
                        "selective_accuracy": operating["selective_accuracy"],
                        "hallucination_fpr": operating["hallucination_fpr"],
                        "error_auroc": roc_auc(
                            [float(sample["error"]) for sample in heldout], heldout_scores
                        ),
                        "hallucination_auroc": roc_auc(
                            [float(sample["hallucination"]) for sample in heldout],
                            heldout_scores,
                        ),
                    }
                )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in split_rows:
        grouped[(str(row["dataset"]), str(row["variant"]))].append(row)
    summary: list[dict[str, Any]] = []
    for _, dataset, _ in RUNS:
        for variant in ("Confidence", "VCD-Contrast", "RECAP"):
            group = grouped[(dataset, variant)]
            out: dict[str, Any] = {
                "dataset": dataset,
                "variant": variant,
                "num_splits": len(group),
            }
            for key in (
                "coverage",
                "selective_accuracy",
                "hallucination_fpr",
                "error_auroc",
                "hallucination_auroc",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                out[f"{key}_mean"] = avg
                out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            summary.append(out)
    return summary


def deployment_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["dataset"], row["variant"]): row for row in rows}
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
    for dataset in ("VSR", "What'sUp"):
        for index, variant in enumerate(("Confidence", "VCD-Contrast", "RECAP")):
            row = lookup[(dataset, variant)]
            label = dataset if index == 0 else ""
            lines.append(
                f"{label} & {variant} & "
                f"{pct(row['selective_accuracy_mean'])} & "
                f"{pct(row['hallucination_fpr_mean'])} & "
                f"{pct(row['hallucination_auroc_mean'])}" + r" \\"
            )
        if dataset == "VSR":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{LLaVA-OneVision-7B held-out deployment over 20 "
                r"group/image-disjoint calibration splits. Each calibration split fixes "
                r"the 80\% coverage threshold; the fixed eligibility test selects "
                r"RECAP-Img in all splits. Entries are held-out means in percent.}"
            ),
            r"\label{tab:onevision-heldout}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def policy_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Data & Veto@95 & Cov. & Acc. & H-FPR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["dataset"]),
                    f"{int(row['selector_count_95'])}/{int(row['num_seeds'])}",
                    mean_std(row, "heldout_coverage"),
                    mean_std(row, "heldout_selective_accuracy"),
                    mean_std(row, "heldout_hallucination_fpr"),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Fixed-reference OneVision deployment over 20 group-disjoint splits. Means and population standard deviations are percentages.}",
            r"\label{tab:onevision-policy}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def bootstrap_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["dataset"], row["metric"]): row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Data & $\Delta$Acc@80 & $\Delta$H-FPR@80 & $\Delta$Err-AUC & $\Delta$Hall-AUC \\",
        r"\midrule",
    ]
    for dataset in ("VSR", "What'sUp"):
        cells = [dataset]
        for metric in ("Acc@80", "H-FPR@80", "Err-AUC", "Hall-AUC"):
            row = lookup[(dataset, metric)]
            cells.append(
                f"{100.0 * float(row['utility_gain_estimate']):+.1f} "
                f"[{100.0 * float(row['ci_low']):+.1f},{100.0 * float(row['ci_high']):+.1f}]"
            )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Paired clustered-bootstrap gains of OneVision RECAP-AC over Confidence. H-FPR gain is Confidence minus RECAP; other gains are RECAP minus Confidence. Brackets are 95\% percentile intervals over 1000 image/choice-group resamples.}",
            r"\label{tab:onevision-bootstrap}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
