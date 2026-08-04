"""Build offline artifacts for the problem.md mitigation experiments.

The script uses cached probe scores only. It adds three reviewer-facing checks:

1. Answer-conditioned RECAP as a no-extra-probe variant.
2. A YesPenalty baseline and direct-answer-stratified metrics, to test whether
   gains are merely yes-bias correction.
3. A small calibration-split deployment policy for choosing between the
   answer-conditioned evidence-only and confidence-gated modes.
4. Multi-coverage operating points and AURC, to avoid relying on a single
   80% coverage point.
5. Cross-model auditors, to test whether relation evidence only works when the
   answering model audits itself.
6. Text-reference calibration effects, to show when image-minus-text pair
   evidence helps or hurts relative to uncalibrated image-pair evidence.
7. Held-out supervised probe combiners, to compare against a stronger
   calibration-trained baseline without using test labels for evaluation.
8. A confidence-first staged policy, to quantify the cost--utility trade-off
   when RECAP is run only on samples not accepted by confidence alone.
9. Calibration-threshold deployment, to replace offline test-set ranks with
   thresholds estimated on a held-out calibration split.
10. Leave-one-relation-family-out deployment transfer, to test whether
    thresholds and mode selection estimated on other families transfer to a
    held-out relation family.
11. A group-bootstrap confidence-reliability test that replaces model-specific
    cutoffs with fixed majority-reliability and chance-ranking references.
12. Equal-budget answer-aware confidence calibration and an image-only
    answer-conditioned RECAP control requested by reviewers.
13. A regularized raw-probe logistic baseline and nested calibration-size
    sensitivity, using the same grouped label budgets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from bisect import bisect_right
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recap.aggregate import coverage_error, coverage_hallucination_fpr, ensure_probe_score, hallucination_fpr
from recap.io import read_jsonl
from recap.metrics import aurc, mean, roc_auc
from recap.recap_ablation import add_recap_ablation_fields, add_selector_fields, group_probe_scores
from recap.recap_analysis import attach_sampling_units, percentile
from recap.scoring import prepare_sample_scores


RUNS = (
    ("Qwen3-VL-8B", "VSR", "qwen3_8b_recap_vcd_vsr_other_relations"),
    ("Qwen3-VL-8B", "What'sUp", "qwen3_8b_recap_vcd_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "VSR", "internvl3_5_8b_hf_recap_vcd_vsr_other_relations"),
    ("InternVL3.5-8B", "What'sUp", "internvl3_5_8b_hf_recap_vcd_whatsup_controlled_other_relations"),
    ("LLaVA-1.5-7B", "VSR", "llava15_7b_hf_recap_vcd_vsr_other_relations"),
    ("LLaVA-1.5-7B", "What'sUp", "llava15_7b_hf_recap_vcd_whatsup_controlled_other_relations"),
)

GSR_RUNS = (
    ("Qwen3-VL-8B", "qwen3_8b_recap_gsrbench_external_two_object"),
    ("InternVL3.5-8B", "internvl3_5_8b_hf_gsrbench_external_two_object"),
    ("LLaVA-1.5-7B", "llava15_7b_hf_gsrbench_external_two_object"),
)

RUNTIME_LOGS = (
    ("Qwen3-VL-8B", "qwen3_8b_recap_vcd_run.log"),
    ("InternVL3.5-8B", "internvl3_5_8b_hf_recap_vcd_run.log"),
    ("LLaVA-1.5-7B", "llava15_7b_hf_recap_vcd_run.log"),
)

RISK_DEFS = (
    ("confidence", "Confidence", "confidence_risk"),
    ("entropy", "Entropy", "entropy_risk"),
    ("yes_penalty", "YesPenalty", "yes_penalty_risk"),
    ("vcd_visual_contrast", "VCD-Contrast", "vcd_visual_contrast_risk"),
    ("recap_full", "RECAP-Full", "recap_evidence_risk"),
    ("answer_cond", "AnswerCond", "recap_answer_conditioned_img_ablation_risk"),
    ("answer_cond_selector", "AnswerCond-Selector", "selector_answer_conditioned_img"),
)

METRIC_KEYS = (
    ("selective_accuracy_80cov", "Acc@80"),
    ("hallucination_fpr_80cov", "H-FPR@80"),
    ("error_auroc", "Err-AUC"),
    ("hallucination_auroc", "Hall-AUC"),
)

ANSWER_COND_CALLS = {
    "VSR": 4.8,
    "What'sUp": 5.0,
}

PRIMARY_AC_KEY = "recap_answer_conditioned_img_ablation_risk"
PRIMARY_SELECTOR_KEY = "selector_answer_conditioned_img"
CALIBRATED_AC_KEY = "recap_answer_conditioned_ablation_risk"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/problem_mitigation_artifacts")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundles: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model, dataset, run_name in RUNS:
        samples = load_samples(runs_root / run_name / "probe_scores.jsonl")
        bundles[(model, dataset)] = samples

    yes_bias_rows = build_yes_bias_rows(bundles)
    by_answer_rows = build_by_answer_rows(bundles)
    policy_rows = build_calibration_policy_rows(bundles)
    operating_rows = build_operating_point_rows(bundles)
    runtime_rows = build_runtime_rows(runs_root, bundles)
    quadrant_rows = build_evidence_quadrant_rows(bundles)
    balanced_rows = build_balanced_error_rows(bundles)
    cross_auditor_rows = build_cross_auditor_rows(bundles)
    calibration_effect_rows = build_text_calibration_effect_rows(bundles)
    supervised_rows = build_supervised_combiner_rows(bundles)
    staged_cost_rows = build_staged_cost_rows(bundles)
    online_threshold_rows = build_online_threshold_rows(bundles)
    principled_policy_rows = build_principled_policy_rows(bundles)
    headline_deployment_rows = build_headline_deployment_rows(bundles, principled_policy_rows)
    principled_policy_summary_rows = summarize_principled_policy_rows(principled_policy_rows)
    multiseed_online_rows = principled_policy_rows
    multiseed_summary_rows = summarize_multiseed_online_rows(multiseed_online_rows)
    pooled_source_policy_rows = build_pooled_source_policy_rows(bundles)
    gsr_bundles = {
        model: load_samples(runs_root / run_name / "probe_scores.jsonl")
        for model, run_name in GSR_RUNS
    }
    strict_source_transfer_rows = build_strict_source_transfer_rows(bundles, gsr_bundles)
    strict_source_transfer_summary_rows = summarize_strict_source_transfer_rows(strict_source_transfer_rows)
    utility_mode_rows = build_utility_mode_selection_rows(bundles)
    utility_mode_summary_rows = summarize_utility_mode_selection_rows(utility_mode_rows)
    label_budget_rows = build_supervised_label_budget_rows(bundles)
    label_budget_summary_rows = summarize_supervised_label_budget_rows(label_budget_rows)
    calibration_size_rows = build_calibration_size_policy_rows(bundles)
    calibration_size_summary_rows = summarize_calibration_size_policy_rows(calibration_size_rows)
    reviewer_control_rows = build_reviewer_control_rows(bundles)
    reviewer_control_summary_rows = summarize_reviewer_control_rows(reviewer_control_rows)
    paired_bootstrap_rows = build_paired_clustered_bootstrap_rows(bundles)
    relation_holdout_rows = build_relation_family_holdout_rows(bundles)

    write_csv(output_dir / "yes_bias_comparison.csv", yes_bias_rows)
    write_csv(output_dir / "direct_answer_stratified.csv", by_answer_rows)
    write_csv(output_dir / "calibration_policy.csv", policy_rows)
    write_csv(output_dir / "headline_deployment.csv", headline_deployment_rows)
    write_csv(output_dir / "coverage_operating_points.csv", operating_rows)
    write_csv(output_dir / "runtime_summary.csv", runtime_rows)
    write_csv(output_dir / "evidence_quadrants.csv", quadrant_rows)
    write_csv(output_dir / "balanced_error_rates.csv", balanced_rows)
    write_csv(output_dir / "cross_auditor.csv", cross_auditor_rows)
    write_csv(output_dir / "text_calibration_effect.csv", calibration_effect_rows)
    write_csv(output_dir / "supervised_combiner.csv", supervised_rows)
    write_csv(output_dir / "staged_cost.csv", staged_cost_rows)
    write_csv(output_dir / "online_thresholding.csv", online_threshold_rows)
    write_csv(output_dir / "online_thresholding_multiseed.csv", multiseed_online_rows)
    write_csv(output_dir / "online_thresholding_multiseed_summary.csv", multiseed_summary_rows)
    write_csv(output_dir / "principled_policy_multiseed.csv", principled_policy_rows)
    write_csv(output_dir / "principled_policy_multiseed_summary.csv", principled_policy_summary_rows)
    write_csv(output_dir / "pooled_source_policy.csv", pooled_source_policy_rows)
    write_csv(output_dir / "strict_source_transfer.csv", strict_source_transfer_rows)
    write_csv(output_dir / "strict_source_transfer_summary.csv", strict_source_transfer_summary_rows)
    write_csv(output_dir / "utility_mode_selection.csv", utility_mode_rows)
    write_csv(output_dir / "utility_mode_selection_summary.csv", utility_mode_summary_rows)
    write_csv(output_dir / "supervised_label_budget.csv", label_budget_rows)
    write_csv(output_dir / "supervised_label_budget_summary.csv", label_budget_summary_rows)
    write_csv(output_dir / "calibration_size_policy.csv", calibration_size_rows)
    write_csv(output_dir / "calibration_size_policy_summary.csv", calibration_size_summary_rows)
    write_csv(output_dir / "reviewer_control_multiseed.csv", reviewer_control_rows)
    write_csv(output_dir / "reviewer_control_multiseed_summary.csv", reviewer_control_summary_rows)
    write_csv(output_dir / "paired_clustered_bootstrap_gains.csv", paired_bootstrap_rows)
    write_csv(output_dir / "relation_family_holdout.csv", relation_holdout_rows)
    (output_dir / "yes_bias_comparison_table.tex").write_text(yes_bias_latex(yes_bias_rows), encoding="utf-8")
    (output_dir / "direct_answer_stratified_table.tex").write_text(by_answer_latex(by_answer_rows), encoding="utf-8")
    (output_dir / "calibration_policy_table.tex").write_text(policy_latex(policy_rows), encoding="utf-8")
    (output_dir / "headline_deployment_table.tex").write_text(
        headline_deployment_latex(headline_deployment_rows),
        encoding="utf-8",
    )
    (output_dir / "coverage_operating_points_table.tex").write_text(operating_points_latex(operating_rows), encoding="utf-8")
    (output_dir / "runtime_summary_table.tex").write_text(runtime_latex(runtime_rows), encoding="utf-8")
    (output_dir / "evidence_quadrants_table.tex").write_text(evidence_quadrants_latex(quadrant_rows), encoding="utf-8")
    (output_dir / "balanced_error_rates_table.tex").write_text(balanced_error_latex(balanced_rows), encoding="utf-8")
    (output_dir / "cross_auditor_table.tex").write_text(cross_auditor_latex(cross_auditor_rows), encoding="utf-8")
    (output_dir / "text_calibration_effect_table.tex").write_text(
        text_calibration_effect_latex(calibration_effect_rows),
        encoding="utf-8",
    )
    (output_dir / "supervised_combiner_table.tex").write_text(
        supervised_combiner_latex(supervised_rows),
        encoding="utf-8",
    )
    (output_dir / "staged_cost_table.tex").write_text(staged_cost_latex(staged_cost_rows), encoding="utf-8")
    (output_dir / "online_thresholding_table.tex").write_text(
        online_threshold_latex(online_threshold_rows),
        encoding="utf-8",
    )
    (output_dir / "online_thresholding_multiseed_table.tex").write_text(
        multiseed_online_latex(multiseed_summary_rows),
        encoding="utf-8",
    )
    (output_dir / "principled_policy_multiseed_table.tex").write_text(
        principled_policy_latex(principled_policy_summary_rows),
        encoding="utf-8",
    )
    (output_dir / "paired_clustered_bootstrap_gains_table.tex").write_text(
        paired_bootstrap_latex(paired_bootstrap_rows),
        encoding="utf-8",
    )
    (output_dir / "relation_family_holdout_table.tex").write_text(
        relation_family_holdout_latex(relation_holdout_rows),
        encoding="utf-8",
    )
    (output_dir / "reviewer_control_multiseed_table.tex").write_text(
        reviewer_control_latex(reviewer_control_summary_rows),
        encoding="utf-8",
    )
    summary = {
        "runs": [{"model": model, "dataset": dataset, "run": run_name} for model, dataset, run_name in RUNS],
        "calibration_rule": {
            "split": "deterministic md5(choice_group_id or image_id) % 5 == 0 calibration; remaining samples held out",
            "selector_condition": (
                "Bonferroni-adjusted group-bootstrap joint 95% bounds establish "
                "direct_hallucination_fpr < 0.50 and confidence_hallucination_auroc > 0.50"
            ),
        },
        "artifacts": [
            "yes_bias_comparison.csv",
            "direct_answer_stratified.csv",
            "calibration_policy.csv",
            "headline_deployment.csv",
            "coverage_operating_points.csv",
            "runtime_summary.csv",
            "evidence_quadrants.csv",
            "balanced_error_rates.csv",
            "cross_auditor.csv",
            "text_calibration_effect.csv",
            "supervised_combiner.csv",
            "staged_cost.csv",
            "online_thresholding.csv",
            "online_thresholding_multiseed.csv",
            "online_thresholding_multiseed_summary.csv",
            "principled_policy_multiseed.csv",
            "principled_policy_multiseed_summary.csv",
            "pooled_source_policy.csv",
            "strict_source_transfer.csv",
            "strict_source_transfer_summary.csv",
            "utility_mode_selection.csv",
            "utility_mode_selection_summary.csv",
            "supervised_label_budget.csv",
            "supervised_label_budget_summary.csv",
            "calibration_size_policy.csv",
            "calibration_size_policy_summary.csv",
            "reviewer_control_multiseed.csv",
            "reviewer_control_multiseed_summary.csv",
            "paired_clustered_bootstrap_gains.csv",
            "relation_family_holdout.csv",
            "yes_bias_comparison_table.tex",
            "direct_answer_stratified_table.tex",
            "calibration_policy_table.tex",
            "headline_deployment_table.tex",
            "coverage_operating_points_table.tex",
            "runtime_summary_table.tex",
            "evidence_quadrants_table.tex",
            "balanced_error_rates_table.tex",
            "cross_auditor_table.tex",
            "text_calibration_effect_table.tex",
            "supervised_combiner_table.tex",
            "staged_cost_table.tex",
            "online_thresholding_table.tex",
            "online_thresholding_multiseed_table.tex",
            "principled_policy_multiseed_table.tex",
            "paired_clustered_bootstrap_gains_table.tex",
            "relation_family_holdout_table.tex",
            "reviewer_control_multiseed_table.tex",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote problem mitigation artifacts to {output_dir}")


def load_samples(path: Path) -> list[dict[str, Any]]:
    return prepare_samples(read_jsonl(path))


def prepare_samples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare cached probe records for offline policy and transfer analyses."""

    records = [ensure_probe_score(record) for record in records]
    samples = prepare_sample_scores(records)
    add_recap_ablation_fields(samples, group_probe_scores(records))
    attach_sampling_units(samples, records)
    add_custom_risks(samples)
    recompute_selectors(samples)
    return samples


def build_headline_deployment_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    policy_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize held-out baselines and the calibration-selected RECAP policy."""

    policy_lookup = {
        (str(row["model"]), str(row["dataset"]), int(row["seed"])): str(row["selected_mode"])
        for row in policy_rows
    }
    split_rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for seed in range(20):
            calibration = [dict(sample) for sample in samples if is_calibration_sample(sample, seed=seed)]
            heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample, seed=seed)]
            selected = policy_lookup[(model, dataset, seed)]
            variants = (
                (
                    "Confidence",
                    [float(sample.get("confidence_risk", 0.0)) for sample in calibration],
                    [float(sample.get("confidence_risk", 0.0)) for sample in heldout],
                ),
                (
                    "VCD-Contrast",
                    [float(sample.get("vcd_visual_contrast_risk", 0.0)) for sample in calibration],
                    [float(sample.get("vcd_visual_contrast_risk", 0.0)) for sample in heldout],
                ),
                (
                    "RECAP",
                    mode_scores(calibration, calibration, selected),
                    mode_scores(heldout, calibration, selected),
                ),
            )
            for variant, calibration_scores, heldout_scores in variants:
                threshold = quantile_threshold(calibration_scores, 0.8)
                operating = threshold_metric_row(heldout, heldout_scores, threshold)
                split_rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "seed": seed,
                        "variant": variant,
                        "selected_recap_mode": selected if variant == "RECAP" else "",
                        "coverage": operating["coverage"],
                        "selective_accuracy": operating["selective_accuracy"],
                        "hallucination_fpr": operating["hallucination_fpr"],
                        "error_auroc": roc_auc(
                            [float(sample["error"]) for sample in heldout],
                            heldout_scores,
                        ),
                        "hallucination_auroc": roc_auc(
                            [float(sample["hallucination"]) for sample in heldout],
                            heldout_scores,
                        ),
                    }
                )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in split_rows:
        grouped[(str(row["model"]), str(row["dataset"]), str(row["variant"]))].append(row)

    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        for variant in ("Confidence", "VCD-Contrast", "RECAP"):
            group = grouped[(model, dataset, variant)]
            out: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "variant": variant,
                "num_splits": len(group),
            }
            if variant == "RECAP":
                out["veto_splits"] = sum(
                    row["selected_recap_mode"] == "AnswerCond-Selector" for row in group
                )
            else:
                out["veto_splits"] = ""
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


def add_custom_risks(samples: list[dict[str, Any]]) -> None:
    for sample in samples:
        sample["yes_penalty_risk"] = 1.0 if str(sample.get("direct_pred", "")).lower() == "yes" else 0.0


def recompute_selectors(samples: list[dict[str, Any]]) -> None:
    add_selector_fields(
        samples,
        {
            PRIMARY_SELECTOR_KEY: PRIMARY_AC_KEY,
            "selector_answer_conditioned": CALIBRATED_AC_KEY,
        },
    )


def build_yes_bias_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for risk, label, key in RISK_DEFS:
            row = {"model": model, "dataset": dataset, "risk": risk, "variant": label}
            row.update(metric_row(samples, key))
            rows.append(row)
    return rows


def build_by_answer_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for answer in ("yes", "no"):
            group = [sample for sample in samples if str(sample.get("direct_pred", "")).lower() == answer]
            for risk, label, key in (
                ("confidence", "Confidence", "confidence_risk"),
                ("yes_penalty", "YesPenalty", "yes_penalty_risk"),
                ("answer_cond", "AnswerCond", PRIMARY_AC_KEY),
                ("answer_cond_selector", "AnswerCond-Selector", PRIMARY_SELECTOR_KEY),
            ):
                row = {
                    "model": model,
                    "dataset": dataset,
                    "direct_answer": answer,
                    "num_samples": len(group),
                    "risk": risk,
                    "variant": label,
                }
                row.update(metric_row(group, key))
                rows.append(row)
    return rows


def build_calibration_policy_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        calibration = [dict(sample) for sample in samples if is_calibration_sample(sample)]
        heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample)]
        recompute_selectors(calibration)
        recompute_selectors(heldout)

        selected, reliability = select_mode_by_confidence_reliability(
            calibration,
            namespace=f"single-policy:{model}:{dataset}",
        )
        risk_key = PRIMARY_SELECTOR_KEY if selected == "AnswerCond-Selector" else PRIMARY_AC_KEY
        row = {
            "model": model,
            "dataset": dataset,
            "calibration_samples": len(calibration),
            "heldout_samples": len(heldout),
            "selected_mode": selected,
            **reliability,
        }
        row.update({f"heldout_{key}": value for key, value in metric_row(heldout, risk_key).items()})
        rows.append(row)
    return rows


def build_operating_point_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    risks = (
        ("confidence", "Confidence", "confidence_risk"),
        ("recap_full", "RECAP-Full", "recap_evidence_risk"),
        ("answer_cond", "AnswerCond", PRIMARY_AC_KEY),
    )
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        labels = [float(sample["error"]) for sample in samples]
        for risk, label, key in risks:
            row: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "risk": risk,
                "variant": label,
                "aurc": aurc(labels, [float(sample.get(key, 0.0)) for sample in samples]),
            }
            for coverage in (0.7, 0.8, 0.9):
                suffix = int(round(coverage * 100))
                row[f"selective_accuracy_{suffix}cov"] = 1.0 - coverage_error(samples, coverage, risk_key=key)
                row[f"hallucination_fpr_{suffix}cov"] = coverage_hallucination_fpr(samples, coverage, risk_key=key)
            rows.append(row)
    return rows


def build_runtime_rows(runs_root: Path, bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_to_dataset = {10226: "VSR", 27064: "What'sUp"}
    for model, log_name in RUNTIME_LOGS:
        log_path = runs_root / log_name
        if not log_path.exists():
            continue
        entries = parse_tqdm_runtime_entries(log_path)
        by_total: dict[int, dict[str, Any]] = {}
        for entry in entries:
            by_total[int(entry["total_probes"])] = entry
        for total, dataset in total_to_dataset.items():
            entry = by_total.get(total)
            if entry is None:
                continue
            sample_count = len(bundles[(model, dataset)])
            seconds = float(entry["wall_seconds"])
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "gpu": "NVIDIA A800 80GB PCIe",
                    "score_cache_probes": total,
                    "samples": sample_count,
                    "wall_minutes": seconds / 60.0,
                    "seconds_per_sample": seconds / sample_count,
                    "probes_per_sample": total / sample_count,
                    "probes_per_second": total / seconds,
                }
            )
    return rows


def build_evidence_quadrant_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    quadrants = (
        ("claim_pos_anti_neg", "Claim+ Anti-", True, False),
        ("claim_neg_anti_pos", "Claim- Anti+", False, True),
        ("claim_pos_anti_pos", "Claim+ Anti+", True, True),
        ("claim_neg_anti_neg", "Claim- Anti-", False, False),
    )
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for key, label, claim_positive, anti_positive in quadrants:
            group = [
                sample
                for sample in samples
                if (float(sample.get("recap_claim_delta", 0.0)) > 0.0) == claim_positive
                and (float(sample.get("recap_best_anti_delta", 0.0)) > 0.0) == anti_positive
            ]
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "quadrant": key,
                    "pattern": label,
                    "num_samples": len(group),
                    "sample_share": len(group) / len(samples) if samples else 0.0,
                    "direct_error_rate": mean([float(sample["error"]) for sample in group]) if group else 0.0,
                    "hallucination_rate": mean([float(sample["hallucination"]) for sample in group]) if group else 0.0,
                    "accepted_error_rate": accepted_error_rate(group, PRIMARY_AC_KEY),
                }
            )
    return rows


def build_balanced_error_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    risks = (
        ("confidence", "Confidence", "confidence_risk"),
        ("answer_cond", "AnswerCond", PRIMARY_AC_KEY),
        ("answer_cond_selector", "AnswerCond-Selector", PRIMARY_SELECTOR_KEY),
    )
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for risk, label, key in risks:
            accepted = accepted_samples(samples, key, 0.8)
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "risk": risk,
                    "variant": label,
                    "direct_fpr": false_positive_rate(samples),
                    "direct_fnr": false_negative_rate(samples),
                    "accepted_fpr": false_positive_rate(accepted),
                    "accepted_fnr": false_negative_rate(accepted),
                    "accepted_balanced_error": 0.5 * (false_positive_rate(accepted) + false_negative_rate(accepted)),
                }
            )
    return rows


def build_cross_auditor_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    models = ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B")
    datasets = ("VSR", "What'sUp")
    for dataset in datasets:
        by_model = {
            model: {str(sample["sample_id"]): sample for sample in bundles[(model, dataset)]}
            for model in models
        }
        for target_model in models:
            target_by_id = by_model[target_model]
            for auditor_model in models:
                auditor_by_id = by_model[auditor_model]
                common_ids = sorted(set(target_by_id) & set(auditor_by_id))
                cross_samples = []
                for sample_id in common_ids:
                    sample = dict(target_by_id[sample_id])
                    sample["cross_answer_conditioned_risk"] = float(
                        auditor_by_id[sample_id].get(PRIMARY_AC_KEY, 0.0)
                    )
                    cross_samples.append(sample)
                row = {
                    "target_model": target_model,
                    "auditor_model": auditor_model,
                    "dataset": dataset,
                    "auditor_type": "self" if target_model == auditor_model else "cross",
                    "num_samples": len(cross_samples),
                }
                row.update(metric_row(cross_samples, "cross_answer_conditioned_risk"))
                rows.append(row)
    return rows


def build_text_calibration_effect_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    variants = (
        ("text_pair", "TextPair", "recap_text_pair_ablation_risk"),
        ("img_pair", "ImgPair", "recap_img_pair_ablation_risk"),
        ("cal_pair", "CalPair", "recap_pair_delta_ablation_risk"),
        ("answer_cond_img", "AnswerCond", PRIMARY_AC_KEY),
        ("answer_cond_cal", "Cal-AC", CALIBRATED_AC_KEY),
    )
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        metrics_by_variant = {name: metric_row(samples, key) for name, _, key in variants}
        for name, label, _ in variants:
            row = {
                "model": model,
                "dataset": dataset,
                "risk": name,
                "variant": label,
            }
            row.update(metrics_by_variant[name])
            row["delta_hall_auc_vs_img_pair"] = (
                row["hallucination_auroc"] - metrics_by_variant["img_pair"]["hallucination_auroc"]
            )
            row["delta_acc80_vs_img_pair"] = (
                row["selective_accuracy_80cov"] - metrics_by_variant["img_pair"]["selective_accuracy_80cov"]
            )
            rows.append(row)
    return rows


SUPERVISED_FEATURE_KEYS = (
    "confidence_risk",
    "yes_penalty_risk",
    "vcd_visual_contrast_risk",
    "recap_claim_delta_ablation_risk",
    "recap_anti_delta_ablation_risk",
    "recap_img_pair_ablation_risk",
    "recap_pair_delta_ablation_risk",
    "recap_answer_conditioned_img_ablation_risk",
    "recap_answer_conditioned_ablation_risk",
)


def build_supervised_combiner_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        calibration = [dict(sample) for sample in samples if is_calibration_sample(sample)]
        heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample)]
        recompute_selectors(calibration)
        recompute_selectors(heldout)

        baselines = (
            ("confidence", "Confidence", "confidence_risk"),
            ("answer_cond", "AnswerCond", PRIMARY_AC_KEY),
            ("answer_cond_selector", "AnswerCond-Selector", PRIMARY_SELECTOR_KEY),
        )
        for risk, label, key in baselines:
            row = {
                "model": model,
                "dataset": dataset,
                "risk": risk,
                "variant": label,
                "training": "none",
                "calibration_samples": len(calibration),
                "heldout_samples": len(heldout),
            }
            row.update(metric_row(heldout, key))
            rows.append(row)

        for label_key, risk_name, variant in (
            ("error", "logit_error", "Logit-Error"),
            ("hallucination", "logit_hallucination", "Logit-Hall"),
        ):
            scored = fit_logistic_combiner(calibration, heldout, label_key=label_key)
            risk_key = f"{risk_name}_risk"
            for sample, score in zip(heldout, scored):
                sample[risk_key] = score
            row = {
                "model": model,
                "dataset": dataset,
                "risk": risk_name,
                "variant": variant,
                "training": f"20% calibration labels for {label_key}",
                "calibration_samples": len(calibration),
                "heldout_samples": len(heldout),
            }
            row.update(metric_row(heldout, risk_key))
            rows.append(row)
    return rows


def build_staged_cost_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        full = metric_row(samples, PRIMARY_AC_KEY)
        full_calls = ANSWER_COND_CALLS[dataset]
        for confidence_accept_fraction in (0.5, 0.6, 0.7):
            accepted = staged_accepted_samples(
                samples,
                confidence_accept_fraction=confidence_accept_fraction,
                total_coverage=0.8,
            )
            avg_calls = 2.0 + (1.0 - confidence_accept_fraction) * (full_calls - 2.0)
            row = {
                "model": model,
                "dataset": dataset,
                "confidence_accept_fraction": confidence_accept_fraction,
                "overall_coverage": 0.8,
                "avg_calls": avg_calls,
                "full_answer_cond_calls": full_calls,
                "full_answer_cond_acc80": full["selective_accuracy_80cov"],
                "full_answer_cond_hfpr80": full["hallucination_fpr_80cov"],
                "accepted_samples": len(accepted),
                "num_samples": len(samples),
                "selective_accuracy_80cov": 1.0 - mean([float(sample["error"]) for sample in accepted]),
                "hallucination_fpr_80cov": hallucination_fpr(accepted),
            }
            row["delta_acc80_vs_full_answer_cond"] = (
                row["selective_accuracy_80cov"] - row["full_answer_cond_acc80"]
            )
            row["delta_hfpr80_vs_full_answer_cond"] = (
                row["hallucination_fpr_80cov"] - row["full_answer_cond_hfpr80"]
            )
            rows.append(row)
    return rows


def build_online_threshold_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        calibration = [dict(sample) for sample in samples if is_calibration_sample(sample)]
        heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample)]
        recompute_selectors(calibration)
        recompute_selectors(heldout)

        selected, reliability = select_mode_by_confidence_reliability(
            calibration,
            namespace=f"online-policy:{model}:{dataset}",
        )
        if selected == "AnswerCond-Selector":
            calibration_scores = online_selector_scores(calibration, calibration)
            heldout_scores = online_selector_scores(heldout, calibration)
        else:
            calibration_scores = [
                float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in calibration
            ]
            heldout_scores = [
                float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in heldout
            ]
        threshold = quantile_threshold(calibration_scores, 0.8)
        row = {
            "model": model,
            "dataset": dataset,
            "selected_mode": selected,
            "calibration_samples": len(calibration),
            "heldout_samples": len(heldout),
            "target_coverage": 0.8,
            "threshold": threshold,
            "calibration_coverage": threshold_coverage(calibration_scores, threshold),
            **reliability,
        }
        row.update({f"heldout_{key}": value for key, value in threshold_metric_row(heldout, heldout_scores, threshold).items()})
        rows.append(row)
    return rows


def build_multiseed_online_threshold_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
) -> list[dict[str, Any]]:
    """Repeat group-disjoint deployment over deterministic seeded splits."""
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for seed in range(num_seeds):
            calibration = [dict(sample) for sample in samples if is_calibration_sample(sample, seed=seed)]
            heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample, seed=seed)]
            recompute_selectors(calibration)
            recompute_selectors(heldout)

            selected, reliability = select_mode_by_confidence_reliability(
                calibration,
                namespace=f"multiseed-policy:{model}:{dataset}:{seed}",
            )
            if selected == "AnswerCond-Selector":
                calibration_scores = online_selector_scores(calibration, calibration)
                heldout_scores = online_selector_scores(heldout, calibration)
            else:
                calibration_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0))
                    for sample in calibration
                ]
                heldout_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in heldout
                ]
            threshold = quantile_threshold(calibration_scores, 0.8)
            row = {
                "model": model,
                "dataset": dataset,
                "seed": seed,
                "selected_mode": selected,
                "calibration_samples": len(calibration),
                "heldout_samples": len(heldout),
                "threshold": threshold,
                "calibration_coverage": threshold_coverage(calibration_scores, threshold),
                **reliability,
            }
            row.update(
                {
                    f"heldout_{key}": value
                    for key, value in threshold_metric_row(heldout, heldout_scores, threshold).items()
                }
            )
            rows.append(row)
    return rows


def summarize_multiseed_online_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["dataset"]))].append(row)

    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        group = grouped[(model, dataset)]
        selector_count = sum(row["selected_mode"] == "AnswerCond-Selector" for row in group)
        out: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "num_seeds": len(group),
            "selector_count": selector_count,
            "selector_frequency": selector_count / len(group),
        }
        for key in (
            "heldout_coverage",
            "heldout_selective_accuracy",
            "heldout_hallucination_fpr",
            "calibration_direct_hfpr",
            "calibration_confidence_hall_auc",
        ):
            values = [float(row[key]) for row in group]
            avg = mean(values)
            out[f"{key}_mean"] = avg
            out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
        summary.append(out)
    return summary


def build_principled_policy_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
    n_bootstrap: int = 1000,
    runs: tuple[tuple[str, str, str], ...] = RUNS,
) -> list[dict[str, Any]]:
    """Select the confidence veto using fixed-reference reliability bounds.

    The veto is eligible only when a group-bootstrap joint confidence test
    supports direct H-FPR below the majority-error boundary and confidence
    Hall-AUC above chance. The two one-sided bounds use a Bonferroni split of
    the error budget.
    """
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in runs:
        samples = bundles[(model, dataset)]
        for seed in range(num_seeds):
            calibration = [dict(sample) for sample in samples if is_calibration_sample(sample, seed=seed)]
            heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample, seed=seed)]
            recompute_selectors(calibration)
            recompute_selectors(heldout)

            bootstrap_seed = int(
                hashlib.md5(f"principled:{model}:{dataset}:{seed}".encode("utf-8")).hexdigest()[:8],
                16,
            )
            reliability = clustered_confidence_reliability(
                calibration,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )
            selected = "AnswerCond-Selector" if reliability["selector_eligible_95"] else "AnswerCond"
            if selected == "AnswerCond-Selector":
                calibration_scores = online_selector_scores(calibration, calibration)
                heldout_scores = online_selector_scores(heldout, calibration)
            else:
                calibration_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0))
                    for sample in calibration
                ]
                heldout_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0))
                    for sample in heldout
                ]
            threshold = quantile_threshold(calibration_scores, 0.8)
            row: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "seed": seed,
                "selected_mode": selected,
                "calibration_samples": len(calibration),
                "heldout_samples": len(heldout),
                "threshold": threshold,
                "calibration_coverage": threshold_coverage(calibration_scores, threshold),
            }
            row.update(reliability)
            row.update(
                {
                    f"heldout_{key}": value
                    for key, value in threshold_metric_row(heldout, heldout_scores, threshold).items()
                }
            )
            rows.append(row)
    return rows


def build_pooled_source_policy_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
    n_bootstrap: int = 1000,
) -> list[dict[str, Any]]:
    """Choose one transfer mode from pooled primary-domain calibration groups."""
    rows: list[dict[str, Any]] = []
    for model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        for seed in range(num_seeds):
            calibration: list[dict[str, Any]] = []
            for dataset in ("VSR", "What'sUp"):
                for sample in bundles[(model, dataset)]:
                    if not is_calibration_sample(sample, seed=seed):
                        continue
                    copied = dict(sample)
                    copied["sampling_unit_id"] = f"{dataset}:{sample.get('sampling_unit_id', sample.get('sample_id', ''))}"
                    calibration.append(copied)
            bootstrap_seed = int(
                hashlib.md5(f"pooled:{model}:{seed}".encode("utf-8")).hexdigest()[:8],
                16,
            )
            reliability = clustered_confidence_reliability(
                calibration,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )
            rows.append(
                {
                    "model": model,
                    "source_domains": "VSR+What'sUp",
                    "seed": seed,
                    "selected_mode": (
                        "AnswerCond-Selector" if reliability["selector_eligible_95"] else "AnswerCond"
                    ),
                    "calibration_samples": len(calibration),
                    **reliability,
                }
            )
    return rows


def pooled_source_calibration(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    model: str,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    calibration: list[dict[str, Any]] = []
    for dataset in ("VSR", "What'sUp"):
        for sample in bundles[(model, dataset)]:
            if not is_calibration_sample(sample, seed=seed):
                continue
            copied = dict(sample)
            copied["sampling_unit_id"] = f"{dataset}:{sample.get('sampling_unit_id', sample.get('sample_id', ''))}"
            calibration.append(copied)
    return calibration


def mode_scores(
    samples: list[dict[str, Any]],
    calibration: list[dict[str, Any]],
    mode: str,
) -> list[float]:
    if mode == "AnswerCond-Selector":
        return online_selector_scores(samples, calibration)
    if mode == "AnswerCond":
        return [
            float(sample.get(PRIMARY_AC_KEY, 0.0))
            for sample in samples
        ]
    if mode == "Confidence":
        return [float(sample.get("confidence_risk", 0.0)) for sample in samples]
    raise ValueError(f"Unsupported deployment mode: {mode}")


def build_strict_source_transfer_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    gsr_bundles: dict[str, list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
    n_bootstrap: int = 1000,
) -> list[dict[str, Any]]:
    """Transfer both mode and threshold from pooled source calibration to GSR.

    Target labels, target empirical CDFs, and target score quantiles are never
    used. For Selector, both channel CDFs are estimated on pooled source
    calibration samples and applied unchanged to GSR scores.
    """
    rows: list[dict[str, Any]] = []
    for model, _ in GSR_RUNS:
        target = [dict(sample) for sample in gsr_bundles[model]]
        recompute_selectors(target)
        for seed in range(num_seeds):
            calibration = pooled_source_calibration(bundles, model, seed=seed)
            bootstrap_seed = int(
                hashlib.md5(f"strict-transfer:{model}:{seed}".encode("utf-8")).hexdigest()[:8],
                16,
            )
            reliability = clustered_confidence_reliability(
                calibration,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )
            selected = "AnswerCond-Selector" if reliability["selector_eligible_95"] else "AnswerCond"
            for mode in ("Confidence", selected):
                calibration_scores = mode_scores(calibration, calibration, mode)
                target_scores = mode_scores(target, calibration, mode)
                threshold = quantile_threshold(calibration_scores, 0.8)
                row: dict[str, Any] = {
                    "model": model,
                    "source_domains": "VSR+What'sUp",
                    "target_domain": "GSR-Bench",
                    "seed": seed,
                    "risk": mode,
                    "selected_recap_mode": selected,
                    "calibration_samples": len(calibration),
                    "target_samples": len(target),
                    "threshold": threshold,
                    "source_calibration_coverage": threshold_coverage(calibration_scores, threshold),
                    **reliability,
                }
                row.update(
                    {
                        f"target_{key}": value
                        for key, value in threshold_metric_row(target, target_scores, threshold).items()
                    }
                )
                rows.append(row)
    return rows


def summarize_strict_source_transfer_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["risk"]))].append(row)
    summary: list[dict[str, Any]] = []
    for model, _ in GSR_RUNS:
        risks = ["Confidence"] + sorted(
            {
                str(row["risk"])
                for row in rows
                if row["model"] == model and row["risk"] != "Confidence"
            }
        )
        for risk in risks:
            group = grouped[(model, risk)]
            out: dict[str, Any] = {
                "model": model,
                "risk": risk,
                "num_seeds": len(group),
            }
            for key in (
                "target_coverage",
                "target_selective_accuracy",
                "target_hallucination_fpr",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                out[f"{key}_mean"] = avg
                out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            summary.append(out)
    return summary


def calibration_mode_utility(
    calibration: list[dict[str, Any]],
    mode: str,
) -> tuple[float, float, float]:
    scores = mode_scores(calibration, calibration, mode)
    threshold = quantile_threshold(scores, 0.8)
    metrics = threshold_metric_row(calibration, scores, threshold)
    hall_auc = roc_auc(
        [float(sample["hallucination"]) for sample in calibration],
        scores,
    )
    return (
        float(metrics["hallucination_fpr"]),
        -float(metrics["selective_accuracy"]),
        -float(hall_auc),
    )


def build_utility_mode_selection_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
    n_bootstrap: int = 1000,
) -> list[dict[str, Any]]:
    """Compare the fixed-reference gate with direct calibration utility.

    The utility rule minimizes calibration H-FPR@80, breaking ties by higher
    selective accuracy and then Hall-AUC. Both rules use the same 20% grouped
    calibration split and the same source-CDF/threshold deployment protocol.
    """
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for seed in range(num_seeds):
            calibration = [dict(sample) for sample in samples if is_calibration_sample(sample, seed=seed)]
            heldout = [dict(sample) for sample in samples if not is_calibration_sample(sample, seed=seed)]
            recompute_selectors(calibration)
            recompute_selectors(heldout)
            chance_mode, reliability = select_mode_by_confidence_reliability(
                calibration,
                namespace=f"utility-comparison:{model}:{dataset}:{seed}",
                n_bootstrap=n_bootstrap,
            )
            utility_mode = min(
                ("AnswerCond", "AnswerCond-Selector"),
                key=lambda mode: calibration_mode_utility(calibration, mode),
            )
            for rule, selected in (
                ("ChanceGate", chance_mode),
                ("CalibrationUtility", utility_mode),
            ):
                calibration_scores = mode_scores(calibration, calibration, selected)
                heldout_scores = mode_scores(heldout, calibration, selected)
                threshold = quantile_threshold(calibration_scores, 0.8)
                row: dict[str, Any] = {
                    "model": model,
                    "dataset": dataset,
                    "seed": seed,
                    "selection_rule": rule,
                    "selected_mode": selected,
                    "calibration_samples": len(calibration),
                    "heldout_samples": len(heldout),
                    "threshold": threshold,
                    **reliability,
                }
                row.update(
                    {
                        f"heldout_{key}": value
                        for key, value in threshold_metric_row(heldout, heldout_scores, threshold).items()
                    }
                )
                rows.append(row)
    return rows


def summarize_utility_mode_selection_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["dataset"]), str(row["selection_rule"]))].append(row)
    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        for rule in ("ChanceGate", "CalibrationUtility"):
            group = grouped[(model, dataset, rule)]
            out: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "selection_rule": rule,
                "num_seeds": len(group),
                "selector_frequency": mean(
                    [1.0 if row["selected_mode"] == "AnswerCond-Selector" else 0.0 for row in group]
                ),
            }
            for key in (
                "heldout_coverage",
                "heldout_selective_accuracy",
                "heldout_hallucination_fpr",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                out[f"{key}_mean"] = avg
                out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            summary.append(out)
    return summary


def grouped_fraction_split(
    samples: list[dict[str, Any]],
    *,
    fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        unit = str(sample.get("sampling_unit_id", sample.get("sample_id", "")))
        grouped[unit].append(sample)
    ordered_units = sorted(
        grouped,
        key=lambda unit: hashlib.md5(f"budget:{seed}:{unit}".encode("utf-8")).hexdigest(),
    )
    keep = max(1, min(len(ordered_units) - 1, int(round(len(ordered_units) * fraction))))
    calibration_units = set(ordered_units[:keep])
    calibration = [dict(sample) for unit in ordered_units if unit in calibration_units for sample in grouped[unit]]
    heldout = [dict(sample) for unit in ordered_units if unit not in calibration_units for sample in grouped[unit]]
    return calibration, heldout


def build_supervised_label_budget_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    fractions: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20),
    num_seeds: int = 20,
) -> list[dict[str, Any]]:
    """Compare fixed RECAP-AC with a label-trained combiner at equal splits."""
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for fraction in fractions:
            for seed in range(num_seeds):
                calibration, heldout = grouped_fraction_split(samples, fraction=fraction, seed=seed)
                recompute_selectors(calibration)
                recompute_selectors(heldout)
                scored_by_variant = {
                    "Confidence": mode_scores(heldout, calibration, "Confidence"),
                    "RECAP-AC": mode_scores(heldout, calibration, "AnswerCond"),
                    "Logit-Hall": fit_logistic_combiner(
                        calibration,
                        heldout,
                        label_key="hallucination",
                    ),
                    "Probe-Logit": fit_raw_probe_logit(
                        calibration,
                        heldout,
                        label_key="error",
                    ),
                }
                calibration_scored = {
                    "Confidence": mode_scores(calibration, calibration, "Confidence"),
                    "RECAP-AC": mode_scores(calibration, calibration, "AnswerCond"),
                    "Logit-Hall": fit_logistic_combiner(
                        calibration,
                        calibration,
                        label_key="hallucination",
                    ),
                    "Probe-Logit": fit_raw_probe_logit(
                        calibration,
                        calibration,
                        label_key="error",
                    ),
                }
                for variant in ("Confidence", "RECAP-AC", "Logit-Hall", "Probe-Logit"):
                    threshold = quantile_threshold(calibration_scored[variant], 0.8)
                    row: dict[str, Any] = {
                        "model": model,
                        "dataset": dataset,
                        "calibration_fraction": fraction,
                        "seed": seed,
                        "variant": variant,
                        "calibration_samples": len(calibration),
                        "heldout_samples": len(heldout),
                        "threshold": threshold,
                    }
                    row.update(
                        {
                            f"heldout_{key}": value
                            for key, value in threshold_metric_row(
                                heldout,
                                scored_by_variant[variant],
                                threshold,
                            ).items()
                        }
                    )
                    rows.append(row)
    return rows


def summarize_supervised_label_budget_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["model"]),
                str(row["dataset"]),
                float(row["calibration_fraction"]),
                str(row["variant"]),
            )
        ].append(row)
    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        for fraction in (0.01, 0.02, 0.05, 0.10, 0.20):
            for variant in ("Confidence", "RECAP-AC", "Logit-Hall", "Probe-Logit"):
                group = grouped[(model, dataset, fraction, variant)]
                out: dict[str, Any] = {
                    "model": model,
                    "dataset": dataset,
                    "calibration_fraction": fraction,
                    "variant": variant,
                    "num_seeds": len(group),
                    "calibration_samples_mean": mean(
                        [float(row["calibration_samples"]) for row in group]
                    ),
                }
                for key in (
                    "heldout_coverage",
                    "heldout_selective_accuracy",
                    "heldout_hallucination_fpr",
                ):
                    values = [float(row[key]) for row in group]
                    avg = mean(values)
                    out[f"{key}_mean"] = avg
                    out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
                summary.append(out)
    return summary


def build_calibration_size_policy_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    fractions: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20),
    num_seeds: int = 20,
    n_bootstrap: int = 1000,
) -> list[dict[str, Any]]:
    """Measure mode eligibility and threshold stability versus label budget."""
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for fraction in fractions:
            for seed in range(num_seeds):
                calibration, heldout = nested_primary_calibration_split(
                    samples,
                    fraction=fraction,
                    seed=seed,
                )
                selected, reliability = select_mode_by_confidence_reliability(
                    calibration,
                    namespace=f"calibration-size:{model}:{dataset}:{fraction}:{seed}",
                    n_bootstrap=n_bootstrap,
                )
                calibration_scores = mode_scores(calibration, calibration, selected)
                heldout_scores = mode_scores(heldout, calibration, selected)
                threshold = quantile_threshold(calibration_scores, 0.8)
                row: dict[str, Any] = {
                    "model": model,
                    "dataset": dataset,
                    "calibration_fraction": fraction,
                    "seed": seed,
                    "selected_mode": selected,
                    "calibration_samples": len(calibration),
                    "heldout_samples": len(heldout),
                    "threshold": threshold,
                    **reliability,
                }
                row.update(
                    {
                        f"heldout_{key}": value
                        for key, value in threshold_metric_row(
                            heldout,
                            heldout_scores,
                            threshold,
                        ).items()
                    }
                )
                rows.append(row)
    return rows


def nested_primary_calibration_split(
    samples: list[dict[str, Any]],
    *,
    fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Subsample nested budgets from the primary 20% grouped calibration split."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        unit = str(sample.get("sampling_unit_id", sample.get("sample_id", "")))
        grouped[unit].append(sample)
    primary_units = [
        unit
        for unit, unit_samples in grouped.items()
        if is_calibration_sample(unit_samples[0], seed=seed)
    ]
    ordered_primary = sorted(
        primary_units,
        key=lambda unit: hashlib.md5(
            f"calibration-size:{seed}:{unit}".encode("utf-8")
        ).hexdigest(),
    )
    if abs(fraction - 0.20) <= 1e-9:
        selected_units = set(ordered_primary)
    else:
        keep = max(
            1,
            min(
                len(ordered_primary),
                int(round(len(grouped) * fraction)),
            ),
        )
        selected_units = set(ordered_primary[:keep])
    calibration = [
        dict(sample)
        for unit, unit_samples in grouped.items()
        if unit in selected_units
        for sample in unit_samples
    ]
    heldout = [
        dict(sample)
        for unit, unit_samples in grouped.items()
        if unit not in selected_units
        for sample in unit_samples
    ]
    return calibration, heldout


def summarize_calibration_size_policy_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["model"]),
                str(row["dataset"]),
                float(row["calibration_fraction"]),
            )
        ].append(row)

    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        for fraction in (0.01, 0.02, 0.05, 0.10, 0.20):
            group = grouped[(model, dataset, fraction)]
            out: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "calibration_fraction": fraction,
                "num_seeds": len(group),
                "calibration_samples_mean": mean(
                    [float(row["calibration_samples"]) for row in group]
                ),
                "selector_frequency": mean(
                    [
                        1.0 if row["selected_mode"] == "AnswerCond-Selector" else 0.0
                        for row in group
                    ]
                ),
            }
            for key in (
                "heldout_coverage",
                "heldout_selective_accuracy",
                "heldout_hallucination_fpr",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                out[f"{key}_mean"] = avg
                out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            summary.append(out)
    return summary


def confidence_answer_features(sample: dict[str, Any]) -> list[float]:
    confidence = float(sample.get("confidence_risk", 0.0))
    predicted_yes = 1.0 if str(sample.get("direct_pred", "")).lower() == "yes" else 0.0
    return [confidence, predicted_yes, confidence * predicted_yes]


RAW_PROBE_FAMILIES = ("left_right", "vertical", "topology", "depth")


def raw_probe_features(sample: dict[str, Any]) -> list[float]:
    """Low-capacity baseline over unaggregated image-probe margins."""
    predicted_yes = 1.0 if str(sample.get("direct_pred", "")).lower() == "yes" else 0.0
    direct_abs_margin = -float(sample.get("confidence_risk", 0.0))
    direct_signed_margin = direct_abs_margin if predicted_yes else -direct_abs_margin

    anti_margins: list[float] = []
    support_margins: list[float] = []
    candidates = sample.get("recap_candidate_margins", {})
    if isinstance(candidates, dict):
        for candidate in candidates.values():
            if not isinstance(candidate, dict):
                continue
            role = str(candidate.get("role", ""))
            margin = float(candidate.get("img", 0.0))
            if role == "anti":
                anti_margins.append(margin)
            elif role == "support":
                support_margins.append(margin)

    family = str(sample.get("relation_family", ""))
    return [
        direct_signed_margin,
        predicted_yes,
        float(sample.get("rec_claim_img_margin", 0.0)),
        max(anti_margins, default=0.0),
        mean(anti_margins) if anti_margins else 0.0,
        min(support_margins, default=0.0),
        mean(support_margins) if support_margins else 0.0,
        float(len(anti_margins)),
        float(len(support_margins)),
        *[1.0 if family == candidate_family else 0.0 for candidate_family in RAW_PROBE_FAMILIES],
    ]


def fit_raw_probe_logit(
    calibration: list[dict[str, Any]],
    evaluated: list[dict[str, Any]],
    *,
    label_key: str,
) -> list[float]:
    """Fit L2 logistic risk directly from raw probe margins at equal label budget."""
    if not evaluated:
        return []
    labels = [int(float(sample.get(label_key, 0.0)) > 0.5) for sample in calibration]
    if len(set(labels)) < 2:
        prior = mean([float(label) for label in labels]) if labels else 0.0
        return [prior for _ in evaluated]

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=13, solver="lbfgs"),
    )
    model.fit([raw_probe_features(sample) for sample in calibration], labels)
    return [
        float(prob[1])
        for prob in model.predict_proba([raw_probe_features(sample) for sample in evaluated])
    ]


def fit_confidence_answer_logit(
    calibration: list[dict[str, Any]],
    evaluated: list[dict[str, Any]],
) -> list[float]:
    """Fit error risk using only confidence and the frozen direct answer."""
    if not evaluated:
        return []
    labels = [int(float(sample.get("error", 0.0)) > 0.5) for sample in calibration]
    if len(set(labels)) < 2:
        prior = mean([float(label) for label in labels]) if labels else 0.0
        return [prior for _ in evaluated]

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=13, solver="lbfgs"),
    )
    model.fit([confidence_answer_features(sample) for sample in calibration], labels)
    return [
        float(prob[1])
        for prob in model.predict_proba(
            [confidence_answer_features(sample) for sample in evaluated]
        )
    ]


def build_reviewer_control_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    num_seeds: int = 20,
) -> list[dict[str, Any]]:
    """Equal-budget controls for answer-aware confidence and text subtraction."""
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for seed in range(num_seeds):
            calibration, heldout = grouped_fraction_split(samples, fraction=0.20, seed=seed)
            score_pairs = {
                "Confidence": (
                    [float(sample["confidence_risk"]) for sample in calibration],
                    [float(sample["confidence_risk"]) for sample in heldout],
                ),
                "Conf-AnsLogit": (
                    fit_confidence_answer_logit(calibration, calibration),
                    fit_confidence_answer_logit(calibration, heldout),
                ),
                "Probe-Logit": (
                    fit_raw_probe_logit(calibration, calibration, label_key="error"),
                    fit_raw_probe_logit(calibration, heldout, label_key="error"),
                ),
                "RECAP-Img": (
                    [
                        float(sample["recap_answer_conditioned_img_ablation_risk"])
                        for sample in calibration
                    ],
                    [
                        float(sample["recap_answer_conditioned_img_ablation_risk"])
                        for sample in heldout
                    ],
                ),
                "RECAP-Cal": (
                    [
                        float(sample["recap_answer_conditioned_ablation_risk"])
                        for sample in calibration
                    ],
                    [
                        float(sample["recap_answer_conditioned_ablation_risk"])
                        for sample in heldout
                    ],
                ),
            }
            for variant, (calibration_scores, heldout_scores) in score_pairs.items():
                threshold = quantile_threshold(calibration_scores, 0.8)
                operating = threshold_metric_row(heldout, heldout_scores, threshold)
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "seed": seed,
                        "variant": variant,
                        "calibration_fraction": 0.20,
                        "calibration_samples": len(calibration),
                        "heldout_samples": len(heldout),
                        "threshold": threshold,
                        "heldout_coverage": operating["coverage"],
                        "heldout_selective_accuracy": operating["selective_accuracy"],
                        "heldout_hallucination_fpr": operating["hallucination_fpr"],
                        "heldout_error_auroc": roc_auc(
                            [float(sample["error"]) for sample in heldout],
                            heldout_scores,
                        ),
                        "heldout_hallucination_auroc": roc_auc(
                            [float(sample["hallucination"]) for sample in heldout],
                            heldout_scores,
                        ),
                    }
                )
    return rows


def summarize_reviewer_control_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["dataset"]), str(row["variant"]))].append(row)

    summary: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        for variant in ("Confidence", "Conf-AnsLogit", "Probe-Logit", "RECAP-Img", "RECAP-Cal"):
            group = grouped[(model, dataset, variant)]
            out: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "variant": variant,
                "num_seeds": len(group),
                "calibration_fraction": 0.20,
                "calibration_samples_mean": mean(
                    [float(row["calibration_samples"]) for row in group]
                ),
            }
            for key in (
                "heldout_coverage",
                "heldout_selective_accuracy",
                "heldout_hallucination_fpr",
                "heldout_error_auroc",
                "heldout_hallucination_auroc",
            ):
                values = [float(row[key]) for row in group]
                avg = mean(values)
                out[f"{key}_mean"] = avg
                out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
            summary.append(out)
    return summary


def select_mode_by_confidence_reliability(
    calibration: list[dict[str, Any]],
    *,
    namespace: str,
    n_bootstrap: int = 1000,
) -> tuple[str, dict[str, Any]]:
    bootstrap_seed = int(hashlib.md5(namespace.encode("utf-8")).hexdigest()[:8], 16)
    reliability = clustered_confidence_reliability(
        calibration,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )
    selected = "AnswerCond-Selector" if reliability["selector_eligible_95"] else "AnswerCond"
    return selected, reliability


def clustered_confidence_reliability(
    samples: list[dict[str, Any]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample.get("sampling_unit_id", sample.get("sample_id", "")))].append(sample)
    units = list(grouped.values())
    rng = random.Random(seed)
    hfpr_draws: list[float] = []
    hall_auc_draws: list[float] = []
    for _ in range(n_bootstrap):
        draw: list[dict[str, Any]] = []
        for _ in range(len(units)):
            draw.extend(units[rng.randrange(len(units))])
        hfpr_draws.append(hallucination_fpr(draw))
        hall_auc_draws.append(
            roc_auc(
                [float(sample["hallucination"]) for sample in draw],
                [float(sample["confidence_risk"]) for sample in draw],
            )
        )
    hfpr_draws.sort()
    hall_auc_draws.sort()
    result: dict[str, Any] = {
        "calibration_direct_hfpr": hallucination_fpr(samples),
        "calibration_confidence_hall_auc": roc_auc(
            [float(sample["hallucination"]) for sample in samples],
            [float(sample["confidence_risk"]) for sample in samples],
        ),
        "num_calibration_units": len(units),
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": seed,
    }
    for confidence in (0.90, 0.95, 0.99):
        # Bonferroni-adjust two one-sided tests to the requested joint level.
        tail = (1.0 - confidence) / 2.0
        suffix = int(round(confidence * 100))
        hfpr_upper = percentile(hfpr_draws, 1.0 - tail)
        hall_auc_lower = percentile(hall_auc_draws, tail)
        result[f"hfpr_upper_{suffix}"] = hfpr_upper
        result[f"hall_auc_lower_{suffix}"] = hall_auc_lower
        result[f"selector_eligible_{suffix}"] = hfpr_upper < 0.5 and hall_auc_lower > 0.5
    return result


def summarize_principled_policy_rows(
    rows: list[dict[str, Any]],
    *,
    runs: tuple[tuple[str, str, str], ...] = RUNS,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["dataset"]))].append(row)

    summary: list[dict[str, Any]] = []
    for model, dataset, _ in runs:
        group = grouped[(model, dataset)]
        out: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "num_seeds": len(group),
        }
        for confidence in (90, 95, 99):
            count = sum(bool(row[f"selector_eligible_{confidence}"]) for row in group)
            out[f"selector_count_{confidence}"] = count
            out[f"selector_frequency_{confidence}"] = count / len(group)
        for key in (
            "heldout_coverage",
            "heldout_selective_accuracy",
            "heldout_hallucination_fpr",
            "calibration_direct_hfpr",
            "calibration_confidence_hall_auc",
            "hfpr_upper_95",
            "hall_auc_lower_95",
        ):
            values = [float(row[key]) for row in group]
            avg = mean(values)
            out[f"{key}_mean"] = avg
            out[f"{key}_std"] = mean([(value - avg) ** 2 for value in values]) ** 0.5
        summary.append(out)
    return summary


def build_paired_clustered_bootstrap_rows(
    bundles: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 13,
    ci: float = 0.95,
    runs: tuple[tuple[str, str, str], ...] = RUNS,
    candidate_by_model: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap utility-oriented gains of the pre-specified mode over confidence."""
    rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    alpha = (1.0 - ci) / 2.0
    metric_specs = (
        ("selective_accuracy_80cov", "Acc@80", 1.0),
        ("hallucination_fpr_80cov", "H-FPR@80", -1.0),
        ("error_auroc", "Err-AUC", 1.0),
        ("hallucination_auroc", "Hall-AUC", 1.0),
    )
    if candidate_by_model is None:
        candidate_by_model = {"Qwen3-VL-8B": "AC-Selector"}
    for model, dataset, _ in runs:
        samples = bundles[(model, dataset)]
        candidate_label = candidate_by_model.get(model, "AnswerCond")
        candidate_key = (
            PRIMARY_SELECTOR_KEY
            if candidate_label == "AC-Selector"
            else PRIMARY_AC_KEY
        )
        actual_conf = metric_row(samples, "confidence_risk")
        actual_candidate = metric_row(samples, candidate_key)
        draws: dict[str, list[float]] = {key: [] for key, _, _ in metric_specs}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            grouped[str(sample.get("sampling_unit_id", sample.get("sample_id", "")))].append(sample)
        units = list(grouped.values())
        for _ in range(n_bootstrap):
            resampled: list[dict[str, Any]] = []
            for _ in range(len(units)):
                resampled.extend(units[rng.randrange(len(units))])
            conf = metric_row(resampled, "confidence_risk")
            candidate = metric_row(resampled, candidate_key)
            for metric_key, _, direction in metric_specs:
                draws[metric_key].append(direction * (candidate[metric_key] - conf[metric_key]))
        for metric_key, metric_label, direction in metric_specs:
            values = sorted(draws[metric_key])
            estimate = direction * (actual_candidate[metric_key] - actual_conf[metric_key])
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "candidate": candidate_label,
                    "baseline": "Confidence",
                    "metric": metric_label,
                    "utility_gain_estimate": estimate,
                    "ci_low": percentile(values, alpha),
                    "ci_high": percentile(values, 1.0 - alpha),
                    "positive_draw_fraction": mean([1.0 if value > 0.0 else 0.0 for value in values]),
                    "num_samples": len(samples),
                    "num_sampling_units": len(units),
                    "n_bootstrap": n_bootstrap,
                    "seed": seed,
                }
            )
    return rows


def build_relation_family_holdout_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        families = sorted({str(sample.get("relation_family", "")) for sample in samples if sample.get("relation_family")})
        for family in families:
            development = [dict(sample) for sample in samples if str(sample.get("relation_family", "")) != family]
            target = [dict(sample) for sample in samples if str(sample.get("relation_family", "")) == family]
            if len(development) < 50 or len(target) < 20:
                continue
            recompute_selectors(development)
            recompute_selectors(target)

            selected, reliability = select_mode_by_confidence_reliability(
                development,
                namespace=f"family-holdout:{model}:{dataset}:{family}",
            )

            conf_dev_scores = [float(sample.get("confidence_risk", 0.0)) for sample in development]
            conf_target_scores = [float(sample.get("confidence_risk", 0.0)) for sample in target]
            conf_threshold = quantile_threshold(conf_dev_scores, 0.8)
            conf_metrics = threshold_metric_row(target, conf_target_scores, conf_threshold)

            if selected == "AnswerCond-Selector":
                recap_dev_scores = online_selector_scores(development, development)
                recap_target_scores = online_selector_scores(target, development)
            else:
                recap_dev_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in development
                ]
                recap_target_scores = [
                    float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in target
                ]
            recap_threshold = quantile_threshold(recap_dev_scores, 0.8)
            recap_metrics = threshold_metric_row(target, recap_target_scores, recap_threshold)

            row = {
                "model": model,
                "dataset": dataset,
                "heldout_family": family,
                "development_samples": len(development),
                "target_samples": len(target),
                "selected_mode": selected,
                "development_direct_hfpr": reliability["calibration_direct_hfpr"],
                "development_confidence_hall_auc": reliability["calibration_confidence_hall_auc"],
                "development_hfpr_upper_95": reliability["hfpr_upper_95"],
                "development_hall_auc_lower_95": reliability["hall_auc_lower_95"],
                "confidence_threshold": conf_threshold,
                "recap_threshold": recap_threshold,
            }
            row.update({f"confidence_{key}": value for key, value in conf_metrics.items()})
            row.update({f"recap_{key}": value for key, value in recap_metrics.items()})
            row["delta_accuracy"] = row["recap_selective_accuracy"] - row["confidence_selective_accuracy"]
            row["delta_hallucination_fpr"] = row["recap_hallucination_fpr"] - row["confidence_hallucination_fpr"]
            rows.append(row)
    return rows


def online_selector_scores(samples: list[dict[str, Any]], calibration: list[dict[str, Any]]) -> list[float]:
    conf_reference = sorted(float(sample.get("confidence_risk", 0.0)) for sample in calibration)
    relation_reference = sorted(
        float(sample.get(PRIMARY_AC_KEY, 0.0)) for sample in calibration
    )
    scores = []
    for sample in samples:
        conf_percentile = empirical_cdf_percentile(float(sample.get("confidence_risk", 0.0)), conf_reference)
        relation_percentile = empirical_cdf_percentile(
            float(sample.get(PRIMARY_AC_KEY, 0.0)),
            relation_reference,
        )
        scores.append(max(conf_percentile, relation_percentile))
    return scores


def empirical_cdf_percentile(value: float, sorted_reference: list[float]) -> float:
    if not sorted_reference:
        return 0.0
    if sorted_reference[-1] - sorted_reference[0] <= 1e-8:
        return 0.0
    return bisect_right(sorted_reference, value) / len(sorted_reference)


def quantile_threshold(scores: list[float], coverage: float) -> float:
    if not scores:
        return 0.0
    keep = max(1, min(len(scores), int(round(len(scores) * coverage))))
    return sorted(scores)[keep - 1]


def threshold_coverage(scores: list[float], threshold: float) -> float:
    if not scores:
        return 0.0
    return mean([1.0 if score <= threshold else 0.0 for score in scores])


def threshold_metric_row(samples: list[dict[str, Any]], scores: list[float], threshold: float) -> dict[str, float]:
    accepted = [sample for sample, score in zip(samples, scores) if score <= threshold]
    if not accepted:
        return {
            "coverage": 0.0,
            "selective_accuracy": 0.0,
            "hallucination_fpr": 0.0,
            "accepted_samples": 0.0,
        }
    return {
        "coverage": len(accepted) / len(samples) if samples else 0.0,
        "selective_accuracy": 1.0 - mean([float(sample["error"]) for sample in accepted]),
        "hallucination_fpr": hallucination_fpr(accepted),
        "accepted_samples": float(len(accepted)),
    }


def staged_accepted_samples(
    samples: list[dict[str, Any]],
    *,
    confidence_accept_fraction: float,
    total_coverage: float,
) -> list[dict[str, Any]]:
    if not samples:
        return []
    total_keep = max(1, int(round(len(samples) * total_coverage)))
    confidence_keep = min(total_keep, int(round(len(samples) * confidence_accept_fraction)))
    by_confidence = sorted(samples, key=lambda sample: float(sample.get("confidence_risk", 0.0)))
    accepted = by_confidence[:confidence_keep]
    remaining = by_confidence[confidence_keep:]
    relation_keep = total_keep - len(accepted)
    accepted.extend(
        sorted(
            remaining,
            key=lambda sample: float(sample.get(PRIMARY_AC_KEY, 0.0)),
        )[:relation_keep]
    )
    return accepted


def fit_logistic_combiner(
    calibration: list[dict[str, Any]],
    heldout: list[dict[str, Any]],
    *,
    label_key: str,
) -> list[float]:
    if not heldout:
        return []
    labels = [int(float(sample.get(label_key, 0.0)) > 0.5) for sample in calibration]
    if len(set(labels)) < 2:
        prior = mean([float(label) for label in labels]) if labels else 0.0
        return [prior for _ in heldout]

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train_features = [supervised_features(sample) for sample in calibration]
    test_features = [supervised_features(sample) for sample in heldout]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=13, solver="lbfgs"),
    )
    model.fit(train_features, labels)
    return [float(prob[1]) for prob in model.predict_proba(test_features)]


def supervised_features(sample: dict[str, Any]) -> list[float]:
    return [float(sample.get(key, 0.0)) for key in SUPERVISED_FEATURE_KEYS]


def accepted_samples(samples: list[dict[str, Any]], risk_key: str, coverage: float) -> list[dict[str, Any]]:
    if not samples:
        return []
    keep = max(1, int(round(len(samples) * coverage)))
    return sorted(samples, key=lambda sample: float(sample.get(risk_key, 0.0)))[:keep]


def false_positive_rate(samples: list[dict[str, Any]]) -> float:
    negatives = [sample for sample in samples if sample.get("target_is_negative")]
    if not negatives:
        return 0.0
    return mean([1.0 if str(sample.get("direct_pred", "")).lower() == "yes" else 0.0 for sample in negatives])


def false_negative_rate(samples: list[dict[str, Any]]) -> float:
    positives = [sample for sample in samples if not sample.get("target_is_negative")]
    if not positives:
        return 0.0
    return mean([1.0 if str(sample.get("direct_pred", "")).lower() == "no" else 0.0 for sample in positives])


def accepted_error_rate(samples: list[dict[str, Any]], risk_key: str, coverage: float = 0.8) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples, key=lambda item: float(item.get(risk_key, 0.0)))
    keep = max(1, int(round(len(ordered) * coverage)))
    accepted = ordered[:keep]
    return mean([float(sample["error"]) for sample in accepted])


def parse_tqdm_runtime_entries(log_path: Path) -> list[dict[str, Any]]:
    text = log_path.read_text(errors="ignore")
    chunks = re.split(r"[\r\n]+", text)
    pattern = re.compile(
        r"(?P<done>\d+)/(?P<total>\d+) \[(?P<elapsed>\d+:\d\d(?::\d\d)?)(?:<00:00,|<00:00\\?)"
    )
    entries: list[dict[str, Any]] = []
    for chunk in chunks:
        if "100%" not in chunk or "probes:" not in chunk:
            continue
        match = pattern.search(chunk)
        if not match:
            continue
        done = int(match.group("done"))
        total = int(match.group("total"))
        if done != total:
            continue
        entries.append(
            {
                "total_probes": total,
                "elapsed": match.group("elapsed"),
                "wall_seconds": elapsed_to_seconds(match.group("elapsed")),
            }
        )
    return entries


def elapsed_to_seconds(elapsed: str) -> float:
    parts = [int(part) for part in elapsed.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    hours, minutes, seconds = parts
    return float(hours * 3600 + minutes * 60 + seconds)


def is_calibration_sample(sample: dict[str, Any], *, seed: int | None = None) -> bool:
    sampling_unit_id = str(sample.get("sampling_unit_id", sample.get("sample_id", "")))
    split_key = sampling_unit_id if seed is None else f"{seed}:{sampling_unit_id}"
    bucket = int(hashlib.md5(split_key.encode("utf-8")).hexdigest()[:8], 16) % 5
    return bucket == 0


def metric_row(samples: list[dict[str, Any]], risk_key: str) -> dict[str, float]:
    if not samples:
        return {
            "selective_accuracy_80cov": 0.0,
            "hallucination_fpr_80cov": 0.0,
            "error_auroc": 0.5,
            "hallucination_auroc": 0.5,
            "direct_accuracy": 0.0,
            "direct_hallucination_fpr": 0.0,
        }
    labels = [float(sample["error"]) for sample in samples]
    hallucination_labels = [float(sample["hallucination"]) for sample in samples]
    scores = [float(sample.get(risk_key, 0.0)) for sample in samples]
    return {
        "selective_accuracy_80cov": 1.0 - coverage_error(samples, 0.8, risk_key=risk_key),
        "hallucination_fpr_80cov": coverage_hallucination_fpr(samples, 0.8, risk_key=risk_key),
        "error_auroc": roc_auc(labels, scores),
        "hallucination_auroc": roc_auc(hallucination_labels, scores),
        "direct_accuracy": mean([1.0 - float(sample["error"]) for sample in samples]),
        "direct_hallucination_fpr": hallucination_fpr(samples),
    }


def headline_deployment_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {
        (str(row["model"]), str(row["dataset"]), str(row["variant"])): row
        for row in rows
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{VSR} & \multicolumn{4}{c}{What'sUp} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        (
            r"Model & Risk & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & "
            r"Err-AUC$\uparrow$ & Hall-AUC$\uparrow$ & Acc@80$\uparrow$ & "
            r"H-FPR@80$\downarrow$ & Err-AUC$\uparrow$ & Hall-AUC$\uparrow$ \\"
        ),
        r"\midrule",
    ]
    for model_index, (model, _, _) in enumerate(RUNS[::2]):
        for variant_index, variant in enumerate(("Confidence", "VCD-Contrast", "RECAP")):
            vsr = lookup[(model, "VSR", variant)]
            whatsup = lookup[(model, "What'sUp", variant)]
            model_label = model if variant_index == 0 else ""
            risk_label = variant + (r"$^\dagger$" if variant == "RECAP" else "")
            values = []
            for row in (vsr, whatsup):
                for key in (
                    "selective_accuracy_mean",
                    "hallucination_fpr_mean",
                    "error_auroc_mean",
                    "hallucination_auroc_mean",
                ):
                    values.append(f"{100.0 * float(row[key]):.1f}")
            lines.append(f"{model_label} & {risk_label} & " + " & ".join(values) + r" \\")
        if model_index < 2:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Held-out means over 20 group-disjoint splits. Each 20\% "
                r"calibration split fixes the 80\% coverage threshold; the RECAP mode "
                r"($\dagger$: image evidence with a calibration-qualified confidence veto) "
                r"is selected without held-out outcomes. All entries are percentages.}"
            ),
            r"\label{tab:main-results}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def yes_bias_latex(rows: list[dict[str, Any]]) -> str:
    keep = {"Confidence", "Entropy", "YesPenalty", "AnswerCond", "AnswerCond-Selector"}
    rows = [row for row in rows if row["variant"] in keep]
    lookup = {(row["model"], row["dataset"], row["variant"]): row for row in rows}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{VSR} & \multicolumn{4}{c}{What'sUp} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"Model & Variant & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & Err-AUC$\uparrow$ & Hall-AUC$\uparrow$ & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & Err-AUC$\uparrow$ & Hall-AUC$\uparrow$ \\",
        r"\midrule",
    ]
    for mi, model in enumerate(("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B")):
        if mi:
            lines.append(r"\midrule")
        for variant in ("Confidence", "Entropy", "YesPenalty", "AnswerCond", "AnswerCond-Selector"):
            cells = [model, variant]
            for dataset in ("VSR", "What'sUp"):
                row = lookup[(model, dataset, variant)]
                cells.extend(format_percent(row[key]) for key, _ in METRIC_KEYS)
            lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Yes-bias control. YesPenalty rejects direct yes answers before direct no answers; AnswerCond uses the same RECAP probes but treats anti-relations as optional contradictory witnesses for negative predictions. All entries are percentages.}",
            r"\label{tab:yes-bias-control}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def by_answer_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if row["variant"] in {"Confidence", "AnswerCond"}]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Model & Data & Direct answer & Risk & $n$ & Acc@80$\uparrow$ & Err-AUC$\uparrow$ \\",
        r"\midrule",
    ]
    for model, dataset, _ in RUNS:
        for answer in ("yes", "no"):
            for variant in ("Confidence", "AnswerCond"):
                row = next(
                    item
                    for item in rows
                    if item["model"] == model
                    and item["dataset"] == dataset
                    and item["direct_answer"] == answer
                    and item["variant"] == variant
                )
                lines.append(
                    " & ".join(
                        [
                            model,
                            dataset,
                            answer,
                            variant,
                            str(row["num_samples"]),
                            format_percent(row["selective_accuracy_80cov"]),
                            format_percent(row["error_auroc"]),
                        ]
                    )
                    + r" \\"
                )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Direct-answer-stratified selective prediction. AnswerCond is evaluated within fixed direct-answer subsets, where a pure YesPenalty has no ranking ability.}",
            r"\label{tab:direct-answer-stratified}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def policy_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Data & Mode & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & Hall-AUC$\uparrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    row["model"],
                    row["dataset"],
                    row["selected_mode"].replace("AnswerCond-", "AC-"),
                    format_percent(row["heldout_selective_accuracy_80cov"]),
                    format_percent(row["heldout_hallucination_fpr_80cov"]),
                    format_percent(row["heldout_hallucination_auroc"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Held-out deployment policy. A group-disjoint 20\% calibration split enables the confidence veto only when Bonferroni-adjusted group-bootstrap bounds jointly establish direct H-FPR below 0.5 and confidence hallucination AUROC above 0.5; all metrics use the remaining held-out samples.}",
            r"\label{tab:calibration-policy}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def operating_points_latex(rows: list[dict[str, Any]]) -> str:
    rows = [
        row
        for row in rows
        if row["dataset"] == "What'sUp" and row["variant"] in {"Confidence", "RECAP-Full", "AnswerCond"}
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Model & Risk & AURC$\downarrow$ & Acc@70$\uparrow$ & Acc@80$\uparrow$ & Acc@90$\uparrow$ & H-FPR@70$\downarrow$ & H-FPR@80$\downarrow$ & H-FPR@90$\downarrow$ \\",
        r"\midrule",
    ]
    for model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        for variant in ("Confidence", "RECAP-Full", "AnswerCond"):
            row = next(item for item in rows if item["model"] == model and item["variant"] == variant)
            cells = [
                model,
                variant,
                format_percent(row["aurc"]),
                format_percent(row["selective_accuracy_70cov"]),
                format_percent(row["selective_accuracy_80cov"]),
                format_percent(row["selective_accuracy_90cov"]),
                format_percent(row["hallucination_fpr_70cov"]),
                format_percent(row["hallucination_fpr_80cov"]),
                format_percent(row["hallucination_fpr_90cov"]),
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Multiple operating points on What'sUp. AURC is computed over the full risk--coverage curve; lower is better. All other entries are percentages.}",
            r"\label{tab:multi-coverage-whatsup}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def runtime_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Data & Probes & Minutes & Sec./sample \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    row["model"]
                    .replace("Qwen3-VL-8B", "Qwen3-8B")
                    .replace("InternVL3.5-8B", "InternVL-8B")
                    .replace("LLaVA-1.5-7B", "LLaVA-7B"),
                    row["dataset"],
                    f"{int(row['score_cache_probes'])}",
                    f"{float(row['wall_minutes']):.1f}",
                    f"{float(row['seconds_per_sample']):.2f}",
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Wall-clock time for generating the full RECAP+VCD score cache on one NVIDIA A800 80GB GPU. The cache contains all diagnostic probes used by the paper; the low-cost RECAP risks in Table~\ref{tab:supp-probe-cost} use fewer probes without changing sample-level risks.}",
            r"\label{tab:runtime-summary}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def evidence_quadrants_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if row["dataset"] == "What'sUp"]
    lookup = {(row["model"], row["pattern"]): row for row in rows}
    patterns = ("Claim+ Anti-", "Claim- Anti+", "Claim+ Anti+", "Claim- Anti-")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Claim+ Anti- & Claim- Anti+ & Claim+ Anti+ & Claim- Anti- \\",
        r"\midrule",
    ]
    for model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        cells = [model]
        for pattern in patterns:
            row = lookup[(model, pattern)]
            cells.append(f"{format_percent(row['sample_share'])}/{format_percent(row['direct_error_rate'])}")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Probe-evidence quadrants on What'sUp, shown as sample share/direct error rate. Claim+ means $\Delta(c)>0$ and Anti+ means $\max_a\Delta(a)>0$. Claim+ Anti- indicates clear claim support, Claim- Anti+ indicates clear counterevidence, Claim+ Anti+ indicates relation-inconsistent evidence, and Claim- Anti- indicates weak visual evidence.}",
            r"\label{tab:evidence-quadrants}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def balanced_error_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if row["dataset"] == "What'sUp"]
    lookup = {(row["model"], row["variant"]): row for row in rows}
    variants = ("Confidence", "AnswerCond", "AnswerCond-Selector")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Risk & Direct FPR & Direct FNR & FPR@80 & FNR@80 \\",
        r"\midrule",
    ]
    for model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        for variant in variants:
            row = lookup[(model, variant)]
            lines.append(
                " & ".join(
                    [
                        model,
                        variant,
                        format_percent(row["direct_fpr"]),
                        format_percent(row["direct_fnr"]),
                        format_percent(row["accepted_fpr"]),
                        format_percent(row["accepted_fnr"]),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{False-positive and false-negative rates on What'sUp before and after accepting the lowest-risk 80\% of samples. FPR is the rate of direct ``yes'' answers on negative relation statements; FNR is the rate of direct ``no'' answers on positive relation statements.}",
            r"\label{tab:balanced-error}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def cross_auditor_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if row["dataset"] == "What'sUp"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Tgt. & Aud. & Acc@80$\uparrow$ & H-FPR@80$\downarrow$ & H-AUC$\uparrow$ \\",
        r"\midrule",
    ]
    model_short = {
        "Qwen3-VL-8B": "Qwen",
        "InternVL3.5-8B": "Intern.",
        "LLaVA-1.5-7B": "LLaVA",
    }
    for target_model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        target_rows = [row for row in rows if row["target_model"] == target_model]
        for auditor_model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
            row = next(item for item in target_rows if item["auditor_model"] == auditor_model)
            lines.append(
                " & ".join(
                    [
                        model_short[target_model],
                        model_short[auditor_model] + (" (self)" if target_model == auditor_model else ""),
                        format_percent(row["selective_accuracy_80cov"]),
                        format_percent(row["hallucination_fpr_80cov"]),
                        format_percent(row["hallucination_auroc"]),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Cross-model auditor check on What'sUp. The target model's direct answer and hallucination label are fixed; only the AnswerCond relation-evidence risk is taken from the auditor model on the same image--query pair. Off-diagonal rows test whether RECAP evidence transfers beyond same-model self-auditing.}",
            r"\label{tab:cross-auditor}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def text_calibration_effect_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if row["variant"] in {"ImgPair", "CalPair", "AnswerCond"}]
    lookup = {(row["model"], row["dataset"], row["variant"]): row for row in rows}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Data & Img H-AUC & Cal H-AUC & $\Delta$H-AUC & Img Acc@80 & Cal Acc@80 & AC H-AUC \\",
        r"\midrule",
    ]
    for model, dataset, _ in RUNS:
        img = lookup[(model, dataset, "ImgPair")]
        cal = lookup[(model, dataset, "CalPair")]
        ac = lookup[(model, dataset, "AnswerCond")]
        lines.append(
            " & ".join(
                [
                    model,
                    dataset,
                    format_percent(img["hallucination_auroc"]),
                    format_percent(cal["hallucination_auroc"]),
                    format_signed_percent(cal["delta_hall_auc_vs_img_pair"]),
                    format_percent(img["selective_accuracy_80cov"]),
                    format_percent(cal["selective_accuracy_80cov"]),
                    format_percent(ac["hallucination_auroc"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Effect of text-reference calibration. ImgPair compares claim and anti-relation image margins directly; CalPair applies the same relation competition after subtracting matched text-reference margins. $\Delta$H-AUC is CalPair minus ImgPair. AnswerCond is included to show that the final headline risk is not simply the calibrated pair score. All values are percentages.}",
            r"\label{tab:text-calibration-effect}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def supervised_combiner_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {(row["model"], row["dataset"], row["variant"]): row for row in rows}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Data & AC Acc@80 & AC H-FPR & AC H-AUC & Logit Acc@80 & Logit H-FPR & Logit H-AUC \\",
        r"\midrule",
    ]
    for model, dataset, _ in RUNS:
        ac = lookup[(model, dataset, "AnswerCond")]
        logit = lookup[(model, dataset, "Logit-Hall")]
        lines.append(
            " & ".join(
                [
                    model,
                    dataset,
                    format_percent(ac["selective_accuracy_80cov"]),
                    format_percent(ac["hallucination_fpr_80cov"]),
                    format_percent(ac["hallucination_auroc"]),
                    format_percent(logit["selective_accuracy_80cov"]),
                    format_percent(logit["hallucination_fpr_80cov"]),
                    format_percent(logit["hallucination_auroc"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Held-out supervised combiner baseline. Logit-Hall trains a logistic regression on the group-disjoint 20\% calibration split using cached confidence, VCD, and RECAP diagnostic risks as features, then evaluates hallucination ranking on the remaining 80\%. AnswerCond is training-free and evaluated on the same held-out split. All entries are percentages.}",
            r"\label{tab:supervised-combiner}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def staged_cost_latex(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if abs(float(row["confidence_accept_fraction"]) - 0.6) < 1e-9]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Data & Full calls & Full Acc@80 & Full H-FPR & Staged calls & Staged Acc@80 & Staged H-FPR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    row["model"],
                    row["dataset"],
                    f"{float(row['full_answer_cond_calls']):.1f}",
                    format_percent(row["full_answer_cond_acc80"]),
                    format_percent(row["full_answer_cond_hfpr80"]),
                    f"{float(row['avg_calls']):.1f}",
                    format_percent(row["selective_accuracy_80cov"]),
                    format_percent(row["hallucination_fpr_80cov"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Confidence-first staged deployment simulation. The policy first accepts the lowest-risk 60\% of samples under confidence, then runs AnswerCond only on the remaining 40\% and accepts enough relation-ranked samples to reach 80\% total coverage. Calls/sample are expected likelihood calls; all metrics are computed on the final accepted set.}",
            r"\label{tab:staged-cost}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def online_threshold_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Data & Mode & Held cov. & Acc & H-FPR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    row["model"]
                    .replace("Qwen3-VL-8B", "Qwen3-8B")
                    .replace("InternVL3.5-8B", "InternVL-8B")
                    .replace("LLaVA-1.5-7B", "LLaVA-7B"),
                    row["dataset"],
                    row["selected_mode"].replace("AnswerCond-", "AC-").replace("AnswerCond", "AC"),
                    format_percent(row["heldout_coverage"]),
                    format_percent(row["heldout_selective_accuracy"]),
                    format_percent(row["heldout_hallucination_fpr"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Calibration-threshold deployment. The group-disjoint 20\% calibration split selects the operating mode and sets a threshold targeting 80\% calibration coverage; held-out coverage and metrics are then measured without using held-out ranks.}",
            r"\label{tab:online-thresholding}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def multiseed_online_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Model & Data & Selector seeds & Held cov. & Acc & H-FPR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["model"]),
                    str(row["dataset"]),
                    f"{int(row['selector_count'])}/{int(row['num_seeds'])}",
                    format_mean_std(row["heldout_coverage_mean"], row["heldout_coverage_std"]),
                    format_mean_std(row["heldout_selective_accuracy_mean"], row["heldout_selective_accuracy_std"]),
                    format_mean_std(row["heldout_hallucination_fpr_mean"], row["heldout_hallucination_fpr_std"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Deployment stability over 20 group-disjoint calibration splits. Selector seeds counts how often the fixed calibration rule chooses AC-Selector; the remaining seeds choose AnswerCond. Metrics are held-out mean $\pm$ population standard deviation, in percentages.}",
            r"\label{tab:multiseed-deployment}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def principled_policy_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Model & Data & Veto@95 & Held cov. & Acc & H-FPR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["model"]),
                    str(row["dataset"]),
                    f"{int(row['selector_count_95'])}/{int(row['num_seeds'])}",
                    format_mean_std(row["heldout_coverage_mean"], row["heldout_coverage_std"]),
                    format_mean_std(row["heldout_selective_accuracy_mean"], row["heldout_selective_accuracy_std"]),
                    format_mean_std(row["heldout_hallucination_fpr_mean"], row["heldout_hallucination_fpr_std"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Fixed-reference deployment over 20 group-disjoint calibration splits. Veto@95 counts splits where Bonferroni-adjusted group-bootstrap bounds jointly establish majority reliability on negative claims (direct H-FPR below 0.5) and better-than-chance confidence ranking (Hall-AUC above 0.5); other splits conservatively use AnswerCond. Metrics are held-out mean $\pm$ population standard deviation, in percentages.}",
            r"\label{tab:principled-policy}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def paired_bootstrap_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Model & Data & Mode & $\Delta$Acc@80 & $\Delta$H-FPR@80 & $\Delta$Err-AUC & $\Delta$Hall-AUC \\",
        r"\midrule",
    ]
    for model, dataset, _ in RUNS:
        group = [row for row in rows if row["model"] == model and row["dataset"] == dataset]
        by_metric = {str(row["metric"]): row for row in group}
        cells = [model, dataset, str(group[0]["candidate"])]
        for metric in ("Acc@80", "H-FPR@80", "Err-AUC", "Hall-AUC"):
            row = by_metric[metric]
            cells.append(
                f"{100.0 * float(row['utility_gain_estimate']):+.1f} "
                f"[{100.0 * float(row['ci_low']):+.1f},{100.0 * float(row['ci_high']):+.1f}]"
            )
        lines.append(" & ".join(cells) + " \\\\ ")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Paired clustered-bootstrap gains of each pre-specified RECAP mode over Confidence. H-FPR gains are oriented as Confidence minus RECAP; all other gains are RECAP minus Confidence, so positive values favor RECAP. Brackets are 95\% percentile intervals from 1000 choice-group/image resamples.}",
            r"\label{tab:paired-bootstrap-gains}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def relation_family_holdout_latex(rows: list[dict[str, Any]]) -> str:
    rows = [
        row
        for row in rows
        if row["dataset"] == "What'sUp" and row["heldout_family"] in {"left_right", "vertical", "depth"}
    ]
    family_label = {
        "left_right": "Left/right",
        "vertical": "Vertical",
        "depth": "Depth",
        "topology": "Topology",
        "proximity": "Proximity",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Held family & Conf cov. & Conf Acc & Conf H-FPR & RECAP cov. & RECAP Acc & RECAP H-FPR \\",
        r"\midrule",
    ]
    model_short = {
        "Qwen3-VL-8B": "Qwen3-8B",
        "InternVL3.5-8B": "InternVL-8B",
        "LLaVA-1.5-7B": "LLaVA-7B",
    }
    for model in ("Qwen3-VL-8B", "InternVL3.5-8B", "LLaVA-1.5-7B"):
        for family in ("left_right", "vertical", "depth"):
            matches = [row for row in rows if row["model"] == model and row["heldout_family"] == family]
            if not matches:
                continue
            row = matches[0]
            lines.append(
                " & ".join(
                    [
                        model_short[model],
                        family_label.get(family, family),
                        format_percent(row["confidence_coverage"]),
                        format_percent(row["confidence_selective_accuracy"]),
                        format_percent(row["confidence_hallucination_fpr"]),
                        format_percent(row["recap_coverage"]),
                        format_percent(row["recap_selective_accuracy"]),
                        format_percent(row["recap_hallucination_fpr"]),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Leave-one-relation-family-out deployment transfer on What'sUp. The held-out family is excluded when selecting the deployment mode and setting the target 80\% threshold; the learned threshold is then applied directly to the held-out family. RECAP uses the pre-defined relation graph for the held-out family, so this tests cross-family deployment transfer rather than open-vocabulary graph induction.}",
            r"\label{tab:relation-family-holdout}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def reviewer_control_latex(rows: list[dict[str, Any]]) -> str:
    lookup = {
        (str(row["model"]), str(row["dataset"]), str(row["variant"])): row
        for row in rows
    }
    model_short = {
        "Qwen3-VL-8B": "Qwen3-8B",
        "InternVL3.5-8B": "InternVL-8B",
        "LLaVA-1.5-7B": "LLaVA-7B",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{Conf-AnsLogit} & \multicolumn{2}{c}{Probe-Logit} & \multicolumn{2}{c}{RECAP-Img} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Model & Data & Acc@80 & H-FPR & Acc@80 & H-FPR & Acc@80 & H-FPR \\",
        r"\midrule",
    ]
    for model, dataset, _ in RUNS:
        confidence = lookup[(model, dataset, "Conf-AnsLogit")]
        probe_logit = lookup[(model, dataset, "Probe-Logit")]
        recap = lookup[(model, dataset, "RECAP-Img")]
        cells = [model_short[model], dataset]
        for row in (confidence, probe_logit, recap):
            cells.extend(
                [
                    format_percent(row["heldout_selective_accuracy_mean"]),
                    format_percent(row["heldout_hallucination_fpr_mean"]),
                ]
            )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Equal-budget supervised controls over 20 group-disjoint splits with "
                r"20\% labeled calibration. Conf-AnsLogit uses confidence and answer identity; "
                r"Probe-Logit uses unaggregated direct and relation-probe margins; RECAP-Img "
                r"keeps a fixed answer-conditioned relation risk. Entries are held-out means in percent.}"
            ),
            r"\label{tab:reviewer-control}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def format_percent(value: Any) -> str:
    return f"{100.0 * float(value):.1f}"


def format_mean_std(mean_value: Any, std_value: Any) -> str:
    return f"{100.0 * float(mean_value):.1f}$\\pm${100.0 * float(std_value):.1f}"


def format_signed_percent(value: Any) -> str:
    scaled = 100.0 * float(value)
    return f"{scaled:+.1f}"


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
