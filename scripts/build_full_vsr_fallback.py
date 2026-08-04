"""Evaluate graph-covered RECAP with confidence fallback on the full VSR test set."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recap.aggregate import ensure_probe_score
from recap.io import read_jsonl
from recap.metrics import roc_auc
from recap.recap_analysis import attach_sampling_units
from recap.scoring import prepare_sample_scores

from scripts.build_problem_mitigation_artifacts import (
    PRIMARY_AC_KEY,
    empirical_cdf_percentile,
    is_calibration_sample,
    load_samples,
    mode_scores,
    quantile_threshold,
    select_mode_by_confidence_reliability,
    threshold_metric_row,
)


MODEL_RUNS = (
    (
        "Qwen3-VL-8B",
        "qwen3_8b_recap_vcd_vsr_other_relations",
        "qwen3_8b_vsr_full_direct/probe_scores.jsonl",
    ),
    (
        "InternVL3.5-8B",
        "internvl3_5_8b_hf_recap_vcd_vsr_other_relations",
        "internvl3_5_8b_vsr_full_direct/probe_scores.jsonl",
    ),
    (
        "LLaVA-1.5-7B",
        "llava15_7b_hf_recap_vcd_vsr_other_relations",
        "llava15_7b_vsr_full_direct/probe_scores.jsonl",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument(
        "--output-dir",
        default="runs/rice_v5/problem_mitigation_artifacts",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated model names for partial evaluation.",
    )
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    requested = {item.strip() for item in args.models.split(",") if item.strip()}
    selected_runs = tuple(
        item for item in MODEL_RUNS if not requested or item[0] in requested
    )
    if requested and len(selected_runs) != len(requested):
        known = ", ".join(model for model, _, _ in MODEL_RUNS)
        raise ValueError(f"Unknown model selection; available models: {known}")

    for model, graph_run, direct_relpath in selected_runs:
        graph_score_path = runs_root / graph_run / "probe_scores.jsonl"
        direct_score_path = runs_root / direct_relpath
        graph_samples = load_samples(graph_score_path)
        full_samples = load_full_direct_samples(graph_score_path, direct_score_path)
        graph_ids = {str(sample["sample_id"]) for sample in graph_samples}
        if len(graph_ids) != 1249 or len(full_samples) != 2195:
            raise ValueError(
                f"Unexpected VSR coverage for {model}: "
                f"graph={len(graph_ids)}, full={len(full_samples)}"
            )

        for seed in range(20):
            graph_cal = [
                dict(sample)
                for sample in graph_samples
                if is_calibration_sample(sample, seed=seed)
            ]
            graph_held = [
                dict(sample)
                for sample in graph_samples
                if not is_calibration_sample(sample, seed=seed)
            ]
            full_cal = [
                dict(sample)
                for sample in full_samples
                if is_calibration_sample(sample, seed=seed)
            ]
            full_held = [
                dict(sample)
                for sample in full_samples
                if not is_calibration_sample(sample, seed=seed)
            ]
            selected, _ = select_mode_by_confidence_reliability(
                graph_cal,
                namespace=f"full-vsr-fallback:{model}:{seed}",
            )

            conf_cal_scores = [float(sample["confidence_risk"]) for sample in full_cal]
            conf_held_scores = [float(sample["confidence_risk"]) for sample in full_held]
            conf_threshold = quantile_threshold(conf_cal_scores, 0.8)
            confidence_row = {
                "model": model,
                "seed": seed,
                "variant": "Confidence",
                "selected_mode": "",
                "graph_coverage": len(graph_ids) / len(full_samples),
                "calibration_samples": len(full_cal),
                "heldout_samples": len(full_held),
            }
            confidence_row.update(
                threshold_and_auc_metrics(
                    full_held,
                    conf_held_scores,
                    conf_threshold,
                )
            )
            rows.append(confidence_row)

            graph_cal_by_id = {str(sample["sample_id"]): sample for sample in graph_cal}
            graph_held_by_id = {str(sample["sample_id"]): sample for sample in graph_held}
            graph_cal_raw = mode_scores(graph_cal, graph_cal, selected)
            graph_held_raw = mode_scores(graph_held, graph_cal, selected)
            graph_reference = sorted(graph_cal_raw)
            graph_cal_risk = {
                str(sample["sample_id"]): empirical_cdf_percentile(score, graph_reference)
                for sample, score in zip(graph_cal, graph_cal_raw)
            }
            graph_held_risk = {
                str(sample["sample_id"]): empirical_cdf_percentile(score, graph_reference)
                for sample, score in zip(graph_held, graph_held_raw)
            }

            fallback_cal = [
                sample for sample in full_cal if str(sample["sample_id"]) not in graph_cal_by_id
            ]
            fallback_held = [
                sample for sample in full_held if str(sample["sample_id"]) not in graph_held_by_id
            ]
            fallback_reference = sorted(
                float(sample["confidence_risk"]) for sample in fallback_cal
            )
            fallback_cal_risk = {
                str(sample["sample_id"]): empirical_cdf_percentile(
                    float(sample["confidence_risk"]),
                    fallback_reference,
                )
                for sample in fallback_cal
            }
            fallback_held_risk = {
                str(sample["sample_id"]): empirical_cdf_percentile(
                    float(sample["confidence_risk"]),
                    fallback_reference,
                )
                for sample in fallback_held
            }

            hybrid_cal_scores = [
                branch_score(
                    sample,
                    graph_ids,
                    graph_cal_risk,
                    fallback_cal_risk,
                )
                for sample in full_cal
            ]
            hybrid_held_scores = [
                branch_score(
                    sample,
                    graph_ids,
                    graph_held_risk,
                    fallback_held_risk,
                )
                for sample in full_held
            ]
            hybrid_threshold = quantile_threshold(hybrid_cal_scores, 0.8)
            hybrid_row = {
                "model": model,
                "seed": seed,
                "variant": "RECAP+Fallback",
                "selected_mode": selected,
                "graph_coverage": len(graph_ids) / len(full_samples),
                "calibration_samples": len(full_cal),
                "heldout_samples": len(full_held),
            }
            hybrid_row.update(
                threshold_and_auc_metrics(
                    full_held,
                    hybrid_held_scores,
                    hybrid_threshold,
                )
            )
            rows.append(hybrid_row)

    summary = summarize(rows, selected_runs)
    write_csv(output_dir / "full_vsr_fallback.csv", rows)
    write_csv(output_dir / "full_vsr_fallback_summary.csv", summary)
    print_summary(summary)


def load_full_direct_samples(
    graph_score_path: Path,
    direct_score_path: Path,
) -> list[dict[str, Any]]:
    graph_orig = [
        record
        for record in read_jsonl(graph_score_path)
        if str(record.get("probe", "")) == "orig"
    ]
    pending_orig = [
        record
        for record in read_jsonl(direct_score_path)
        if str(record.get("probe", "")) == "orig"
    ]
    records = [ensure_probe_score(record) for record in graph_orig + pending_orig]
    samples = prepare_sample_scores(records)
    attach_sampling_units(samples, records)
    return samples


def branch_score(
    sample: dict[str, Any],
    graph_ids: set[str],
    graph_scores: dict[str, float],
    fallback_scores: dict[str, float],
) -> float:
    sample_id = str(sample["sample_id"])
    if sample_id in graph_ids:
        return graph_scores[sample_id]
    return fallback_scores[sample_id]


def threshold_and_auc_metrics(
    samples: list[dict[str, Any]],
    scores: list[float],
    threshold: float,
) -> dict[str, float]:
    metrics = threshold_metric_row(samples, scores, threshold)
    metrics["error_auroc"] = roc_auc(
        [float(sample["error"]) for sample in samples],
        scores,
    )
    metrics["hallucination_auroc"] = roc_auc(
        [float(sample["hallucination"]) for sample in samples],
        scores,
    )
    return metrics


def summarize(
    rows: list[dict[str, Any]],
    model_runs: tuple[tuple[str, str, str], ...] = MODEL_RUNS,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["variant"]))].append(row)

    summary: list[dict[str, Any]] = []
    for model, _, _ in model_runs:
        for variant in ("Confidence", "RECAP+Fallback"):
            group = grouped[(model, variant)]
            out: dict[str, Any] = {
                "model": model,
                "variant": variant,
                "num_seeds": len(group),
                "graph_coverage": mean(float(row["graph_coverage"]) for row in group),
                "selector_frequency": (
                    mean(
                        1.0 if row["selected_mode"] == "AnswerCond-Selector" else 0.0
                        for row in group
                    )
                    if variant == "RECAP+Fallback"
                    else ""
                ),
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
                out[f"{key}_std"] = mean((value - avg) ** 2 for value in values) ** 0.5
            summary.append(out)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        print(
            row["model"],
            row["variant"],
            f"coverage={100 * float(row['coverage_mean']):.1f}",
            f"Acc={100 * float(row['selective_accuracy_mean']):.1f}",
            f"H-FPR={100 * float(row['hallucination_fpr_mean']):.1f}",
            f"Err-AUC={100 * float(row['error_auroc_mean']):.1f}",
            f"Hall-AUC={100 * float(row['hallucination_auroc_mean']):.1f}",
        )


if __name__ == "__main__":
    main()
