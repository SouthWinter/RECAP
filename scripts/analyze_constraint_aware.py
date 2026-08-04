#!/usr/bin/env python3
"""Summarize constraint-aware answer-change risks with paired bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from recap.aggregate import coverage_error, coverage_hallucination_fpr
from recap.io import read_jsonl
from recap.metrics import mean, roc_auc
from recap.recap_analysis import build_recap_analysis_samples, percentile


RISK_KEYS = {
    "Confidence": "confidence_risk",
    "Bidirectional": "constraint_bidirectional_risk",
    "Bidirectional-Flip": "constraint_bidirectional_flip_risk",
    "Combined": "constraint_combined_risk",
    "Combined-Flip": "constraint_combined_flip_risk",
    "RECAP-AC": "recap_answer_conditioned_risk",
}

METRICS = (
    ("selective_accuracy_80cov", "Acc@80", 1.0),
    ("hallucination_fpr_80cov", "H-FPR@80", -1.0),
    ("error_auroc", "Err-AUC", 1.0),
    ("hallucination_auroc", "Hall-AUC", 1.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constraint-scores", required=True)
    parser.add_argument("--recap-scores", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv-output", default="")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def metric_row(samples: list[dict[str, Any]], risk_key: str) -> dict[str, float]:
    error = [float(sample["error"]) for sample in samples]
    hallucination = [float(sample["hallucination"]) for sample in samples]
    risks = [float(sample[risk_key]) for sample in samples]
    return {
        "selective_accuracy_80cov": 1.0 - coverage_error(samples, 0.8, risk_key=risk_key),
        "hallucination_fpr_80cov": coverage_hallucination_fpr(samples, 0.8, risk_key=risk_key),
        "error_auroc": roc_auc(error, risks),
        "hallucination_auroc": roc_auc(hallucination, risks),
    }


def merge_samples(
    constraint_records: list[dict[str, Any]], recap_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    constraint_samples, _ = build_recap_analysis_samples(constraint_records)
    recap_samples, _ = build_recap_analysis_samples(recap_records)
    recap_by_id = {str(sample["sample_id"]): sample for sample in recap_samples}
    merged: list[dict[str, Any]] = []
    for sample in constraint_samples:
        sample_id = str(sample["sample_id"])
        recap = recap_by_id.get(sample_id)
        if recap is None:
            raise ValueError(f"Missing RECAP sample: {sample_id}")
        if sample["direct_pred"] != recap["direct_pred"] or sample["direct_target"] != recap["direct_target"]:
            raise ValueError(f"Direct prediction mismatch: {sample_id}")
        copied = dict(sample)
        copied["recap_answer_conditioned_risk"] = float(recap["recap_answer_conditioned_risk"])
        copied["recap_probe_count"] = float(recap["probe_count"])
        merged.append(copied)
    if len(merged) != len(recap_samples):
        raise ValueError(f"Sample count mismatch: {len(merged)} versus {len(recap_samples)}")
    return merged


def paired_bootstrap(
    samples: list[dict[str, Any]], *, n_bootstrap: int, seed: int
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        unit = str(sample.get("sampling_unit_id", sample["sample_id"]))
        grouped[unit].append(sample)
    units = list(grouped.values())
    actual = {name: metric_row(samples, key) for name, key in RISK_KEYS.items()}
    pairs = [
        (candidate, baseline)
        for candidate in ("Bidirectional", "Bidirectional-Flip", "Combined", "Combined-Flip")
        for baseline in ("Confidence", "RECAP-AC")
    ]
    draws = {(candidate, baseline, key): [] for candidate, baseline in pairs for key, _, _ in METRICS}
    rng = random.Random(seed)
    for _ in range(n_bootstrap):
        resampled: list[dict[str, Any]] = []
        for _ in range(len(units)):
            resampled.extend(units[rng.randrange(len(units))])
        boot = {name: metric_row(resampled, key) for name, key in RISK_KEYS.items()}
        for candidate, baseline in pairs:
            for key, _, direction in METRICS:
                draws[candidate, baseline, key].append(
                    direction * (boot[candidate][key] - boot[baseline][key])
                )

    rows: list[dict[str, Any]] = []
    for candidate, baseline in pairs:
        for key, label, direction in METRICS:
            values = sorted(draws[candidate, baseline, key])
            rows.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": label,
                    "utility_gain": direction * (actual[candidate][key] - actual[baseline][key]),
                    "ci_low": percentile(values, 0.025),
                    "ci_high": percentile(values, 0.975),
                    "positive_draw_fraction": mean([float(value > 0.0) for value in values]),
                }
            )
    return rows


def flip_diagnostics(samples: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    changed = [sample for sample in samples if bool(sample[f"constraint_{prefix}_changed"])]
    wrong = [sample for sample in samples if bool(sample["error"])]
    changed_wrong = [sample for sample in changed if bool(sample["error"])]
    changed_correct = [sample for sample in changed if not bool(sample["error"])]
    original_yes = [sample for sample in samples if sample["direct_pred"] == "yes"]
    constrained_yes = [
        sample
        for sample in samples
        if (sample["direct_pred"] == "yes") != bool(sample[f"constraint_{prefix}_changed"])
    ]
    return {
        "flip_rate": len(changed) / len(samples),
        "flipped_wrong_rate": len(changed_wrong) / len(wrong) if wrong else 0.0,
        "flip_precision_for_error": len(changed_wrong) / len(changed) if changed else 0.0,
        "flipped_correct_count": float(len(changed_correct)),
        "original_yes_rate": len(original_yes) / len(samples),
        "constrained_yes_rate": len(constrained_yes) / len(samples),
    }


def main() -> None:
    args = parse_args()
    constraint_records = read_jsonl(args.constraint_scores)
    recap_records = read_jsonl(args.recap_scores)
    samples = merge_samples(constraint_records, recap_records)
    rows = paired_bootstrap(samples, n_bootstrap=args.n_bootstrap, seed=args.seed)
    report = {
        "dataset": args.dataset,
        "num_samples": len(samples),
        "num_sampling_units": len({sample.get("sampling_unit_id", sample["sample_id"]) for sample in samples}),
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "metrics": {name: metric_row(samples, key) for name, key in RISK_KEYS.items()},
        "flip_diagnostics": {
            "bidirectional": flip_diagnostics(samples, "bidirectional"),
            "combined": flip_diagnostics(samples, "combined"),
        },
        "cost": {
            "constraint_all_probes_per_sample": mean([float(sample["probe_count"]) for sample in samples]),
            "constraint_combined_probes_per_sample": 2.0,
            "constraint_combined_incremental_probes": 1.0,
            "recap_probes_per_sample": mean([float(sample["recap_probe_count"]) for sample in samples]),
        },
        "paired_utility_gains": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.csv_output:
        csv_output = Path(args.csv_output)
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with csv_output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
