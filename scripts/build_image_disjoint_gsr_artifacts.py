"""Audit primary/GSR image overlap and rebuild external-transfer artifacts.

The script filters cached GSR probe scores by sample ID, so no model inference
is repeated and the original run records remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recap.dataset_audit import audit_target_overlap
from recap.io import read_jsonl, write_json, write_jsonl
from scripts.build_problem_mitigation_artifacts import (
    CALIBRATED_AC_KEY,
    GSR_RUNS,
    PRIMARY_AC_KEY,
    PRIMARY_SELECTOR_KEY,
    RUNS,
    build_strict_source_transfer_rows,
    load_samples,
    metric_row,
    prepare_samples,
    summarize_strict_source_transfer_rows,
)


TARGET_RISKS = (
    ("Confidence", "confidence_risk"),
    ("RECAP-Img", PRIMARY_AC_KEY),
    ("RECAP-Cal", CALIBRATED_AC_KEY),
    ("RECAP-Selector", PRIMARY_SELECTOR_KEY),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vsr-index", default="data/rice_vsr_random_test_other_relations.jsonl")
    parser.add_argument("--whatsup-index", default="data/rice_whatsup_controlled_other_relations.jsonl")
    parser.add_argument("--gsr-index", default="data/recap_gsrbench_external_two_object.jsonl")
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/image_disjoint_gsr_artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_rows = [*read_jsonl(args.vsr_index), *read_jsonl(args.whatsup_index)]
    target_rows = read_jsonl(args.gsr_index)
    audit = audit_target_overlap(primary_rows, target_rows)
    excluded = set(audit.pop("excluded_target_sample_ids"))
    kept_rows = audit.pop("kept_rows")

    audit["primary_indexes"] = [args.vsr_index, args.whatsup_index]
    audit["target_index"] = args.gsr_index
    audit["excluded_target_sample_ids"] = sorted(excluded)
    audit["target_choice_groups_after"] = len(
        {str(row.get("choice_group_id", row.get("id", ""))) for row in kept_rows}
    )
    write_json(output_dir / "dataset_overlap_audit.json", audit)
    write_jsonl(output_dir / "gsrbench_external_two_object_image_disjoint.jsonl", kept_rows)

    runs_root = Path(args.runs_root)
    target_bundles: dict[str, list[dict[str, Any]]] = {}
    target_metric_rows: list[dict[str, Any]] = []
    for model, run_name in GSR_RUNS:
        records = [
            row
            for row in read_jsonl(runs_root / run_name / "probe_scores.jsonl")
            if str(row.get("sample_id", "")) not in excluded
        ]
        samples = prepare_samples(records)
        target_bundles[model] = samples
        for risk_label, risk_key in TARGET_RISKS:
            target_metric_rows.append(
                {
                    "model": model,
                    "risk": risk_label,
                    "num_samples": len(samples),
                    **metric_row(samples, risk_key),
                }
            )

    primary_bundles = {
        (model, dataset): load_samples(runs_root / run_name / "probe_scores.jsonl")
        for model, dataset, run_name in RUNS
    }
    strict_rows = build_strict_source_transfer_rows(primary_bundles, target_bundles)
    strict_summary = summarize_strict_source_transfer_rows(strict_rows)

    write_csv(output_dir / "target_ranked_results.csv", target_metric_rows)
    write_csv(output_dir / "strict_source_transfer.csv", strict_rows)
    write_csv(output_dir / "strict_source_transfer_summary.csv", strict_summary)
    print(
        f"Wrote image-disjoint GSR artifacts to {output_dir} "
        f"({audit['overlap_unique_images']} images and {audit['overlap_rows']} rows excluded)."
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
