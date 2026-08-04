"""Build held-out Qwen3-VL-2B scale-stress deployment artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_problem_mitigation_artifacts import (  # noqa: E402
    build_principled_policy_rows,
    load_samples,
    summarize_principled_policy_rows,
)


RUNS = (
    ("Qwen3-VL-2B", "VSR", "qwen3_2b_recap_vsr_other_relations"),
    (
        "Qwen3-VL-2B",
        "What'sUp",
        "qwen3_2b_recap_whatsup_controlled_other_relations",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/qwen2b_scale_artifacts")
    args = parser.parse_args()

    root = Path(args.runs_root)
    output = Path(args.output_dir)
    bundles = {
        (model, dataset): load_samples(root / run_name / "probe_scores.jsonl")
        for model, dataset, run_name in RUNS
    }
    rows = build_principled_policy_rows(bundles, runs=RUNS)
    summary = summarize_principled_policy_rows(rows, runs=RUNS)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "qwen2b_policy_multiseed.csv", rows)
    write_csv(output / "qwen2b_policy_summary.csv", summary)
    (output / "summary.json").write_text(
        json.dumps({"runs": RUNS, "policy": summary}, indent=2), encoding="utf-8"
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
