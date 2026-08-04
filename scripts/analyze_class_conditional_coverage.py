#!/usr/bin/env python3
"""Report gold-label coverage induced by one global selective threshold."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from recap.io import read_jsonl
from recap.recap_analysis import build_recap_analysis_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument(
        "--risk",
        action="append",
        default=[],
        metavar="NAME=KEY",
        help="Risk label and sample field; may be repeated.",
    )
    parser.add_argument("--output", default="")
    return parser.parse_args()


def parse_risks(values: list[str]) -> list[tuple[str, str]]:
    if not values:
        return [
            ("Confidence", "confidence_risk"),
            ("AnswerCond", "recap_answer_conditioned_risk"),
        ]
    risks = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=KEY, got {value!r}")
        name, key = value.split("=", 1)
        risks.append((name.strip(), key.strip()))
    return risks


def conditional_coverage(
    samples: list[dict[str, Any]], coverage: float, risk_key: str
) -> dict[str, Any]:
    accepted_count = max(1, int(math.ceil(len(samples) * coverage)))
    accepted = sorted(samples, key=lambda sample: float(sample[risk_key]))[:accepted_count]
    accepted_ids = {str(sample["sample_id"]) for sample in accepted}
    by_label = {}
    for label in ("yes", "no"):
        subset = [sample for sample in samples if sample["direct_target"] == label]
        label_accepted = sum(str(sample["sample_id"]) in accepted_ids for sample in subset)
        by_label[label] = {
            "count": len(subset),
            "accepted": label_accepted,
            "coverage": label_accepted / len(subset) if subset else 0.0,
        }
    return {
        "accepted": accepted_count,
        "realized_coverage": accepted_count / len(samples),
        "by_gold_label": by_label,
    }


def main() -> None:
    args = parse_args()
    if not 0.0 < args.coverage <= 1.0:
        raise ValueError("--coverage must be in (0, 1]")
    samples, _ = build_recap_analysis_samples(read_jsonl(args.scores))
    report = {
        "scores": args.scores,
        "num_samples": len(samples),
        "target_coverage": args.coverage,
        "threshold_scope": "global",
        "risks": {
            name: conditional_coverage(samples, args.coverage, key)
            for name, key in parse_risks(args.risk)
        },
    }
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
