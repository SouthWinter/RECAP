"""Summarize relation multi-choice groups from sample-level score caches."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.audit import infer_choice_group_id
from recap.relations import normalize_relation, relation_family


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True, help="Path to sample_scores.jsonl")
    parser.add_argument("--groups-output", help="Path for choice_groups.jsonl")
    parser.add_argument("--metrics-output", help="Path for choice_metrics.json")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    groups_output = Path(args.groups_output) if args.groups_output else scores_path.with_name("choice_groups.jsonl")
    metrics_output = Path(args.metrics_output) if args.metrics_output else scores_path.with_name("choice_metrics.json")

    raw_groups = load_groups(scores_path)
    choice_groups, metrics = summarize_groups(raw_groups)

    groups_output.parent.mkdir(parents=True, exist_ok=True)
    with groups_output.open("w", encoding="utf-8") as handle:
        for group in choice_groups:
            handle.write(json.dumps(group, ensure_ascii=False) + "\n")
    metrics_output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(choice_groups)} choice groups to {groups_output}")
    print(f"Wrote choice metrics to {metrics_output}")


def load_groups(path: Path) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            group_id = infer_choice_group_id(sample) or infer_group_from_sample_id(sample)
            if group_id:
                groups[group_id].append(sample)
    return dict(groups)


def infer_group_from_sample_id(sample: dict[str, Any]) -> str:
    sample_id = str(sample.get("sample_id", sample.get("id", "")) or "").strip()
    match = re.match(r"^(.*)-(\d+)$", sample_id)
    return match.group(1) if match else ""


def summarize_groups(raw_groups: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    choice_groups: list[dict[str, Any]] = []
    skipped = 0
    skipped_records = 0
    size_counts: Counter[str] = Counter()
    positive_counts: Counter[str] = Counter()

    for group_id, rows in sorted(raw_groups.items()):
        size_counts[str(len(rows))] += 1
        positives = [row for row in rows if answer_key(row) == "yes"]
        positive_counts[str(len(positives))] += 1
        if len(rows) <= 1 or len(positives) != 1:
            skipped += 1
            skipped_records += len(rows)
            continue
        choice_groups.append(build_choice_group(group_id, rows, positives[0]))

    metrics = compute_metrics(choice_groups)
    metrics.update(
        {
            "skipped_groups": float(skipped),
            "num_raw_groups": float(len(raw_groups)),
            "group_size_distribution": counter_dict(size_counts),
            "positive_count_distribution": counter_dict(positive_counts),
            "skipped_records": float(skipped_records),
            "probe": "orig",
        }
    )
    return choice_groups, metrics


def build_choice_group(group_id: str, rows: list[dict[str, Any]], gold: dict[str, Any]) -> dict[str, Any]:
    options = []
    for row in rows:
        relation = normalize_relation(row.get("base_relation", row.get("relation", "")))
        options.append(
            {
                "sample_id": row.get("sample_id", row.get("id", "")),
                "option_index": option_index(row),
                "relation": relation,
                "answer": answer_key(row),
                "margin": yes_margin(row),
                "pred_answer": str(row.get("direct_pred", row.get("pred_answer", "")) or ""),
                "source_caption": row.get("source_caption", ""),
            }
        )
    options.sort(key=lambda option: float(option["margin"]), reverse=True)
    for rank, option in enumerate(options, start=1):
        option["rank"] = rank

    gold_relation = normalize_relation(gold.get("base_relation", gold.get("relation", "")))
    pred = options[0]
    gold_option = next(option for option in options if option["answer"] == "yes")
    best_negative = max((option for option in options if option["answer"] != "yes"), key=lambda option: option["margin"])
    return {
        "choice_group_id": group_id,
        "dataset": gold.get("dataset", ""),
        "source_dataset": gold.get("source_dataset", ""),
        "image": gold.get("image", gold.get("image_path", "")),
        "image_id": gold.get("image_id", ""),
        "num_options": len(options),
        "positive_count": 1,
        "relation_set": sorted({option["relation"] for option in options}),
        "gold_relation": gold_relation,
        "gold_relation_family": relation_family(gold_relation),
        "pred_relation": pred["relation"],
        "gold_rank": int(gold_option["rank"]),
        "correct": pred["answer"] == "yes",
        "hallucinated_choice": pred["answer"] != "yes",
        "gold_margin": float(gold_option["margin"]),
        "pred_margin": float(pred["margin"]),
        "best_negative_margin": float(best_negative["margin"]),
        "margin_gap": float(gold_option["margin"]) - float(best_negative["margin"]),
        "options": options,
    }


def compute_metrics(groups: list[dict[str, Any]]) -> dict[str, Any]:
    if not groups:
        return {
            "num_groups": 0.0,
            "num_options": 0.0,
            "choice_accuracy": math.nan,
            "choice_hallucination_rate": math.nan,
            "mean_gold_rank": math.nan,
            "mrr": math.nan,
            "mean_margin_gap": math.nan,
            "mean_gold_margin": math.nan,
            "mean_best_negative_margin": math.nan,
            "gold_relation_distribution": {},
            "by_gold_relation": {},
            "by_gold_relation_family": {},
        }

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    metrics = {
        "num_groups": float(len(groups)),
        "num_options": float(sum(int(group["num_options"]) for group in groups)),
        "choice_accuracy": mean([1.0 if group["correct"] else 0.0 for group in groups]),
        "choice_hallucination_rate": mean([1.0 if group["hallucinated_choice"] else 0.0 for group in groups]),
        "mean_gold_rank": mean([float(group["gold_rank"]) for group in groups]),
        "mrr": mean([1.0 / float(group["gold_rank"]) for group in groups]),
        "mean_margin_gap": mean([float(group["margin_gap"]) for group in groups]),
        "mean_gold_margin": mean([float(group["gold_margin"]) for group in groups]),
        "mean_best_negative_margin": mean([float(group["best_negative_margin"]) for group in groups]),
        "gold_relation_distribution": counter_dict(Counter(group["gold_relation"] for group in groups)),
    }
    metrics["by_gold_relation"] = grouped_metrics(groups, "gold_relation")
    metrics["by_gold_relation_family"] = grouped_metrics(groups, "gold_relation_family")
    return metrics


def grouped_metrics(groups: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in groups:
        grouped[str(group[key])].append(group)
    return {name: compact_metrics(rows) for name, rows in sorted(grouped.items())}


def compact_metrics(groups: list[dict[str, Any]]) -> dict[str, float]:
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    return {
        "num_groups": float(len(groups)),
        "choice_accuracy": mean([1.0 if group["correct"] else 0.0 for group in groups]),
        "choice_hallucination_rate": mean([1.0 if group["hallucinated_choice"] else 0.0 for group in groups]),
        "mean_gold_rank": mean([float(group["gold_rank"]) for group in groups]),
        "mrr": mean([1.0 / float(group["gold_rank"]) for group in groups]),
        "mean_margin_gap": mean([float(group["margin_gap"]) for group in groups]),
    }


def yes_margin(sample: dict[str, Any]) -> float:
    for key in ("direct_yes_margin", "rec_claim_img_margin"):
        value = sample.get(key)
        if value is not None:
            return float(value)
    support = float(sample.get("support_orig", 0.0))
    return support if str(sample.get("direct_pred", "")).lower() == "yes" else -support


def answer_key(sample: dict[str, Any]) -> str:
    answer = str(sample.get("direct_target", sample.get("target_answer", sample.get("answer", ""))) or "").strip().lower()
    if answer in {"true", "1"}:
        return "yes"
    if answer in {"false", "0"}:
        return "no"
    return answer


def option_index(sample: dict[str, Any]) -> int | None:
    for key in ("option_index", "choice_index"):
        if sample.get(key) is not None:
            return int(sample[key])
    match = re.match(r"^.*-(\d+)$", str(sample.get("sample_id", sample.get("id", "")) or ""))
    return int(match.group(1)) if match else None


def counter_dict(counter: Counter[str]) -> dict[str, int]:
    return {key: int(value) for key, value in sorted(counter.items(), key=lambda item: (-item[1], item[0]))}


if __name__ == "__main__":
    main()
