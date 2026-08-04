"""Build semi-automatic relation-graph edge diagnostics from choice groups.

This script proposes candidate contradiction edges from controlled What'sUp
choice groups, validates them on a deterministic calibration split, and
evaluates the resulting graph on held-out binary relation statements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.aggregate import coverage_error, coverage_hallucination_fpr
from recap.metrics import mean, roc_auc
from recap.relations import RECAP_RELATION_GRAPH, normalize_relation


RUNS = (
    ("Qwen3-VL-8B", "qwen3_8b_recap_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "internvl3_5_8b_hf_whatsup_controlled_other_relations"),
    ("LLaVA-1.5-7B", "llava15_7b_hf_whatsup_controlled_other_relations"),
)

WIN_RATE_THRESHOLD = 0.55


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/semiauto_graph_artifacts")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    edge_detail_rows: list[dict[str, Any]] = []
    choice_score_rows: list[dict[str, Any]] = []
    for model, run_name in RUNS:
        run_dir = runs_root / run_name
        groups = load_choice_groups(run_dir / "choice_groups.jsonl")
        scores_by_id = load_sample_scores(run_dir / "sample_scores.jsonl")
        samples = choice_samples(groups)
        candidate_edges = candidate_edges_from_groups(groups)
        validated_edges, details = validate_edges(groups, candidate_edges)
        manual_edges = manual_edges_for(candidate_edges)

        for row in details:
            row["model"] = model
            edge_detail_rows.append(row)
        edge_rows.append(edge_summary_row(model, candidate_edges, validated_edges, manual_edges))
        choice_score_rows.extend(
            build_choice_score_rows(model, groups, scores_by_id, validated_edges=validated_edges)
        )

        for key, label in (
            ("confidence_risk", "Confidence"),
            ("manual_graph_risk", "Manual RECAP graph"),
            ("auto_all_risk", "Auto-All option graph"),
            ("auto_validated_risk", "Auto-Validated graph"),
        ):
            add_graph_risks(samples, groups, manual_edges=manual_edges, candidate_edges=candidate_edges, validated_edges=validated_edges)
            heldout = [sample for sample in samples if not is_calibration_id(sample["choice_group_id"])]
            row = {"model": model, "variant": label, "risk_key": key, "heldout_samples": len(heldout)}
            row.update(metric_row(heldout, key))
            metric_rows.append(row)

    write_csv(output_dir / "semiauto_graph_metrics.csv", metric_rows)
    write_csv(output_dir / "semiauto_graph_edges.csv", edge_rows)
    write_csv(output_dir / "semiauto_graph_edge_details.csv", edge_detail_rows)
    write_csv(output_dir / "choice_score_comparison.csv", choice_score_rows)
    (output_dir / "semiauto_graph_metrics_table.tex").write_text(metrics_latex(metric_rows), encoding="utf-8")
    (output_dir / "semiauto_graph_edges_table.tex").write_text(edges_latex(edge_rows), encoding="utf-8")
    (output_dir / "choice_score_comparison_table.tex").write_text(
        choice_score_latex(choice_score_rows),
        encoding="utf-8",
    )
    summary = {
        "split": "deterministic md5(choice_group_id) % 5 == 0 calibration; remaining groups held out",
        "validation_rule": f"keep directed edge when calibration win-rate >= {WIN_RATE_THRESHOLD} and mean gold-minus-alternative margin > 0",
        "artifacts": [
            "semiauto_graph_metrics.csv",
            "semiauto_graph_edges.csv",
            "semiauto_graph_edge_details.csv",
            "choice_score_comparison.csv",
            "semiauto_graph_metrics_table.tex",
            "semiauto_graph_edges_table.tex",
            "choice_score_comparison_table.tex",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote semi-auto graph artifacts to {output_dir}")


def load_choice_groups(path: Path) -> list[dict[str, Any]]:
    groups = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                groups.append(json.loads(line))
    return groups


def load_sample_scores(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            rows[str(sample.get("sample_id", sample.get("id", "")))] = sample
    return rows


def choice_samples(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples = []
    for group in groups:
        for option in group["options"]:
            margin = float(option["margin"])
            answer = str(option["answer"]).lower()
            pred = "yes" if margin >= 0.0 else "no"
            samples.append(
                {
                    "sample_id": option["sample_id"],
                    "choice_group_id": group["choice_group_id"],
                    "relation": normalize_relation(option["relation"]),
                    "margin": margin,
                    "direct_pred": pred,
                    "direct_target": answer,
                    "error": 0.0 if pred == answer else 1.0,
                    "hallucination": 1.0 if answer == "no" and pred == "yes" else 0.0,
                    "target_is_negative": answer == "no",
                    "confidence_risk": -abs(margin),
                }
            )
    return samples


def candidate_edges_from_groups(groups: list[dict[str, Any]]) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for group in groups:
        relations = [normalize_relation(option["relation"]) for option in group["options"]]
        for src in relations:
            for dst in relations:
                if src != dst:
                    edges.add((src, dst))
    return edges


def manual_edges_for(candidate_edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    relations = sorted({src for src, _ in candidate_edges} | {dst for _, dst in candidate_edges})
    edges = set()
    for relation in relations:
        graph = RECAP_RELATION_GRAPH.get(relation)
        if not graph:
            continue
        for anti in graph.anti:
            anti = normalize_relation(anti)
            if (relation, anti) in candidate_edges:
                edges.add((relation, anti))
    return edges


def validate_edges(
    groups: list[dict[str, Any]],
    candidate_edges: set[tuple[str, str]],
) -> tuple[set[tuple[str, str]], list[dict[str, Any]]]:
    stats: dict[tuple[str, str], dict[str, Any]] = {
        edge: {"count": 0, "wins": 0, "gap_sum": 0.0} for edge in candidate_edges
    }
    for group in groups:
        if not is_calibration_id(group["choice_group_id"]):
            continue
        gold = normalize_relation(group["gold_relation"])
        margins = {normalize_relation(option["relation"]): float(option["margin"]) for option in group["options"]}
        if gold not in margins:
            continue
        for relation, margin in margins.items():
            if relation == gold:
                continue
            edge = (gold, relation)
            if edge not in stats:
                continue
            gap = margins[gold] - margin
            stats[edge]["count"] += 1
            stats[edge]["wins"] += int(gap > 0.0)
            stats[edge]["gap_sum"] += gap

    validated = set()
    details = []
    manual_edges = manual_edges_for(candidate_edges)
    for edge, row in sorted(stats.items()):
        count = int(row["count"])
        win_rate = float(row["wins"]) / count if count else 0.0
        mean_gap = float(row["gap_sum"]) / count if count else 0.0
        keep = count > 0 and win_rate >= WIN_RATE_THRESHOLD and mean_gap > 0.0
        if keep:
            validated.add(edge)
        details.append(
            {
                "src": edge[0],
                "dst": edge[1],
                "calibration_count": count,
                "win_rate": win_rate,
                "mean_gap": mean_gap,
                "validated": int(keep),
                "manual_edge": int(edge in manual_edges),
                "new_validated_edge": int(keep and edge not in manual_edges),
            }
        )
    return validated, details


def add_graph_risks(
    samples: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    *,
    manual_edges: set[tuple[str, str]],
    candidate_edges: set[tuple[str, str]],
    validated_edges: set[tuple[str, str]],
) -> None:
    margins_by_group = {
        group["choice_group_id"]: {normalize_relation(option["relation"]): float(option["margin"]) for option in group["options"]}
        for group in groups
    }
    for sample in samples:
        margins = margins_by_group.get(sample["choice_group_id"], {})
        sample["manual_graph_risk"] = graph_risk(sample, margins, manual_edges)
        sample["auto_all_risk"] = graph_risk(sample, margins, candidate_edges)
        sample["auto_validated_risk"] = graph_risk(sample, margins, validated_edges)


def graph_risk(sample: dict[str, Any], margins: dict[str, float], edges: set[tuple[str, str]]) -> float:
    relation = normalize_relation(sample["relation"])
    claim_margin = float(sample["margin"])
    anti_values = [margins[dst] for src, dst in edges if src == relation and dst in margins]
    best_anti = max(anti_values) if anti_values else 0.0
    pred = str(sample["direct_pred"]).lower()
    if pred == "yes":
        evidence = claim_margin - best_anti
    else:
        evidence = max(-claim_margin, best_anti)
    return -evidence


def build_choice_score_rows(
    model: str,
    groups: list[dict[str, Any]],
    scores_by_id: dict[str, dict[str, Any]],
    *,
    validated_edges: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    heldout = [group for group in groups if not is_calibration_id(group["choice_group_id"])]
    variants = (
        ("image_margin", "Image margin"),
        ("claim_lift", "Claim lift"),
        ("fixed_graph", "Fixed RECAP graph"),
        ("auto_validated", "Auto-Validated graph"),
    )
    rows: list[dict[str, Any]] = []
    for variant, label in variants:
        ranks: list[int] = []
        for group in heldout:
            margins = {
                normalize_relation(option["relation"]): float(option["margin"]) for option in group["options"]
            }
            scored_options: list[tuple[float, bool]] = []
            for option in group["options"]:
                sample = scores_by_id[str(option["sample_id"])]
                relation = normalize_relation(option["relation"])
                if variant == "image_margin":
                    score = float(sample.get("rec_claim_img_margin", option["margin"]))
                elif variant == "claim_lift":
                    score = float(sample.get("recap_claim_delta", 0.0))
                elif variant == "fixed_graph":
                    score = float(sample.get("recap_evidence_margin", 0.0))
                else:
                    anti_values = [
                        margins[dst]
                        for src, dst in validated_edges
                        if src == relation and dst in margins
                    ]
                    score = float(option["margin"]) - (max(anti_values) if anti_values else 0.0)
                scored_options.append((score, str(option["answer"]).lower() == "yes"))
            scored_options.sort(key=lambda item: item[0], reverse=True)
            ranks.append(next(index for index, (_, is_gold) in enumerate(scored_options, start=1) if is_gold))
        rows.append(
            {
                "model": model,
                "variant": label,
                "num_groups": len(ranks),
                "choice_accuracy": mean([1.0 if rank == 1 else 0.0 for rank in ranks]),
                "mrr": mean([1.0 / rank for rank in ranks]),
                "top2_recall": mean([1.0 if rank <= 2 else 0.0 for rank in ranks]),
            }
        )
    return rows


def edge_summary_row(
    model: str,
    candidate_edges: set[tuple[str, str]],
    validated_edges: set[tuple[str, str]],
    manual_edges: set[tuple[str, str]],
) -> dict[str, Any]:
    new_validated = validated_edges - manual_edges
    missed_manual = manual_edges - validated_edges
    return {
        "model": model,
        "candidate_edges": len(candidate_edges),
        "manual_edges_observable": len(manual_edges),
        "validated_edges": len(validated_edges),
        "new_validated_edges": len(new_validated),
        "manual_edges_kept": len(validated_edges & manual_edges),
        "manual_edges_not_validated": len(missed_manual),
        "new_edge_examples": "; ".join(f"{a}->{b}" for a, b in sorted(new_validated)[:8]),
    }


def metric_row(samples: list[dict[str, Any]], risk_key: str) -> dict[str, float]:
    labels = [float(sample["error"]) for sample in samples]
    hall_labels = [float(sample["hallucination"]) for sample in samples]
    scores = [float(sample[risk_key]) for sample in samples]
    return {
        "selective_accuracy_80cov": 1.0 - coverage_error(samples, 0.8, risk_key=risk_key),
        "hallucination_fpr_80cov": coverage_hallucination_fpr(samples, 0.8, risk_key=risk_key),
        "error_auroc": roc_auc(labels, scores),
        "hallucination_auroc": roc_auc(hall_labels, scores),
    }


def is_calibration_id(group_id: str) -> bool:
    digest = hashlib.md5(str(group_id).encode("utf-8")).hexdigest()
    return int(digest, 16) % 5 == 0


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


def metrics_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Variant & Acc@80 & H-FPR@80 & Err-AUC & Hall-AUC \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{short_model(row['model'])} & {row['variant']} & {pct(row['selective_accuracy_80cov'])} & "
            f"{pct(row['hallucination_fpr_80cov'])} & {pct(row['error_auroc'])} & {pct(row['hallucination_auroc'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Semi-automatic relation-graph validation on held-out controlled What'sUp groups. Auto-All connects every non-identical option relation within the same choice group; Auto-Validated keeps only candidate edges that pass the calibration win-rate and margin-gap rule. All entries are percentages.}",
            r"\label{tab:supp-semiauto-graph}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def edges_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Cand. & Manual & Valid. & New \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{short_model(row['model'])} & {row['candidate_edges']} & {row['manual_edges_observable']} & "
            f"{row['validated_edges']} & {row['new_validated_edges']} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Candidate and validated directed relation edges in the semi-automatic graph experiment. New edges are validated candidates outside the manual RECAP graph.}",
            r"\label{tab:supp-semiauto-edges}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def choice_score_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Candidate score & Accuracy & MRR & Top-2 recall \\",
        r"\midrule",
    ]
    previous_model = None
    for row in rows:
        model = short_model(str(row["model"]))
        if previous_model is not None and model != previous_model:
            lines.append(r"\midrule")
        display_model = model if model != previous_model else ""
        previous_model = model
        lines.append(
            f"{display_model} & {row['variant']} & {pct(row['choice_accuracy'])} & "
            f"{pct(row['mrr'])} & {pct(row['top2_recall'])}" + " \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Held-out four-way relation selection on controlled What'sUp. Image margin ranks the original candidate likelihoods; Claim lift subtracts matched text-reference preference; Fixed RECAP graph adds the pre-defined contradiction/support competition; Auto-Validated uses option-derived edges retained on the disjoint calibration groups. Each model is evaluated on the same 646 held-out groups. All entries are percentages.}",
            r"\label{tab:supp-choice-score-comparison}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}"


def short_model(model: str) -> str:
    return (
        model.replace("Qwen3-VL-", "Qwen3-")
        .replace("InternVL3.5-", "InternVL-")
        .replace("LLaVA-1.5-", "LLaVA-")
    )


if __name__ == "__main__":
    main()
