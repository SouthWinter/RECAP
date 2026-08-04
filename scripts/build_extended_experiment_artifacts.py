"""Build extended reviewer-facing experiments from cached RECAP scores.

The experiments are offline diagnostics only. They do not add model calls or
train the underlying MLLM; calibration variants use the deterministic 20%
sample split already used elsewhere in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.aggregate import coverage_error, coverage_hallucination_fpr, hallucination_fpr
from recap.metrics import mean, roc_auc
from recap.scoring import support_for_answer


RUNS = (
    ("Qwen3-VL-8B", "VSR", "qwen3_8b_recap_vsr_other_relations"),
    ("Qwen3-VL-8B", "What'sUp", "qwen3_8b_recap_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "VSR", "internvl3_5_8b_hf_vsr_other_relations"),
    ("InternVL3.5-8B", "What'sUp", "internvl3_5_8b_hf_whatsup_controlled_other_relations"),
    ("LLaVA-1.5-7B", "VSR", "llava15_7b_hf_vsr_other_relations"),
    ("LLaVA-1.5-7B", "What'sUp", "llava15_7b_hf_whatsup_controlled_other_relations"),
)

CHOICE_RUNS = (
    ("Qwen3-VL-8B", "qwen3_8b_recap_whatsup_controlled_other_relations"),
    ("InternVL3.5-8B", "internvl3_5_8b_hf_whatsup_controlled_other_relations"),
    ("LLaVA-1.5-7B", "llava15_7b_hf_whatsup_controlled_other_relations"),
)

ANTI_WEIGHTS = (0.0, 0.5, 1.0, 1.5)
SUPPORT_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs/rice_v5")
    parser.add_argument("--output-dir", default="runs/rice_v5/extended_experiment_artifacts")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundles = {(model, dataset): load_samples(runs_root / run / "sample_scores.jsonl") for model, dataset, run in RUNS}
    choice_groups = {model: load_choice_groups(runs_root / run / "choice_groups.jsonl") for model, run in CHOICE_RUNS}

    graph_rows = build_graph_sensitivity_rows(bundles)
    weight_rows = build_weight_calibration_rows(bundles)
    depth_rows = build_depth_reliability_rows(bundles)
    correction_rows = build_correction_rows(choice_groups)
    choice_ci_rows = build_choice_ci_rows(
        choice_groups,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    transfer_rows = build_family_weight_transfer_rows(bundles)

    artifacts = {
        "graph_sensitivity.csv": graph_rows,
        "graph_weight_calibration.csv": weight_rows,
        "depth_reliability.csv": depth_rows,
        "choice_correction_potential.csv": correction_rows,
        "choice_bootstrap_ci.csv": choice_ci_rows,
        "family_weight_transfer.csv": transfer_rows,
    }
    for name, rows in artifacts.items():
        write_csv(output_dir / name, rows)

    (output_dir / "graph_sensitivity_table.tex").write_text(graph_sensitivity_latex(graph_rows), encoding="utf-8")
    (output_dir / "graph_weight_calibration_table.tex").write_text(weight_calibration_latex(weight_rows), encoding="utf-8")
    (output_dir / "depth_reliability_table.tex").write_text(depth_reliability_latex(depth_rows), encoding="utf-8")
    (output_dir / "choice_correction_table.tex").write_text(correction_latex(correction_rows), encoding="utf-8")
    (output_dir / "choice_bootstrap_ci_table.tex").write_text(choice_ci_latex(choice_ci_rows), encoding="utf-8")
    (output_dir / "family_weight_transfer_table.tex").write_text(family_transfer_latex(transfer_rows), encoding="utf-8")

    summary = {
        "note": "All experiments are computed from cached sample_scores/choice_groups files.",
        "weight_grid": {"anti": list(ANTI_WEIGHTS), "support": list(SUPPORT_WEIGHTS)},
        "artifacts": sorted(list(artifacts) + [
            "graph_sensitivity_table.tex",
            "graph_weight_calibration_table.tex",
            "depth_reliability_table.tex",
            "choice_correction_table.tex",
            "choice_bootstrap_ci_table.tex",
            "family_weight_transfer_table.tex",
        ]),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote extended experiment artifacts to {output_dir}")


def load_samples(path: Path) -> list[dict[str, Any]]:
    samples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            add_extended_risks(sample)
            samples.append(sample)
    return samples


def load_choice_groups(path: Path) -> list[dict[str, Any]]:
    groups = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                groups.append(json.loads(line))
    return groups


def add_extended_risks(sample: dict[str, Any]) -> None:
    sample["x_claim_only_risk"] = answer_conditioned_risk(sample, anti_weight=0.0, support_weight=0.0)
    sample["x_pair_risk"] = answer_conditioned_risk(sample, anti_weight=1.0, support_weight=0.0)
    sample["x_full_risk"] = answer_conditioned_risk(sample, anti_weight=1.0, support_weight=0.5)
    sample["x_support_only_risk"] = answer_conditioned_risk(sample, anti_weight=0.0, support_weight=0.5)
    sample["x_overweighted_risk"] = answer_conditioned_risk(sample, anti_weight=1.5, support_weight=1.0)
    for anti_weight in ANTI_WEIGHTS:
        for support_weight in SUPPORT_WEIGHTS:
            sample[weight_key(anti_weight, support_weight)] = answer_conditioned_risk(
                sample,
                anti_weight=anti_weight,
                support_weight=support_weight,
            )


def answer_conditioned_risk(sample: dict[str, Any], *, anti_weight: float, support_weight: float) -> float:
    claim = float(sample.get("recap_claim_delta", 0.0) or 0.0)
    anti = float(sample.get("recap_best_anti_delta", 0.0) or 0.0)
    support = support_violation(sample) * support_weight
    predicted = str(sample.get("direct_pred", "yes")).lower()
    if predicted == "yes":
        margin = claim - anti_weight * anti - support
    else:
        margin = max(-claim, anti_weight * anti, support)
    return -margin


def support_violation(sample: dict[str, Any]) -> float:
    violation = 0.0
    candidates = sample.get("recap_candidate_margins") or {}
    for record in candidates.values():
        if record.get("role") == "support":
            violation += max(0.0, -float(record.get("delta", 0.0) or 0.0))
    return violation


def weight_key(anti_weight: float, support_weight: float) -> str:
    return f"x_w_a{str(anti_weight).replace('.', 'p')}_s{str(support_weight).replace('.', 'p')}"


def build_graph_sensitivity_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    risks = (
        ("confidence", "Confidence", "confidence_risk"),
        ("claim_only", "Cal claim only", "x_claim_only_risk"),
        ("support_only", "Support only", "x_support_only_risk"),
        ("pair", "Cal claim+anti", "x_pair_risk"),
        ("full", "Claim+anti+support", "x_full_risk"),
        ("overweighted", "Overweighted edges", "x_overweighted_risk"),
    )
    rows = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        for risk, variant, key in risks:
            row = {"model": model, "dataset": dataset, "risk": risk, "variant": variant}
            row.update(metric_row(samples, key))
            rows.append(row)
    return rows


def build_weight_calibration_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for model, dataset, _ in RUNS:
        samples = bundles[(model, dataset)]
        calibration = [sample for sample in samples if is_calibration_sample(sample)]
        heldout = [sample for sample in samples if not is_calibration_sample(sample)]
        best_key, anti_weight, support_weight = select_weight_key(calibration)
        for risk, variant, key in (
            ("confidence", "Confidence", "confidence_risk"),
            ("fixed", "Fixed graph", "x_full_risk"),
            ("learned", f"Calibrated a={anti_weight:g}, s={support_weight:g}", best_key),
        ):
            row = {
                "model": model,
                "dataset": dataset,
                "risk": risk,
                "variant": variant,
                "anti_weight": anti_weight if risk == "learned" else "",
                "support_weight": support_weight if risk == "learned" else "",
                "calibration_samples": len(calibration),
                "heldout_samples": len(heldout),
            }
            row.update({f"heldout_{name}": value for name, value in metric_row(heldout, key).items()})
            rows.append(row)
    return rows


def build_depth_reliability_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for model in dict.fromkeys(model for model, _, _ in RUNS):
        if (model, "What'sUp") not in bundles:
            continue
        samples = [sample for sample in bundles[(model, "What'sUp")] if sample.get("relation_family") == "depth"]
        if not samples:
            continue
        calibration = [sample for sample in samples if is_calibration_sample(sample)]
        threshold = percentile([abs(float(sample.get("recap_pair_margin", 0.0) or 0.0)) for sample in calibration], 50)
        for sample in samples:
            sample["x_depth_reliable"] = abs(float(sample.get("recap_pair_margin", 0.0) or 0.0)) >= threshold
            sample["x_depth_gate_risk"] = (
                sample.get("x_full_risk", 0.0) if sample["x_depth_reliable"] else sample.get("confidence_risk", 0.0)
            )
        for subset_name, subset in (
            ("all_depth", samples),
            ("reliable_depth", [sample for sample in samples if sample["x_depth_reliable"]]),
            ("ambiguous_depth", [sample for sample in samples if not sample["x_depth_reliable"]]),
        ):
            for risk, variant, key in (
                ("confidence", "Confidence", "confidence_risk"),
                ("fixed", "Fixed graph", "x_full_risk"),
                ("gate", "Reliability gate", "x_depth_gate_risk"),
            ):
                row = {
                    "model": model,
                    "dataset": "What'sUp",
                    "subset": subset_name,
                    "risk": risk,
                    "variant": variant,
                    "threshold": threshold,
                    "num_samples": len(subset),
                }
                row.update(metric_row(subset, key))
                rows.append(row)
    return rows


def build_correction_rows(choice_groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for model, groups in choice_groups.items():
        wrong = [group for group in groups if not group["correct"]]
        for family in ("all", "left_right", "vertical", "depth"):
            subset = groups if family == "all" else [g for g in groups if g["gold_relation_family"] == family]
            wrong_subset = [g for g in subset if not g["correct"]]
            rows.append(
                {
                    "model": model,
                    "family": family,
                    "num_groups": len(subset),
                    "top1_accuracy": mean([1.0 if g["correct"] else 0.0 for g in subset]),
                    "top2_gold_recall": mean([1.0 if int(g["gold_rank"]) <= 2 else 0.0 for g in subset]),
                    "top3_gold_recall": mean([1.0 if int(g["gold_rank"]) <= 3 else 0.0 for g in subset]),
                    "wrong_top1_groups": len(wrong_subset),
                    "wrong_with_gold_rank2": mean([1.0 if int(g["gold_rank"]) == 2 else 0.0 for g in wrong_subset]),
                    "wrong_with_gold_top2": mean([1.0 if int(g["gold_rank"]) <= 2 else 0.0 for g in wrong_subset]),
                    "mean_margin_gap": mean([float(g["margin_gap"]) for g in subset]),
                }
            )
        rows[-1]["all_wrong_groups"] = len(wrong)
    return rows


def build_choice_ci_rows(
    choice_groups: dict[str, list[dict[str, Any]]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for model, groups in choice_groups.items():
        for family in ("all", "left_right", "vertical", "depth"):
            subset = groups if family == "all" else [g for g in groups if g["gold_relation_family"] == family]
            ci = bootstrap_choice_ci(subset, bootstrap_samples=bootstrap_samples, seed=seed)
            rows.append({"model": model, "family": family, "num_groups": len(subset), **ci})
    return rows


def build_family_weight_transfer_rows(bundles: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for model in dict.fromkeys(model for model, _, _ in RUNS):
        if (model, "What'sUp") not in bundles:
            continue
        samples = bundles[(model, "What'sUp")]
        families = sorted({sample.get("relation_family") for sample in samples})
        for held_family in families:
            train = [sample for sample in samples if sample.get("relation_family") != held_family and is_calibration_sample(sample)]
            held = [sample for sample in samples if sample.get("relation_family") == held_family]
            if not train or not held:
                continue
            best_key, anti_weight, support_weight = select_weight_key(train)
            for risk, variant, key in (
                ("confidence", "Confidence", "confidence_risk"),
                ("fixed", "Fixed graph", "x_full_risk"),
                ("transfer", f"Family-held-out a={anti_weight:g}, s={support_weight:g}", best_key),
            ):
                row = {
                    "model": model,
                    "dataset": "What'sUp",
                    "held_family": held_family,
                    "risk": risk,
                    "variant": variant,
                    "anti_weight": anti_weight if risk == "transfer" else "",
                    "support_weight": support_weight if risk == "transfer" else "",
                    "train_samples": len(train),
                    "held_samples": len(held),
                }
                row.update(metric_row(held, key))
                rows.append(row)
    return rows


def select_weight_key(samples: list[dict[str, Any]]) -> tuple[str, float, float]:
    best: tuple[float, float, float, str] | None = None
    labels = [float(sample.get("hallucination", 0.0)) for sample in samples]
    for anti_weight in ANTI_WEIGHTS:
        for support_weight in SUPPORT_WEIGHTS:
            key = weight_key(anti_weight, support_weight)
            scores = [float(sample.get(key, 0.0)) for sample in samples]
            score = roc_auc(labels, scores)
            candidate = (score, anti_weight, support_weight, key)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    _, anti_weight, support_weight, key = best
    return key, anti_weight, support_weight


def metric_row(samples: list[dict[str, Any]], risk_key: str) -> dict[str, float]:
    labels = [float(sample.get("error", 0.0)) for sample in samples]
    hall_labels = [float(sample.get("hallucination", 0.0)) for sample in samples]
    scores = [float(sample.get(risk_key, 0.0)) for sample in samples]
    return {
        "selective_accuracy_80cov": 1.0 - coverage_error(samples, 0.8, risk_key=risk_key),
        "hallucination_fpr_80cov": coverage_hallucination_fpr(samples, 0.8, risk_key=risk_key),
        "error_auroc": roc_auc(labels, scores),
        "hallucination_auroc": roc_auc(hall_labels, scores),
    }


def is_calibration_sample(sample: dict[str, Any]) -> bool:
    import hashlib

    digest = hashlib.md5(str(sample.get("sample_id", "")).encode("utf-8")).hexdigest()
    return int(digest, 16) % 5 == 0


def bootstrap_choice_ci(groups: list[dict[str, Any]], *, bootstrap_samples: int, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(groups)
    if not groups:
        return {
            "accuracy": 0.0,
            "accuracy_ci_half": 0.0,
            "mrr": 0.0,
            "mrr_ci_half": 0.0,
            "top2_recall": 0.0,
            "top2_ci_half": 0.0,
        }
    acc_values = []
    mrr_values = []
    top2_values = []
    for _ in range(bootstrap_samples):
        sample = [groups[rng.randrange(n)] for _ in range(n)]
        acc_values.append(mean([1.0 if group["correct"] else 0.0 for group in sample]))
        mrr_values.append(mean([1.0 / float(group["gold_rank"]) for group in sample]))
        top2_values.append(mean([1.0 if int(group["gold_rank"]) <= 2 else 0.0 for group in sample]))
    return {
        "accuracy": mean([1.0 if group["correct"] else 0.0 for group in groups]),
        "accuracy_ci_half": ci_half(acc_values),
        "mrr": mean([1.0 / float(group["gold_rank"]) for group in groups]),
        "mrr_ci_half": ci_half(mrr_values),
        "top2_recall": mean([1.0 if int(group["gold_rank"]) <= 2 else 0.0 for group in groups]),
        "top2_ci_half": ci_half(top2_values),
    }


def ci_half(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    lo = ordered[int(0.025 * (len(ordered) - 1))]
    hi = ordered[int(0.975 * (len(ordered) - 1))]
    return (hi - lo) / 2.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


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


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}"


def graph_sensitivity_latex(rows: list[dict[str, Any]]) -> str:
    keep = {("Qwen3-VL-8B", "What'sUp"), ("InternVL3.5-8B", "What'sUp"), ("LLaVA-1.5-7B", "What'sUp")}
    caption = (
        "Graph-edge sensitivity on controlled What'sUp using the RECAP-Cal channel "
        "$x=\\Delta$. All entries are percentages."
    )
    label = "tab:supp-graph-sensitivity"
    lines = table_header("llrrrr")
    lines.append("Model & Variant & Acc@80 & H-FPR@80 & Err-AUC & Hall-AUC \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if (row["model"], row["dataset"]) not in keep:
            continue
        if row["risk"] not in {"confidence", "claim_only", "pair", "full", "overweighted"}:
            continue
        lines.append(
            f"{short_model(row['model'])} & {row['variant']} & {pct(row['selective_accuracy_80cov'])} & "
            f"{pct(row['hallucination_fpr_80cov'])} & {pct(row['error_auroc'])} & {pct(row['hallucination_auroc'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def weight_calibration_latex(rows: list[dict[str, Any]]) -> str:
    caption = (
        "Held-out edge-weight calibration for the RECAP-Cal channel. Weights are selected "
        "on the deterministic calibration split and evaluated on held-out samples. "
        "All metric entries are percentages."
    )
    label = "tab:supp-weight-calibration"
    lines = table_header("llrrrr")
    lines.append("Model/Data & Variant & Acc@80 & H-FPR@80 & Err-AUC & Hall-AUC \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if row["dataset"] != "What'sUp" or row["risk"] not in {"confidence", "fixed", "learned"}:
            continue
        lines.append(
            f"{short_model(row['model'])} & {row['variant']} & {pct(row['heldout_selective_accuracy_80cov'])} & "
            f"{pct(row['heldout_hallucination_fpr_80cov'])} & {pct(row['heldout_error_auroc'])} & {pct(row['heldout_hallucination_auroc'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def depth_reliability_latex(rows: list[dict[str, Any]]) -> str:
    caption = "Depth-relation reliability split on controlled What'sUp. Reliable/ambiguous subsets are split by the calibration median of $|E_{pair}|$. All metric entries are percentages."
    label = "tab:supp-depth-reliability"
    lines = table_header("lllrrrr")
    lines.append("Model & Subset & Variant & Acc@80 & H-FPR@80 & Err-AUC & Hall-AUC \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if row["subset"] == "all_depth" and row["risk"] not in {"confidence", "fixed", "gate"}:
            continue
        if row["subset"] != "all_depth" and row["risk"] != "fixed":
            continue
        lines.append(
            f"{short_model(row['model'])} & {row['subset'].replace('_', ' ')} & {row['variant']} & "
            f"{pct(row['selective_accuracy_80cov'])} & {pct(row['hallucination_fpr_80cov'])} & "
            f"{pct(row['error_auroc'])} & {pct(row['hallucination_auroc'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def correction_latex(rows: list[dict[str, Any]]) -> str:
    caption = "Relation-selection correction potential on controlled What'sUp. Top-2/Top-3 report whether the gold relation is recoverable after the top choice is wrong. All metric entries are percentages except counts."
    label = "tab:supp-correction-potential"
    lines = table_header("lrrrrr")
    lines.append("Model & Wrong top1 & Top1 & Top2 & Top3 & Wrong gold@2 \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if row["family"] != "all":
            continue
        lines.append(
            f"{short_model(row['model'])} & {int(row['wrong_top1_groups'])} & {pct(row['top1_accuracy'])} & "
            f"{pct(row['top2_gold_recall'])} & {pct(row['top3_gold_recall'])} & {pct(row['wrong_with_gold_rank2'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def choice_ci_latex(rows: list[dict[str, Any]]) -> str:
    caption = (
        "Full-pool bootstrap intervals for the direct image-margin baseline on controlled "
        "What'sUp four-way relation selection. Values are point estimate $\\pm$ half-width "
        "of the 95\\% bootstrap interval."
    )
    label = "tab:supp-choice-ci"
    lines = table_header("llrrr")
    lines.append("Model & Family & Acc & MRR & Top2 \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if row["family"] not in {"all", "depth"}:
            continue
        lines.append(
            f"{short_model(row['model'])} & {row['family']} & {pct_pm(row['accuracy'], row['accuracy_ci_half'])} & "
            f"{pct_pm(row['mrr'], row['mrr_ci_half'])} & {pct_pm(row['top2_recall'], row['top2_ci_half'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def family_transfer_latex(rows: list[dict[str, Any]]) -> str:
    caption = "Leave-one-family-out edge-weight transfer on controlled What'sUp. Weights are selected on other families' calibration samples and evaluated on the held-out family. All metric entries are percentages."
    label = "tab:supp-family-weight-transfer"
    lines = table_header("lllrr")
    lines.append("Model & Held family & Variant & Acc@80 & H-FPR@80 \\\\")
    lines.append(r"\midrule")
    for row in rows:
        if row["risk"] not in {"confidence", "fixed", "transfer"}:
            continue
        lines.append(
            f"{short_model(row['model'])} & {row['held_family']} & {row['variant']} & "
            f"{pct(row['selective_accuracy_80cov'])} & {pct(row['hallucination_fpr_80cov'])} \\\\"
        )
    lines.extend(table_footer(caption, label))
    return "\n".join(lines)


def table_header(columns: str) -> list[str]:
    return [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
    ]


def table_footer(caption: str, label: str) -> list[str]:
    return [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}", ""]


def pct_pm(value: float, half: float) -> str:
    return f"{100.0 * float(value):.1f}$\\pm${100.0 * float(half):.1f}"


def short_model(model: str) -> str:
    return (
        model.replace("Qwen3-VL-", "Qwen3-")
        .replace("InternVL3.5-", "InternVL-")
        .replace("LLaVA-1.5-", "LLaVA-")
    )


if __name__ == "__main__":
    main()
