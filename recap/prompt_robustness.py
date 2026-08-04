"""Aggregate fixed-template prompt robustness runs without winner selection."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from recap.aggregate import RISK_KEYS, coverage_error, coverage_hallucination_fpr
from recap.io import read_json, read_jsonl
from recap.metrics import roc_auc


ROBUSTNESS_METRICS = (
    "selective_accuracy_80cov",
    "hallucination_fpr_80cov",
    "error_auroc",
    "hallucination_auroc",
)

DEFAULT_ROBUSTNESS_RISKS = (
    "confidence",
    "recap_evidence",
    "recap_answer_conditioned",
    "rice_recap_selector",
)

DERIVED_RISK_KEYS = {
    "recap_answer_conditioned_img": "recap_answer_conditioned_img_risk",
}

SUPPORT_WEIGHTS = {
    ("on", "above"): 0.5,
}


def summarize_prompt_robustness(
    run_dirs: dict[str, str | Path],
    *,
    risks: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize mean, population std, and pairwise Spearman correlations."""

    if len(run_dirs) < 2:
        raise ValueError("Prompt robustness requires at least two fixed templates")
    risk_names = list(risks or DEFAULT_ROBUSTNESS_RISKS)
    unknown = [risk for risk in risk_names if risk not in RISK_KEYS and risk not in DERIVED_RISK_KEYS]
    if unknown:
        raise ValueError(f"Unknown robustness risks: {unknown}")

    template_metrics: dict[str, dict[str, Any]] = {}
    template_samples: dict[str, dict[str, dict[str, Any]]] = {}
    for template, run_dir_text in run_dirs.items():
        run_dir = Path(run_dir_text)
        metrics_path = run_dir / "metrics.json"
        samples_path = run_dir / "sample_scores.jsonl"
        if not metrics_path.exists() or not samples_path.exists():
            raise FileNotFoundError(f"Missing metrics.json or sample_scores.jsonl in {run_dir}")
        template_metrics[template] = read_json(metrics_path)
        rows = read_jsonl(samples_path)
        for row in rows:
            row["recap_answer_conditioned_img_risk"] = image_answer_conditioned_risk(row)
        template_samples[template] = {str(row["sample_id"]): row for row in rows}

    templates = list(run_dirs)
    reference_ids = set(template_samples[templates[0]])
    for template in templates[1:]:
        ids = set(template_samples[template])
        if ids != reference_ids:
            raise ValueError(
                f"Template {template!r} has a different sample set: "
                f"missing={len(reference_ids - ids)}, extra={len(ids - reference_ids)}"
            )
    sample_ids = sorted(reference_ids)

    report: dict[str, Any] = {
        "templates": templates,
        "num_templates": len(templates),
        "num_samples": len(sample_ids),
        "selection_policy": "fixed templates; report mean and population std; never select the best template",
        "risks": {},
    }
    for risk in risk_names:
        risk_key = RISK_KEYS[risk] if risk in RISK_KEYS else DERIVED_RISK_KEYS[risk]
        metric_summary: dict[str, Any] = {}
        for metric in ROBUSTNESS_METRICS:
            metric_key = f"{risk}_{metric}"
            values = {}
            for template in templates:
                if metric_key in template_metrics[template]:
                    values[template] = float(template_metrics[template][metric_key])
                else:
                    rows = list(template_samples[template].values())
                    values[template] = metric_from_samples(rows, risk_key=risk_key, metric=metric)
            vector = list(values.values())
            metric_summary[metric] = {
                "mean": fmean(vector),
                "std": pstdev(vector),
                "by_template": values,
            }

        correlations: dict[str, float] = {}
        for left, right in combinations(templates, 2):
            left_scores = [float(template_samples[left][sample_id][risk_key]) for sample_id in sample_ids]
            right_scores = [float(template_samples[right][sample_id][risk_key]) for sample_id in sample_ids]
            correlations[f"{left}__{right}"] = spearman_correlation(left_scores, right_scores)
        corr_values = list(correlations.values())
        report["risks"][risk] = {
            "metrics": metric_summary,
            "ranking_spearman": {
                "mean_pairwise": fmean(corr_values) if corr_values else 1.0,
                "min_pairwise": min(corr_values) if corr_values else 1.0,
                "by_pair": correlations,
            },
        }
    return report


def prompt_robustness_to_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for risk, risk_report in report.get("risks", {}).items():
        row: dict[str, Any] = {
            "risk": risk,
            "num_templates": report.get("num_templates", 0),
            "num_samples": report.get("num_samples", 0),
        }
        for metric, metric_report in risk_report.get("metrics", {}).items():
            row[f"{metric}_mean"] = metric_report["mean"]
            row[f"{metric}_std"] = metric_report["std"]
        correlation = risk_report.get("ranking_spearman", {})
        row["spearman_mean_pairwise"] = correlation.get("mean_pairwise", 0.0)
        row["spearman_min_pairwise"] = correlation.get("min_pairwise", 0.0)
        rows.append(row)
    return rows


def prompt_robustness_latex(
    report: dict[str, Any],
    *,
    caption: str = "Prompt robustness over four fixed templates. Values are mean $\\pm$ population standard deviation; $\\rho$ is pairwise Spearman risk-ranking correlation.",
    label: str = "tab:prompt-robustness",
) -> str:
    labels = {
        "confidence": "Confidence",
        "recap_evidence": "RECAP-Full",
        "recap_answer_conditioned": "AnswerCond",
        "recap_answer_conditioned_img": "RECAP-Img",
        "rice_recap_selector": "Selector",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        "Risk & Acc@80$\\uparrow$ & H-FPR@80$\\downarrow$ & Err-AUC$\\uparrow$ & Hall-AUC$\\uparrow$ & Mean $\\rho\\uparrow$ & Min $\\rho\\uparrow$ \\\\",
        r"\midrule",
    ]
    for risk, risk_report in report.get("risks", {}).items():
        cells = [labels.get(risk, risk.replace("_", "-"))]
        for metric in ROBUSTNESS_METRICS:
            values = risk_report["metrics"][metric]
            cells.append(f"{100.0 * values['mean']:.1f}$\\pm${100.0 * values['std']:.1f}")
        correlation = risk_report["ranking_spearman"]
        cells.extend([f"{correlation['mean_pairwise']:.3f}", f"{correlation['min_pairwise']:.3f}"])
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def image_answer_conditioned_risk(sample: dict[str, Any]) -> float:
    """Recover RECAP-Img from cached per-relation image margins."""

    claim_margin, best_anti, support_penalty, has_contrast = image_evidence_components(sample)
    if claim_margin is None or not has_contrast:
        return 0.0
    if str(sample.get("direct_pred", "")).lower() == "yes":
        margin = claim_margin - best_anti - support_penalty
    else:
        margin = max(-claim_margin, best_anti, support_penalty)
    return -margin


def image_evidence_components(sample: dict[str, Any]) -> tuple[float | None, float, float, bool]:
    """Return claim, strongest anti, support penalty, and graph availability."""

    candidates = sample.get("recap_candidate_margins", {})
    claim_margin: float | None = None
    anti_margins: list[float] = []
    support_penalty = 0.0
    support_count = 0
    canonical = str(sample.get("recap_canonical_relation", ""))

    for candidate in candidates.values():
        role = str(candidate.get("role", ""))
        relation = str(candidate.get("relation", ""))
        image_margin = candidate.get("img")
        if image_margin is None:
            continue
        margin = float(image_margin)
        if role == "claim":
            claim_margin = margin
        elif role == "anti":
            anti_margins.append(margin)
        elif role == "support":
            support_count += 1
            beta = float(candidate.get("support_beta", SUPPORT_WEIGHTS.get((canonical, relation), 0.0)))
            support_penalty += beta * max(0.0, -margin)

    best_anti = max(anti_margins) if anti_margins else 0.0
    return claim_margin, best_anti, support_penalty, bool(anti_margins or support_count)


def metric_from_samples(samples: list[dict[str, Any]], *, risk_key: str, metric: str) -> float:
    if metric == "selective_accuracy_80cov":
        return 1.0 - coverage_error(samples, 0.8, risk_key=risk_key)
    if metric == "hallucination_fpr_80cov":
        return coverage_hallucination_fpr(samples, 0.8, risk_key=risk_key)
    if metric == "error_auroc":
        return roc_auc([float(sample["error"]) for sample in samples], [float(sample[risk_key]) for sample in samples])
    if metric == "hallucination_auroc":
        return roc_auc(
            [float(sample["hallucination"]) for sample in samples],
            [float(sample[risk_key]) for sample in samples],
        )
    raise ValueError(f"Unsupported prompt-robustness metric: {metric}")


def spearman_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Spearman inputs must have equal length")
    if not left:
        return 0.0
    return pearson_correlation(average_ranks(left), average_ranks(right))


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def pearson_correlation(left: list[float], right: list[float]) -> float:
    left_mean = fmean(left)
    right_mean = fmean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    numerator = sum(a * b for a, b in zip(left_centered, right_centered))
    left_norm = sum(value * value for value in left_centered) ** 0.5
    right_norm = sum(value * value for value in right_centered) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)
