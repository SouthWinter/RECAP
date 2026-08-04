"""Generate publication figures for the RECAP paper.

The numbers are copied from the current manuscript tables. The script exports
PDF and SVG files into arxiv_submission/figures for LaTeX inclusion.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "arxiv_submission" / "figures"
sys.path.insert(0, str(ROOT))

from recap.aggregate import coverage_error, coverage_hallucination_fpr
from scripts.build_problem_mitigation_artifacts import load_samples


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


MODEL_COLORS = {
    "Qwen3-8B": "#0072B2",
    "InternVL-8B": "#009E73",
    "LLaVA-7B": "#D55E00",
}

RUNS = (
    ("Qwen3-8B", "VSR", "qwen3_8b_recap_vsr_other_relations"),
    ("Qwen3-8B", "What'sUp", "qwen3_8b_recap_whatsup_controlled_other_relations"),
    ("InternVL-8B", "VSR", "internvl3_5_8b_hf_vsr_other_relations"),
    ("InternVL-8B", "What'sUp", "internvl3_5_8b_hf_whatsup_controlled_other_relations"),
    ("LLaVA-7B", "VSR", "llava15_7b_hf_vsr_other_relations"),
    ("LLaVA-7B", "What'sUp", "llava15_7b_hf_whatsup_controlled_other_relations"),
)

CURVE_RISKS = (
    ("Confidence", "confidence_risk", "#4D4D4D", "--"),
    ("RECAP-Img", "recap_answer_conditioned_img_ablation_risk", "#0072B2", "-"),
    ("RECAP-Selector", "selector_answer_conditioned_img", "#D55E00", "-."),
)


def save_pub(fig: mpl.figure.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def annotate_heatmap(ax: plt.Axes, data: np.ndarray, fmt: str = ".1f") -> None:
    finite = data[np.isfinite(data)]
    max_abs = max(abs(finite.min()), abs(finite.max())) if finite.size else 1.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isfinite(data[i, j]):
                continue
            color = "white" if abs(data[i, j]) > 0.58 * max_abs else "#222222"
            ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", color=color, fontsize=10)


def relation_family_heatmap() -> None:
    rows = [
        ("VSR", "Qwen3-8B", "Left/right", 12.9, 11.8, 78.1, 76.3),
        ("VSR", "Qwen3-8B", "Vertical", 23.0, 19.5, 64.7, 67.6),
        ("VSR", "Qwen3-8B", "Topology", 6.6, 2.7, 80.3, 86.7),
        ("VSR", "Qwen3-8B", "Depth", 22.0, 25.3, 69.4, 63.6),
        ("VSR", "InternVL-8B", "Left/right", 100.0, 83.1, 65.3, 86.8),
        ("VSR", "InternVL-8B", "Vertical", 92.2, 82.1, 57.4, 68.6),
        ("VSR", "InternVL-8B", "Topology", 75.4, 53.3, 64.6, 81.9),
        ("VSR", "InternVL-8B", "Depth", 100.0, 99.0, 59.9, 61.5),
        ("VSR", "LLaVA-7B", "Left/right", 97.4, 78.1, 66.7, 84.0),
        ("VSR", "LLaVA-7B", "Vertical", 75.1, 66.5, 53.5, 63.5),
        ("VSR", "LLaVA-7B", "Topology", 22.5, 9.5, 59.1, 88.8),
        ("VSR", "LLaVA-7B", "Depth", 74.2, 62.0, 52.4, 70.3),
        ("What'sUp", "Qwen3-8B", "Left/right", 21.3, 13.7, 70.2, 87.8),
        ("What'sUp", "Qwen3-8B", "Vertical", 31.3, 27.3, 68.8, 77.6),
        ("What'sUp", "Qwen3-8B", "Depth", 16.5, 21.8, 76.3, 69.8),
        ("What'sUp", "InternVL-8B", "Left/right", 88.7, 74.5, 64.9, 98.6),
        ("What'sUp", "InternVL-8B", "Vertical", 59.6, 42.6, 50.6, 89.8),
        ("What'sUp", "InternVL-8B", "Depth", 99.3, 94.0, 74.1, 90.2),
        ("What'sUp", "LLaVA-7B", "Left/right", 65.6, 43.9, 55.5, 96.6),
        ("What'sUp", "LLaVA-7B", "Vertical", 85.2, 73.1, 44.4, 66.8),
        ("What'sUp", "LLaVA-7B", "Depth", 87.7, 74.7, 42.5, 79.5),
    ]
    models = ["Qwen3-8B", "InternVL-8B", "LLaVA-7B"]
    families = ["VSR-L/R", "VSR-Vert.", "VSR-Topo.", "VSR-Depth",
                "WU-L/R", "WU-Vert.", "WU-Depth"]
    index = {(d, m, f): (conf_h - recap_h, recap_a - conf_a) for d, m, f, conf_h, recap_h, conf_a, recap_a in rows}
    key_map = [
        ("VSR", "Left/right"),
        ("VSR", "Vertical"),
        ("VSR", "Topology"),
        ("VSR", "Depth"),
        ("What'sUp", "Left/right"),
        ("What'sUp", "Vertical"),
        ("What'sUp", "Depth"),
    ]
    h_fpr = np.array([[index[(d, m, f)][0] for d, f in key_map] for m in models])
    h_auc = np.array([[index[(d, m, f)][1] for d, f in key_map] for m in models])
    vmax = float(np.ceil(np.max(np.abs(np.concatenate([h_fpr.ravel(), h_auc.ravel()]))) / 5) * 5)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), sharey=True)
    for ax, data, title in zip(axes, [h_fpr, h_auc], ["H-FPR gain", "Hall-AUC gain"]):
        im = ax.imshow(data, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(families)), families, rotation=25, ha="right", rotation_mode="anchor")
        ax.set_yticks(np.arange(len(models)), models)
        ax.tick_params(axis="both", length=0, labelsize=10)
        ax.set_title(title, loc="left", pad=4, fontsize=10)
        annotate_heatmap(ax, data, fmt=".0f")
        for x in [3.5]:
            ax.axvline(x, color="white", linewidth=1.2)
        for y in [0.5, 1.5]:
            ax.axhline(y, color="white", linewidth=1.0)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015)
    cbar.set_label("percentage points", fontsize=10)
    cbar.ax.tick_params(labelsize=10)
    save_pub(fig, "relation_family_heatmap")


def evidence_quadrants() -> None:
    models = ["Qwen3-8B", "InternVL-8B", "LLaVA-7B"]
    quadrants = ["Claim+ Anti-", "Claim- Anti+", "Claim+ Anti+", "Claim- Anti-"]
    shares = np.array(
        [
            [24.9, 33.9, 31.4, 9.7],
            [13.2, 45.6, 20.9, 20.3],
            [13.2, 40.1, 33.8, 12.9],
        ]
    )
    errors = np.array(
        [
            [17.6, 3.1, 49.7, 6.6],
            [20.0, 65.6, 54.7, 73.5],
            [38.2, 49.3, 59.5, 59.7],
        ]
    )
    colors = ["#8DD3C7", "#80B1D3", "#FDB462", "#B3B3B3"]
    hatches = ["", "///", "\\\\\\", "..."]
    fig, ax = plt.subplots(figsize=(6.9, 2.6))
    left = np.zeros(len(models))
    y = np.arange(len(models))
    for j, q in enumerate(quadrants):
        ax.barh(y, shares[:, j], left=left, color=colors[j], edgecolor="#333333", linewidth=0.6, hatch=hatches[j], label=q)
        for i in range(len(models)):
            if shares[i, j] >= 9:
                ax.text(
                    left[i] + shares[i, j] / 2,
                    i,
                    f"{errors[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#202020",
                )
        left += shares[:, j]
    ax.set_yticks(y, models)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of samples (%)")
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.48), columnspacing=1.0, handlelength=1.2, fontsize=10)
    save_pub(fig, "evidence_quadrants_stacked")


def evidence_quadrants_column() -> None:
    """Single-column version with publication-size labels."""
    models = ["Qwen3-8B", "InternVL-8B", "LLaVA-7B"]
    quadrants = ["Claim+ Anti-", "Claim- Anti+", "Claim+ Anti+", "Claim- Anti-"]
    shares = np.array(
        [
            [24.9, 33.9, 31.4, 9.7],
            [13.2, 45.6, 20.9, 20.3],
            [13.2, 40.1, 33.8, 12.9],
        ]
    )
    errors = np.array(
        [
            [17.6, 3.1, 49.7, 6.6],
            [20.0, 65.6, 54.7, 73.5],
            [38.2, 49.3, 59.5, 59.7],
        ]
    )
    colors = ["#8DD3C7", "#80B1D3", "#FDB462", "#B3B3B3"]
    hatches = ["", "///", "\\\\\\", "..."]
    fig, ax = plt.subplots(figsize=(3.25, 2.55))
    left = np.zeros(len(models))
    y = np.arange(len(models))
    for j, quadrant in enumerate(quadrants):
        ax.barh(
            y,
            shares[:, j],
            left=left,
            height=0.62,
            color=colors[j],
            edgecolor="#333333",
            linewidth=0.55,
            hatch=hatches[j],
            label=quadrant,
        )
        for i in range(len(models)):
            if shares[i, j] >= 9:
                ax.text(
                    left[i] + shares[i, j] / 2,
                    i,
                    f"{errors[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#202020",
                )
        left += shares[:, j]
    ax.set_yticks(y, models)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Sample share (%)", fontsize=9)
    ax.tick_params(axis="both", labelsize=8.5)
    ax.invert_yaxis()
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.55),
        columnspacing=0.8,
        handlelength=1.2,
        fontsize=8.2,
    )
    save_pub(fig, "evidence_quadrants_column")


def cross_auditor_heatmap() -> None:
    models = ["Qwen", "InternVL", "LLaVA"]
    hauc = np.array(
        [
            [79.3, 62.2, 62.0],
            [85.4, 94.2, 67.9],
            [79.0, 66.6, 90.9],
        ]
    )
    fig, ax = plt.subplots(figsize=(3.25, 2.75))
    im = ax.imshow(hauc, cmap="Blues", vmin=55, vmax=100)
    ax.set_xticks(np.arange(3), models)
    ax.set_yticks(np.arange(3), models)
    ax.set_xlabel("Auditor")
    ax.set_ylabel("Target")
    for i in range(3):
        for j in range(3):
            color = "white" if hauc[i, j] >= 82 else "#111111"
            ax.text(j, i, f"{hauc[i, j]:.1f}", ha="center", va="center", color=color, fontsize=10)
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#111111", linewidth=1.4))
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    cbar.set_label("Hall-AUC", fontsize=10)
    cbar.ax.tick_params(labelsize=10)
    save_pub(fig, "cross_auditor_heatmap")


def coverage_frontiers() -> None:
    """Plot full risk--coverage behavior for the fixed image-risk modes."""
    coverages = np.arange(0.10, 1.001, 0.05)
    bundles = {
        (model, dataset): load_samples(ROOT / "runs" / "rice_v5" / run / "probe_scores.jsonl")
        for model, dataset, run in RUNS
    }
    for metric, ylabel, filename in (
        ("accuracy", "Selective accuracy (%)", "coverage_accuracy"),
        ("h_fpr", "Hallucination FPR (%)", "coverage_hallucination_fpr"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.65), sharex=True)
        for ax, (model, dataset, _) in zip(axes.ravel(), RUNS):
            samples = bundles[(model, dataset)]
            for label, risk_key, color, linestyle in CURVE_RISKS:
                if metric == "accuracy":
                    values = [100.0 * (1.0 - coverage_error(samples, c, risk_key=risk_key)) for c in coverages]
                else:
                    values = [100.0 * coverage_hallucination_fpr(samples, c, risk_key=risk_key) for c in coverages]
                ax.plot(
                    100.0 * coverages,
                    values,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.35,
                    label=label,
                )
            ax.axvline(80, color="#BDBDBD", linewidth=0.7, zorder=0)
            ax.set_title(f"{model} | {dataset}", fontsize=8, loc="left", pad=3)
            ax.grid(axis="y", color="#E8E8E8", linewidth=0.5)
            ax.tick_params(labelsize=7)
            ax.set_xlim(10, 100)
            ax.set_xticks([20, 40, 60, 80, 100])
        for ax in axes[-1, :]:
            ax.set_xlabel("Coverage (%)", fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel, fontsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.01),
            fontsize=8,
            handlelength=2.4,
        )
        fig.subplots_adjust(top=0.88, hspace=0.35, wspace=0.28)
        save_pub(fig, filename)


def semiauto_graph_progression() -> None:
    variants = ["Conf.", "Manual", "All", "Valid."]
    x = np.arange(len(variants))
    data = {
        "Qwen3-8B": {
            "H-FPR": [23.6, 22.1, 3.0, 3.0],
            "Hall-AUC": [68.9, 76.7, 99.4, 99.4],
        },
        "InternVL-8B": {
            "H-FPR": [82.9, 71.0, 70.8, 70.7],
            "Hall-AUC": [67.0, 85.7, 91.8, 93.5],
        },
        "LLaVA-7B": {
            "H-FPR": [75.2, 58.2, 57.9, 57.3],
            "Hall-AUC": [50.8, 77.5, 88.0, 87.4],
        },
    }
    markers = {"Qwen3-8B": "o", "InternVL-8B": "s", "LLaVA-7B": "^"}
    linestyles = {"Qwen3-8B": "-", "InternVL-8B": "--", "LLaVA-7B": "-."}
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 3.0))
    for ax, metric, ylabel in zip(axes, ["H-FPR", "Hall-AUC"], ["H-FPR@80 (%)", "Hall-AUC (%)"]):
        for model, vals in data.items():
            ax.plot(
                x,
                vals[metric],
                marker=markers[model],
                linestyle=linestyles[model],
                linewidth=1.35,
                markersize=4,
                color=MODEL_COLORS[model],
                label=model,
            )
        ax.set_xticks(x, variants, rotation=28, ha="right")
        ax.set_ylabel(ylabel, fontsize=7)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
        ax.set_title(metric, loc="left", fontsize=8, pad=3)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylim(0, 90)
    axes[1].set_ylim(45, 103)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.52, 1.01),
        fontsize=5.8,
        handlelength=1.5,
        columnspacing=0.6,
    )
    fig.subplots_adjust(top=0.82, bottom=0.25, left=0.16, right=0.99, wspace=0.38)
    save_pub(fig, "semiauto_graph_progression")


def main() -> None:
    relation_family_heatmap()
    evidence_quadrants()
    evidence_quadrants_column()
    cross_auditor_heatmap()
    semiauto_graph_progression()
    coverage_frontiers()


if __name__ == "__main__":
    main()
