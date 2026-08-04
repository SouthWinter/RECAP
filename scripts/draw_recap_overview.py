#!/usr/bin/env python3
"""Draw the RECAP overview as a publication-size vector figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image


COLORS = {
    "claim": "#2F6BCE",
    "anti": "#D9544D",
    "support": "#3F8B62",
    "navy": "#202A44",
    "text": "#20242B",
    "mid": "#7D838C",
    "light": "#D8DCE2",
    "lighter": "#EEF1F4",
    "active": "#EAF1FC",
    "reject": "#B3261E",
    "accept": "#7FA286",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        default="",
        help="Optional full reference figure used only to extract the example scene.",
    )
    parser.add_argument(
        "--scene",
        default="",
        help="Optional direct path to the example scene image.",
    )
    parser.add_argument(
        "--output-dir",
        default="arxiv_submission/figures",
    )
    parser.add_argument("--stem", default="recap_overview_vector")
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "mathtext.fontset": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_scene(args: argparse.Namespace, output_dir: Path) -> tuple[Image.Image, Path]:
    generated_scene = output_dir / "recap_example_scene.png"
    if args.scene:
        scene_path = Path(args.scene)
        scene = Image.open(scene_path).convert("RGB")
        scene.save(generated_scene)
        return scene, generated_scene
    if generated_scene.exists():
        return Image.open(generated_scene).convert("RGB"), generated_scene
    if not args.reference:
        raise FileNotFoundError("Provide --scene or --reference on the first run.")

    reference = Image.open(args.reference).convert("RGB")
    width, height = reference.size
    crop = (
        round(width * 18 / 1942),
        round(height * 98 / 809),
        round(width * 585 / 1942),
        round(height * 565 / 809),
    )
    scene = reference.crop(crop)
    scene.save(generated_scene)
    return scene, generated_scene


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["navy"],
    width: float = 1.15,
    dashed: bool = False,
    mutation_scale: float = 7.0,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=width,
            color=color,
            linestyle=(0, (3, 2)) if dashed else "-",
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def add_double_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["text"],
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="<|-|>",
            mutation_scale=6.2,
            linewidth=1.0,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=3,
        )
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    edge: str,
    face: str = "white",
    linewidth: float = 0.8,
    radius: float = 0.007,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_document_icon(ax: plt.Axes, x: float, y: float, scale: float = 1.0) -> None:
    w, h = 0.016 * scale, 0.055 * scale
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=COLORS["text"], linewidth=0.8))
    ax.plot([x + w * 0.62, x + w, x + w], [y + h, y + h * 0.72, y + h], color=COLORS["text"], lw=0.7)
    for frac in (0.52, 0.36, 0.20):
        ax.plot([x + w * 0.18, x + w * 0.78], [y + h * frac, y + h * frac], color=COLORS["mid"], lw=0.55)


def draw_lock_icon(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Rectangle((x - 0.006, y - 0.011), 0.012, 0.018, facecolor=COLORS["text"], edgecolor="none", zorder=2))
    ax.add_patch(Arc((x, y + 0.008), 0.010, 0.018, theta1=0, theta2=180, color=COLORS["text"], lw=1.0, zorder=2))
    ax.add_patch(Circle((x, y - 0.003), 0.0015, facecolor="white", edgecolor="none", zorder=3))


def draw_bar(
    ax: plt.Axes,
    x: float,
    y: float,
    value: float,
    *,
    color: str,
    max_width: float = 0.076,
    height: float = 0.013,
    track: bool = True,
) -> None:
    if track:
        ax.plot([x, x + max_width], [y, y], color=COLORS["light"], lw=1.25, solid_capstyle="round", zorder=1)
    ax.add_patch(Rectangle((x, y - height / 2), max_width * value, height, facecolor=color, edgecolor="none", zorder=2))


def draw_underbrace(ax: plt.Axes, x0: float, x1: float, y: float, depth: float = 0.018) -> None:
    mid = (x0 + x1) / 2
    verts = [
        (x0, y),
        (x0, y - depth * 0.55),
        (x0 + 0.008, y - depth * 0.55),
        (mid - 0.012, y - depth * 0.55),
        (mid - 0.004, y - depth),
        (mid, y - depth * 1.25),
        (mid + 0.004, y - depth),
        (mid + 0.012, y - depth * 0.55),
        (x1 - 0.008, y - depth * 0.55),
        (x1, y - depth * 0.55),
        (x1, y),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE3] * (len(verts) - 1)
    ax.add_patch(PathPatch(MplPath(verts, codes), fill=False, color=COLORS["text"], lw=0.75, zorder=2))


def draw_figure(scene: Image.Image, output_dir: Path, stem: str) -> None:
    configure_matplotlib()
    fig = plt.figure(figsize=(7.2, 3.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel separators and stage-to-stage flow.
    for x in (0.305, 0.671):
        ax.plot([x, x], [0.06, 0.96], color="#C8CDD3", lw=0.7, zorder=0)
    add_arrow(ax, (0.294, 0.50), (0.313, 0.50), width=1.6, mutation_scale=8.5)
    add_arrow(ax, (0.660, 0.50), (0.679, 0.50), width=1.6, mutation_scale=8.5)

    title_kw = dict(fontsize=8.6, fontweight="bold", color=COLORS["text"], va="top")
    ax.text(0.018, 0.968, r"$\bf{(a)}$  Frozen prediction", ha="left", **title_kw)
    ax.text(0.325, 0.968, r"$\bf{(b)}$  Matched evidence probes", ha="left", **title_kw)
    ax.text(0.697, 0.968, r"$\bf{(c)}$  Answer-conditioned audit", ha="left", **title_kw)

    # Panel (a): source image and frozen answer.
    image_ax = fig.add_axes([0.010, 0.315, 0.285, 0.565], zorder=1)
    image_ax.imshow(scene)
    image_ax.set_axis_off()
    ax.text(0.151, 0.255, "Is A left of B?", ha="center", va="center", fontsize=9.0, fontweight="semibold", color=COLORS["text"])
    ax.text(0.144, 0.175, "Frozen answer:", ha="right", va="center", fontsize=8.1, color=COLORS["text"])
    ax.text(0.150, 0.175, "No", ha="left", va="center", fontsize=8.6, fontweight="bold", color=COLORS["reject"])
    draw_lock_icon(ax, 0.193, 0.175)

    # Panel (b): relation structure.
    ax.text(0.393, 0.845, "Claim", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["claim"])
    ax.text(0.393, 0.802, "A left of B", ha="center", va="center", fontsize=7.0, fontweight="semibold", color=COLORS["claim"])
    ax.text(0.517, 0.845, "Contradiction", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["anti"])
    ax.text(0.517, 0.802, "A right of B", ha="center", va="center", fontsize=7.0, fontweight="semibold", color=COLORS["anti"])
    ax.text(0.620, 0.845, "Support", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["support"])
    ax.text(0.620, 0.802, "inactive here", ha="center", va="center", fontsize=6.4, color=COLORS["mid"])
    add_double_arrow(ax, (0.432, 0.825), (0.476, 0.825))
    add_arrow(ax, (0.420, 0.763), (0.599, 0.763), color=COLORS["support"], width=1.0, dashed=True, mutation_scale=6.8)

    # Evidence ledger rules.
    x_cols = (0.430, 0.535, 0.630)
    for x in (0.380, 0.482, 0.586):
        ax.plot([x, x], [0.315, 0.690], color="#C5CAD0", lw=0.65)
    for y in (0.550, 0.420):
        ax.plot([0.315, 0.653], [y, y], color="#D0D4D9", lw=0.55, linestyle=(0, (2, 2)))

    thumb_ax = fig.add_axes([0.317, 0.590, 0.026, 0.048], zorder=2)
    thumb_ax.imshow(scene)
    thumb_ax.set_axis_off()
    ax.text(0.371, 0.615, r"$m_I(r)$", ha="right", va="center", fontsize=7.7)

    draw_document_icon(ax, 0.322, 0.456, 0.95)
    ax.text(0.371, 0.485, r"$m_T(r)$", ha="right", va="center", fontsize=7.7)

    ax.text(0.371, 0.355, r"$\Delta(r)$", ha="right", va="center", fontsize=7.9)

    # Same scale for both evidence rows. Anti text evidence is deliberately
    # longer than anti image evidence so the displayed lift is negative.
    draw_bar(ax, x_cols[0] - 0.038, 0.615, 0.92, color=COLORS["claim"])
    draw_bar(ax, x_cols[0] - 0.038, 0.485, 0.53, color=COLORS["claim"])
    draw_bar(ax, x_cols[1] - 0.038, 0.615, 0.35, color=COLORS["anti"])
    draw_bar(ax, x_cols[1] - 0.038, 0.485, 0.78, color=COLORS["anti"])

    draw_bar(ax, x_cols[0] - 0.038, 0.355, 0.78, color=COLORS["claim"], track=False)
    ax.text(x_cols[0] + 0.045, 0.355, "+", ha="left", va="center", fontsize=9.0, fontweight="bold", color=COLORS["claim"])
    draw_bar(ax, x_cols[1] - 0.038, 0.355, 0.48, color=COLORS["anti"], track=False)
    ax.text(x_cols[1] + 0.010, 0.355, "−", ha="left", va="center", fontsize=9.0, fontweight="bold", color=COLORS["anti"])

    for y in (0.615, 0.485, 0.355):
        ax.text(x_cols[2], y, "—", ha="center", va="center", fontsize=8.0, color=COLORS["mid"], fontweight="bold")
    ax.text(x_cols[2], 0.550, "N/A", ha="center", va="center", fontsize=5.8, color=COLORS["mid"])
    ax.text(0.485, 0.235, r"$\Delta(r)=m_I(r)-m_T(r)$", ha="center", va="center", fontsize=9.0, color=COLORS["text"])

    # Panel (c): answer-conditioned score with one highlighted case row.
    ax.text(0.835, 0.870, r"$\hat{y}=\mathrm{No}$", ha="center", va="center", fontsize=10.0, color=COLORS["text"])
    ax.text(0.695, 0.765, r"$M_{\mathrm{AC}}=$", ha="left", va="center", fontsize=9.0, color=COLORS["text"])
    ax.text(0.741, 0.765, "{", ha="center", va="center", fontsize=28.0, color=COLORS["text"], family="DejaVu Serif")
    rounded_box(ax, 0.754, 0.686, 0.232, 0.060, edge="none", face=COLORS["active"], radius=0.003, zorder=0)
    ax.add_patch(Rectangle((0.756, 0.692), 0.004, 0.048, facecolor=COLORS["claim"], edgecolor="none", zorder=1))
    ax.text(0.765, 0.797, r"$\Delta(c)-A^{+}(c)-P_S(c),\quad \hat y=\mathrm{Yes}$", ha="left", va="center", fontsize=6.5, color="#9A9EA5")
    ax.text(0.765, 0.716, r"$\max\{-\Delta(c),A^{+}(c),P_S(c)\},\quad \hat y=\mathrm{No}$", ha="left", va="center", fontsize=6.7, color=COLORS["text"])

    witness_x = (0.748, 0.842, 0.936)
    witness_symbols = (r"$-\Delta(c)$", r"$A^{+}(c)$", r"$P_S(c)$")
    witness_names = ("Missing claim", "Anti evidence", "Support failure")
    witness_values = ("∅", "∅", "N/A")
    for x, symbol, name, value in zip(witness_x, witness_symbols, witness_names, witness_values):
        ax.text(x, 0.615, symbol, ha="center", va="center", fontsize=8.3, color=COLORS["text"])
        slot = Circle((x, 0.545), 0.024, edgecolor="#969CA4", facecolor="white", linewidth=0.8, zorder=1)
        ax.add_patch(slot)
        ax.text(x, 0.545, value, ha="center", va="center", fontsize=7.0 if value != "N/A" else 5.4, color=COLORS["mid"])
        ax.text(x, 0.485, name, ha="center", va="center", fontsize=5.7, color=COLORS["text"])

    draw_underbrace(ax, 0.713, 0.974, 0.445, depth=0.018)
    ax.text(0.843, 0.397, "No sufficient witness", ha="center", va="center", fontsize=6.4, color=COLORS["text"])

    # Final decision rail; confidence is an optional side input only.
    rounded_box(ax, 0.715, 0.235, 0.090, 0.055, edge=COLORS["reject"], face="white", linewidth=0.8, radius=0.006)
    ax.text(0.760, 0.263, r"High $R_{\mathrm{AC}}$", ha="center", va="center", fontsize=6.5, color=COLORS["reject"], fontweight="semibold")
    add_arrow(ax, (0.843, 0.382), (0.760, 0.294), color=COLORS["reject"], width=1.05, mutation_scale=6.5)
    add_arrow(ax, (0.805, 0.263), (0.829, 0.263), color=COLORS["navy"], width=1.0, mutation_scale=6.5)
    ax.add_patch(Circle((0.853, 0.263), 0.024, edgecolor=COLORS["navy"], facecolor="white", linewidth=0.9, zorder=2))
    ax.text(0.853, 0.263, "max", ha="center", va="center", fontsize=6.4, color=COLORS["navy"], fontweight="semibold")
    add_arrow(ax, (0.877, 0.263), (0.925, 0.263), color=COLORS["reject"], width=1.2, mutation_scale=7.0)
    ax.text(0.932, 0.263, "REJECT", ha="left", va="center", fontsize=7.8, fontweight="bold", color=COLORS["reject"])

    add_arrow(ax, (0.803, 0.100), (0.842, 0.233), color="#9DA2A9", width=0.9, dashed=True, mutation_scale=6.2)
    ax.text(0.795, 0.102, r"$R_{\mathrm{conf}}$", ha="right", va="center", fontsize=6.2, color="#8A8F96")
    ax.text(0.795, 0.073, "optional", ha="right", va="center", fontsize=5.5, color="#8A8F96")
    add_arrow(ax, (0.865, 0.238), (0.920, 0.145), color="#C7CBD0", width=0.8, dashed=True, mutation_scale=6.0)
    ax.text(0.932, 0.132, "ACCEPT", ha="left", va="center", fontsize=7.0, color="#B1B6BC", fontweight="bold")

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene, _ = load_scene(args, output_dir)
    draw_figure(scene, output_dir, args.stem)


if __name__ == "__main__":
    main()
