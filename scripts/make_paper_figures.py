from __future__ import annotations

import json
import shutil
from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "sensors_mdpi_template" / "sensors_pure_template" / "figures"
MANUAL = OUT / "manual_sources"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    }
)

COL = {
    "blue": "#0F4D92",
    "blue2": "#3775BA",
    "teal": "#42949E",
    "red": "#B64342",
    "green": "#2E9E44",
    "gray": "#767676",
    "dark": "#272727",
    "light": "#E8E8E8",
    "pale_blue": "#E5EEF8",
    "pale_teal": "#E5F3F4",
    "pale_red": "#F7E6E4",
}


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png", "tiff"):
        kwargs = {"bbox_inches": "tight"}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def wrap(text: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def box(ax: plt.Axes, xy: tuple[float, float], w: float, h: float, text: str, fc: str, ec: str = "#555555") -> None:
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=0.9,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    display = text if "\n" in text else wrap(text)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, display, ha="center", va="center", fontsize=6.8)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#555555") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, linewidth=0.9, color=color))


def make_fig1_method() -> None:
    manual_pdf = MANUAL / "fig1_method_overview.pdf"
    if manual_pdf.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        for ext in ("svg", "pdf", "png", "tiff"):
            source = MANUAL / f"fig1_method_overview.{ext}"
            if source.exists():
                shutil.copy2(source, OUT / source.name)
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.05))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    palette = {
        "ink": COL["dark"],
        "muted": "#676B72",
        "line": "#4A4A4A",
        "blue": "#DCEAF7",
        "teal": "#DDEFEA",
        "gray": "#F3F4F6",
        "rose": "#F5DFDD",
        "gold": "#F7EAC8",
        "red": COL["red"],
    }

    def method_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        fs_title: float = 7.4,
        fs_body: float = 5.75,
        lw: float = 1.0,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.010,rounding_size=0.018",
            facecolor=fc,
            edgecolor=palette["line"],
            linewidth=lw,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs_title, fontweight="bold", color=palette["ink"])
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=fs_body, color=palette["ink"], linespacing=1.15)

    def method_arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        color: str = palette["line"],
        style: str = "solid",
        rad: float = 0,
        lw: float = 1.0,
    ) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=lw,
                color=color,
                linestyle=style,
                connectionstyle=f"arc3,rad={rad}",
            )
        )

    ax.text(0.5, 0.955, "GCPR-DOA method overview", ha="center", va="center", fontsize=9.5, fontweight="bold", color=palette["ink"])
    ax.text(
        0.5,
        0.915,
        "Pair-wise geometry conditioning links variable-array observations to set-valued DOA estimates and covariance consistency.",
        ha="center",
        va="center",
        fontsize=6.2,
        color=palette["muted"],
    )

    for x, text in (
        (0.105, "Input representation"),
        (0.445, "Permutation-invariant estimator"),
        (0.825, "Output and consistency"),
    ):
        ax.text(x, 0.835, text, ha="center", fontsize=6.6, fontweight="bold", color=palette["muted"])

    method_box(0.035, 0.63, 0.19, 0.16, "Pair observations", "CSM R_f(m,n), coherence C_f(m,n)\nreal / imaginary / magnitude", palette["blue"])
    method_box(0.035, 0.40, 0.19, 0.16, "Geometry and mask", "baseline p_m - p_n; frequency f\nvalid-pair mask", palette["teal"])
    method_box(0.285, 0.515, 0.13, 0.16, "Pair feature", "acoustic relation\n+ geometry\n+ frequency", palette["gray"])
    method_box(0.470, 0.515, 0.13, 0.16, "Shared encoder", "same weights for\nall valid pairs", palette["gray"])
    method_box(0.655, 0.515, 0.13, 0.16, "Masked pooling", "symmetric aggregation\norder-invariant", palette["gray"])
    method_box(0.835, 0.62, 0.14, 0.16, "DOA set head", "up to 3 unit vectors\nexistence probabilities\nsource count", palette["blue"], fs_body=5.45)
    method_box(0.835, 0.39, 0.14, 0.16, "PSD covariance", "A(u)diag(q)A(u)^H\n+ diagonal noise\nreconstructed CSM", palette["rose"], fs_body=5.25)
    method_box(0.57, 0.15, 0.18, 0.13, "Training losses", "set-matched angular\nexistence\nreconstruction", palette["gold"], fs_body=5.25)
    method_box(0.80, 0.15, 0.18, 0.13, "Inference modes", "zero-step output\noptional refinement\nlatency-controlled use", palette["gold"], fs_body=5.25)

    method_arrow((0.225, 0.71), (0.285, 0.605))
    method_arrow((0.225, 0.48), (0.285, 0.585))
    method_arrow((0.415, 0.595), (0.470, 0.595))
    method_arrow((0.600, 0.595), (0.655, 0.595))
    method_arrow((0.785, 0.595), (0.835, 0.69))
    method_arrow((0.905, 0.62), (0.905, 0.55), palette["red"], lw=0.95)
    method_arrow((0.835, 0.47), (0.785, 0.535), palette["red"], lw=0.95)
    method_arrow((0.875, 0.39), (0.690, 0.28), palette["red"], style="dashed", rad=-0.05, lw=0.85)
    method_arrow((0.930, 0.39), (0.900, 0.28), palette["red"], style="dashed", rad=0.02, lw=0.85)
    method_arrow((0.720, 0.515), (0.670, 0.28), palette["line"], style="dashed", rad=0.02, lw=0.8)

    ax.text(0.35, 0.735, "geometry enters before pair encoding", ha="center", va="center", fontsize=5.4, color=palette["muted"])
    ax.text(0.70, 0.735, "pooling supports changing pair sets", ha="center", va="center", fontsize=5.4, color=palette["muted"])
    ax.text(0.907, 0.585, "directions to covariance", ha="center", va="center", fontsize=5.1, color=palette["red"])
    ax.text(
        0.50,
        0.055,
        "Blue/teal: inputs; gray: order-invariant estimator; rose/gold: covariance consistency, losses, and inference modes.",
        ha="center",
        va="center",
        fontsize=5.8,
        color=palette["muted"],
    )
    save_all(fig, "fig1_method_overview")


def make_fig3_locata() -> None:
    frame = pd.read_csv(ROOT / "results" / "formal" / "full.csv")
    frame = frame[(frame["method"] == "full") & (frame["refinement_steps"] == 3)].copy()
    grouped = (
        frame.groupby(["array", "task"], observed=True)
        .agg(ospa=("ospa_deg", "mean"), f1=("loc_f1_10", "mean"), frames=("frame_id", "count"))
        .reset_index()
    )
    arrays = ["benchmark2", "dicit", "dummy", "eigenmike"]
    tasks = [1, 3, 4, 5, 6]
    matrix = grouped.pivot(index="array", columns="task", values="ospa").reindex(index=arrays, columns=tasks)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    im = ax.imshow(matrix.values, cmap="YlGnBu_r", vmin=30, vmax=80, aspect="auto")
    ax.set_xticks(range(len(tasks)), [str(t) for t in tasks])
    ax.set_yticks(range(len(arrays)), arrays)
    ax.set_xlabel("LOCATA task")
    ax.set_ylabel("Evaluation array")
    for i, array in enumerate(arrays):
        for j, task in enumerate(tasks):
            value = matrix.loc[array, task]
            r, g, b, _ = im.cmap(im.norm(value))
            luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
            color = "black" if luminance > 0.58 else "white"
            stroke = "white" if color == "black" else "black"
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
                path_effects=[pe.withStroke(linewidth=0.8, foreground=stroke)],
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Mean OSPA (deg)")
    ax.set_title("LOCATA refinement-three performance by array and task", fontsize=9)
    save_all(fig, "fig3_locata_strata")


def make_fig4_ablation_stress() -> None:
    ab = pd.read_csv(ROOT / "results" / "formal" / "paired_ablation_summary.csv")
    syn = pd.read_csv(ROOT / "results" / "formal" / "synthetic.csv")
    syn = syn[(syn["method"] == "full") & (syn["refinement_steps"] == 3)].copy()
    stress = syn.groupby("synthetic_scenario", observed=True).agg(ospa=("ospa_deg", "mean"), f1=("loc_f1_10", "mean")).reset_index()
    order = ["nominal", "low_snapshots", "sensor_position_5mm", "sensor_dropout_25pct", "coherent_sources"]
    stress["synthetic_scenario"] = pd.Categorical(stress["synthetic_scenario"], categories=order, ordered=True)
    stress = stress.sort_values("synthetic_scenario")
    fig = plt.figure(figsize=(7.0, 3.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.25], wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(ab))
    x = ab["difference_reference_minus_comparator_deg"].values
    lo = ab["ci95_low_deg"].values
    hi = ab["ci95_high_deg"].values
    ax1.axvline(0, color=COL["gray"], lw=0.8)
    ax1.errorbar(x, y, xerr=[x - lo, hi - x], fmt="o", color=COL["blue"], ecolor=COL["blue2"], capsize=3, ms=4)
    ax1.set_yticks(y, ab["comparator"].str.replace("_", " ", regex=False))
    ax1.invert_yaxis()
    ax1.set_xlabel("Full minus comparator OSPA (deg)")
    ax1.set_title("Paired ablations", fontsize=9)
    panel_label(ax1, "a")
    ax1.set_xlim(min(lo) - 0.6, max(hi) + 0.6)
    ax2 = fig.add_subplot(gs[0, 1])
    labels = [str(v).replace("_", "\n") for v in stress["synthetic_scenario"]]
    ax2.bar(range(len(stress)), stress["ospa"], color=[COL["teal"], COL["blue2"], COL["gray"], COL["green"], COL["red"]], width=0.68)
    ax2.set_xticks(range(len(stress)), labels, rotation=0)
    ax2.set_ylabel("Mean OSPA (deg)")
    ax2.set_ylim(0, max(85, stress["ospa"].max() * 1.12))
    ax2.set_title("Synthetic stress tests", fontsize=9)
    panel_label(ax2, "b")
    for i, value in enumerate(stress["ospa"]):
        ax2.text(i, value + 1.3, f"{value:.1f}", ha="center", fontsize=6)
    save_all(fig, "fig4_ablation_stress")


def write_manifest() -> None:
    manifest = {
        "generated": True,
        "figures": [
            {
                "id": "fig1",
                "stem": "fig1_method_overview",
                "purpose": "Method architecture and covariance-reconstruction training logic.",
            },
            {
                "id": "fig3",
                "stem": "fig3_locata_strata",
                "purpose": "LOCATA OSPA variation across evaluation arrays and tasks.",
            },
            {
                "id": "fig4",
                "stem": "fig4_ablation_stress",
                "purpose": "Ablation confidence intervals and synthetic stress robustness.",
            },
        ],
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    make_fig1_method()
    make_fig3_locata()
    make_fig4_ablation_stress()
    write_manifest()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
