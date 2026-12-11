"""Create the publication Figure 4 for AP uncertainty validity (Python only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.fixed_missing_labels import protocol as p


PURPLE = "#6F55A5"
PURPLE_LIGHT = "#B9ACD8"
GREY = "#8C969E"
GREY_LIGHT = "#D7DCE0"
INK = "#222222"
GRID = "#E7E9EC"


def _style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def _panel_label(axis, label: str) -> None:
    axis.text(-0.18, 1.08, label, transform=axis.transAxes, fontsize=9, fontweight="bold", va="top")


def _finish_axis(axis) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    axis.tick_params(length=2.5, width=0.6, color="#555555")


def create_figure(root: Path) -> None:
    root = Path(root)
    summary = root / "summary"
    directory = root / "figure4"
    inputs = [
        root / "study.json",
        summary / "deciles_per_seed.csv",
        summary / "deciles_mean_sd.csv",
        summary / "coverage_per_seed.csv",
        summary / "coverage_mean_sd.csv",
        summary / "quartiles_per_seed.csv",
        summary / "downstream_identity_per_seed.csv",
        summary / "figure4_source_data.csv",
    ]
    if not p.stage_begin(directory, inputs):
        return

    deciles = pd.read_csv(summary / "deciles_per_seed.csv")
    deciles_agg = pd.read_csv(summary / "deciles_mean_sd.csv")
    coverage = pd.read_csv(summary / "coverage_per_seed.csv")
    coverage_agg = pd.read_csv(summary / "coverage_mean_sd.csv")
    quartiles = pd.read_csv(summary / "quartiles_per_seed.csv")
    identity = pd.read_csv(summary / "downstream_identity_per_seed.csv")

    _style()
    fig = plt.figure(figsize=(7.2, 5.15), constrained_layout=False)
    grid = fig.add_gridspec(2, 6, left=0.075, right=0.985, bottom=0.105, top=0.94, wspace=1.05, hspace=0.58)
    ax_a = fig.add_subplot(grid[0, 0:3])
    ax_b = fig.add_subplot(grid[0, 3:6])
    ax_c = fig.add_subplot(grid[1, 0:2])
    ax_d = fig.add_subplot(grid[1, 2:4])
    ax_e = fig.add_subplot(grid[1, 4:6])

    # a: uncertainty deciles versus empirical AP error.
    for seed, group in deciles.groupby("train_seed"):
        ax_a.plot(group["mean_ap_std"], group["ap_mae_raw"], color=PURPLE_LIGHT, linewidth=0.8, alpha=0.8)
        ax_a.scatter(group["mean_ap_std"], group["ap_mae_raw"], s=9, facecolor="white", edgecolor=PURPLE_LIGHT, linewidth=0.7)
    ax_a.errorbar(
        deciles_agg["mean_ap_std_mean"], deciles_agg["ap_mae_raw_mean"],
        xerr=deciles_agg["mean_ap_std_sd"], yerr=deciles_agg["ap_mae_raw_sd"],
        color=PURPLE, marker="o", markersize=3.5, linewidth=1.5, capsize=2,
        markerfacecolor=PURPLE, markeredgewidth=0, zorder=4,
    )
    ax_a.set_title("Predicted uncertainty tracks AP error", loc="left", fontweight="bold")
    ax_a.set_xlabel("Mean predicted AP scale, σ")
    ax_a.set_ylabel("Empirical AP MAE")
    _panel_label(ax_a, "a")
    _finish_axis(ax_a)

    # b: interval coverage.
    ax_b.plot([0.45, 1.0], [0.45, 1.0], linestyle="--", color=GREY, linewidth=1.0, label="Ideal")
    for seed, group in coverage.groupby("train_seed"):
        ax_b.plot(group["nominal_coverage"], group["empirical_coverage"], color=PURPLE_LIGHT, linewidth=0.8, alpha=0.8)
        ax_b.scatter(group["nominal_coverage"], group["empirical_coverage"], s=9, facecolor="white", edgecolor=PURPLE_LIGHT, linewidth=0.7)
    ax_b.errorbar(
        coverage_agg["nominal_coverage"], coverage_agg["empirical_coverage_mean"],
        yerr=coverage_agg["empirical_coverage_sd"], color=PURPLE, marker="s",
        markersize=3.5, linewidth=1.5, capsize=2, markerfacecolor=PURPLE,
        markeredgewidth=0, label="UPG-Diff posterior", zorder=4,
    )
    ax_b.set_xlim(0.47, 0.98)
    ax_b.set_ylim(0.47, 1.005)
    ax_b.set_xticks([0.5, 0.8, 0.9, 0.95])
    ax_b.set_yticks([0.5, 0.7, 0.9, 1.0])
    ax_b.set_title("Predictive-interval coverage", loc="left", fontweight="bold")
    ax_b.set_xlabel("Nominal coverage")
    ax_b.set_ylabel("Empirical coverage")
    ax_b.legend(loc="lower right", fontsize=6)
    _panel_label(ax_b, "b")
    _finish_axis(ax_b)

    # c: paired low/high uncertainty quartiles.
    labels_c = ["Low σ\nquartile", "High σ\nquartile"]
    positions = [0, 1]
    for seed in sorted(quartiles["train_seed"].unique()):
        group = quartiles[quartiles["train_seed"] == seed].set_index("uncertainty_group")
        values = [group.loc["low_uncertainty", "ap_mae_raw"], group.loc["high_uncertainty", "ap_mae_raw"]]
        ax_c.plot(positions, values, color=GREY_LIGHT, linewidth=1.0, zorder=1)
        ax_c.scatter(positions, values, s=22, facecolor="white", edgecolor=PURPLE, linewidth=1.0, zorder=3)
    means = quartiles.groupby("uncertainty_group")["ap_mae_raw"].mean()
    ax_c.plot(positions, [means["low_uncertainty"], means["high_uncertainty"]], color=PURPLE, linewidth=2.0, zorder=2)
    ax_c.set_xticks(positions, labels_c)
    ax_c.set_ylabel("AP MAE")
    ax_c.set_title("Error stratification", loc="left", fontweight="bold")
    _panel_label(ax_c, "c")
    _finish_axis(ax_c)

    # d/e: paired downstream correct versus shuffled uncertainty identity.
    method_order = ["shuffled_dynamic", "ours_up"]
    method_labels = ["Shuffled σ", "Correct σ"]
    for axis, metric, title, ylabel, favorable in (
        (ax_d, "AP_proxy_MAE", "Downstream AP control", "AP proxy MAE", "lower"),
        (ax_e, "strict_novel_joint_condition_AP_count", "Strict candidate yield", "SN-D+AP / 600", "higher"),
    ):
        for seed in sorted(identity["train_seed"].unique()):
            group = identity[identity["train_seed"] == seed].set_index("method")
            values = [group.loc[method, metric] for method in method_order]
            axis.plot(positions, values, color=GREY_LIGHT, linewidth=1.0, zorder=1)
            axis.scatter([0], [values[0]], s=22, facecolor="white", edgecolor=GREY, linewidth=1.0, zorder=3)
            axis.scatter([1], [values[1]], s=22, facecolor="white", edgecolor=PURPLE, linewidth=1.0, zorder=3)
        means = identity.groupby("method")[metric].mean()
        axis.plot(positions, [means[method_order[0]], means[method_order[1]]], color=PURPLE, linewidth=2.0, zorder=2)
        axis.set_xticks(positions, method_labels)
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.text(0.98, 0.05, f"{favorable} is better", transform=axis.transAxes, ha="right", va="bottom", fontsize=5.8, color="#666666")
        _finish_axis(axis)
    _panel_label(ax_d, "d")
    _panel_label(ax_e, "e")

    fig.text(
        0.985, 0.025,
        "n = 3 independently trained pipelines; points/lines show training seeds; error bars show mean ± SD",
        ha="right", va="bottom", fontsize=5.8, color="#666666",
    )

    directory.mkdir(parents=True, exist_ok=True)
    base = directory / "figure4_uncertainty_validity"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    legend = """# Figure 4 | AP posterior uncertainty identifies difficult imputations and improves downstream control

**a,** Test peptides were sorted within each independently trained posterior model by the predicted AP scale σ and divided into ten equal-count bins. Open pale points and lines denote model seeds; the dark line and error bars denote mean ± s.d. across three model seeds. **b,** Empirical coverage of central Gaussian predictive intervals versus nominal coverage; the dashed line indicates ideal calibration. **c,** AP mean absolute error in the lowest- and highest-uncertainty quartiles, paired by model seed. **d,e,** Downstream paired ablation comparing the correct peptide-specific uncertainty with the same uncertainty values shuffled among samples. AP and SA were hidden from every posterior input. Calibration was evaluated on the fixed held-out test split without test-time scaling. Each posterior model evaluated the same test peptides; the model seed, rather than individual peptides, is the replicate unit.
"""
    legend_path = directory / "figure4_legend.md"
    legend_path.write_text(legend, encoding="utf-8")

    qa = {
        "core_conclusion": "Learned AP predictive scale stratifies held-out error, and preserving its sample identity benefits downstream control.",
        "archetype": "quantitative grid with a hero calibration panel",
        "backend": "Python/matplotlib only",
        "plot_runtime": {
            "python": sys.version,
            "executable": sys.executable,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": mpl.__version__,
        },
        "final_width_inches": 7.2,
        "replicate_unit": "independently trained paired posterior-generator pipeline",
        "n_training_seeds": 3,
        "spread": "sample standard deviation across model seeds",
        "split": "fixed held-out test",
        "test_time_calibration": False,
        "source_data": [str(path.name) for path in inputs[1:]],
        "review_risk": "ap_std is a learned heteroscedastic predictive scale, not a claim of Bayesian or biological uncertainty",
    }
    qa_path = directory / "figure4_QA.json"
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs = [
        base.with_suffix(".svg"), base.with_suffix(".pdf"),
        base.with_suffix(".tiff"), base.with_suffix(".png"),
        legend_path, qa_path,
    ]
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Figure export failed: {path}")
    p.stage_finish(directory, outputs)
    print(f"FIGURE 4: {base.with_suffix('.png')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw Figure 4 in a clean Python process that does not import PyTorch."
    )
    parser.add_argument("mode", choices=("smoke", "full"))
    args = parser.parse_args()
    name = "ap_uncertainty_calibration_multiseed_v1"
    if args.mode == "smoke":
        name += "_smoke"
    root = p.ROOT / "results" / name
    if not (root / "completed.json").is_file():
        raise RuntimeError(f"Evaluation is incomplete: {root}. Run the {args.mode} stage first.")
    p.verify_hashes(p.read_json(root / "completed.json")["outputs"])
    create_figure(root)


if __name__ == "__main__":
    main()
