#!/usr/bin/env python3
"""Create publication-ready figures from the final manuscript result tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="rba-mpl-"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator


POLICY_ORDER = [
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
]
POLICY_LABELS = {
    "no_coop": "Receiver-only",
    "all": "All-object",
    "periodic_3": "Periodic-3",
    "random_30": "Random-30",
    "uncertainty": "Uncertainty",
    "innovation": "Innovation",
    "learned": "RBA-Update",
}
COLORS = {
    "no_coop": "#000000",
    "all": "#CC79A7",
    "periodic_3": "#E69F00",
    "random_30": "#F0E442",
    "uncertainty": "#009E73",
    "innovation": "#56B4E9",
    "learned": "#D55E00",
}
MARKERS = {
    "no_coop": "s",
    "all": "*",
    "periodic_3": "P",
    "random_30": "X",
    "uncertainty": "^",
    "innovation": "v",
    "learned": "D",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "lines.markersize": 5.0,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.28,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def require_columns(table: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(table.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def save_figure(fig: plt.Figure, output: Path, stem: str) -> list[Path]:
    pdf = output / f"{stem}.pdf"
    png = output / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return [pdf, png]


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
    )


def plot_main_tradeoff(main: pd.DataFrame, output: Path) -> list[Path]:
    require_columns(
        main, {"policy", "bitrate_bps", "quality_score", "AMOTA"}, "Table 6"
    )
    by_policy = main.set_index("policy")
    missing = [name for name in POLICY_ORDER if name not in by_policy.index]
    if missing:
        raise ValueError(f"Table 6 is missing policies: {missing}")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    for ax, metric, ylabel in (
        (axes[0], "quality_score", r"Diagnostic quality $Q$"),
        (axes[1], "AMOTA", "AMOTA (%)"),
    ):
        for policy in POLICY_ORDER:
            row = by_policy.loc[policy]
            ax.scatter(
                float(row["bitrate_bps"]),
                float(row[metric]),
                s=58 if policy in {"all", "learned"} else 42,
                marker=MARKERS[policy],
                color=COLORS[policy],
                edgecolor="black" if policy == "random_30" else "white",
                linewidth=0.45,
                zorder=3,
                label=POLICY_LABELS[policy],
            )
        ax.set_xscale("symlog", linthresh=10.0, linscale=0.8, base=10)
        ticks = [0, 10, 50, 100, 500, 2000]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0", "10", "50", "100", "500", "2000"])
        ax.set_xlabel("Payload bitrate (bit/s; symlog scale)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major")
        ax.margins(y=0.13)
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handletextpad=0.35,
        columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.27, wspace=0.30)
    return save_figure(fig, output, "fig1_main_quality_resource_tradeoff")


def plot_matched_budget(
    curves: pd.DataFrame, selected: pd.DataFrame, main: pd.DataFrame, output: Path
) -> list[Path]:
    require_columns(
        curves, {"family", "bitrate_bps", "quality_score"}, "matched curves"
    )
    require_columns(
        selected, {"family", "bitrate_bps", "quality_score"}, "matched selection"
    )
    learned = main.loc[main["policy"].eq("learned")]
    if len(learned) != 1:
        raise ValueError("Table 6 must contain exactly one learned result.")
    learned = learned.iloc[0]
    families = ["learned", "uncertainty", "innovation", "random", "periodic"]
    family_policy = {
        "learned": "learned",
        "uncertainty": "uncertainty",
        "innovation": "innovation",
        "random": "random_30",
        "periodic": "periodic_3",
    }
    family_labels = {
        "learned": "RBA-Update",
        "uncertainty": "Uncertainty",
        "innovation": "Innovation",
        "random": "Random",
        "periodic": "Periodic",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2))
    for ax in axes:
        for family in families:
            data = curves[curves["family"].eq(family)].sort_values("bitrate_bps")
            if data.empty:
                raise ValueError(f"Matched curves are missing family {family}.")
            policy = family_policy[family]
            ax.plot(
                data["bitrate_bps"],
                data["quality_score"],
                color=COLORS[policy],
                marker=MARKERS[policy],
                markevery=max(1, len(data) // 5),
                linewidth=2.0 if family == "learned" else 1.15,
                alpha=1.0 if family == "learned" else 0.82,
                label=family_labels[family],
            )
        ax.grid(True)
        ax.set_xlabel("Payload bitrate (bit/s)")
        ax.set_ylabel(r"Diagnostic quality $Q$")

    axes[0].set_xscale("log")
    axes[0].set_xlim(8, 2500)
    axes[0].set_ylim(0.452, 0.484)
    axes[0].set_title("Full operating curves")

    axes[1].set_xlim(90, 205)
    axes[1].set_ylim(0.452, 0.4825)
    axes[1].set_title("Nearest-bitrate comparison")
    axes[1].axvline(
        float(learned["bitrate_bps"]),
        color="#777777",
        linestyle=":",
        linewidth=0.9,
        zorder=1,
    )
    axes[1].scatter(
        float(learned["bitrate_bps"]),
        float(learned["quality_score"]),
        color=COLORS["learned"],
        marker=MARKERS["learned"],
        s=74,
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
    )
    for row in selected.itertuples(index=False):
        policy = family_policy[str(row.family)]
        axes[1].scatter(
            float(row.bitrate_bps),
            float(row.quality_score),
            color=COLORS[policy],
            marker="*",
            s=78,
            edgecolor="black",
            linewidth=0.45,
            zorder=5,
        )
    axes[1].text(
        0.98,
        0.04,
        "Stars: selected baselines\nDiamond: locked RBA point",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=6.7,
        color="#333333",
    )
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
        handletextpad=0.35,
        columnspacing=1.05,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.24, wspace=0.29)
    return save_figure(fig, output, "fig2_matched_budget_operating_curves")


def _annotate_heatmap(
    ax: plt.Axes, values: np.ndarray, image, formatter
) -> None:
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = float(values[row, col])
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            color = "black" if luminance > 0.55 else "white"
            ax.text(
                col,
                row,
                formatter(value),
                ha="center",
                va="center",
                fontsize=7.0,
                color=color,
            )


def plot_channel_heatmap(channel: pd.DataFrame, output: Path) -> list[Path]:
    require_columns(
        channel,
        {"policy", "delay_ms", "p_loss", "quality_score", "delivery_rate"},
        "channel sweep",
    )
    learned = channel[channel["policy"].eq("learned")].copy()
    quality = learned.pivot(
        index="delay_ms", columns="p_loss", values="quality_score"
    ).sort_index()
    delivery = learned.pivot(
        index="delay_ms", columns="p_loss", values="delivery_rate"
    ).sort_index()
    if quality.isna().any().any() or delivery.isna().any().any():
        raise ValueError("Learned channel sweep is not a complete delay/loss grid.")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    q_values = quality.to_numpy(dtype=float)
    d_values = delivery.to_numpy(dtype=float)
    q_image = axes[0].imshow(q_values, aspect="auto", cmap="viridis")
    d_image = axes[1].imshow(d_values, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
    _annotate_heatmap(axes[0], q_values, q_image, lambda value: f"{value:.3f}")
    _annotate_heatmap(
        axes[1], d_values, d_image, lambda value: f"{100 * value:.1f}%"
    )

    for ax in axes:
        ax.set_xticks(np.arange(len(quality.columns)))
        ax.set_xticklabels([f"{value:g}" for value in quality.columns])
        ax.set_yticks(np.arange(len(quality.index)))
        ax.set_yticklabels([f"{value:g}" for value in quality.index])
        ax.set_xlabel("Packet-loss probability")
        ax.set_ylabel("Delay (ms)")
        # The line falls between 100 and 300 ms, bracketing the locked 120-ms deadline.
        ax.axhline(1.5, color="white", linestyle="--", linewidth=1.0)
    axes[0].set_title(r"Quality $Q$")
    axes[1].set_title("On-time delivery rate")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    fig.colorbar(q_image, ax=axes[0], fraction=0.045, pad=0.03)
    dbar = fig.colorbar(d_image, ax=axes[1], fraction=0.045, pad=0.03)
    dbar.set_label("Rate", rotation=90)
    fig.text(
        0.5,
        0.015,
        "Dashed boundary: delays above the locked 120-ms deadline",
        ha="center",
        fontsize=7.0,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.20, wspace=0.31)
    return save_figure(fig, output, "fig3_channel_robustness")


def _forest_panel(
    ax: plt.Axes,
    rows: pd.DataFrame,
    labels: dict[str, str],
    direction: str,
) -> None:
    rows = rows[rows["metric"].eq("quality_score")].copy()
    rows["delta"] = -rows["mean_difference"].astype(float)
    rows["low"] = -rows["ci_high"].astype(float)
    rows["high"] = -rows["ci_low"].astype(float)
    rows["label"] = rows["variant"].map(labels)
    if rows["label"].isna().any():
        raise ValueError("Forest plot contains an unknown variant label.")
    y = np.arange(len(rows))[::-1]
    for index, (_, row) in enumerate(rows.iterrows()):
        yi = y[index]
        if row["low"] > 0.0:
            color = "#009E73"
        elif row["high"] < 0.0:
            color = "#D55E00"
        else:
            color = "#666666"
        xerr = np.array([[row["delta"] - row["low"]], [row["high"] - row["delta"]]])
        ax.errorbar(
            row["delta"],
            yi,
            xerr=xerr,
            fmt="o",
            color=color,
            ecolor=color,
            capsize=2.5,
            markersize=5.0,
            linewidth=1.35,
            zorder=3,
        )
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(rows["label"])
    ax.set_xlabel(direction)
    ax.grid(True, axis="x")
    ax.margins(x=0.08, y=0.22)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if abs(value) < 5e-7 else f"{value:.3f}")
    )


def plot_confidence_intervals(
    matched_ci: pd.DataFrame, ablation_ci: pd.DataFrame, output: Path
) -> list[Path]:
    required = {"variant", "metric", "mean_difference", "ci_low", "ci_high"}
    require_columns(matched_ci, required, "matched bootstrap")
    require_columns(ablation_ci, required, "ablation bootstrap")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2))
    _forest_panel(
        axes[0],
        matched_ci,
        {
            "uncertainty": "Uncertainty",
            "innovation": "Innovation",
            "random": "Random",
            "periodic": "Periodic",
        },
        r"$\Delta Q$: RBA $-$ baseline",
    )
    _forest_panel(
        axes[1],
        ablation_ci,
        {
            "without_receiver_belief": "Without receiver belief",
            "without_innovation_nis": "Without innovation/NIS",
            "sender_confidence_only": "Sender confidence only",
            "without_channel_features": "Without channel features",
        },
        r"$\Delta Q$: full $-$ ablation",
    )
    axes[0].set_title("Matched-bitrate baselines")
    axes[1].set_title("Feature ablations")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    fig.text(
        0.5,
        0.01,
        "Points show sequence means; bars show paired-bootstrap 95% confidence intervals",
        ha="center",
        fontsize=7.0,
    )
    fig.subplots_adjust(left=0.17, right=0.99, top=0.88, bottom=0.21, wspace=0.72)
    return save_figure(fig, output, "fig4_paired_bootstrap_confidence_intervals")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_support_files(
    manuscript: Path, output: Path, input_paths: dict[str, Path], figures: list[Path]
) -> None:
    captions = """# Suggested manuscript figures and captions

## Figure 1 — main text, immediately after Table 6

**Tracking-quality and communication operating points on the held-out
official-validation sequences.** (a) The diagnostic quality score
`Q = Recall - 0.05 RMSEp` and (b) public-AB3DMOT-compatible AMOTA are plotted
against payload bitrate. RBA-Update transmits 93.46% fewer payload bits than
All-object and retains 86.74% of its Q gain over Receiver-only. Its AMOTA is
slightly below Receiver-only, so the figure does not support an AMOTA
non-inferiority claim. The horizontal axis uses a symmetric-log scale to retain
the zero-bitrate Receiver-only point.

Files: `fig1_main_quality_resource_tradeoff.pdf` and `.png`.

## Figure 2 — main text, matched-budget subsection

**Quality-bitrate operating curves and nearest-bitrate comparison.** (a) Full
operating curves for the learned and rule-based policies. (b) Enlargement near
the locked RBA operating point; stars identify baseline points chosen only by
nearest observed bitrate, without using test quality. RBA has a positive
sequence-level quality confidence interval against Random and Periodic, but not
against Uncertainty or Innovation.

Files: `fig2_matched_budget_operating_curves.pdf` and `.png`.

## Figure 3 — main text, channel-results subsection

**RBA-Update under packet loss and delay.** Cells report diagnostic Q and
on-time delivery rate. Delays of 0 and 100 ms satisfy the locked 120-ms
deadline. At 300 ms and above every packet misses the deadline, delivery falls
to zero, and Q returns to the Receiver-only value. This is a deadline/loss
replay result, not evidence of a physical-layer or channel-aware utility model.

Files: `fig3_channel_robustness.pdf` and `.png`.

## Figure 4 — main text if space permits; otherwise supplementary material

**Paired sequence-bootstrap quality differences.** Points are mean differences
and bars are 95% confidence intervals over nine held-out sequences with 2,000
bootstrap resamples. Panel (a) uses RBA minus matched-bitrate baseline; panel
(b) uses full model minus ablation. Intervals crossing zero are inconclusive.
The without-innovation/NIS ablation is significantly better than the full model
on Q and must not be presented as confirming the proposed feature contribution.

Files: `fig4_paired_bootstrap_confidence_intervals.pdf` and `.png`.
"""
    (output / "FIGURE_CAPTIONS.md").write_text(captions, encoding="utf-8")
    manifest = {
        "checkpoint": "MANUSCRIPT_FIGURES",
        "source_directory": str(manuscript.resolve()),
        "inputs_sha256": {name: sha256(path) for name, path in input_paths.items()},
        "outputs": [path.name for path in figures],
        "formats": {"paper": "PDF vector", "preview": "PNG 300 dpi"},
        "interpretation_source": "FINAL_AUDIT.md",
    }
    (output / "FIGURE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manuscript = args.manuscript_dir.resolve()
    output = (args.output or manuscript / "figures").resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_style()

    input_paths = {
        "table6": manuscript / "Table6_main_results.csv",
        "matched_curves": manuscript / "matched_budget_curves.csv",
        "matched_tracking": manuscript / "matched_budget_tracking.csv",
        "matched_bootstrap": manuscript / "matched_budget_paired_bootstrap.csv",
        "ablation_bootstrap": manuscript / "ablation_paired_bootstrap.csv",
        "channel": manuscript / "channel_all_policy.csv",
    }
    missing = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing manuscript inputs: {missing}")

    tables = {name: pd.read_csv(path) for name, path in input_paths.items()}
    figures: list[Path] = []
    figures.extend(plot_main_tradeoff(tables["table6"], output))
    figures.extend(
        plot_matched_budget(
            tables["matched_curves"],
            tables["matched_tracking"],
            tables["table6"],
            output,
        )
    )
    figures.extend(plot_channel_heatmap(tables["channel"], output))
    figures.extend(
        plot_confidence_intervals(
            tables["matched_bootstrap"], tables["ablation_bootstrap"], output
        )
    )
    write_support_files(manuscript, output, input_paths, figures)
    print(output)


if __name__ == "__main__":
    main()
