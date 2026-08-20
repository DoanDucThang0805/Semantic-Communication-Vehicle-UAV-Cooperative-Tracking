#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">"]
LINESTYLES = ["-", "--", "-.", ":"]


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    frontier = pd.read_csv(args.experiment / "CP6_tracking_statistics/CP6_frontier.csv")
    ci = pd.read_csv(args.experiment / "CP6_tracking_statistics/CP6_paired_bootstrap.csv")
    frontier_ci_path = args.experiment / "CP6_tracking_statistics/CP6_frontier_bootstrap.csv"
    frontier_ci = pd.read_csv(frontier_ci_path) if frontier_ci_path.exists() else pd.DataFrame()
    validity = pd.read_csv(args.experiment / "CP4_models/CP4_utility_validity.csv")
    calibration_path = args.experiment / "CP4_models/CP4_utility_calibration.csv"
    calibration = pd.read_csv(calibration_path) if calibration_path.exists() else pd.DataFrame()
    gates_path = args.experiment / "CP8_paper_csv/CP8_gates.json"
    if gates_path.exists():
        primary_rate = float(json.loads(gates_path.read_text(encoding="utf-8"))["primary_rate_bps"])
    else:
        primary_rate = 140.0

    rank = frontier[frontier.rate_bps_target.notna()].copy()
    policies = [
        "tu_update", "legacy_position", "uncertainty", "innovation", "confidence",
        "kld", "ecd", "random", "periodic",
    ]
    extremes = frontier[frontier.rate_bps_target.isna()]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharex=True)
    for ax, metric in zip(axes, ("AMOTA", "MOTA")):
        for index, policy in enumerate(policies):
            part = rank[rank.policy == policy].sort_values("bitrate_bps")
            if part.empty:
                continue
            ax.plot(
                part["bitrate_bps"], part[metric],
                marker=MARKERS[index % len(MARKERS)],
                linestyle=LINESTYLES[index % len(LINESTYLES)],
                linewidth=1.1, markersize=4.0, label=policy,
            )
        for _, row in extremes.iterrows():
            ax.scatter(
                [row.bitrate_bps], [row[metric]], marker="*", s=60,
                label=row.policy,
            )
        ax.set_xscale("symlog", linthresh=10.0)
        ax.set_xlabel("Semantic payload rate (bit/s)")
        ax.set_ylabel(metric)
        ax.grid(True, linewidth=0.4, alpha=0.4)
    axes[0].legend(fontsize=7, ncol=2)
    save(fig, args.output / "fig_task_utility_tracking_frontier")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    x = np.arange(len(validity))
    ax.bar(x - 0.18, validity["spearman_vs_task_utility"].fillna(0), width=0.36, label="Spearman")
    ax.bar(x + 0.18, validity["auroc_beneficial_task"].fillna(0), width=0.36, label="AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels(validity["value_function"], rotation=35, ha="right")
    ax.set_ylabel("Validation score")
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    ax.legend(fontsize=8)
    save(fig, args.output / "fig_utility_validity")

    if not calibration.empty:
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        ax.plot(
            calibration["mean_prediction"],
            calibration["mean_observed_utility"],
            marker="o", linewidth=1.1, label="validation bins",
        )
        lo = float(min(calibration["mean_prediction"].min(), calibration["mean_observed_utility"].min()))
        hi = float(max(calibration["mean_prediction"].max(), calibration["mean_observed_utility"].max()))
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=0.8, label="ideal")
        ax.set_xlabel("Mean predicted task utility")
        ax.set_ylabel("Mean observed counterfactual utility")
        ax.grid(True, linewidth=0.4, alpha=0.4)
        ax.legend(fontsize=8)
        save(fig, args.output / "fig_utility_calibration")

    if not frontier_ci.empty:
        part = frontier_ci[frontier_ci.metric == "normalized_frontier_AMOTA"].sort_values("mean_difference")
        if not part.empty:
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            y = np.arange(len(part))
            means = part["mean_difference"].to_numpy(dtype=float)
            low = means - part["ci_low"].to_numpy(dtype=float)
            high = part["ci_high"].to_numpy(dtype=float) - means
            ax.errorbar(means, y, xerr=np.vstack([low, high]), fmt="o", capsize=3)
            ax.axvline(0.0, linewidth=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(part["baseline"])
            ax.set_xlabel("Normalized frontier AMOTA: TU-Update - baseline")
            ax.grid(True, axis="x", linewidth=0.4, alpha=0.4)
            save(fig, args.output / "fig_frontier_paired_ci")

    if not ci.empty:
        primary = ci[(ci.metric == "AMOTA")].copy()
        rates = sorted(primary.rate_bps_target.unique())
        if rates:
            rate = min(rates, key=lambda value: abs(value - primary_rate))
            part = primary[np.isclose(primary.rate_bps_target, rate)].sort_values("mean_difference")
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            y = np.arange(len(part))
            means = part["mean_difference"].to_numpy(dtype=float)
            low = means - part["ci_low"].to_numpy(dtype=float)
            high = part["ci_high"].to_numpy(dtype=float) - means
            ax.errorbar(means, y, xerr=np.vstack([low, high]), fmt="o", capsize=3)
            ax.axvline(0.0, linewidth=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(part["baseline"])
            ax.set_xlabel("AMOTA difference: TU-Update - baseline")
            ax.grid(True, axis="x", linewidth=0.4, alpha=0.4)
            save(fig, args.output / "fig_primary_paired_ci")

    channel_path = args.experiment / "CP7_channel_robustness/CP7_channel_robustness.csv"
    if channel_path.exists():
        try:
            channel = pd.read_csv(channel_path)
        except pd.errors.EmptyDataError:
            channel = pd.DataFrame()
        if not channel.empty:
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            for index, (loss, part) in enumerate(channel.groupby("p_loss")):
                part = part.sort_values("delay_ms")
                ax.plot(part.delay_ms, part.AMOTA, marker=MARKERS[index], label=f"loss={loss:g}")
            ax.axvline(120.0, linestyle="--", linewidth=0.8, label="deadline")
            ax.set_xlabel("Packet delay (ms)")
            ax.set_ylabel("AMOTA")
            ax.grid(True, linewidth=0.4, alpha=0.4)
            ax.legend(fontsize=8)
            save(fig, args.output / "fig_channel_robustness")

    print(args.output)


if __name__ == "__main__":
    main()
