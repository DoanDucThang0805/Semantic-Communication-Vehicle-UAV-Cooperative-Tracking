#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="rba-mpl-"))
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    args = p.parse_args()
    summary = pd.read_csv(args.experiment / "CP6_policy_summary.csv")
    figures = args.experiment / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter(summary["bitrate_bps"], summary["quality_score"], s=55)
    for row in summary.itertuples():
        ax.annotate(row.policy, (row.bitrate_bps, row.quality_score), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    ax.set(xlabel="Bitrate (bit/s)", ylabel="Quality = recall - 0.05 RMSE",
           title="Quality-bandwidth operating points")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "quality_bandwidth.pdf")
    fig.savefig(figures / "quality_bandwidth.png", dpi=180)
    plt.close(fig)

    sweep_path = args.experiment / "CP6_channel_sweep.csv"
    if sweep_path.exists() and sweep_path.stat().st_size > 1:
        sweep = pd.read_csv(sweep_path)
        if not sweep.empty:
            pivot = sweep.pivot(
                index="delay_ms", columns="p_loss", values="quality_score"
            )
            fig, ax = plt.subplots(figsize=(6.2, 4.0))
            for loss in pivot.columns:
                ax.plot(pivot.index, pivot[loss], marker="o", label=f"loss={loss:g}")
            ax.set(
                xlabel="Delay (ms)", ylabel="Quality",
                title="Learned policy channel sweep",
            )
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures / "channel_sweep.pdf")
            fig.savefig(figures / "channel_sweep.png", dpi=180)
            plt.close(fig)
    print(figures)


if __name__ == "__main__":
    main()
