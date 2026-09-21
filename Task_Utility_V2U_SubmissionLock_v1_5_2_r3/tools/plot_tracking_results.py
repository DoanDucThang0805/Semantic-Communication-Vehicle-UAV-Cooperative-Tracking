#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="rba-mpl-"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DISPLAY_METRICS = ["AMOTA", "AMOTP", "sAMOTA", "MOTA", "MOTP", "MT", "ML"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics_path = args.tracking_dir / "CP7_tracking_metrics.csv"
    protocol_path = args.tracking_dir / "CP7_tracking_report.json"
    metrics = pd.read_csv(metrics_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    figures = args.tracking_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for offset, name in zip((-width, 0.0, width), ("AMOTA", "sAMOTA", "MOTA")):
        ax.bar(x + offset, metrics[name], width, label=name)
    ax.set_xticks(x, metrics["policy"], rotation=25, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_title("V2U4Real vehicle tracking accuracy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "tracking_accuracy.pdf")
    fig.savefig(figures / "tracking_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.scatter(metrics["AMOTA"], metrics["MOTP"], s=60)
    for row in metrics.itertuples():
        ax.annotate(
            row.policy,
            (row.AMOTA, row.MOTP),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("AMOTA (%)")
    ax.set_ylabel("MOTP / mean matched 3D IoU (%)")
    ax.set_title("Tracking accuracy-precision operating points")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "tracking_amota_motp.pdf")
    fig.savefig(figures / "tracking_amota_motp.png", dpi=180)
    plt.close(fig)

    header = "| Policy | " + " | ".join(DISPLAY_METRICS) + " | IDS | FRAG |\n"
    separator = "|---|" + "---:|" * (len(DISPLAY_METRICS) + 2) + "\n"
    rows = []
    for row in metrics.itertuples(index=False):
        values = [f"{getattr(row, name):.2f}" for name in DISPLAY_METRICS]
        rows.append(
            "| " + row.policy + " | " + " | ".join(values)
            + f" | {int(row.IDS)} | {int(row.FRAG)} |\n"
        )
    note = protocol["comparability_note"]
    report = (
        "# V2U4Real/AB3DMOT tracking evaluation\n\n"
        f"- Protocol: `{protocol['protocol']}`\n"
        f"- Evaluation split: `{protocol['evaluation_split']}`\n"
        f"- Sequences/frames: {protocol['n_test_sequences']} / {protocol['n_test_frames']}\n"
        "- Class: vehicle (`car` + `truck`)\n"
        "- Association: Hungarian, oriented 3D IoU >= 0.25\n"
        "- AMOTA/AMOTP/sAMOTA: normalized over 40 non-zero recall slots; "
        "unreachable slots contribute zero\n"
        "- All displayed tracking metrics are percentages except IDS/FRAG.\n\n"
        "## Results\n\n"
        + header
        + separator
        + "".join(rows)
        + "\n## Interpretation boundary\n\n"
        + note
        + "\n"
    )
    (args.tracking_dir / "TRACKING_REPORT.md").write_text(report, encoding="utf-8")
    print(args.tracking_dir / "TRACKING_REPORT.md")


if __name__ == "__main__":
    main()
