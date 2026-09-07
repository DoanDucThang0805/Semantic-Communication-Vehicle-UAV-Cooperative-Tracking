#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for D1/D2 diagnostics.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.output / "base_fixture"
    diag = args.output / "diagnostics"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/run_task_utility_fixture.py"),
            "--output", str(base),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/run_d1_d2_diagnostics.py"),
            "--config", str(base / "fixture_config.yaml"),
            "--observations", str(base / "observations.csv"),
            "--ground-truth", str(base / "ground_truth.csv"),
            "--base-run", str(base / "run"),
            "--output", str(diag),
            "--resume",
        ],
        check=True,
    )
    marker = diag / "DIAGNOSTICS_COMPLETE.json"
    if not marker.exists():
        raise RuntimeError("D1/D2 fixture did not create DIAGNOSTICS_COMPLETE.json")
    print(f"D1/D2 fixture PASS: {diag}")


if __name__ == "__main__":
    main()
