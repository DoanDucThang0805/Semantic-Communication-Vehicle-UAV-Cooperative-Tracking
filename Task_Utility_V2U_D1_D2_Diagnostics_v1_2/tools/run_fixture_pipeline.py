#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = args.output / "fixture_dataset"
    canonical = args.output / "CP2_canonical"
    experiment = args.output / "CP4_CP7"
    run(str(root / "tools/make_fixture.py"), "--output", str(data))
    run(str(root / "tools/audit_v2u4real.py"), "--dataset-root", str(data), "--split", "val", "--output", str(args.output / "CP1_audit"))
    run(str(root / "tools/convert_v2u4real.py"), "--dataset-root", str(data), "--split", "val", "--lidar", "ouster", "--mode", "annotation_proxy", "--output", str(canonical))
    cfg = yaml.safe_load(
        (root / "configs/resource_optimized.yaml").read_text(encoding="utf-8")
    )
    cfg["data_mode"] = "annotation_proxy"
    cfg["utility_model"]["min_samples_leaf"] = 2
    fixture_cfg = args.output / "fixture_config.yaml"
    fixture_cfg.parent.mkdir(parents=True, exist_ok=True)
    fixture_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    run(str(root / "tools/run_experiment.py"), "--config", str(fixture_cfg), "--observations", str(canonical / "observations.csv"), "--ground-truth", str(canonical / "ground_truth.csv"), "--data-mode", "annotation_proxy", "--output", str(experiment))
    run(str(root / "tools/plot_results.py"), "--experiment", str(experiment))
    print(f"Fixture pipeline completed: {args.output}")


if __name__ == "__main__":
    main()
