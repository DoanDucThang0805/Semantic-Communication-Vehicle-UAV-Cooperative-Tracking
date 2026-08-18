#!/usr/bin/env python3
"""Export per-agent detections from a pretrained V2U4Real late-fusion model.

The official late-fusion pipeline evaluates the shared detector separately for
each CAV and fuses boxes only in post-processing. This script performs singleton
post-processing for each branch and saves its boxes before cross-agent fusion.
Both branches are already represented in agent-1 ego coordinates by the
official LateFusionDataset.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value)
    temporary.replace(path)


def frame_key(dataset, index: int) -> tuple[str, str]:
    scenario_index = 0
    for i, end in enumerate(dataset.len_record):
        if index < end:
            scenario_index = i
            break
    start = 0 if scenario_index == 0 else dataset.len_record[scenario_index - 1]
    local_index = index - start
    scenario_database = dataset.scenario_database[scenario_index]
    timestamp = dataset.return_timestamp_key(scenario_database, local_index)
    return dataset.get_scenario_name(index), str(timestamp)


def tensor_numpy(tensor) -> np.ndarray:
    if tensor is None:
        return np.empty((0,), dtype=np.float32)
    return tensor.detach().cpu().numpy()


def load_existing(index_path: Path) -> dict[int, dict]:
    if not index_path.exists():
        return {}
    table = pd.read_csv(index_path)
    return {
        int(row.global_index): row._asdict()
        for row in table.itertuples(index=False)
    }


def load_reusable(cache: Path | None) -> dict[tuple[str, str], dict]:
    if cache is None:
        return {}
    index_path = cache / "export_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(index_path)
    table = pd.read_csv(
        index_path, dtype={"sequence_id": str, "timestamp": str}
    )
    if table.duplicated(["sequence_id", "timestamp"]).any():
        raise ValueError("Reusable cache has duplicate sequence/timestamp keys.")
    return {
        (str(row.sequence_id), str(row.timestamp)): row._asdict()
        for row in table.itertuples(index=False)
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2u4real-repo", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True,
                   help="One official split or symlink view.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--max-gpu-temp-c", type=int, default=85)
    p.add_argument("--cooldown-seconds", type=float, default=20.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--reuse-cache",
        type=Path,
        help="Reuse a compatible detector cache by sequence/timestamp key.",
    )
    args = p.parse_args()

    repo = args.v2u4real_repo.resolve()
    if not (repo / "opencood").is_dir():
        raise FileNotFoundError(f"Official opencood package not found: {repo}")
    sys.path.insert(0, str(repo))
    import torch
    from torch.utils.data import DataLoader
    # V2U4Real still calls matplotlib.cm.get_cmap, which was removed in
    # Matplotlib 3.11. Keep the compatibility local to this exporter instead
    # of modifying the checked-out official repository.
    import matplotlib
    import matplotlib.cm as mpl_cm
    if not hasattr(mpl_cm, "get_cmap"):
        mpl_cm.get_cmap = matplotlib.colormaps.get_cmap
    import opencood.hypes_yaml.yaml_utils as yaml_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.tools import train_utils

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cpu":
        print("WARNING: official SpConv PointPillar is normally evaluated on CUDA.")

    opt = argparse.Namespace(model_dir=str(args.model_dir))
    hypes = yaml_utils.load_yaml(None, opt)
    hypes["validate_dir"] = str(args.dataset_dir.resolve())
    hypes["test_dir"] = str(args.dataset_dir.resolve())
    hypes.setdefault("wild_setting", {})["async"] = False
    hypes["wild_setting"]["loc_err"] = False
    if "fusion" not in hypes or "late" not in str(
        hypes["fusion"].get("core_method", "")
    ).lower():
        raise ValueError("The checkpoint config is not a late-fusion dataset.")

    dataset = build_dataset(hypes, visualize=False, train=False, mode="test")
    args.output.mkdir(parents=True, exist_ok=True)
    for agent in ("agent1", "agent2"):
        (args.output / agent).mkdir(exist_ok=True)
    index_path = args.output / "export_index.csv"
    existing = {} if args.no_resume else load_existing(index_path)
    reusable = load_reusable(args.reuse_cache)
    records = dict(existing)
    processed_now = 0
    reused_now = 0
    started = time.perf_counter()
    limit = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    start_index = 0
    while start_index < limit:
        paths = [
            args.output / agent / f"{start_index:06d}_pred.npy"
            for agent in ("agent1", "agent2")
        ] + [
            args.output / agent / f"{start_index:06d}_score.npy"
            for agent in ("agent1", "agent2")
        ]
        if start_index not in existing or not all(path.exists() for path in paths):
            break
        start_index += 1
    if start_index:
        print(f"resume_start_index={start_index}")
    loader_kwargs = {
        "batch_size": 1,
        "num_workers": args.num_workers,
        "collate_fn": dataset.collate_batch_test,
        "sampler": range(start_index, limit),
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs.update({"prefetch_factor": 1, "persistent_workers": True})
    loader = DataLoader(dataset, **loader_kwargs)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(str(args.model_dir), model)
    model.to(device)
    model.eval()

    def write_checkpoint() -> None:
        table = pd.DataFrame([records[key] for key in sorted(records)])
        table.to_csv(index_path, index=False)
        report = {
            "checkpoint": "CP2_DETECTION_CACHE",
            "model_dir": str(args.model_dir.resolve()),
            "dataset_dir": str(args.dataset_dir.resolve()),
            "detector_scope": "per_agent_shared_weights_pre_fusion",
            "coordinate_frame": "agent1_ego",
            "async_disabled_during_detection": True,
            "n_cached_frames": len(records),
            "n_dataset_frames": len(dataset),
            "device": str(device),
            "amp": bool(args.amp),
            "resume_enabled": not args.no_resume,
            "reuse_cache": (
                str(args.reuse_cache.resolve())
                if args.reuse_cache is not None else None
            ),
            "n_reused_current_run": reused_now,
            "elapsed_seconds_current_run": time.perf_counter() - started,
        }
        if device.type == "cuda":
            report["peak_cuda_memory_mib"] = (
                torch.cuda.max_memory_allocated() / 2**20
            )
        (args.output / "CP2_cache_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        if device.type == "cuda":
            # SpConv can leave a large CUDA cache behind for variable-sized
            # point clouds. Release unused blocks at checkpoints and pause if
            # the board is thermally saturated during long full runs.
            torch.cuda.empty_cache()
            while True:
                try:
                    temperature = int(
                        subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-gpu=temperature.gpu",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                        ).strip().splitlines()[0]
                    )
                except (OSError, ValueError, subprocess.SubprocessError):
                    break
                if temperature <= args.max_gpu_temp_c:
                    break
                print(
                    f"cooldown: gpu_temperature={temperature}C "
                    f"> {args.max_gpu_temp_c}C"
                )
                time.sleep(args.cooldown_seconds)

    with torch.no_grad():
        for global_index, batch_data in enumerate(loader, start=start_index):
            if global_index >= limit:
                break
            paths = [
                args.output / agent / f"{global_index:06d}_pred.npy"
                for agent in ("agent1", "agent2")
            ] + [
                args.output / agent / f"{global_index:06d}_score.npy"
                for agent in ("agent1", "agent2")
            ]
            if global_index in existing and all(path.exists() for path in paths):
                continue
            sequence, timestamp = frame_key(dataset, global_index)
            reuse_record = reusable.get((str(sequence), str(timestamp)))
            if reuse_record is not None:
                reuse_index = int(reuse_record["global_index"])
                reuse_paths = [
                    args.reuse_cache / agent / f"{reuse_index:06d}_pred.npy"
                    for agent in ("agent1", "agent2")
                ] + [
                    args.reuse_cache / agent / f"{reuse_index:06d}_score.npy"
                    for agent in ("agent1", "agent2")
                ]
                if not all(path.is_file() for path in reuse_paths):
                    raise FileNotFoundError(
                        f"Reusable cache is incomplete for {sequence}/{timestamp}"
                    )
                for source, destination in zip(reuse_paths, paths):
                    shutil.copy2(source, destination)
                records[global_index] = {
                    "global_index": global_index,
                    "sequence_id": sequence,
                    "timestamp": timestamp,
                    "agent1_detections": int(
                        reuse_record["agent1_detections"]
                    ),
                    "agent2_detections": int(
                        reuse_record["agent2_detections"]
                    ),
                    "coordinate_frame": "agent1_ego",
                    "detector_scope": "per_agent_shared_weights_pre_fusion",
                }
                processed_now += 1
                reused_now += 1
                if processed_now % args.checkpoint_every == 0:
                    write_checkpoint()
                    print(f"cached={len(records)}/{limit}")
                continue
            batch_data = train_utils.to_device(batch_data, device)
            per_agent_counts = {"agent1": 0, "agent2": 0}
            exported_agents: set[str] = set()
            for cav_id, cav_content in batch_data.items():
                agent_name = "agent1" if cav_id == "ego" else "agent2"
                exported_agents.add(agent_name)
                autocast_enabled = args.amp and device.type == "cuda"
                with torch.autocast(
                    device_type=device.type,
                    enabled=autocast_enabled,
                    dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                ):
                    raw_output = model(cav_content)
                    boxes, scores = dataset.post_processor.post_process(
                        {cav_id: cav_content}, {cav_id: raw_output}
                    )
                box_array = (
                    np.empty((0, 8, 3), dtype=np.float32)
                    if boxes is None else tensor_numpy(boxes).astype(np.float32)
                )
                score_array = (
                    np.empty((0,), dtype=np.float32)
                    if scores is None else tensor_numpy(scores).astype(np.float32)
                )
                atomic_save_npy(
                    args.output / agent_name / f"{global_index:06d}_pred.npy",
                    box_array,
                )
                atomic_save_npy(
                    args.output / agent_name / f"{global_index:06d}_score.npy",
                    score_array,
                )
                per_agent_counts[agent_name] = int(len(score_array))
            # Preserve a complete two-agent cache if a source frame is absent:
            # empty arrays mean "no observation", while a missing file means
            # "export interrupted".
            for agent_name in ("agent1", "agent2"):
                if agent_name in exported_agents:
                    continue
                atomic_save_npy(
                    args.output / agent_name / f"{global_index:06d}_pred.npy",
                    np.empty((0, 8, 3), dtype=np.float32),
                )
                atomic_save_npy(
                    args.output / agent_name / f"{global_index:06d}_score.npy",
                    np.empty((0,), dtype=np.float32),
                )
            records[global_index] = {
                "global_index": global_index,
                "sequence_id": sequence,
                "timestamp": timestamp,
                "agent1_detections": per_agent_counts["agent1"],
                "agent2_detections": per_agent_counts["agent2"],
                "coordinate_frame": "agent1_ego",
                "detector_scope": "per_agent_shared_weights_pre_fusion",
            }
            processed_now += 1
            if processed_now % args.checkpoint_every == 0:
                write_checkpoint()
                print(f"cached={len(records)}/{limit}")
    write_checkpoint()
    print(args.output)


if __name__ == "__main__":
    main()
