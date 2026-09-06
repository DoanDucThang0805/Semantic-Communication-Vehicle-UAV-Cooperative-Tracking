from __future__ import annotations

import hashlib
import json
import math
import shutil
import tarfile
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
try:
    import zstandard as zstd
except ImportError:  # portable fallback; requirements-lite still recommends zstandard
    zstd = None

from .geometry import pose_to_pose, transform_center_yaw
from .schema import GT_COLUMNS, OBS_COLUMNS, validate_tables


def safe_extract_archive(
    archive: Path,
    output_root: Path,
    ouster_only: bool = False,
    remote_path: str | None = None,
) -> dict:
    """Safely stream-extract one scene-agent archive.

    ``ouster_only`` retains OS-128 point clouds and their YAML metadata. Camera,
    Ruby, and M1 payloads are skipped, so extracted storage is reduced even
    though the compressed archive still has to be downloaded.
    """
    source_key = str(remote_path) if remote_path is not None else archive.as_posix()
    source = Path(source_key)
    split = source.parent.name if source.parent.name in {"train", "val", "test"} else archive.parent.name
    stem = source.name.removesuffix(".tar.zst")
    if "__agent-" not in stem:
        raise ValueError(f"Unexpected archive name: {source.name}")
    scene, agent = stem.rsplit("__agent-", 1)
    if split not in {"train", "val", "test"} or agent not in {"1", "2"}:
        raise ValueError(
            f"Unexpected archive key/path: remote_path={remote_path!r}, local={archive}"
        )
    target = output_root / split / scene / agent
    target.mkdir(parents=True, exist_ok=True)
    extracted_files = skipped_files = 0

    # Hugging Face stores the release as multi-GB .tar.zst archives. Prefer
    # Python zstandard, but permit the system ``zstd`` binary as a fallback so
    # an interrupted detector workstation can still materialize the dataset.
    process = None
    compressed = None
    reader = None
    try:
        if zstd is not None:
            compressed = archive.open("rb")
            reader = zstd.ZstdDecompressor().stream_reader(compressed)
        else:
            process = subprocess.Popen(
                ["zstd", "-dc", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if process.stdout is None:
                raise RuntimeError("Cannot open zstd decompression stream.")
            reader = process.stdout

        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if member.islnk() or member.issym():
                    raise ValueError("Links are not allowed in dataset archives.")
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe archive member: {member.name}")
                if member.isdir():
                    continue
                lowered = [part.lower() for part in member_path.parts]
                if ouster_only and "ouster" not in lowered:
                    skipped_files += 1
                    continue
                # Archives may contain either direct sensor folders or wrapper
                # prefixes such as "<scene>/1/". Normalize to the official
                # per-agent root instead of producing duplicated directories.
                roots = {
                    "camera", "camera0", "front", "left", "right",
                    "ouster", "ruby", "m1", "yaml",
                }
                start = next(
                    (i for i, part in enumerate(lowered) if part in roots),
                    0,
                )
                relative = Path(*member_path.parts[start:])
                destination = target / relative
                resolved_target = target.resolve()
                resolved_destination = destination.resolve()
                if (
                    resolved_destination != resolved_target
                    and resolved_target not in resolved_destination.parents
                ):
                    raise ValueError(f"Unsafe extraction target: {destination}")
                source = tar.extractfile(member)
                if source is None:
                    skipped_files += 1
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source, destination.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
                extracted_files += 1
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        if compressed is not None:
            compressed.close()
        if process is not None:
            stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
            if process.stderr is not None:
                process.stderr.close()
            code = process.wait()
            if code != 0:
                raise RuntimeError(f"zstd decompression failed ({code}): {stderr.strip()}")
    return {
        "archive": str(archive),
        "target": str(target),
        "ouster_only": bool(ouster_only),
        "extracted_files": extracted_files,
        "skipped_files": skipped_files,
    }


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML mapping: {path}")
    return data


def deterministic_uniform(*parts, seed: int) -> float:
    text = "|".join(map(str, (seed,) + parts)).encode("utf-8")
    digest = hashlib.sha256(text).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def discover_sequences(dataset_root: Path, split: str) -> list[Path]:
    root = dataset_root / split
    if not root.is_dir():
        raise FileNotFoundError(f"Split directory not found: {root}")
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "1").is_dir() and (path / "2").is_dir()
    )


def yaml_map(sequence: Path, agent: int, lidar: str) -> dict[str, Path]:
    folder = sequence / str(agent) / "yaml" / lidar
    if not folder.is_dir():
        return {}
    return {
        path.stem: path
        for path in sorted(folder.glob("*.yaml"))
        if "additional" not in path.name
    }


def pcd_map(sequence: Path, agent: int, lidar: str) -> dict[str, Path]:
    folder = sequence / str(agent) / lidar
    if not folder.is_dir():
        return {}
    return {path.stem: path for path in sorted(folder.glob("*.pcd"))}


def complete_sensor_map(sequence: Path, agent: int, lidar: str) -> dict[str, tuple[Path, Path]]:
    y = yaml_map(sequence, agent, lidar)
    p = pcd_map(sequence, agent, lidar)
    return {timestamp: (y[timestamp], p[timestamp]) for timestamp in sorted(set(y) & set(p))}


def audit_dataset(
    dataset_root: Path, split: str, lidar: str
) -> tuple[pd.DataFrame, dict]:
    rows = []
    total_ego = total_uav = total_paired = duplicate_ids = invalid_yaml = 0
    missing_pcd_for_yaml = missing_yaml_for_pcd = invalid_object_records = 0
    for sequence in discover_sequences(dataset_root, split):
        agent_complete: dict[int, dict[str, tuple[Path, Path]]] = {}
        agent_yaml: dict[int, dict[str, Path]] = {}
        agent_pcd: dict[int, dict[str, Path]] = {}
        for agent in (1, 2):
            ym = yaml_map(sequence, agent, lidar)
            pm = pcd_map(sequence, agent, lidar)
            agent_yaml[agent] = ym
            agent_pcd[agent] = pm
            agent_complete[agent] = {
                ts: (ym[ts], pm[ts]) for ts in sorted(set(ym) & set(pm))
            }
            missing_pcd_for_yaml += len(set(ym) - set(pm))
            missing_yaml_for_pcd += len(set(pm) - set(ym))

        ego = agent_complete[1]
        uav = agent_complete[2]
        paired = sorted(set(ego) & set(uav))
        total_ego += len(ego)
        total_uav += len(uav)
        total_paired += len(paired)
        for agent, mapping in ((1, ego), (2, uav)):
            for timestamp, (path, _pcd) in mapping.items():
                try:
                    content = load_yaml(path)
                    vehicles = content.get("vehicles", {})
                    if not isinstance(vehicles, dict):
                        raise ValueError("vehicles must be a mapping")
                    ids = [str(key) for key in vehicles]
                    duplicate_ids += len(ids) - len(set(ids))
                    pose = content.get("lidar_pose")
                    valid = isinstance(pose, (list, tuple)) and len(pose) >= 6
                    for obj in vehicles.values():
                        if not isinstance(obj, dict) or any(
                            key not in obj for key in ("location", "extent", "angle")
                        ):
                            invalid_object_records += 1
                except Exception:
                    valid = False
                if not valid:
                    invalid_yaml += 1
        rows.append(
            {
                "sequence_id": sequence.name,
                "ego_yaml_frames": len(agent_yaml[1]),
                "ego_pcd_frames": len(agent_pcd[1]),
                "uav_yaml_frames": len(agent_yaml[2]),
                "uav_pcd_frames": len(agent_pcd[2]),
                "ego_complete_frames": len(ego),
                "uav_complete_frames": len(uav),
                "paired_frames": len(paired),
                "pair_rate": len(paired) / max(len(set(ego) | set(uav)), 1),
            }
        )
    sequence_table = pd.DataFrame(rows)
    summary = {
        "split": split,
        "lidar": lidar,
        "n_sequences": len(rows),
        "ego_complete_frames": total_ego,
        "uav_complete_frames": total_uav,
        "paired_frames": total_paired,
        "global_pair_rate": total_paired
        / max(total_ego + total_uav - total_paired, 1),
        "missing_pcd_for_yaml": int(missing_pcd_for_yaml),
        "missing_yaml_for_pcd": int(missing_yaml_for_pcd),
        "duplicate_ids_within_frame": duplicate_ids,
        "invalid_yaml_files": invalid_yaml,
        "invalid_object_records": int(invalid_object_records),
    }
    return sequence_table, summary


def _object_record(
    obj_id: str,
    obj: dict,
    transform: np.ndarray | None,
) -> dict | None:
    required = ("location", "extent", "angle")
    if any(key not in obj for key in required):
        return None
    location = np.asarray(obj["location"], dtype=float)
    center_offset = np.asarray(obj.get("center", [0.0, 0.0, 0.0]), dtype=float)
    extent = np.asarray(obj["extent"], dtype=float)
    angle = np.asarray(obj["angle"], dtype=float)
    if location.shape != (3,) or extent.shape != (3,) or angle.shape != (3,):
        return None
    center = location + center_offset
    yaw = math.radians(float(angle[1]))
    if transform is not None:
        center, yaw = transform_center_yaw(center, yaw, transform)
    class_name = str(obj.get("obj_type", "unknown")).lower()
    return {
        "source_object_id": str(obj_id),
        "class_name": class_name,
        "x": float(center[0]),
        "y": float(center[1]),
        "z": float(center[2]),
        "length": float(extent[0]),
        "width": float(extent[1]),
        "height": float(extent[2]),
        "yaw": float(yaw),
    }


def _merge_ground_truth(
    ego_objects: list[dict], uav_objects: list[dict]
) -> list[dict]:
    """Prefer ego annotation when a globally consistent ID is in both agents."""
    merged = {row["source_object_id"]: row for row in uav_objects}
    merged.update({row["source_object_id"]: row for row in ego_objects})
    return list(merged.values())


def _add_velocities(
    table: pd.DataFrame,
    id_column: str,
    frame_dt: float,
    groups: list[str],
) -> pd.DataFrame:
    table = table.sort_values(groups + [id_column, "frame_id"]).copy()
    table["vx"] = 0.0
    table["vy"] = 0.0
    for _, indices in table.groupby(groups + [id_column], sort=False).groups.items():
        index = list(indices)
        frames = table.loc[index, "frame_id"].to_numpy(dtype=float)
        x = table.loc[index, "x"].to_numpy(dtype=float)
        y = table.loc[index, "y"].to_numpy(dtype=float)
        if len(index) > 1:
            time = frames * frame_dt
            vx = np.gradient(x, time)
            vy = np.gradient(y, time)
            table.loc[index, "vx"] = vx
            table.loc[index, "vy"] = vy
    return table


def convert_annotations(
    dataset_root: Path,
    split: str,
    lidar: str,
    frame_dt: float,
    seed: int,
    default_snr_db: float,
    default_p_loss: float,
    default_delay_ms: float,
    sigma_pos_by_agent: dict[int, float] | None = None,
    sigma_vel_by_agent: dict[int, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sigma_pos_by_agent = sigma_pos_by_agent or {1: 1.5, 2: 1.0}
    sigma_vel_by_agent = sigma_vel_by_agent or {1: 1.0, 2: 0.8}
    obs_rows: list[dict] = []
    gt_rows: list[dict] = []
    index_rows: list[dict] = []
    global_index = 0

    for sequence in discover_sequences(dataset_root, split):
        ego_complete = complete_sensor_map(sequence, 1, lidar)
        uav_complete = complete_sensor_map(sequence, 2, lidar)
        paired = sorted(set(ego_complete) & set(uav_complete))
        ego_map = {ts: ego_complete[ts][0] for ts in paired}
        uav_map = {ts: uav_complete[ts][0] for ts in paired}
        for frame_id, timestamp in enumerate(paired):
            ego_yaml = load_yaml(ego_map[timestamp])
            uav_yaml = load_yaml(uav_map[timestamp])
            transform = pose_to_pose(
                uav_yaml["lidar_pose"], ego_yaml["lidar_pose"]
            )
            agent_distance = float(np.linalg.norm(transform[:2, 3]))
            agent_objects: dict[int, list[dict]] = {}
            for agent_id, content, tfm in (
                (1, ego_yaml, None),
                (2, uav_yaml, transform),
            ):
                parsed = []
                for obj_id, obj in content.get("vehicles", {}).items():
                    row = _object_record(str(obj_id), obj, tfm)
                    if row is not None:
                        parsed.append(row)
                agent_objects[agent_id] = parsed
                for local_rank, row in enumerate(parsed):
                    u = deterministic_uniform(
                        split,
                        sequence.name,
                        frame_id,
                        agent_id,
                        row["source_object_id"],
                        seed=seed,
                    )
                    obs_rows.append(
                        {
                            "split": split,
                            "sequence_id": sequence.name,
                            "frame_id": frame_id,
                            "timestamp": timestamp,
                            "agent_id": agent_id,
                            **row,
                            "sender_track_id": int(
                                hashlib.sha1(
                                    f"{agent_id}|{row['source_object_id']}".encode()
                                ).hexdigest()[:6],
                                16,
                            ),
                            "sigma_pos": sigma_pos_by_agent[agent_id],
                            "sigma_vel": sigma_vel_by_agent[agent_id],
                            "confidence": 1.0,
                            "agent_distance_m": 0.0
                            if agent_id == 1
                            else agent_distance,
                            "snr_db": default_snr_db,
                            "p_loss": default_p_loss,
                            "delay_ms": default_delay_ms,
                            "delivery_u": u,
                        }
                    )
            for row in _merge_ground_truth(
                agent_objects[1], agent_objects[2]
            ):
                gt_state = {
                    key: value
                    for key, value in row.items()
                    if key != "source_object_id"
                }
                gt_rows.append(
                    {
                        "split": split,
                        "sequence_id": sequence.name,
                        "frame_id": frame_id,
                        "timestamp": timestamp,
                        "object_id": row["source_object_id"],
                        **gt_state,
                    }
                )
            index_rows.append(
                {
                    "global_index": global_index,
                    "split": split,
                    "sequence_id": sequence.name,
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "ego_yaml": str(ego_map[timestamp]),
                    "uav_yaml": str(uav_map[timestamp]),
                }
            )
            global_index += 1

    observations = pd.DataFrame(obs_rows)
    ground_truth = pd.DataFrame(gt_rows)
    frame_index = pd.DataFrame(index_rows)
    if observations.empty or ground_truth.empty:
        raise ValueError("No paired V2U4Real annotations were converted.")
    observations = _add_velocities(
        observations,
        id_column="source_object_id",
        frame_dt=frame_dt,
        groups=["split", "sequence_id", "agent_id"],
    )
    ground_truth = _add_velocities(
        ground_truth,
        id_column="object_id",
        frame_dt=frame_dt,
        groups=["split", "sequence_id"],
    )
    observations = observations[OBS_COLUMNS]
    ground_truth = ground_truth[GT_COLUMNS]
    validate_tables(observations, ground_truth)
    return observations, ground_truth, frame_index


def save_conversion_report(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    frame_index: pd.DataFrame,
    output_path: Path,
) -> None:
    report = {
        "n_sequences": int(frame_index.sequence_id.nunique()),
        "n_frames": int(len(frame_index)),
        "n_observations": int(len(observations)),
        "n_ground_truth_states": int(len(ground_truth)),
        "agents": sorted(map(int, observations.agent_id.unique())),
        "pairing_mode": "timestamp intersection",
        "coordinate_frame": "agent-1 ego LiDAR frame",
        "evidence_mode": "annotation_proxy",
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
