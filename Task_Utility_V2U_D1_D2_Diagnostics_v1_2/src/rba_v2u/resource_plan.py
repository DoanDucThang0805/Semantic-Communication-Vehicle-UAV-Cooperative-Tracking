from __future__ import annotations

import random
import re
from dataclasses import dataclass

import pandas as pd


ARCHIVE_PATTERN = re.compile(
    r"^(?P<split>train|val|test)/(?P<scene>.+)__agent-(?P<agent>[12])\.tar\.zst$"
)


@dataclass(frozen=True)
class ArchiveEntry:
    official_split: str
    sequence_id: str
    agent_id: int
    path: str
    size_bytes: int


def parse_archive(path: str, size_bytes: int | None) -> ArchiveEntry | None:
    match = ARCHIVE_PATTERN.match(path)
    if match is None:
        return None
    return ArchiveEntry(
        official_split=match.group("split"),
        sequence_id=match.group("scene"),
        agent_id=int(match.group("agent")),
        path=path,
        size_bytes=int(size_bytes or 0),
    )


def pair_archives(entries: list[ArchiveEntry]) -> pd.DataFrame:
    grouped: dict[tuple[str, str], dict[int, ArchiveEntry]] = {}
    for entry in entries:
        grouped.setdefault(
            (entry.official_split, entry.sequence_id), {}
        )[entry.agent_id] = entry
    rows = []
    for (split, sequence), agents in sorted(grouped.items()):
        if set(agents) != {1, 2}:
            continue
        rows.append(
            {
                "official_split": split,
                "sequence_id": sequence,
                "archive_agent_1": agents[1].path,
                "archive_agent_2": agents[2].path,
                "agent_1_bytes": agents[1].size_bytes,
                "agent_2_bytes": agents[2].size_bytes,
                "compressed_bytes": agents[1].size_bytes
                + agents[2].size_bytes,
            }
        )
    return pd.DataFrame(rows)


def _even_roles(n: int) -> list[str]:
    if n <= 1:
        return ["train"] * n
    n_calibration = max(1, round(n / 3))
    return ["train"] * (n - n_calibration) + ["val"] * n_calibration


def select_protocol(
    inventory: pd.DataFrame,
    profile: str,
    seed: int,
    val_count: int | None = None,
    test_count: int | None = None,
    budget_gib: float | None = None,
) -> pd.DataFrame:
    """Select complete sequences; never sample individual frames."""
    required = {
        "official_split",
        "sequence_id",
        "archive_agent_1",
        "archive_agent_2",
        "compressed_bytes",
    }
    missing = sorted(required - set(inventory.columns))
    if missing:
        raise ValueError(f"Inventory columns missing: {missing}")
    defaults = {
        "smoke": (2, 0),
        "pilot": (6, 8),
        "full-val-test": (None, None),
    }
    if profile not in defaults:
        raise ValueError(f"Unknown profile: {profile}")
    default_val, default_test = defaults[profile]
    val_count = default_val if val_count is None else val_count
    test_count = default_test if test_count is None else test_count
    rng = random.Random(seed)
    selected_parts = []
    for split, requested in (("val", val_count), ("test", test_count)):
        part = inventory[inventory.official_split == split].copy()
        indices = list(part.index)
        rng.shuffle(indices)
        part = part.loc[indices]
        if profile != "full-val-test" and requested is not None:
            part = part.head(max(0, requested))
        selected_parts.append(part)
    selected = pd.concat(selected_parts, ignore_index=True)
    if selected.empty:
        raise ValueError("No paired val/test archives were selected.")
    if budget_gib is not None:
        budget_bytes = int(budget_gib * (1024**3))
        keep = []
        used = 0
        # Preserve at least one validation sequence when possible, then add
        # complete sequences in the randomized order.
        ordered = pd.concat(
            [
                selected[selected.official_split == "val"].head(1),
                selected.drop(
                    selected[selected.official_split == "val"].head(1).index
                ),
            ]
        )
        for index, row in ordered.iterrows():
            size = int(row.compressed_bytes)
            if used + size <= budget_bytes or not keep:
                keep.append(index)
                used += size
        selected = ordered.loc[keep].reset_index(drop=True)
    selected["role"] = "test"
    val_mask = selected.official_split == "val"
    roles = _even_roles(int(val_mask.sum()))
    selected.loc[val_mask, "role"] = roles
    selected["selection_seed"] = int(seed)
    selected["profile"] = profile
    selected["compressed_gib"] = selected["compressed_bytes"] / (1024**3)
    return selected.sort_values(
        ["official_split", "role", "sequence_id"]
    ).reset_index(drop=True)
