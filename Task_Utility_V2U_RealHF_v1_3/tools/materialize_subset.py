#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rba_v2u.v2u4real import safe_extract_archive


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download, filter-extract, and checkpoint selected archives."
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument(
        "--archive-root",
        type=Path,
        help="Use already-downloaded <split>/*.tar.zst files from this root.",
    )
    p.add_argument("--repo-id", default="VJiaLi/V2U4Real")
    p.add_argument("--profile", choices=["ouster-only", "full"],
                   default="ouster-only")
    p.add_argument("--remove-archive-after-success", action="store_true")
    p.add_argument(
        "--hash-archives", action="store_true",
        help="Compute local SHA-256 receipts after download. Slower for multi-GB archives."
    )
    args = p.parse_args()
    if args.archive_root is None:
        from huggingface_hub import hf_hub_download

    manifest = pd.read_csv(args.manifest)
    revisions = set(manifest.get("hf_revision", pd.Series(["main"])).astype(str))
    if len(revisions) != 1:
        raise ValueError("Manifest must contain exactly one hf_revision.")
    revision = next(iter(revisions))
    args.dataset_root.mkdir(parents=True, exist_ok=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.dataset_root / "CP0_materialization.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    else:
        checkpoint = {"completed_archives": [], "failed_archives": []}
    completed = set(checkpoint["completed_archives"])
    receipt_path = args.dataset_root / "CP0_download_receipts.csv"
    if receipt_path.exists():
        receipts = pd.read_csv(receipt_path).to_dict("records")
    else:
        receipts = []
    receipt_by_archive = {str(r.get("archive")): r for r in receipts}
    expected = []
    # Interleave both agents of each sequence. This bounds temporary storage to
    # one archive pair and makes each completed sequence immediately usable.
    archive_meta = {}
    for row in manifest.itertuples(index=False):
        for agent in (1, 2):
            filename = str(getattr(row, f"archive_agent_{agent}"))
            expected.append(filename)
            size_col = f"agent_{agent}_bytes"
            expected_size = int(getattr(row, size_col, 0) or 0)
            archive_meta[filename] = {
                "expected_size": expected_size,
                "sequence_id": str(row.sequence_id),
                "official_split": str(row.official_split),
                "agent_id": int(agent),
            }
    required = int(manifest["compressed_bytes"].sum())
    free = shutil.disk_usage(args.dataset_root).free
    if not args.remove_archive_after_success and free < required:
        raise OSError(
            f"Free space {free / 2**30:.1f} GiB is below compressed input "
            f"{required / 2**30:.1f} GiB. Use sequential removal or a larger disk."
        )
    for filename in expected:
        if filename in completed:
            print("SKIP", filename)
            continue
        try:
            if args.archive_root is not None:
                archive_root = args.archive_root.resolve()
                local = (archive_root / filename).resolve()
                if archive_root not in local.parents or not local.is_file():
                    raise FileNotFoundError(
                        f"Local archive is missing or outside archive-root: {local}"
                    )
            else:
                local = Path(
                    hf_hub_download(
                        repo_id=args.repo_id,
                        repo_type="dataset",
                        filename=filename,
                        revision=revision,
                        local_dir=args.cache_root,
                    )
                )
            meta = archive_meta[filename]
            actual_size = int(local.stat().st_size)
            if meta["expected_size"] > 0 and actual_size != meta["expected_size"]:
                raise IOError(
                    f"Archive size mismatch for {filename}: "
                    f"expected {meta['expected_size']}, got {actual_size}"
                )
            extraction = safe_extract_archive(
                local,
                args.dataset_root,
                ouster_only=args.profile == "ouster-only",
                remote_path=filename,
            )
            digest = None
            if args.hash_archives:
                h = hashlib.sha256()
                with local.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        h.update(chunk)
                digest = h.hexdigest()
            receipt_by_archive[filename] = {
                "archive": filename,
                "hf_revision": revision,
                "sequence_id": meta["sequence_id"],
                "official_split": meta["official_split"],
                "agent_id": meta["agent_id"],
                "expected_size_bytes": meta["expected_size"],
                "actual_size_bytes": actual_size,
                "sha256_local": digest or "NOT_COMPUTED",
                "extracted_files": int(extraction["extracted_files"]),
                "skipped_files": int(extraction["skipped_files"]),
                "extraction_profile": args.profile,
                "status": "PASS",
            }
            pd.DataFrame(sorted(receipt_by_archive.values(), key=lambda r: r["archive"])).to_csv(
                receipt_path, index=False
            )
            completed.add(filename)
            checkpoint["completed_archives"] = sorted(completed)
            checkpoint_path.write_text(
                json.dumps(checkpoint, indent=2), encoding="utf-8"
            )
            if args.remove_archive_after_success:
                resolved_cache = args.cache_root.resolve()
                resolved_file = local.resolve()
                if resolved_cache not in resolved_file.parents:
                    raise RuntimeError("Refusing to remove a file outside cache-root.")
                local.unlink()
        except Exception as exc:
            checkpoint["failed_archives"].append(
                {"archive": filename, "error": repr(exc)}
            )
            checkpoint_path.write_text(
                json.dumps(checkpoint, indent=2), encoding="utf-8"
            )
            raise
    checkpoint["pass"] = set(expected).issubset(completed)
    checkpoint["extraction_profile"] = args.profile
    checkpoint["source"] = (
        str(args.archive_root.resolve())
        if args.archive_root is not None
        else f"huggingface:{args.repo_id}"
    )
    checkpoint["hf_revision"] = revision
    checkpoint["download_receipts"] = receipt_path.name
    checkpoint_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(checkpoint_path)


if __name__ == "__main__":
    main()
