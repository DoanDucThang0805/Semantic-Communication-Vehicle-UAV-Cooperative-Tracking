#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


REQUIRED = [
    "T0_input_audit.json",
    "T0_run_signature.json",
    "T0_sequence_manifest.csv",
    "T1_temporal_labels/T1_complete.json",
    "T1_temporal_labels/T1_feature_audit.csv",
    "T1_temporal_labels/T1_label_summary_by_split.csv",
    "T1_temporal_labels/T1_temporal_labels.csv.gz.provenance.json",
    "T2_submission_predictor/T2_validation_metrics.csv",
    "T2_submission_predictor/T2_branch_metrics.csv",
    "T2_submission_predictor/T2_shrinkage_audit.json",
    "T2_submission_predictor/T2_validation_sequence_validity.csv",
    "T2_submission_predictor/T2_validation_calibration.csv",
    "T2_submission_predictor/T2_feature_importance.csv",
    "T4_validation_analysis/T4_primary_paired_CI.csv",
    "T4_validation_analysis/T4_frontier_paired_CI.csv",
    "T4_validation_analysis/T4_frontier_support_by_sequence.csv",
    "T4_validation_analysis/T4_oracle_headroom_recovery.csv",
    "T5_crossfit/T5_fold_manifest.csv",
    "T5_crossfit/T5_fold_model_reports.csv",
    "T5_crossfit/T5_OOF_predictor_validity.json",
    "T5_crossfit/T5_OOF_branch_metrics.csv",
    "T5_crossfit/T5_OOF_sequence_predictor_validity.csv",
    "T5_crossfit/T5_OOF_calibration.csv",
    "T5_crossfit/T5_OOF_primary_paired_CI.csv",
    "T5_crossfit/T5_OOF_frontier_paired_CI.csv",
    "T5_crossfit/T5_OOF_frontier_support_by_sequence.csv",
    "T5_crossfit/T5_OOF_tracking_metrics.csv",
    "T5_crossfit/T5_OOF_budget_utilization.csv",
    "T6_channel_stress/T6_channel_robustness.csv",
    "T7_paper_lock/T7_gate_summary.csv",
    "T7_paper_lock/T7_lock_decision.json",
    "T7_paper_lock/T7_final_shrinkage_audit.json",
    "TEMPORAL_LOCK_COMPLETE.json",
]
REQUIRED += [f'T5_crossfit/fold_{fold}/shrinkage_audit.json' for fold in range(5)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect compact v1.5.2-r3 submission artifacts and label provenance.")
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.run_root
    missing = [rel for rel in REQUIRED if not (root / rel).exists()]
    if missing:
        raise SystemExit("Missing required artifacts:\n" + "\n".join(missing))
    complete = json.loads((root / "TEMPORAL_LOCK_COMPLETE.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rel in REQUIRED:
        src = root / rel
        dst = args.output / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest.append({"path": rel, "sha256": sha256(dst), "bytes": dst.stat().st_size})
    paper_dir = root / "T7_paper_lock/paper_csv"
    if paper_dir.exists():
        for src in sorted(paper_dir.glob("*.csv")):
            rel = Path("paper_csv") / src.name
            dst = args.output / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest.append({"path": str(rel), "sha256": sha256(dst), "bytes": dst.stat().st_size})
    (args.output / "ARTIFACT_MANIFEST.json").write_text(
        json.dumps({"run_status": complete.get("status"), "files": manifest}, indent=2), encoding="utf-8"
    )
    zip_path = args.output.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(args.output.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(args.output.parent))
    print(zip_path)


if __name__ == "__main__":
    main()
