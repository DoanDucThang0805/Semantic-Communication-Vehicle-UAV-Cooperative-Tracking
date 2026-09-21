#!/usr/bin/env python3
"""Reuse detector boxes, correct velocity causality, preserve split and GT bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from rba_v2u.causal_observations import VELOCITY_POLICY, audit_causal_velocities, causal_detector_velocities
from rba_v2u.table_io import read_table, write_table


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or not output.is_relative_to(ROOT / 'work_real'):
        raise ValueError('Write prepared data to a separate r3/work_real directory.')
    sop, sgp = source / 'observations.parquet', source / 'ground_truth.parquet'
    op, gp = output / 'observations.parquet', output / 'ground_truth.parquet'
    signature = {'source_observations': str(sop), 'source_ground_truth': str(sgp),
                 'source_observations_sha256': digest(sop), 'source_ground_truth_sha256': digest(sgp),
                 'velocity_policy': VELOCITY_POLICY, 'frame_dt': .1,
                 'preprocessing_code_sha256': digest(ROOT / 'src/rba_v2u/causal_observations.py'),
                 'prepare_code_sha256': digest(Path(__file__))}
    manifest = output / 'causal_input_provenance.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if (any(old.get(k) != v for k, v in signature.items())
                or not op.exists() or not gp.exists()
                or digest(op) != old.get('observations_sha256')
                or digest(gp) != old.get('ground_truth_sha256')):
            raise ValueError('Prepared input changed; use a new r3 input directory.')
        audit_causal_velocities(read_table(op))
        return old
    if output.exists() and any(output.iterdir()):
        raise ValueError('Nonempty prepared directory has no provenance; use a new directory.')
    original = read_table(sop)
    corrected = causal_detector_velocities(original)
    unchanged = [c for c in original.columns if c not in ('vx', 'vy')]
    if not corrected[unchanged].equals(original[unchanged]):
        raise AssertionError('Preprocessing modified fields other than velocity.')
    audit = audit_causal_velocities(corrected)
    output.mkdir(parents=True, exist_ok=True)
    write_table(corrected, op)
    temporary_gt = output / '.ground_truth.parquet.tmp'
    shutil.copyfile(sgp, temporary_gt)
    temporary_gt.replace(gp)
    roles = corrected[['sequence_id', 'split']].drop_duplicates()
    payload = {**signature, **audit, 'observations_sha256': digest(op), 'ground_truth_sha256': digest(gp),
               'n_ground_truth_rows': len(read_table(gp)),
               'sequence_roles': roles.to_dict('records'), 'detector_reinference': False,
               'changed_velocity_rows': int((original[['vx', 'vy']] != corrected[['vx', 'vy']]).any(axis=1).sum())}
    manifest.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=ROOT.parent / 'Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2')
    parser.add_argument('--output', type=Path, default=ROOT / 'work_real/R4_causal_r3')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
