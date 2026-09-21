"""Backward detector differences; no future frame or ground-truth identity."""
from __future__ import annotations

import numpy as np
import pandas as pd

VELOCITY_POLICY = 'backward_difference_sender_track_first_zero_v1'


def causal_detector_velocities(observations: pd.DataFrame, frame_dt: float = .1) -> pd.DataFrame:
    keys = ['sequence_id', 'agent_id', 'sender_track_id']
    required = keys + ['frame_id', 'x', 'y']
    if not np.isfinite(frame_dt) or frame_dt <= 0:
        raise ValueError('frame_dt must be finite and positive.')
    if not set(required).issubset(observations.columns):
        raise ValueError('Detector sequence, agent, track, frame and positions are required.')
    if observations[required].isna().any().any():
        raise ValueError('Missing detector identity, frame or position.')
    if not np.isfinite(observations[['frame_id', 'x', 'y']].to_numpy(float)).all():
        raise ValueError('Detector frames and positions must be finite.')
    if observations.duplicated(keys + ['frame_id']).any():
        raise ValueError('Duplicate frame within a detector track.')
    # A private positional index preserves the input order, including duplicate index labels.
    ordered = observations[required].reset_index(drop=True).sort_values(keys + ['frame_id'])
    groups = ordered.groupby(keys, sort=False)
    elapsed = groups.frame_id.diff() * frame_dt
    velocity = groups[['x', 'y']].diff().div(elapsed, axis=0).fillna(0.)
    if not np.isfinite(velocity.to_numpy(float)).all():
        raise ValueError('Invalid backward velocity.')
    result = observations.copy()
    result[['vx', 'vy']] = velocity.reindex(range(len(result))).to_numpy(float)
    return result


def audit_causal_velocities(observations: pd.DataFrame, frame_dt: float = .1) -> dict:
    expected = causal_detector_velocities(observations, frame_dt)
    if not {'vx', 'vy'}.issubset(observations.columns):
        raise ValueError('Missing causal velocities; prepare r3 observations first.')
    actual = observations[['vx', 'vy']].to_numpy(float)
    target = expected[['vx', 'vy']].to_numpy(float)
    if not np.allclose(actual, target, rtol=1e-9, atol=1e-9):
        raise ValueError('Input velocities are not r3 backward differences; prepare r3 observations first.')
    return {'pass': True, 'velocity_policy': VELOCITY_POLICY, 'frame_dt': frame_dt,
            'n_observations': len(observations), 'future_positions_used_for_velocity': False}
