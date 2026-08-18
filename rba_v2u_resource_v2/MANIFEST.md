# Artifact manifest

Version: 2.0 (2026-07-28)

## Verified locally

- Python syntax compilation: pass
- Unit tests: 11/11 pass
- Safe streaming extraction: direct/wrapped Ouster paths pass
- Deterministic sequence-pair planning: pass
- Official-schema fixture: 3 sequences, 24 paired frames
- CP1 audit and canonical conversion: pass
- CP4/CP5/CP6/CP7 fixture pipeline: pass
- Resume signature and per-policy checkpoints: pass
- Ground-truth leakage gate G0: pass
- Fixture feasibility gates G1--G3: pass
- Vietnamese one-column IEEE-style guide: 7 pages, XeLaTeX compiled
- All seven PDF pages rendered and visually inspected

## Verified against official V2U4Real source

- `LateFusionDataset` projects each agent's points to agent-1 coordinates
  before detector preprocessing.
- Official late-fusion inference runs the shared model once per CAV and fuses
  the resulting boxes during post-processing.
- The exporter uses singleton post-processing to cache each branch before
  cross-agent fusion.
- Official testing requires batch size 1.

## Not executed in this workspace

- Official-test evaluation, because the released test archives do not contain
  YAML poses or ground-truth annotations.
- The unpublished V2U4Real-specific AB3DMOT adapter/evaluator.

## Executed after the original artifact verification

- Real V2U4Real Ouster-only materialization and CP1 audit.
- Official pretrained PointPillar inference and per-agent detector cache.
- Full official-train development plus official-val held-out evaluation.
- Seven policy replays, 15 channel settings, and 2,000 sequence bootstraps.
- Public AB3DMOT KITTI-3DMOT metric reproduction for vehicle tracking,
  including AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT, and ML.
- Five real-data feature-set ablations and the 208-bit versus 448-bit codec
  ablation, with paired sequence bootstrap intervals.
- Full 7-policy channel matrix at 5 delays x 3 packet-loss rates: 105 aggregate
  rows, 945 sequence rows, 180 paired-bootstrap rows, and six RBA tracking runs.
- Matched-budget curves with 51 operating points, four nearest-bitrate tracking
  comparisons, and 45 sequence-level rows for paired bootstrap.

Fixture values are software-verification evidence only. They are not scientific
results. A pilot must be labeled `selected_sequence_subset`. The completed
official-train development plus official-val held-out evaluation may only be
reported with that protocol label; it is not an official-test benchmark, and
the public-metric reproduction must not be called the unpublished official
V2U4Real tracking evaluator.
