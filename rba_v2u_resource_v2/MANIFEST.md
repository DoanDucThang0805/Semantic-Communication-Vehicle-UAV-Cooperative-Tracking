# Artifact manifest

Version: 2.0 (2026-07-28)

## Verified locally

- Python syntax compilation: pass
- Unit tests: 6/6 pass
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

- Download/materialization of the real V2U4Real archives
- Inference with the official pretrained PointPillar checkpoint
- Full official val+test tracking evaluation

Fixture values are software-verification evidence only. They are not scientific
results. A pilot must be labeled `selected_sequence_subset`; a paper main table
requires `detector_export`, `full-val-test`, and the official tracking evaluator.
