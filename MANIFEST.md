# Artifact manifest

Version: 2.1 (2026-08-08)

## Verified locally

- Python syntax compilation: pass
- Unit tests: 10/10 pass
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
- Full local data inventory: 44 sequences, 56,420 PCD, 44,788 YAML
- Train/val Ouster timestamp pairing: 11,197/11,197 frames
- PCD binary/ASCII parsing and packed-RGB decoding: pass
- PCD--YAML timestamp pairing and oriented-box point check: pass
- Reproducible data-exploration tables and plots: pass

## Verified against official V2U4Real source

- `LateFusionDataset` projects each agent's points to agent-1 coordinates
  before detector preprocessing.
- Official late-fusion inference runs the shared model once per CAV and fuses
  the resulting boxes during post-processing.
- The exporter uses singleton post-processing to cache each branch before
  cross-agent fusion.
- Official testing requires batch size 1.

## Available locally but not completed end-to-end

- Inference with the official pretrained PointPillar checkpoint
- Full official val+test tracking evaluation

The full raw dataset is materialized locally, but official test contains PCD
without YAML metadata/ground truth. See `data_description.md` for the measured
inventory and its evaluation implications.

Fixture values are software-verification evidence only. They are not scientific
results. A pilot must be labeled `selected_sequence_subset`; a paper main table
requires `detector_export`, `full-val-test`, and the official tracking evaluator.
