# Final audit — Task Utility V2U on reviewed CP3

Audit date: 2026-08-20.

## Verdict

The CP1–CP8 run is complete and internally reproducible. It used the exact
audited predecessor CP3 inputs required by `guide/main.pdf` and
`guide/huong_dan_chay_Task_Utility_V2U.pdf`; it did not use the separately
generated 40,182-row detector cache. Protocol and artifact-integrity checks
pass. Scientific superiority gates G3, G5, and G6 fail and must remain visible.

This verdict distinguishes two questions:

1. **Implementation/execution fidelity: PASS.** The locked data, split,
   packet, tracker/evaluator, validation-only weight selection, rate sweep,
   bootstrap count, channel grid, and required outputs were used.
2. **TU-Update superiority: FAIL/NOT ESTABLISHED.** The run does not support a
   claim that TU-Update is a better scheduler than the strong baselines.

## Locked input integrity

| Item | Audited value | Result |
|---|---:|:---:|
| Observations | 40,173 rows | PASS |
| Ground truth | 169,802 rows | PASS |
| Test observations | 7,029 rows | PASS |
| Observation rows by agent | agent 1: 23,458; agent 2: 16,715 | PASS |
| Observation SHA-256 | `cdd5909d170a00cdb0fdd8999c3b31d2d73d1370a1d6643d6716cf9216658c77` | PASS |
| GT SHA-256 | `37c8ab0ac85290c69fab373b768e13037b003b0b124df76b6ee0e33a7aaefa7f` | PASS |
| Split | 17 train / 8 validation / 9 held-out; no overlap | PASS |
| Packet | 208 bits/object | PASS |

The input guard was also tested against
`work/real_run/CP3_protocol/observations.parquet` (40,182 rows). It rejected
that input before creating an experiment output directory because its hashes,
row count, per-agent counts, and test count differ from the locked CP3.

The predecessor audit records that official cached predictions are already in
`agent1_ego`. Its converter transforms agent-2 boxes only when metadata says
`agent2` or `agent2_local`; therefore this run does not apply a second,
incorrect UAV-to-agent-1 transform. The predecessor directory was read only.

## Signature and checkpoint integrity

| Check | Result |
|---|:---:|
| CP1 run signature equals `RUN_COMPLETE.json` | PASS |
| Current code signature equals CP1 and `RUN_COMPLETE.json` | PASS — `74cb17d63266a1afc482d93d1322ecf614ca856ed911e667d93bffbf7650c648` |
| Run signature | `fbdb4ea0f4011187f90b6a8e9fbb57d1a1bb8c0493df25df73f442b310c6d498` |
| CP2/CP3/CP4 stage checkpoints | 3/3 complete | PASS |
| CP5 policy-rate checkpoints | 128/128 complete | PASS |
| CP6 tracking checkpoints | 128/128 complete | PASS |
| CP7 replay + tracking checkpoints | 15 + 15 complete | PASS |
| Named policy/scenario checkpoints audited | 286; zero invalid | PASS |
| Temporary/incomplete files | 0 | PASS |

Parallel workers were used only to execute disjoint policy-rate/scenario
checkpoints faster. They called the same canonical replay/evaluator functions,
used the same seed/config/model/run signature, and wrote distinct checkpoint
names. The canonical runner then re-read every persisted checkpoint and alone
created the aggregate CP6–CP8 tables.

## Required output counts

| Artifact | Rows/result | Status |
|---|---:|:---:|
| CP2 counterfactual candidates | 14,194 | PASS |
| CP3 lambda sensitivity | 5 settings | PASS |
| CP4 utility validity | 7 value functions | PASS |
| CP5 budget sweep | 128 configurations | PASS |
| CP6 tracking metrics | 128 configurations | PASS |
| CP6 sequence metrics | 1,152 = 128 × 9 | PASS |
| CP6 paired bootstrap | 224 rows, 2,000 resamples each | PASS |
| CP6 frontier bootstrap | 16 rows, 2,000 resamples each | PASS with limitation below |
| CP7 robustness | 15 = 5 delays × 3 losses | PASS |
| CP7 sequence metrics | 135 = 15 × 9 | PASS |
| CP7 bootstrap | 30 = 15 × 2 metrics; 2,000 resamples each | PASS |
| CP8 paper CSV files | 14 | PASS |
| Figures | 6 PDF + 6 PNG | PASS |
| Completion marker | `complete: true` | PASS |

Paper-table copies are numerically equal to their checkpoint sources. Files
that are copied through pandas can differ byte-for-byte because of CSV float
serialization, but comparison at `1e-14` tolerance passes.

## Reference reproduction

The unchanged extremes reproduce the audited predecessor exactly:

| Policy | AMOTA | MOTA | bit/s |
|---|---:|---:|---:|
| receiver-only | 10.14063070741507 | 37.00231340557652 | 0 |
| all-object | 10.77438207719469 | 37.51369779617679 | 2119.514955537591 |

The difference from the predecessor values stored at full precision is `0.0`
for all values above. This is a strong end-to-end check that the correct CP3,
tracker, and evaluator were reused.

## Scientific gates and result boundary

| Gate | Result | Evidence |
|---|:---:|---|
| G0 no sequence leakage | PASS | 17/8/9 split; no overlap |
| G1 exact 208-bit packet | PASS | CP1/codec audit |
| G2 validation-only weight lock | PASS | `lambda_ID = 0.0`; selection split `val` |
| G3 task utility predictable | FAIL | validation Spearman 0.094853; AUROC 0.512703 |
| G4 all-object improves receiver-only AMOTA | PASS | 10.774382 > 10.140631 |
| G5 positive 140-bps CI versus required competitors | FAIL | all four required CI lower bounds are non-positive |
| G6 positive normalized-frontier CI versus required competitors | FAIL | all four required CI lower bounds are non-positive |
| G7 channel results generated | PASS | 15 aggregate and 30 bootstrap rows |

At 140 bit/s, TU-Update has AMOTA 10.145805 and MOTA 37.087544. Its AMOTA
paired confidence intervals versus uncertainty, innovation, KLD, and ECD all
include zero. No superior-scheduler claim is permitted.

## Explicit limitations found by the audit

1. Counterfactual event coverage contains track recovery (55 eligible),
   occlusion exit (40), localization correction (1,095), harmful update
   (1,174), and redundant update (224), but no eligible
   identity-risk-correction case. No example was fabricated.
2. Per-rate paired bootstrap uses all 9 held-out sequences. Normalized
   frontier-AUC bootstrap uses 7/9 sequences because two sequences have no
   common achieved-bitrate support between positive-only TU scheduling and the
   compared rank policy. The table reports `n_sequences = 7`; this limitation
   must accompany any frontier-AUC discussion.
3. These are held-out official-validation results, not an official V2U4Real
   test leaderboard result.

## Verification commands

- `PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -v`:
  24/24 passed.
- `PYTHONPATH=src pytest -q`: 24/24 passed.
- Synthetic CP1–CP8 fixture, full channel grid, resume, and figure generation:
  PASS at `outputs/task_utility_fixture_protocol_v7/run/`.

## Final conclusion

The output is a complete, audited execution of the locked Task-Utility
protocol on the correct reviewed CP3 cache. It is valid for reporting the
observed positive and negative findings. It is not valid for claiming that
TU-Update is superior, because the predeclared scientific gates do not pass.
