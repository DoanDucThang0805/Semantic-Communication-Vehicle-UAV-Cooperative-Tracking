# Validation v1.5.1 — 07/09/2026

- 43/43 unit tests PASS, including 12 new regression tests.
- Synthetic T0–T7: exit 0. Fixture: 25 sequences × 3 frames, 8 trees per head, 4 rate points, 4 channel scenarios; scientific config unchanged.
- Full synthetic --resume: exit 0; T2/fold fitted model modification times unchanged.
- Label reuse from a separate synthetic output with matching provenance: exit 0.
- Artifact collector including label provenance and frontier support: exit 0.
- Real-data T0: PASS, 25 sequences (15 train/10 val), packet 208 bits, H=5, gamma=0.9, 34 predictor features. No real-data T1–T7 run launched for v1.5.1.
- tracker.py, tracking_evaluation.py and codec.py are byte-identical to v1.5.

## Follow-up verification and real run

- 46/46 unit tests PASS (43.427 seconds), including three new tests for the read-only result reviewer. Log: `work_real/v151_unit_tests_review.log`.
- `review_submission_results.py` executed against the actual v1.5 output: validation predictor FAIL, validation primary 1/4 and frontier 2/4 positive CI; OOF PENDING, not a final failure inferred from partial folds.
- Real T0–T7 v1.5.1 has now been launched through `tools/supervise_v151.py` with `--resume`; the scientific signature remains `e675eb47eefe6f094268915b699597071f9ed463a76eddb4111b3c5bbca06deb`. This supersedes the earlier note that only T0 had been launched.
- Read `work_real/v151_run_status.json` and `work_real/v151_run.log` for current process state, and `work_real/v151_progress_latest.md` for hourly gate reports. Launching a run is not evidence of scientific PASS.

Fixture results validate software only. No claim that real AMOTA/AUROC improved or that the scientific gates pass. See work_real/v151_unit_tests.log and work_real/v151_synthetic_integration.log for local logs.
