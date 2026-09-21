# Manifest v1.5.2

- Base code: Task_Utility_V2U_SubmissionLock_v1_5_1; two-view design informed by completed v1.5 and v1.5.1 results.
- Entrypoints: tools/run_v152.py, tools/supervise_v152.py.
- Config: configs/task_utility_submission_lock_v1_5_2.yaml.
- New predictor: src/rba_v2u/submission_blend.py; factory in submission_predictor.py.
- Integration: tools/run_submission_lock_pipeline.py; tools/collect_submission_artifacts.py.
- Tests: tests/test_submission_blend.py and inherited suites; tools/smoke_v152.py.
- Design: DESIGN_V1.5.2.md; reports/comparison_v15_v151.csv; source SHA-256 in reports/comparison_sources.json.
- work_real and Python caches are excluded from release checksums.
- Historical version-named documentation/configs apply to the original releases.
