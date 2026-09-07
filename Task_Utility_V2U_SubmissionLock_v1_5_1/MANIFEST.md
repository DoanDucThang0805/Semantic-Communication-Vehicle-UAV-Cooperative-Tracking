# Manifest v1.5.1

- Base: Task_Utility_V2U_SubmissionLock_v1_5.
- Entrypoint: tools/run_v151.py; pipeline: tools/run_submission_lock_pipeline.py.
- Config: configs/task_utility_submission_lock_v1_5_1.yaml.
- Predictor: src/rba_v2u/submission_predictor.py.
- Shared features: src/rba_v2u/submission_features.py.
- Tests: tests/test_submission_lock_v1_5_1.py plus inherited suites.
- Documentation: README.md, IMPROVEMENT_PLAN_V1.5.1.md, RELEASE_NOTES_V1.5.1.md.
- Inherited v1.4/v1.5 guides and reports describe their original releases, not measurements of v1.5.1.
- work_real and Python caches are excluded from release checksums.
