# Task-Utility V2U package manifest

## Paper-specific files

- `configs/task_utility_final.yaml` - locked utility weights/grid, semantic-rate sweep, token bucket and primary competitors.
- `src/rba_v2u/task_utility.py` - tracking surrogate, token bucket, KLD/ECD and task-utility helpers.
- `src/rba_v2u/task_experiment.py` - counterfactual labels, predictors and budget replay.
- `tools/run_task_utility_experiments.py` - CP1-CP8 real-data pipeline with code/data/config signatures and resume.
- `tools/run_task_utility_fixture.py` - software-only synthetic fixture.
- `tools/plot_task_utility_results.py` - paper figure generation.
- `tests/test_task_utility.py` - unit tests for the new method.
- `guide/huong_dan_chay_Task_Utility_V2U.tex` - Vietnamese IEEE one-column guide.
- `guide/huong_dan_chay_Task_Utility_V2U.pdf` - compiled guide.
- `outputs_template/*.csv` - header-only paper CSV templates, including calibration and selected operating-point tables.

## Retained audited components

The original detector export, V2U4Real conversion, 208-bit codec, Kalman tracker, AB3DMOT-compatible tracking evaluator, resource planning tools and legacy RBA experiment code are retained so the new study can reuse the verified perception pipeline and reproduce predecessor evidence when needed.

## Scientific separation

The new TU-Update output must be written to a new directory, for example `work/task_utility_v1`. Do not overwrite the predecessor `CP4_CP7` output. The template CSV files contain no scientific values.
