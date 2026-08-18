# Resource-aware receiver-belief transmission on V2U4Real

This repository tests:

> Receiver-belief-aware transmission of object-level semantic innovations for
> bandwidth-constrained vehicle-to-UAV cooperative tracking.

It is designed for a single workstation. The detector runs once per selected
frame and agent; its outputs are cached. Tracking policies and channel settings
are then replayed on CPU without rerunning PointPillar.

## What saves resources

1. Select complete sequence pairs from official `val` and `test`; never sample
   isolated frames.
2. Download and extract one agent archive at a time, keeping only `ouster`
   point clouds and YAML metadata. The compressed archive still has to be
   downloaded in full.
3. Reuse the official PointPillar late-fusion checkpoint. Both agents share the
   same detector weights. Predictions are exported before late fusion, already
   in the agent-1/receiver coordinate frame.
4. Cache `*.npy` detector results and canonical tables. Parquet is preferred;
   compressed CSV is the automatic fallback.
5. Resume CP0 materialization, CP2 detector export, CP4/CP5 feature/model
   creation, and each completed CP6 policy replay.
6. Keep the expensive channel sweep disabled in
   `configs/resource_optimized.yaml` until the method is stable.

## Evidence levels

| Profile | Intended use | Scientific claim |
|---|---|---|
| `smoke` | software/coordinate checks | not a benchmark |
| `pilot` | ablation and feasibility | selected-sequence subset only |
| `full-val-test` | final experiment | full official val+test protocol |

`annotation_proxy` is also software-only. A paper main table requires
`detector_export`, an official sequence split, and the full protocol.

## Installation

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-lite.txt
```

The official detector environment must additionally follow the official
V2U4Real/OpenCOOD repository and provide PyTorch, CUDA/spconv where applicable.

## Fast local verification

```bash
python -m unittest discover -s tests -v
python tools/run_fixture_pipeline.py --output outputs/fixture
```

The fixture contains no real sensor samples. Passing it validates software
behavior only.

## Resource-aware real-data path

Plan a deterministic pilot:

```bash
python tools/plan_remote_subset.py \
  --profile pilot --seed 20260728 --output work/CP0_plan
```

Stream-download and retain only Ouster data:

```bash
python tools/materialize_subset.py \
  --manifest work/CP0_plan/protocol_manifest.csv \
  --dataset-root /data/V2U4Real \
  --cache-root /data/hf_cache \
  --profile ouster-only --remove-archive-after-success

python tools/make_protocol_views.py \
  --manifest work/CP0_plan/protocol_manifest.csv \
  --dataset-root /data/V2U4Real --output-root work/views
```

For each available official split, audit and create GT/frame indices:

```bash
python tools/audit_v2u4real.py \
  --dataset-root work/views --split val --output work/val/CP1_audit

python tools/convert_v2u4real.py \
  --dataset-root work/views --split val --mode annotation_proxy \
  --output work/val/CP1_canonical
```

Download the official PointPillar late-fusion model-zoo checkpoint. Export
per-agent predictions once (use `--device cpu --workers 0` when no GPU is
available):

```bash
python official_export/export_late_fusion_agents.py \
  --v2u4real-repo /opt/V2U4Real \
  --model-dir /models/point_pillar_late_fusion \
  --dataset-dir work/views/val \
  --output work/val/CP2_detector_cache \
  --device cuda --workers 2 --amp
```

Convert the cache. `--uav-frame agent1` is intentional: official late-fusion
preprocessing projects each agent into receiver coordinates before inference.

```bash
python tools/convert_opencood_npy.py \
  --frame-index work/val/CP1_canonical/frame_index.csv \
  --export-index work/val/CP2_detector_cache/export_index.csv \
  --vehicle-npy work/val/CP2_detector_cache/agent1 \
  --uav-npy work/val/CP2_detector_cache/agent2 \
  --uav-frame agent1 \
  --ground-truth work/val/CP1_canonical/ground_truth.csv \
  --output work/val/CP2_detector_tables --format auto
```

Repeat CP1--CP2 for official test when selected, then build sequence-disjoint
tables:

```bash
python tools/build_protocol_tables.py \
  --manifest work/CP0_plan/protocol_manifest.csv \
  --val-observations work/val/CP2_detector_tables/observations.parquet \
  --val-ground-truth work/val/CP1_canonical/ground_truth.csv \
  --test-observations work/test/CP2_detector_tables/observations.parquet \
  --test-ground-truth work/test/CP1_canonical/ground_truth.csv \
  --output work/CP3_protocol
```

If `pyarrow` is absent, use the generated `.csv.gz` paths instead. Run CPU
policy replay and safely continue after interruption:

```bash
python tools/run_experiment.py \
  --config configs/resource_optimized.yaml \
  --observations work/CP3_protocol/observations.parquet \
  --ground-truth work/CP3_protocol/ground_truth.parquet \
  --data-mode detector_export --resume \
  --output work/CP4_CP7
```

## Checkpoints

- CP0: remote inventory, subset manifest, materialization state;
- CP1: paired-frame and annotation audit;
- CP2: per-agent detector cache and export index;
- CP3: disjoint protocol tables and run signature;
- CP4: utility candidates;
- CP5: trained utility regressor;
- CP6: one JSON per policy plus channel replay;
- CP7: sequence metrics, bootstrap interval, decision gates.

The Vietnamese one-column IEEE guide is
`guide/huong_dan_toi_uu_tai_nguyen.tex`.

## V2U4Real/AB3DMOT tracking metrics

After CP4--CP7, export the per-frame trajectories and evaluate the vehicle
class (`car` + `truck`) with the public AB3DMOT KITTI-3DMOT definitions:

```bash
python tools/evaluate_tracking.py \
  --config configs/resource_optimized_final.yaml \
  --observations work/remapped_full/CP3_protocol/observations.parquet \
  --ground-truth work/remapped_full/CP3_protocol/ground_truth.parquet \
  --model work/remapped_full/CP4_CP7/CP5_utility_model.joblib \
  --output work/remapped_full/CP7_tracking

python tools/plot_tracking_results.py \
  --tracking-dir work/remapped_full/CP7_tracking
```

The evaluator uses Hungarian assignment at oriented 3D IoU 0.25, an average
confidence per predicted trajectory, and 40 non-zero recall operating points.
V2U4Real has not released its dataset adapter/evaluator, so the report records
the public AB3DMOT reproduction protocol and does not claim bit-identical
reproduction of the authors' private evaluation pipeline.
