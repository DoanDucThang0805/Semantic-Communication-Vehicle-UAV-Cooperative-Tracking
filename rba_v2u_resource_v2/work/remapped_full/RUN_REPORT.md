# RBA-V2U full run report

## Protocol

- Seed: `20260728`
- Detector mode: `detector_export`
- Split strategy: official train -> train/validation; official val -> test
- Train/validation/test sequences: 17 / 8 / 9
- This is a full train-val-as-test experiment, not an official-test benchmark.
- Official test archives were excluded because the released archives contain
  point clouds but no YAML poses or ground-truth annotations.

## Reproducibility

- V2U4Real commit: `e099a3a746c6092a614e18b74d1f5b2f3c8351e8`
- PointPillar checkpoint SHA-256:
  `c6ef405f1b2047eb8f8293cbc1811032db2d104239ae053215791768027e5fac`
- Detector: per-agent shared weights, pre-fusion, receiver/agent-1 frame
- Detector AMP: disabled because official post-processing mixes FP16/FP32
- Final config: `configs/resource_optimized_final.yaml`

## Checkpoints

- CP1 train: 25 sequences, 8,723 paired frames, pair rate 1.0
- CP1 held-out official-val: 9 sequences, 2,474 paired frames, pair rate 1.0
- CP2 train: 8,723 cached frames
- CP2 held-out official-val: 2,474 cached frames
- CP3: 40,173 observations and 169,802 ground-truth states
- CP3 split overlap: none
- Sender-track duplicates within a frame: 0
- Bootstrap samples: 2,000, unit = sequence
- Channel sweep: 5 delays x 3 loss rates = 15 scenarios

## Main diagnostic results

| Policy | Quality | RMSE (m) | Recall | Precision | Bit/s | Send rate |
|---|---:|---:|---:|---:|---:|---:|
| no_coop | 0.064871 | 1.226872 | 0.126215 | 0.540733 | 0.00 | 0.0000 |
| all | 0.071076 | 1.239049 | 0.133029 | 0.514873 | 2119.51 | 1.0000 |
| periodic_3 | 0.069691 | 1.220797 | 0.130731 | 0.526260 | 713.79 | 0.3368 |
| random_30 | 0.069468 | 1.214706 | 0.130203 | 0.531021 | 631.40 | 0.2979 |
| uncertainty | 0.068630 | 1.273705 | 0.132316 | 0.518473 | 137.04 | 0.0647 |
| innovation | 0.068878 | 1.259247 | 0.131840 | 0.521467 | 145.45 | 0.0686 |
| learned | 0.069487 | 1.249187 | 0.131946 | 0.519713 | 141.24 | 0.0666 |

Learned saves 93.34% of bits relative to all-coop. Its paired sequence-level
quality difference against no-coop is +0.009409 with 95% CI
[+0.001725, +0.019441]. Validation AUROC is 0.698819 and Spearman is
0.550388.

## V2U4Real/AB3DMOT tracking results

The tracker trajectories were evaluated for the V2U4Real vehicle category
(`car` + `truck`) on the nine official-val sequences used as held-out test.
Matching uses Hungarian assignment with oriented 3D IoU >= 0.25, with invalid
pairs gated before assignment. AMOTA, AMOTP, and sAMOTA use the public
AB3DMOT 41-point setup and are normalized over 40 non-zero recall slots;
unreachable recall slots contribute zero. Values below are percentages except
IDS and FRAG.

| Policy | AMOTA | AMOTP | sAMOTA | MOTA | MOTP | MT | ML | IDS | FRAG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_coop | 9.98 | 31.33 | 43.02 | 36.47 | 66.61 | 6.83 | 88.29 | 7 | 25 |
| all | 10.28 | 33.65 | 44.10 | 34.62 | 67.91 | 6.83 | 86.83 | 30 | 50 |
| periodic_3 | 10.16 | 33.27 | 43.32 | 35.74 | 67.29 | 8.78 | 83.90 | 30 | 51 |
| random_30 | 10.09 | 33.34 | 43.28 | 35.83 | 66.95 | 8.78 | 83.90 | 20 | 42 |
| uncertainty | 9.70 | 32.80 | 42.78 | 36.11 | 66.67 | 6.83 | 87.32 | 6 | 20 |
| innovation | 9.53 | 32.85 | 43.07 | 35.99 | 65.86 | 7.32 | 85.37 | 5 | 33 |
| learned | 9.73 | 32.73 | 43.23 | 36.11 | 65.93 | 8.29 | 84.88 | 9 | 37 |

All-coop has the highest AMOTA (+0.29 point over no-coop), while learned is
0.25 AMOTA point below no-coop despite improving the repository-native quality
score and reducing ML. The communication gate and the formal tracking metric
therefore measure different trade-offs; both are reported rather than using
one to replace the other.

## Gates

- G0 leakage: PASS
- G1 all-coop > no-coop: PASS
- G2 learned uses fewer bits than all-coop: PASS
- G3 learned is not more than 0.02 worse than no-coop: PASS
- G4 validation AUROC >= 0.62 and Spearman >= 0.20: PASS
- G5 test improvement has positive sequence-level CI and retains bit saving:
  PASS

## Tracking evaluator provenance and limitation

The released V2U4Real repository does not include the V2U4Real-to-AB3DMOT
adapter or tracking evaluator used for its published table. This repository
now reproduces the public AB3DMOT KITTI-3DMOT formulas directly and records
the input hashes, class/range filters, IoU threshold, trajectory scoring, and
recall grid in `CP7_tracking/CP7_tracking_report.json`. The resulting metrics
are auditable and valid for the protocol stated above, but numerical identity
with the authors' unpublished adapter cannot be independently guaranteed.

## Manuscript completion experiments

The preregistered missing experiments from `rba_update_manuscript.pdf` are
complete under the same held-out official-val protocol. Machine-readable
tables, sequence-level data, bootstrap intervals, trajectories, tracking
curves, and a manuscript-facing summary are stored in `manuscript/`.

- Feature ablations: full, without receiver belief, without innovation/NIS,
  sender-confidence-only, and without channel features.
- Codec ablation: the main fixed-length quantized codec remains 208 bit; the
  byte-aligned float32 comparison is 448 bit and is not the main configuration.
- Channel sweep: 7 policies x 5 delays x 3 loss rates = 105 aggregate results,
  plus 945 policy-scenario-sequence results and 180 paired-bootstrap rows.
- Matched-budget sweep: 51 validation-selected/default operating points; four
  nearest-bitrate baselines, 45 sequence results, and paired bootstrap CIs.

At nearest observed bitrate, the sequence-level quality difference
`RBA - baseline` has a positive 95% CI for Innovation (`+0.000862`,
`[+0.000236,+0.001563]`), Random (`+0.004951`,
`[+0.000878,+0.009972]`), and Periodic (`+0.007630`,
`[+0.001540,+0.016428]`). It is not established against Uncertainty
(`-0.001015`, `[-0.004706,+0.001473]`).

The full model does not obtain a positive held-out sequence-level quality CI
over the receiver-belief, innovation/NIS, sender-only, or channel-feature
ablations. Consequently these runs complete the requested evidence tables,
but they do not support a strong causal receiver-belief-aware or channel-aware
claim. In particular, the current utility lacks delivery probability/cost and
SNR does not drive delivery.
