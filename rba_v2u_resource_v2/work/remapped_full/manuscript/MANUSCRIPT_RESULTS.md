# Real-data results for `rba_update_manuscript.pdf`

Protocol: official-train → train/validation; all official-val → held-out test. This is not an official-test benchmark.

## Replacement for Table 5

Real archive materialization, official PointPillar cache generation, the full held-out run, eleven unit/protocol tests, and public AB3DMOT-compatible tracking evaluation are complete.

## Replacement for Table 6

| Policy | AMOTA ↑ | MOTA ↑ | RMSEp ↓ | bit/s ↓ | Send% ↓ |
|---|---:|---:|---:|---:|---:|
| no_coop | 9.982 | 36.467 | 1.227 | 0.00 | 0.00% |
| all | 10.276 | 34.616 | 1.239 | 2119.51 | 100.00% |
| periodic_3 | 10.159 | 35.736 | 1.221 | 713.79 | 33.68% |
| random_30 | 10.090 | 35.833 | 1.215 | 631.40 | 29.79% |
| uncertainty | 9.697 | 36.113 | 1.274 | 137.04 | 6.47% |
| innovation | 9.526 | 35.992 | 1.259 | 145.45 | 6.86% |
| learned | 9.734 | 36.113 | 1.249 | 141.24 | 6.66% |

## Replacement for Table 7

| Variant | Spearman ↑ | AUROC ↑ | AMOTA ↑ | Q ↑ | bit/s ↓ |
|---|---:|---:|---:|---:|---:|
| full_feature_set | 0.550388 | 0.698819 | 9.734 | 0.069487 | 141.24 |
| without_receiver_belief | 0.548967 | 0.697762 | 10.037 | 0.069654 | 204.30 |
| without_innovation_nis | 0.498841 | 0.653052 | 9.913 | 0.069631 | 143.77 |
| sender_confidence_only | 0.187106 | 0.523886 | 10.424 | 0.069433 | 435.51 |
| without_channel_features | 0.550374 | 0.698829 | 9.709 | 0.069532 | 144.61 |

Paired sequence bootstrap below uses `full − ablation` (2,000 resamples).

| Ablation | ΔQ (full − ablation) | 95% CI |
|---|---:|---:|
| without_receiver_belief | 0.000056 | [-0.001026, 0.001224] |
| without_innovation_nis | -0.002127 | [-0.005513, 0.000014] |
| sender_confidence_only | -0.001779 | [-0.005541, 0.000822] |
| without_channel_features | -0.000167 | [-0.000553, 0.000051] |

## Codec ablation

| Codec | Payload bits | AMOTA ↑ | Q ↑ | bit/s ↓ |
|---|---:|---:|---:|---:|
| quantized_fixed_length | 208 | 9.734 | 0.069487 | 141.24 |
| float32_byte_aligned | 448 | 9.792 | 0.069436 | 304.22 |

## RBA channel sweep

| Delay ms | Loss | AMOTA ↑ | Q ↑ | bit/s ↓ | Send% ↓ | Delivery% ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 9.734 | 0.069487 | 141.24 | 6.66% | 100.00% |
| 0 | 0.1 | 9.743 | 0.069744 | 149.65 | 7.06% | 90.45% |
| 0 | 0.3 | 9.673 | 0.069375 | 165.63 | 7.81% | 74.11% |
| 100 | 0.0 | 9.734 | 0.069487 | 141.24 | 6.66% | 100.00% |
| 100 | 0.1 | 9.743 | 0.069744 | 149.65 | 7.06% | 90.45% |
| 100 | 0.3 | 9.673 | 0.069375 | 165.63 | 7.81% | 74.11% |
| 300 | 0.0 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 300 | 0.1 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 300 | 0.3 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 500 | 0.0 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 500 | 0.1 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 500 | 0.3 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 1000 | 0.0 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 1000 | 0.1 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |
| 1000 | 0.3 | not evaluated | 0.064871 | 339.66 | 16.03% | 0.00% |

## Nearest-bitrate rule-trigger comparison

The operating point is selected by distance to the default RBA test bitrate; test quality is not used for selection.

| Family | bit/s ↓ | Q ↑ | AMOTA ↑ | MOTA ↑ |
|---|---:|---:|---:|---:|
| uncertainty | 137.04 | 0.068630 | 9.697 | 36.113 |
| innovation | 145.45 | 0.068878 | 9.526 | 35.992 |
| random | 139.56 | 0.066934 | 10.085 | 36.990 |
| periodic | 146.29 | 0.065961 | 10.045 | 36.661 |

Paired sequence bootstrap below uses `RBA − baseline` (2,000 resamples).

| Baseline | ΔQ (RBA − baseline) | 95% CI | Positive CI? |
|---|---:|---:|:---:|
| uncertainty | -0.001015 | [-0.004706, 0.001473] | no |
| innovation | 0.000862 | [0.000236, 0.001563] | yes |
| random | 0.004951 | [0.000878, 0.009972] | yes |
| periodic | 0.007630 | [0.001540, 0.016428] | yes |

At the nearest observed bitrate, the positive-CI quality claim is supported against Innovation, Random, and Periodic, but not against Uncertainty. The receiver-belief, innovation/NIS, and channel-feature ablations do not show a positive held-out sequence-level quality CI for the full model. These negative/inconclusive results must remain visible in any manuscript update.

## Interpretation boundary

The public AB3DMOT metric definitions are reproduced in-repository. The unpublished V2U4Real adapter and official-test annotations are unavailable, so these values must be reported as held-out official-val results rather than official-test benchmark numbers.
The current utility label does not include delivery probability or communication cost, and SNR does not drive the delivery model; therefore the evidence supports evaluation under channel impairments, not a channel-aware policy claim.
