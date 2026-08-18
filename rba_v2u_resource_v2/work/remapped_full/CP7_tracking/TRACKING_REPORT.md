# V2U4Real/AB3DMOT tracking evaluation

- Protocol: `official-train -> train/validation; official-val -> test`
- Evaluation split: `test (official-val)`
- Sequences/frames: 9 / 2474
- Class: vehicle (`car` + `truck`)
- Association: Hungarian, oriented 3D IoU >= 0.25
- AMOTA/AMOTP/sAMOTA: normalized over 40 non-zero recall slots; unreachable slots contribute zero
- All displayed tracking metrics are percentages except IDS/FRAG.

## Results

| Policy | AMOTA | AMOTP | sAMOTA | MOTA | MOTP | MT | ML | IDS | FRAG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_coop | 9.98 | 31.33 | 43.02 | 36.47 | 66.61 | 6.83 | 88.29 | 7 | 25 |
| all | 10.28 | 33.65 | 44.10 | 34.62 | 67.91 | 6.83 | 86.83 | 30 | 50 |
| periodic_3 | 10.16 | 33.27 | 43.32 | 35.74 | 67.29 | 8.78 | 83.90 | 30 | 51 |
| random_30 | 10.09 | 33.34 | 43.28 | 35.83 | 66.95 | 8.78 | 83.90 | 20 | 42 |
| uncertainty | 9.70 | 32.80 | 42.78 | 36.11 | 66.67 | 6.83 | 87.32 | 6 | 20 |
| innovation | 9.53 | 32.85 | 43.07 | 35.99 | 65.86 | 7.32 | 85.37 | 5 | 33 |
| learned | 9.73 | 32.73 | 43.23 | 36.11 | 65.93 | 8.29 | 84.88 | 9 | 37 |

## Interpretation boundary

Metric formulas follow public AB3DMOT. V2U4Real did not publish its dataset adapter/evaluator, so exact numerical identity with its table cannot be independently guaranteed.
