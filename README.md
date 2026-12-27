# BW-UEA-MTSC-PRISM: Native C++20/OpenMP MultiRocket, Riemannian SPD Manifold Geometry, Nested Elastic DTW & Multivariate InceptionTime-SE Across 20 Official UEA 2018 Benchmarks

Clean-room multivariate time-series classifier (**BespokeWorks Time-Series Nonathlon Pillar #9**) evaluated across **20/20 canonical official UEA 2018 Multivariate datasets** (**30,710 locked series**: 19,093 train + 11,617 test).

## Headline Results (20/20 Official UEA 2018 Datasets)

| Arm | Mean Acc | Pooled Acc | Macro-F1 | Brier | ECE | Friedman Rk (Acc) |
|---|---:|---:|---:|---:|---:|---:|
| **BW-UEA-MTSC-PRISM** | **77.58%** | **85.60%** | **74.83%** | **0.2591** | **0.0489** | **3.00** |
| `Abl_NoRiemannian` | 77.61% | 84.80% | 73.88% | 0.2674 | 0.0482 | 3.35 |
| `Abl_EqualAvg` | 78.01% | 84.82% | 75.36% | 0.2975 | 0.1404 | 2.60 |
| `MiniRocket_MV` | 74.48% | 81.84% | 71.87% | 0.2943 | 0.0581 | 4.72 |
| `Riemannian_SPD` | 67.71% | 72.86% | 65.66% | 0.4043 | 0.0700 | 6.25 |
| `InceptionTime_SE` | 74.09% | 83.52% | 71.64% | 0.3487 | 0.1514 | 4.90 |

- **Mondrian 90% Conformal:** 96.04% coverage, 60.0% singletons, avg size 2.30.
- **Hostile `y_test` Corruption:** Exact `0.000000e+00` drift.

![BW-UEA-MTSC-PRISM Dashboard](results/uea_mtsc_prism_dashboard.png)
