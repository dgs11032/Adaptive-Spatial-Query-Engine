# Selection audit

Each row compares the strategy chosen by a policy with the fastest eligible fixed strategy measured for the same workload and index cache state. Latencies are median milliseconds across five repetitions. Selection matches compare names, so timings can differ even on a match.

| Workload | Cache | Policy | Chosen | Fastest fixed | Policy ms | Fixed ms |
|---|---|---|---|---|---:|---:|
| eval-knn-uniform-1k-k10 | cold | adaptive_calibrated | scipy_kdtree | scipy_kdtree | 0.452 | 0.356 |
| eval-knn-uniform-1k-k10 | cold | adaptive_uncalibrated | scipy_kdtree | scipy_kdtree | 0.370 | 0.356 |
| eval-knn-uniform-1k-k10 | warm | adaptive_calibrated | scipy_kdtree | scipy_kdtree | 0.290 | 0.225 |
| eval-knn-uniform-1k-k10 | warm | adaptive_uncalibrated | scipy_kdtree | scipy_kdtree | 0.207 | 0.225 |
| eval-nn-tubular-1k | cold | adaptive_calibrated | brute_force | brute_force | 0.328 | 0.205 |
| eval-nn-tubular-1k | cold | adaptive_uncalibrated | scipy_kdtree | brute_force | 0.319 | 0.205 |
| eval-nn-tubular-1k | warm | adaptive_calibrated | scipy_kdtree | scipy_kdtree | 0.345 | 0.192 |
| eval-nn-tubular-1k | warm | adaptive_uncalibrated | kd_tree | scipy_kdtree | 1.325 | 0.192 |
| eval-radius-grid-1k-dense | cold | adaptive_calibrated | spatial_hash | scipy_kdtree | 2.117 | 0.452 |
| eval-radius-grid-1k-dense | cold | adaptive_uncalibrated | spatial_hash | scipy_kdtree | 2.046 | 0.452 |
| eval-radius-grid-1k-dense | warm | adaptive_calibrated | spatial_hash | scipy_kdtree | 1.569 | 0.367 |
| eval-radius-grid-1k-dense | warm | adaptive_uncalibrated | spatial_hash | scipy_kdtree | 1.136 | 0.367 |
| eval-range-clustered-1k-sparse | cold | adaptive_calibrated | spatial_hash | spatial_query_engine | 1.347 | 0.566 |
| eval-range-clustered-1k-sparse | cold | adaptive_uncalibrated | spatial_hash | spatial_query_engine | 1.294 | 0.566 |
| eval-range-clustered-1k-sparse | warm | adaptive_calibrated | spatial_hash | spatial_query_engine | 0.277 | 0.201 |
| eval-range-clustered-1k-sparse | warm | adaptive_uncalibrated | spatial_hash | spatial_query_engine | 0.207 | 0.201 |

The quick matrix has only four evaluation workloads. Cold builds a fresh index, while warm primes the eligible indexes. See the [run settings](../README.md#benchmark-results).
