# Adaptive Index Selection Analysis

[Back to README](../README.md)

## Objective

Evaluate whether the adaptive spatial query engine selects an efficient index under different radius search workloads.

The experiment compares three fixed spatial indexes against the automatic selection policy while keeping the reference point cloud and query centers identical.

## Experimental setup

| Parameter | Value |
|---|---|
| Reference points | 4,096 |
| Query centers | 64 |
| Dimensions | 3 |
| Point distribution | Uniform |
| Random seed | 42 |
| Search radii | 0.05, 0.30 |
| Warm-up runs | 1 |
| Timed repetitions | 5 |
| Cache | Disabled |
| Timing metric | Median latency per batch |
| Environment | macOS, Apple Silicon |

## Index selection results

| Radius | Selected index | Adaptive latency | Fastest fixed index | Fixed latency |
|---:|---|---:|---|---:|
| 0.05 | Spatial Hash | 4.212 ms | KD-Tree | 1.974 ms |
| 0.30 | Spatial Hash | 4.858 ms | Spatial Hash | 4.896 ms |

## Analysis

### Small-radius workload

At radius 0.05, the query batch returned 139 matching point–center pairs.

The KD-tree achieved the lowest fixed-index latency of 1.974 ms, while the adaptive engine selected spatial hashing and required 4.212 ms.

The observed latency gap was 2.238 ms per batch.

This difference includes both index selection and backend execution. Additional profiling is required to isolate their individual costs.

### Large-radius workload

At radius 0.30, the query batch returned 21,138 matching point–center pairs.

Spatial hashing achieved the lowest fixed-index latency of 4.896 ms. The adaptive engine selected the same backend and recorded 4.858 ms.

The small timing difference between these measurements may reflect normal execution variability.

## Current selection strategy

The adaptive engine estimates the relative cost of eligible backends using workload characteristics.

For radius search, the expected result size is estimated from point density and search volume.

$$
E[K] = \min\left(N,\rho \cdot \frac{4}{3}\pi r^3\right)
$$

Where:

- $N$ represents the number of reference points.
- $\rho$ represents the estimated spatial point density.
- $r$ represents the search radius.
- $E[K]$ represents the estimated number of matching points per query.

The selection process also considers index construction cost, query volume and index reuse availability.

Implementation: [AdaptiveSpatialQueryEngine](../src/spatial_engine/adaptive_engine.py)

## Limitations

The experiment covers two search radii and a single synthetic point distribution.

The results demonstrate that the relative performance of spatial indexes can change with query characteristics. Further experiments are required to identify the crossover point and evaluate generalization across different workloads.

## Future experiments

| Experiment | Objective |
|---|---|
| Radius sweep | Identify performance crossover points |
| Density variation | Evaluate sensitivity to point density |
| Clustered point clouds | Assess non-uniform spatial distributions |
| Cache reuse | Measure amortized index construction costs |
| Memory profiling | Compare memory consumption across indexes |
| Calibration analysis | Improve backend selection accuracy |

## Reproduction

From the repository root, run:

```bash
python examples/compare_radius.py
```

The example validates query results against exhaustive NumPy search.

Execution times may vary depending on hardware and runtime conditions.

---

[Benchmark implementation](../examples/compare_radius.py) · [Source code](../src/spatial_engine/) · [README](../README.md)
