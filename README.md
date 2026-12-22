# Adaptive Spatial Query Engine

**When is it worth building a spatial index, and which one should you use?**

I built this engine to study distances between tumors and vessels in 3D liver CT scans as part of a team project. This repository contains my spatial search implementation and synthetic benchmarks. It runs without scans, cloud credentials or the team's preprocessing pipeline.

The engine supports exact nearest-neighbor, k-nearest-neighbor, radius and axis-aligned box queries. You can select a backend explicitly or let the [adaptive engine](src/spatial_engine/adaptive_engine.py) choose one based on the workload.

## Try it locally

Use Python 3.11 or newer. From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python examples/compare_radius.py
python -m pytest -q
```

The [example](examples/compare_radius.py) generates 4,096 points and 64 query centers with a fixed seed. It checks every result against an exhaustive NumPy search before reporting timings. To see the selected index for a single query, try

```python
import numpy as np
from spatial_engine.adaptive_engine import AdaptiveSpatialQueryEngine

points = np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]])
centers = np.array([[0.4, 0., 0.]])
run = AdaptiveSpatialQueryEngine().radius_search(points, centers, radius=0.7)
print(run.selected_backend)
print(np.sort(run.result["indices"][0]).tolist())  # [0, 1]
```

## Benchmark results

### Changing only the radius changed the fastest index

Median milliseconds per batch, including index construction, across five timed runs after one warm-up. Each run starts with a new engine. Hits count point–center pairs across all 64 queries.

| Radius | Hits | KD-tree | Spatial hash | Octree | Automatic choice |
|---:|---:|---:|---:|---:|---|
| 0.05 | 139 | **5.792** | 9.131 | 8.862 | Spatial hash |
| 0.30 | 21,138 | 17.638 | **10.394** | 52.274 | Spatial hash |

The policy chose the same index both times. It missed the faster KD-tree at the smaller radius. A useful next experiment is to estimate how many points a query will return before choosing an index.

### Does calibration help?

The [multi-query benchmark](benchmarks/benchmark_adaptive_multi_query.py) separates calibration from evaluation. It compares four synthetic workloads with cold and warm indexes, giving eight selection decisions per policy.

| Unrestricted policy | Matched the fastest eligible fixed backend |
|---|---:|
| Without calibration | 2 / 8 |
| With calibration | 4 / 8 |

All 620 benchmark records passed the correctness checks. Matching a backend measures selection accuracy. The policy also takes time to run. On a cold, dense grid radius query, the calibrated policy chose spatial hashing and took **2.117 ms**. Calling SciPy's KD-tree directly took **0.452 ms**. See the [full comparison](docs/selection.md) for all eight cases.

To repeat the comparison and study how index construction cost spreads over repeated queries, run

```bash
export OPENBLAS_NUM_THREADS=1
python benchmarks/benchmark_adaptive_multi_query.py --mode quick --repeats 5 --no-subprocess-peak-rss --out-dir benchmark_runs/multi
python benchmarks/benchmark_amortized_series.py --mode quick --out-dir benchmark_runs/series
```

These measurements come from one Windows run with Python 3.12.2, NumPy 2.5.5 and SciPy 1.18.1. The quick benchmark is small. Hardware, point distributions and index reuse can change the ranking.

## Explore the implementation

- [KD-tree](src/spatial_engine/kdtree_optimized.py), [spatial hashing](src/spatial_engine/spatial_hash.py) and [octree](src/spatial_engine/octree.py) implement alternative indexing strategies.
- [Prepared point clouds](src/spatial_engine/prepared_benchmarking.py) separate reusable setup from query execution.
- [Tumor–vessel features](src/spatial_engine/tumor_vessel.py) show how the geometry routines fit the original imaging problem.
- [Tests](tests/) cover search results, geometry, policy decisions and benchmark behavior.

Research software by Yerim Kim. The synthetic benchmarks evaluate computational behavior only.
