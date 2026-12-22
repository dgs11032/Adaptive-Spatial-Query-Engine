# Adaptive Spatial Query Engine

**Which spatial index should a 3D search use when the query radius changes?**

I built a Python engine to measure distances between tumors and blood vessels in a team project on liver CT. This repository isolates my spatial search implementation so that anyone can compare spatial indexes on synthetic point clouds without medical images or cloud access.

**169 tests passed on macOS** · [Benchmark results](#benchmark-results) · [How the engine works](#how-the-engine-works) · [Run locally](#run-locally)

In my radius search benchmark, the **KD-tree** was fastest among the three fixed indexes at radius 0.05. At radius 0.30, **spatial hashing** was fastest. The automatic selector chose hashing both times, missing the faster option for the smaller search.

## My contribution

I designed and implemented the spatial analysis component of a collaborative medical imaging research project.

My work focused on:

- Implementing spatial indexing algorithms from scratch in Python.
- Supporting nearest-neighbor, KNN, radius and axis-aligned range queries.
- Developing a workload-aware adaptive index selection engine.
- Optimizing KD-tree construction and query execution.
- Designing reusable spatial indexes for repeated queries.
- Building reproducible benchmarks and correctness tests.
- Extracting tumor–vessel spatial features from 3D medical images.

The original application uses physical coordinates to express distances in millimeters. The standalone benchmarks use synthetic, unitless coordinates.

## Benchmark results

### How does the search radius affect performance?

The experiment uses 4,096 reference points and 64 query centers generated with a fixed random seed.

Increasing the search radius sixfold raised the total number of matching point–center pairs from **139 to 21,138**.

Every query result was verified against an exhaustive NumPy search.

| Radius | Hits | KD-tree | Spatial Hash | Octree | Adaptive |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 139 | **1.974** | 4.254 | 4.614 | 4.212 |
| 0.30 | 21,138 | 7.969 | **4.896** | 20.949 | 4.858 |

*Median execution time in milliseconds per batch. Bold indicates the fastest fixed index.*

Each measurement consists of five timed runs after one warm-up. A fresh engine is created for every run with caching disabled. The measurements include index construction and query execution.

### Key observations

- **KD-tree** achieved the lowest latency among fixed indexes for the smaller radius.
- **Spatial hashing** achieved the lowest latency among fixed indexes for the larger radius.
- **Octree** showed the largest increase in execution time as the radius increased.
- The adaptive engine selected spatial hashing for both workloads.

The adaptive and fixed spatial hashing paths were measured separately, so small timing differences can reflect run-to-run variation.

### Experimental environment

| Component | Configuration |
|---|---|
| Operating system | macOS |
| Architecture | Apple Silicon (ARM64) |
| Python | 3.12 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| pytest | 9.2.0 |
| Automated tests | **169 passed** |
| Test execution time | 7.69 seconds |

## How the engine works

### Spatial index implementations

| Algorithm | Implementation focus |
|---|---|
| [Brute Force](src/spatial_engine/brute_force.py) | Exhaustive search without index construction |
| [KD-Tree](src/spatial_engine/kdtree.py) | Recursive spatial partitioning and branch pruning |
| [Optimized KD-Tree](src/spatial_engine/kdtree_optimized.py) | Median partitioning and vectorized leaf evaluation |
| [Spatial Hashing](src/spatial_engine/spatial_hash.py) | Grid-based indexing and local candidate retrieval |
| [Octree](src/spatial_engine/octree.py) | Hierarchical subdivision of 3D space |

### Supported queries

| Query | Description |
|---|---|
| Nearest Neighbor | Find the closest reference point |
| K-Nearest Neighbors | Retrieve the K closest reference points |
| Radius Search | Retrieve points within a specified distance |
| Range Search | Retrieve points inside an axis-aligned bounding box |

### Adaptive index selection

The [adaptive engine](src/spatial_engine/adaptive_engine.py) identifies eligible search backends and estimates their execution costs based on workload characteristics.

The selection process considers:

- Number of reference points
- Number of query points
- Query type and search parameters
- Estimated result size
- Index construction cost
- Availability of reusable indexes

For radius queries, the engine estimates the expected number of results using point density and the volume of the search sphere, capped at the total number of reference points.

The engine also supports measurement-based calibration and amortized cost estimation for repeated queries.

### Index reuse and amortized cost

Building a spatial index introduces an initial computational cost. Reusing the same index across multiple queries can distribute this cost over subsequent requests.

The engine supports:

- Prepared point clouds with immutable reference coordinates.
- Cached spatial indexes.
- Configurable cache capacity.
- Reusable geometry statistics.
- Amortized cost-aware backend selection.

## Medical imaging application

The original motivation for this engine was the analysis of spatial relationships between tumors and blood vessels in three-dimensional liver CT images.

The implementation includes:

- Voxel-to-world coordinate transformation.
- Tumor–vessel distance computation.
- Spatial neighborhood analysis.
- KD-tree and Euclidean distance transform approaches.
- Spatial feature extraction for downstream analysis.

Implementation: [Tumor–vessel spatial features](src/spatial_engine/tumor_vessel.py)

The repository excludes original medical images, patient-level data and private team infrastructure.

## Limitations and future work

### Adaptive selection accuracy

At radius 0.05, the adaptive engine required 4.212 ms, while the fixed KD-tree required 1.974 ms.

This result highlights a limitation of the current selection heuristic. Further experiments are needed to determine how accurately the cost model predicts the relative performance of candidate indexes.

### Planned improvements

- Evaluate a wider range of search radii and point densities.
- Compare estimated and observed result sizes.
- Measure index construction and query execution separately.
- Evaluate spatially clustered and non-uniform point distributions.
- Improve calibration for repeated workloads.
- Investigate memory usage and latency trade-offs at larger scales.

## Run locally

Requires Python 3.11 or newer.

### Installation

```bash
git clone https://github.com/dgs11032/Adaptive-Spatial-Query-Engine.git
cd Adaptive-Spatial-Query-Engine

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e ".[test]"
```

### Run the example

```bash
python examples/compare_radius.py
```

### Run the test suite

```bash
python -m pytest -q
```

### Example usage

```python
import numpy as np
from spatial_engine import adaptive_engine

engine = adaptive_engine.AdaptiveSpatialQueryEngine()

points = np.array([
    [0., 0., 0.],
    [1., 0., 0.],
    [3., 0., 0.]
])

centers = np.array([[0.4, 0., 0.]])

run = engine.radius_search(
    points,
    centers,
    radius=0.7
)

print(run.selected_backend)
print(np.sort(run.result["indices"][0]).tolist())
# [0, 1]
```

## Repository structure

| Directory | Description |
|---|---|
| [src/spatial_engine/](src/spatial_engine/) | Spatial indexes, query algorithms and adaptive selection |
| [benchmarks/](benchmarks/) | Performance comparison and calibration experiments |
| [tests/](tests/) | Automated correctness and regression tests |
| [examples/](examples/) | Standalone execution examples |

## Technology stack

`Python` `NumPy` `SciPy` `pytest` `Git`

---

**Yerim Kim** · SKKU × AWS AI Campus · December 2026

Developed as part of a collaborative medical imaging research project.

Research and educational purposes only.
