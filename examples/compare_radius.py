"""Run from the repository root after installing the package."""
from statistics import median
from time import perf_counter

import numpy as np

from spatial_engine.adaptive_engine import AdaptiveSpatialQueryEngine


def main():
    rng = np.random.default_rng(42)
    points = rng.random((4096, 3))
    queries = rng.random((64, 3))
    print("radius | hits | requested | selected | median ms")
    for radius in (0.05, 0.30):
        expected = [
            np.flatnonzero(np.linalg.norm(points - q, axis=1) <= radius)
            for q in queries
        ]
        for backend in ("spatial_query_engine", "spatial_hash", "octree", None):
            timings = []
            for repeat in range(6):
                engine = AdaptiveSpatialQueryEngine()
                start = perf_counter()
                run = engine.radius_search(
                    points, queries, radius=radius, backend=backend, use_cache=False
                )
                elapsed = (perf_counter() - start) * 1000
                for ids, truth in zip(run.result["indices"], expected, strict=True):
                    np.testing.assert_array_equal(np.sort(ids), truth)
                if repeat:
                    timings.append(elapsed)
            print(f"{radius:.2f} | {sum(map(len, expected))} | {backend or 'auto'} | "
                  f"{run.selected_backend} | {median(timings):.3f}")


if __name__ == "__main__":
    main()

