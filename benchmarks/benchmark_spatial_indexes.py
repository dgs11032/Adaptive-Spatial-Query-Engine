import csv
import statistics
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from spatial_engine.queries import (
    SpatialQueryEngine,
)
from spatial_engine.spatial_hash import (
    SpatialHashIndex,
)
from spatial_engine.octree import (
    OctreeIndex,
)


def make_points(kind, n, rng):

    if kind == "uniform":

        return rng.uniform(
            0, 500, (n, 3)
        )

    if kind == "clustered":

        centers = rng.uniform(
            50, 450, (8, 3)
        )

        ids = rng.integers(0, 8, n)

        return (
            centers[ids]
            + rng.normal(0, 15, (n, 3))
        )

    if kind == "tubular":

        t = rng.uniform(0, 500, n)

        return np.column_stack([
            250 + 80 * np.sin(t / 80),
            250 + 60 * np.cos(t / 70),
            t,
        ]) + rng.normal(0, 3, (n, 3))

    raise ValueError(kind)


def radius_query(index, queries, radius):

    if isinstance(index, cKDTree):

        return index.query_ball_point(
            queries, radius,
            return_sorted=True,
        )

    return index.query_radius(
        queries, radius
    )


def measure(factory, points, queries, radius, expected):

    builds = []
    searches = []

    for _ in range(3):

        start = time.perf_counter()

        index = factory(points)

        builds.append(
            time.perf_counter() - start
        )

        radius_query(
            index, queries[:5], radius
        )

        start = time.perf_counter()

        result = radius_query(
            index, queries, radius
        )

        searches.append(
            time.perf_counter() - start
        )

        for actual, target in zip(result, expected):

            np.testing.assert_array_equal(
                actual, target
            )

    return {
        "build_ms": statistics.median(builds) * 1000,
        "query_ms": statistics.median(searches) * 1000,
        "mean_matches": float(np.mean([
            len(ids) for ids in expected
        ])),
        "accuracy": "PASS",
    }


def main():

    rng = np.random.default_rng(42)

    methods = {
        "KDTreeV2": SpatialQueryEngine,
        "Hash5": lambda p: SpatialHashIndex(p, 5),
        "Hash10": lambda p: SpatialHashIndex(p, 10),
        "Hash20": lambda p: SpatialHashIndex(p, 20),
        "Octree": OctreeIndex,
        "SciPy": cKDTree,
    }

    rows = []

    for kind in [
        "uniform",
        "clustered",
        "tubular",
    ]:

        points = make_points(
            kind, 50000, rng
        )

        # Query near the actual data distribution.
        queries = points[
            rng.choice(
                len(points), 200,
                replace=False,
            )
        ] + rng.normal(0, 5, (200, 3))

        reference = cKDTree(points)

        for radius in [5, 20, 50]:

            expected = reference.query_ball_point(
                queries, radius,
                return_sorted=True,
            )

            print(
                f"\n=== {kind} | radius={radius} ===",
                flush=True,
            )

            for name, factory in methods.items():

                result = measure(
                    factory,
                    points,
                    queries,
                    radius,
                    expected,
                )

                rows.append({
                    "distribution": kind,
                    "reference_points": len(points),
                    "query_points": len(queries),
                    "radius": radius,
                    "method": name,
                    **result,
                })

                print(
                    f"{name:12} "
                    f"Build={result['build_ms']:9.3f}ms "
                    f"Query={result['query_ms']:9.3f}ms "
                    f"Matches={result['mean_matches']:8.1f} "
                    "PASS",
                    flush=True,
                )

    output = (
        Path.home()
        / "spatial_benchmarks"
        / "spatial_index_comparison.csv"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nAll accuracy checks passed.")
    print("Saved:", output)


if __name__ == "__main__":
    main()
