import csv
import statistics
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from spatial_engine.brute_force import (
    BruteForceIndex,
)
from spatial_engine.kdtree import (
    KDTreeIndex,
)
from spatial_engine.kdtree_optimized import (
    LeafKDTreeIndex,
)


def measure(factory, points, queries, expected):

    builds = []
    searches = []

    for _ in range(3):

        start = time.perf_counter()
        index = factory(points)

        builds.append(
            time.perf_counter() - start
        )

        index.query(queries[:5])

        start = time.perf_counter()

        distances, indices = index.query(queries)

        searches.append(
            time.perf_counter() - start
        )

        np.testing.assert_allclose(
            distances, expected,
            rtol=1e-10, atol=1e-10,
        )

        actual = np.linalg.norm(
            queries - points[indices], axis=1
        )

        np.testing.assert_allclose(
            actual, expected,
            rtol=1e-10, atol=1e-10,
        )

    visited_pct = None

    if isinstance(index, (KDTreeIndex, LeafKDTreeIndex)):

        _, _, visited = index.query(
            queries, return_stats=True
        )

        visited_pct = (
            visited.mean() / len(points) * 100
        )

    elif isinstance(index, BruteForceIndex):
        visited_pct = 100.0

    return {
        "build_ms": statistics.median(builds) * 1000,
        "query_ms": statistics.median(searches) * 1000,
        "visited_pct": visited_pct,
        "accuracy": "PASS",
    }


def main():

    rng = np.random.default_rng(42)
    all_rows = []

    methods = {
        "BruteForce": BruteForceIndex,
        "KDTreeV1": KDTreeIndex,
        **{
            f"KDTreeV2_L{size}":
                lambda p, s=size:
                    LeafKDTreeIndex(p, leaf_size=s)
            for size in [4, 8, 16, 32, 64]
        },
        "SciPyKDTree": cKDTree,
    }

    for n in [1000, 10000, 50000]:

        points = rng.uniform(
            0, 500, (n, 3)
        )

        queries = rng.uniform(
            0, 500, (200, 3)
        )

        expected, _ = BruteForceIndex(
            points
        ).query(queries)

        rows = []

        for name, factory in methods.items():

            result = measure(
                factory,
                points,
                queries,
                expected,
            )

            rows.append({
                "points": n,
                "method": name,
                **result,
            })

        brute_ms = rows[0]["query_ms"]
        v1_ms = rows[1]["query_ms"]

        print(f"\n=== Reference points: {n:,} ===")

        print(
            f"{'Method':<18}"
            f"{'Build(ms)':>12}"
            f"{'Query(ms)':>12}"
            f"{'vs BF':>10}"
            f"{'vs V1':>10}"
            f"{'Visit %':>12}"
        )

        for row in rows:

            row["speedup_vs_brute"] = (
                brute_ms / row["query_ms"]
            )

            row["speedup_vs_v1"] = (
                v1_ms / row["query_ms"]
            )

            visit = (
                "-"
                if row["visited_pct"] is None
                else f"{row['visited_pct']:.4f}"
            )

            print(
                f"{row['method']:<18}"
                f"{row['build_ms']:>12.4f}"
                f"{row['query_ms']:>12.4f}"
                f"{row['speedup_vs_brute']:>10.2f}"
                f"{row['speedup_vs_v1']:>10.2f}"
                f"{visit:>12}"
            )

            all_rows.append(row)

    output = (
        Path.home()
        / "spatial_benchmarks"
        / "kdtree_optimization.csv"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0])
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\nAll accuracy checks passed.")
    print("Saved:", output)


if __name__ == "__main__":
    main()
