import statistics
import time

import numpy as np

from scipy.spatial import cKDTree

from spatial_engine.kdtree import (
    KDTreeIndex,
)

from spatial_engine.brute_force import (
    BruteForceIndex,
)


def benchmark(points, queries, repeats=3):

    reference_dist, _ = (
        BruteForceIndex(points).query(queries)
    )

    methods = {
        "BruteForce": BruteForceIndex,
        "CustomKDTree": KDTreeIndex,
        "SciPyKDTree": cKDTree,
    }

    rows = []

    for name, factory in methods.items():

        build_times = []
        query_times = []

        for _ in range(repeats):

            start = time.perf_counter()

            index = factory(points)

            build_times.append(
                time.perf_counter() - start
            )

            # Warm-up
            index.query(queries[:5])

            start = time.perf_counter()

            distances, indices = index.query(
                queries
            )

            query_times.append(
                time.perf_counter() - start
            )

            np.testing.assert_allclose(
                distances,
                reference_dist,
                atol=1e-10,
                rtol=1e-10,
            )

            actual_dist = np.linalg.norm(
                queries - points[indices],
                axis=1,
            )

            np.testing.assert_allclose(
                actual_dist,
                reference_dist,
                atol=1e-10,
                rtol=1e-10,
            )

        row = {
            "method": name,
            "build_ms": (
                statistics.median(build_times)
                * 1000
            ),
            "query_ms": (
                statistics.median(query_times)
                * 1000
            ),
            "accuracy": "PASS",
            "visited_pct": None,
        }

        if name == "CustomKDTree":

            _, _, visited = index.query(
                queries,
                return_stats=True,
            )

            row["visited_pct"] = (
                visited.mean()
                / len(points)
                * 100
            )

        elif name == "BruteForce":
            row["visited_pct"] = 100.0

        rows.append(row)

    baseline = rows[0]["query_ms"]

    for row in rows:

        row["speedup"] = (
            baseline / row["query_ms"]
        )

    return rows


def main():

    rng = np.random.default_rng(42)

    for n in [1000, 10000, 50000]:

        points = rng.uniform(
            0, 500, size=(n, 3)
        )

        queries = rng.uniform(
            0, 500, size=(200, 3)
        )

        print("\n" + "=" * 80)
        print(f"Reference points: {n:,}")
        print(f"Query points: {len(queries)}")
        print("=" * 80)

        results = benchmark(points, queries)

        for r in results:

            print(f"\nMethod: {r['method']}")
            print(
                f"Build: {r['build_ms']:.4f} ms"
            )
            print(
                f"Query: {r['query_ms']:.4f} ms"
            )
            print(
                f"Speedup: {r['speedup']:.2f}x"
            )
            print(
                f"Accuracy: {r['accuracy']}"
            )

            if r["visited_pct"] is not None:

                print(
                    "Visited points: "
                    f"{r['visited_pct']:.4f}%"
                )

                print(
                    "Pruning rate: "
                    f"{100-r['visited_pct']:.4f}%"
                )


if __name__ == "__main__":
    main()
