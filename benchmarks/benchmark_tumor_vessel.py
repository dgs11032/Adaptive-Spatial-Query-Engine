import csv
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spatial_engine.tumor_vessel import (
    compute_tumor_vessel_distances,
)


def make_case(size, tumor_radius):

    x, y, z = np.ogrid[
        :size, :size, :size
    ]

    center = size // 2

    tumor = (
        (x - center)**2
        + (y - center)**2
        + (z - center)**2
        <= tumor_radius**2
    )

    vessel = np.broadcast_to(
        (
            (x - int(size * 0.8))**2
            + (y - center)**2
        ) <= 4**2,
        (size, size, size),
    )

    data = np.zeros(
        (size, size, size),
        dtype=np.uint8,
    )

    data[vessel] = 1
    data[tumor] = 2

    return SimpleNamespace(
        data=data,
        affine=np.eye(4),
        spatial_unit="mm",
    )


def main():

    rows = []

    methods = [
        "custom_kdtree",
        "scipy_kdtree",
        "edt",
    ]

    for size, radius in [
        (64, 5),
        (128, 10),
        (128, 20),
    ]:

        mask = make_case(size, radius)

        expected = None

        print(
            f"\n=== Grid {size}^3 / "
            f"Tumor radius {radius} ===",
            flush=True,
        )

        for method in methods:

            results = []

            for _ in range(3):

                result = (
                    compute_tumor_vessel_distances(
                        mask,
                        "Task08",
                        method=method,
                    )
                )

                if expected is None:
                    expected = result[
                        "distances_mm"
                    ].copy()

                np.testing.assert_allclose(
                    result["distances_mm"],
                    expected,
                    atol=1e-10,
                    rtol=1e-10,
                )

                results.append(result)

            row = {
                "grid_size": size,
                "tumor_radius": radius,
                "method": method,
                "tumor_voxels":
                    result["tumor_voxels"],
                "vessel_voxels":
                    result["vessel_voxels"],
                "full_grid_voxels":
                    result["full_grid_voxels"],
                "crop_grid_voxels":
                    result["crop_grid_voxels"],
                "accuracy": "PASS",
            }

            for name in [
                "preparation_seconds",
                "build_seconds",
                "query_seconds",
                "total_seconds",
            ]:

                row[name] = statistics.median(
                    r[name] for r in results
                )

            rows.append(row)

            print(
                f"{method:18} "
                f"Build: {row['build_seconds']*1000:9.3f}ms "
                f"Query: {row['query_seconds']*1000:9.3f}ms "
                f"Total: {row['total_seconds']*1000:9.3f}ms "
                "PASS",
                flush=True,
            )

    output = (
        Path.home()
        / "spatial_benchmarks"
        / "tumor_vessel_benchmark.csv"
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

    print("\nAll distance checks passed.")
    print("Saved:", output)


if __name__ == "__main__":
    main()
