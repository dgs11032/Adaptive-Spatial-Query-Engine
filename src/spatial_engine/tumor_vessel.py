import time

import numpy as np

from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from spatial_engine.geometry import (
    validate_affine,
    voxel_to_world,
)

from spatial_engine.queries import (
    SpatialQueryEngine,
)


RADII_MM = (1, 3, 5, 10, 20)

# Task08 and the delivered TCGA adapter share the exact label contract:
# 1 = vessel and 2 = tumor.  The physical distance algorithm remains unchanged.
VESSEL_DATASETS = {"Task08", "TCGA-LIHC"}

METHODS = {
    "custom_kdtree",
    "scipy_kdtree",
    "edt",
}


def summarize_distances(distances):

    distances = np.asarray(
        distances, dtype=np.float64
    )

    if (
        distances.ndim != 1
        or len(distances) == 0
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
    ):
        raise ValueError("Invalid distances")

    features = {
        "tv_distance_min_mm":
            float(distances.min()),
        "tv_distance_mean_mm":
            float(distances.mean()),
        "tv_distance_median_mm":
            float(np.median(distances)),
        "tv_distance_std_mm":
            float(distances.std()),
        "tv_distance_p10_mm":
            float(np.percentile(distances, 10)),
        "tv_distance_p90_mm":
            float(np.percentile(distances, 90)),
        "tv_distance_max_mm":
            float(distances.max()),
    }

    for radius in RADII_MM:
        features[
            f"tv_within_{radius}mm_ratio"
        ] = float(np.mean(distances <= radius))

    return features


def compute_tumor_vessel_distances(
    mask,
    dataset,
    method="scipy_kdtree",
    leaf_size=64,
    chunk_size=16384,
):

    if dataset not in VESSEL_DATASETS:
        raise ValueError(
            "Vessel analysis requires a Task08-compatible label map"
        )

    if method not in METHODS:
        raise ValueError("Unknown distance method")

    if mask.spatial_unit != "mm":
        raise ValueError("Spatial unit not confirmed")

    if mask.data.ndim != 3:
        raise ValueError("Expected 3D mask")

    if (
        not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("Invalid chunk size")

    start = time.perf_counter()

    affine = validate_affine(mask.affine)

    tumor = np.argwhere(mask.data == 2)
    vessel = np.argwhere(mask.data == 1)

    if len(tumor) == 0:
        raise ValueError("No tumor region")

    if len(vessel) == 0:
        raise ValueError("No vessel region")

    lower = np.minimum(
        tumor.min(axis=0),
        vessel.min(axis=0),
    )

    upper = np.maximum(
        tumor.max(axis=0),
        vessel.max(axis=0),
    ) + 1

    crop_shape = tuple(
        int(x) for x in upper - lower
    )

    crop_voxels = int(np.prod(crop_shape))

    preparation_seconds = (
        time.perf_counter() - start
    )

    build_start = time.perf_counter()

    if method == "edt":

        linear = affine[:3, :3]

        spacing = np.linalg.norm(
            linear, axis=0
        )

        direction = linear / spacing

        if not np.allclose(
            direction.T @ direction,
            np.eye(3),
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError(
                "EDT requires orthogonal voxel axes"
            )

        slices = tuple(
            slice(int(a), int(b))
            for a, b in zip(lower, upper)
        )

        crop = mask.data[slices]

        # Zero voxels represent vessels.
        field = distance_transform_edt(
            crop != 1,
            sampling=spacing,
        )

        build_seconds = (
            time.perf_counter() - build_start
        )

        query_start = time.perf_counter()

        local_tumor = tumor - lower

        distances = field[
            tuple(local_tumor.T)
        ]

        del field

    else:

        vessel_world = voxel_to_world(
            vessel, affine
        )

        if method == "custom_kdtree":
            index = SpatialQueryEngine(
                vessel_world,
                leaf_size=leaf_size,
            )
        else:
            index = cKDTree(vessel_world)

        build_seconds = (
            time.perf_counter() - build_start
        )

        query_start = time.perf_counter()

        distances = np.empty(
            len(tumor), dtype=np.float64
        )

        for i in range(
            0, len(tumor), chunk_size
        ):
            j = min(
                i + chunk_size, len(tumor)
            )

            queries = voxel_to_world(
                tumor[i:j], affine
            )

            d, _ = index.query(queries)
            distances[i:j] = d

    query_seconds = (
        time.perf_counter() - query_start
    )

    features = summarize_distances(distances)

    return {
        "method": method,
        "distance_definition":
            "voxel_center_to_nearest_vessel_voxel_center",
        "tumor_voxels": len(tumor),
        "vessel_voxels": len(vessel),
        "full_grid_voxels": int(mask.data.size),
        "crop_grid_voxels": crop_voxels,
        "preparation_seconds": preparation_seconds,
        "build_seconds": build_seconds,
        "query_seconds": query_seconds,
        "total_seconds":
            time.perf_counter() - start,
        "distances_mm": distances,
        "features": features,
    }
