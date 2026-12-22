import numpy as np


def validate_affine(affine):
    affine = np.asarray(
        affine, dtype=np.float64
    )

    if affine.shape != (4, 4):
        raise ValueError("Affine must be 4x4")

    if not np.isfinite(affine).all():
        raise ValueError("Non-finite affine")

    if not np.allclose(
        affine[3], [0, 0, 0, 1]
    ):
        raise ValueError("Invalid affine last row")

    if np.linalg.matrix_rank(
        affine[:3, :3]
    ) != 3:
        raise ValueError("Singular affine")

    return affine


def validate_points(points):
    points = np.asarray(
        points, dtype=np.float64
    )

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3)")

    if not np.isfinite(points).all():
        raise ValueError("Non-finite points")

    return points


def voxel_to_world(points, affine):
    points = validate_points(points)
    affine = validate_affine(affine)

    return (
        points @ affine[:3, :3].T
        + affine[:3, 3]
    )


def world_to_voxel(points, affine):
    points = validate_points(points)
    affine = validate_affine(affine)

    return np.linalg.solve(
        affine[:3, :3],
        (points - affine[:3, 3]).T,
    ).T


def extract_label_points(mask, label):
    if mask.spatial_unit != "mm":
        raise ValueError("Spatial unit not confirmed")

    if mask.data.ndim != 3:
        raise ValueError("Expected 3D mask")

    if label not in {1, 2}:
        raise ValueError("Unsupported foreground label")

    voxel_points = np.argwhere(
        mask.data == label
    )

    world_points = voxel_to_world(
        voxel_points,
        mask.affine,
    )

    return world_points


def bounding_box(points):
    points = validate_points(points)

    if len(points) == 0:
        raise ValueError("Empty point cloud")

    lower = points.min(axis=0)
    upper = points.max(axis=0)

    return {
        "min": lower,
        "max": upper,
        "extent": upper - lower,
        "center": (lower + upper) / 2,
    }
