from types import SimpleNamespace

import numpy as np
import pytest

from spatial_engine.geometry import (
    voxel_to_world,
    world_to_voxel,
    extract_label_points,
    bounding_box,
)


def test_identity_transform():
    points = np.array([
        [1, 2, 3],
        [4, 5, 6],
    ])

    np.testing.assert_allclose(
        voxel_to_world(points, np.eye(4)),
        points,
    )


def test_spacing_and_translation():
    affine = np.array([
        [2, 0, 0, 10],
        [0, 3, 0, 20],
        [0, 0, 4, 30],
        [0, 0, 0, 1],
    ])

    actual = voxel_to_world(
        [[1, 2, 3]], affine
    )

    np.testing.assert_allclose(
        actual, [[12, 26, 42]]
    )


def test_rotated_affine():
    affine = np.array([
        [0, -1, 0, 10],
        [1, 0, 0, 20],
        [0, 0, 1, 30],
        [0, 0, 0, 1],
    ])

    actual = voxel_to_world(
        [[1, 2, 3]], affine
    )

    np.testing.assert_allclose(
        actual, [[8, 21, 33]]
    )


def test_round_trip():
    rng = np.random.default_rng(42)
    points = rng.random((1000, 3))

    affine = np.array([
        [0, -2, 0, 10],
        [1, 0, 0, 20],
        [0, 0, 3, 30],
        [0, 0, 0, 1],
    ])

    world = voxel_to_world(points, affine)
    recovered = world_to_voxel(world, affine)

    np.testing.assert_allclose(
        recovered, points,
        atol=1e-10,
    )


def test_extract_label_points():
    data = np.zeros(
        (10, 10, 10), dtype=np.uint8
    )

    data[1, 2, 3] = 2
    data[4, 5, 6] = 2

    mask = SimpleNamespace(
        data=data,
        affine=np.eye(4),
        spatial_unit="mm",
    )

    actual = extract_label_points(mask, 2)

    np.testing.assert_array_equal(
        actual,
        [[1, 2, 3], [4, 5, 6]],
    )


def test_bounding_box():
    result = bounding_box([
        [1, 2, 3],
        [4, 6, 8],
    ])

    np.testing.assert_array_equal(
        result["extent"],
        [3, 4, 5],
    )

    np.testing.assert_allclose(
        result["center"],
        [2.5, 4, 5.5],
    )


def test_empty_point_cloud():
    with pytest.raises(ValueError):
        bounding_box(np.empty((0, 3)))


def test_invalid_affine():
    with pytest.raises(ValueError):
        voxel_to_world(
            [[1, 2, 3]], np.eye(3)
        )


def test_unconfirmed_unit():
    mask = SimpleNamespace(
        data=np.zeros((3, 3, 3)),
        affine=np.eye(4),
        spatial_unit="unknown",
    )

    with pytest.raises(ValueError):
        extract_label_points(mask, 2)
