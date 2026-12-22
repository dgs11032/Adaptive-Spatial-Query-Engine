from types import SimpleNamespace

import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.components import (
    analyze_components,
)

from spatial_engine.brute_force import (
    BruteForceIndex,
)


def make_mask(data):
    return SimpleNamespace(
        data=data,
        affine=np.eye(4),
        spatial_unit="mm",
    )


def test_two_components():
    data = np.zeros(
        (20, 20, 20), dtype=np.uint8
    )

    data[1:3, 1:3, 1:3] = 2
    data[10:13, 10:13, 10:13] = 2

    result = analyze_components(
        make_mask(data)
    )

    assert result["component_count"] == 2
    assert result["total_voxels"] == 35
    assert result["total_volume_mm3"] == 35.0

    assert [
        c["voxel_count"]
        for c in result["components"]
    ] == [27, 8]


def test_connectivity_difference():
    data = np.zeros(
        (5, 5, 5), dtype=np.uint8
    )

    data[1, 1, 1] = 2
    data[2, 2, 2] = 2

    mask = make_mask(data)

    assert analyze_components(
        mask, connectivity=6
    )["component_count"] == 2

    assert analyze_components(
        mask, connectivity=26
    )["component_count"] == 1


def test_empty_component():
    mask = make_mask(
        np.zeros((5, 5, 5), dtype=np.uint8)
    )

    result = analyze_components(mask)

    assert result["component_count"] == 0
    assert result["components"] == []


def test_known_nearest_neighbor():
    points = [
        [0, 0, 0],
        [3, 4, 0],
        [10, 10, 10],
    ]

    index = BruteForceIndex(points)

    distances, indices = index.query([
        [3, 5, 0]
    ])

    np.testing.assert_allclose(
        distances, [1]
    )

    np.testing.assert_array_equal(
        indices, [1]
    )


def test_multiple_blocks():
    rng = np.random.default_rng(42)

    points = rng.random((100, 3))
    queries = rng.random((35, 3))

    index = BruteForceIndex(
        points,
        query_block_size=7,
        reference_block_size=11,
    )

    actual_dist, actual_idx = index.query(queries)

    expected_dist, expected_idx = (
        cKDTree(points).query(queries)
    )

    np.testing.assert_allclose(
        actual_dist, expected_dist
    )

    np.testing.assert_array_equal(
        actual_idx, expected_idx
    )


def test_equal_distance():
    index = BruteForceIndex(
        [[-1, 0, 0], [1, 0, 0]],
        reference_block_size=1,
    )

    distances, indices = index.query([
        [0, 0, 0]
    ])

    np.testing.assert_allclose(
        distances, [1]
    )

    np.testing.assert_array_equal(
        indices, [0]
    )


def test_empty_queries():
    index = BruteForceIndex([
        [0, 0, 0]
    ])

    distances, indices = index.query(
        np.empty((0, 3))
    )

    assert len(distances) == 0
    assert len(indices) == 0


def test_empty_reference():
    with pytest.raises(ValueError):
        BruteForceIndex(
            np.empty((0, 3))
        )
