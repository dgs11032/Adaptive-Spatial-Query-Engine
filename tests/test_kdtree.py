import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.kdtree import (
    KDTreeIndex,
)

from spatial_engine.brute_force import (
    BruteForceIndex,
)


def test_known_neighbor():
    points = [
        [0, 0, 0],
        [3, 4, 0],
        [10, 10, 10],
    ]

    tree = KDTreeIndex(points)

    distances, indices = tree.query([
        [3, 5, 0]
    ])

    np.testing.assert_allclose(
        distances, [1.0]
    )

    np.testing.assert_array_equal(
        indices, [1]
    )


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_against_brute_force(seed):
    rng = np.random.default_rng(seed)

    points = rng.random((1000, 3))
    queries = rng.random((100, 3))

    tree = KDTreeIndex(points)
    brute = BruteForceIndex(points)

    actual_dist, actual_idx = tree.query(queries)
    expected_dist, expected_idx = brute.query(queries)

    np.testing.assert_allclose(
        actual_dist, expected_dist
    )

    np.testing.assert_array_equal(
        actual_idx, expected_idx
    )


def test_against_scipy():
    rng = np.random.default_rng(42)

    points = rng.random((2000, 3))
    queries = rng.random((200, 3))

    actual_dist, actual_idx = (
        KDTreeIndex(points).query(queries)
    )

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
    tree = KDTreeIndex([
        [-1, 0, 0],
        [1, 0, 0],
    ])

    distances, indices = tree.query([
        [0, 0, 0]
    ])

    np.testing.assert_allclose(
        distances, [1.0]
    )

    np.testing.assert_array_equal(
        indices, [0]
    )


def test_duplicate_points():
    tree = KDTreeIndex([
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ])

    distances, indices = tree.query([
        [1, 1, 1]
    ])

    np.testing.assert_allclose(
        distances, [0.0]
    )

    np.testing.assert_array_equal(
        indices, [0]
    )


def test_single_point():
    tree = KDTreeIndex([[0, 0, 0]])

    distances, indices = tree.query([
        [3, 4, 0]
    ])

    np.testing.assert_allclose(
        distances, [5.0]
    )

    np.testing.assert_array_equal(
        indices, [0]
    )


def test_empty_queries():
    tree = KDTreeIndex([[0, 0, 0]])

    distances, indices = tree.query(
        np.empty((0, 3))
    )

    assert len(distances) == 0
    assert len(indices) == 0


def test_empty_reference():
    with pytest.raises(ValueError):
        KDTreeIndex(
            np.empty((0, 3))
        )


def test_pruning_statistics():
    points = np.array([
        [i, 0, 0]
        for i in range(1024)
    ])

    tree = KDTreeIndex(points)

    distances, indices, visited = tree.query(
        [[511, 0, 0]],
        return_stats=True,
    )

    np.testing.assert_allclose(
        distances, [0]
    )

    assert indices[0] == 511
    assert 0 < visited[0] < len(points)


def test_regular_voxel_grid():
    points = np.indices(
        (10, 10, 10)
    ).reshape(3, -1).T

    queries = [
        [1.5, 1.5, 1.5],
        [4.5, 5.5, 6.5],
        [-2, 0, 0],
    ]

    actual_dist, actual_idx = (
        KDTreeIndex(points).query(queries)
    )

    expected_dist, expected_idx = (
        BruteForceIndex(points).query(queries)
    )

    np.testing.assert_allclose(
        actual_dist, expected_dist
    )

    np.testing.assert_array_equal(
        actual_idx, expected_idx
    )
