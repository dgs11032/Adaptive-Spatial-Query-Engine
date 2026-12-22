import numpy as np
import pytest

from spatial_engine.brute_force import (
    BruteForceIndex,
)

from spatial_engine.kdtree_optimized import (
    LeafKDTreeIndex,
)


@pytest.mark.parametrize(
    "leaf_size", [1, 8, 16, 64]
)
def test_random_points(leaf_size):

    rng = np.random.default_rng(42)

    points = rng.random((2000, 3))
    queries = rng.random((100, 3))

    expected_d, expected_i = (
        BruteForceIndex(points).query(queries)
    )

    tree = LeafKDTreeIndex(
        points, leaf_size=leaf_size
    )

    actual_d, actual_i = tree.query(queries)

    np.testing.assert_allclose(
        actual_d, expected_d
    )

    np.testing.assert_array_equal(
        actual_i, expected_i
    )


@pytest.mark.parametrize("leaf_size", [1, 8, 32])
def test_regular_grid_and_ties(leaf_size):

    points = np.indices(
        (10, 10, 10)
    ).reshape(3, -1).T

    queries = [
        [1.5, 1.5, 1.5],
        [4.5, 5.5, 6.5],
        [-2, 0, 0],
    ]

    expected_d, expected_i = (
        BruteForceIndex(points).query(queries)
    )

    actual_d, actual_i = (
        LeafKDTreeIndex(
            points, leaf_size=leaf_size
        ).query(queries)
    )

    np.testing.assert_allclose(
        actual_d, expected_d
    )

    np.testing.assert_array_equal(
        actual_i, expected_i
    )


@pytest.mark.parametrize(
    "leaf_size", [0, -1, 1.5]
)
def test_invalid_leaf_size(leaf_size):

    with pytest.raises(ValueError):
        LeafKDTreeIndex(
            [[0, 0, 0]],
            leaf_size=leaf_size,
        )


def test_empty_inputs():

    with pytest.raises(ValueError):
        LeafKDTreeIndex(np.empty((0, 3)))

    tree = LeafKDTreeIndex([[0, 0, 0]])

    distances, indices = tree.query(
        np.empty((0, 3))
    )

    assert len(distances) == 0
    assert len(indices) == 0


def test_duplicate_points():

    points = np.ones((100, 3))

    tree = LeafKDTreeIndex(
        points, leaf_size=8
    )

    distances, indices, visited = tree.query(
        [[1, 1, 1]],
        return_stats=True,
    )

    np.testing.assert_array_equal(
        distances, [0]
    )

    np.testing.assert_array_equal(
        indices, [0]
    )

    assert 0 < visited[0] <= len(points)
