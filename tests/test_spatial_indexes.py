import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.spatial_hash import (
    SpatialHashIndex,
)

from spatial_engine.octree import (
    OctreeIndex,
)


@pytest.fixture(params=["hash", "octree"])
def factory(request):

    if request.param == "hash":
        return lambda p: SpatialHashIndex(
            p, cell_size=5
        )

    return lambda p: OctreeIndex(
        p, leaf_size=8
    )


@pytest.mark.parametrize("radius", [1, 5, 20])
def test_radius_accuracy(factory, radius):

    rng = np.random.default_rng(42)

    points = rng.uniform(
        -50, 50, (2000, 3)
    )

    queries = rng.uniform(
        -50, 50, (50, 3)
    )

    index = factory(points)

    actual = index.query_radius(
        queries, radius
    )

    expected = cKDTree(points).query_ball_point(
        queries, radius
    )

    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(
            a, sorted(e)
        )


def test_range_accuracy(factory):

    rng = np.random.default_rng(42)

    points = rng.uniform(
        -50, 50, (2000, 3)
    )

    lower = [-20, -10, -5]
    upper = [10, 20, 30]

    actual = factory(points).query_range(
        lower, upper
    )

    expected = np.flatnonzero(
        np.all(
            (points >= lower)
            & (points <= upper),
            axis=1,
        )
    )

    np.testing.assert_array_equal(
        actual, expected
    )


def test_boundary_and_duplicates(factory):

    points = [
        [0, 0, 0],
        [0, 0, 0],
        [-5, 0, 0],
        [5, 0, 0],
        [6, 0, 0],
    ]

    index = factory(points)

    np.testing.assert_array_equal(
        index.query_radius([[0, 0, 0]], 5)[0],
        [0, 1, 2, 3],
    )

    np.testing.assert_array_equal(
        index.query_radius([[0, 0, 0]], 0)[0],
        [0, 1],
    )

    np.testing.assert_array_equal(
        index.query_range(
            [-5, 0, 0], [5, 0, 0]
        ),
        [0, 1, 2, 3],
    )


def test_empty_results(factory):

    index = factory([[0, 0, 0]])

    assert len(
        index.query_radius([[100, 100, 100]], 1)[0]
    ) == 0

    assert len(
        index.query_range([10, 10, 10], [20, 20, 20])
    ) == 0

    assert index.query_radius(
        np.empty((0, 3)), 1
    ) == []


def test_identical_points(factory):

    index = factory(np.ones((100, 3)))

    np.testing.assert_array_equal(
        index.query_radius([[1, 1, 1]], 0)[0],
        np.arange(100),
    )


def test_large_range(factory):

    points = [
        [-100, 0, 0],
        [100, 0, 0],
    ]

    index = factory(points)

    np.testing.assert_array_equal(
        index.query_range(
            [-10000] * 3,
            [10000] * 3,
        ),
        [0, 1],
    )


def test_invalid_input(factory):

    with pytest.raises(ValueError):
        factory(np.empty((0, 3)))

    index = factory([[0, 0, 0]])

    with pytest.raises(ValueError):
        index.query_radius([[0, 0, 0]], -1)

    with pytest.raises(ValueError):
        index.query_range(
            [1, 1, 1], [0, 0, 0]
        )


@pytest.mark.parametrize("size", [0, -1, np.nan, np.inf])
def test_invalid_cell_size(size):

    with pytest.raises(ValueError):
        SpatialHashIndex(
            [[0, 0, 0]], cell_size=size
        )
