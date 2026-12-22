import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.queries import (
    SpatialQueryEngine,
)


@pytest.mark.parametrize("k", [1, 5, 20])
def test_knn_against_scipy(k):

    rng = np.random.default_rng(42)

    points = rng.random((1000, 3))
    queries = rng.random((50, 3))

    engine = SpatialQueryEngine(points)

    actual_d, actual_i = engine.query_knn(
        queries, k=k
    )

    expected_d, expected_i = cKDTree(
        points
    ).query(queries, k=k)

    np.testing.assert_allclose(
        actual_d, expected_d.reshape(-1, k)
    )

    np.testing.assert_array_equal(
        actual_i, expected_i.reshape(-1, k)
    )


def test_knn_ties():
    points = [
        [-1, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
    ]

    engine = SpatialQueryEngine(
        points, leaf_size=1
    )

    distances, indices = engine.query_knn(
        [[0, 0, 0]], k=2
    )

    np.testing.assert_allclose(
        distances, [[1, 1]]
    )

    np.testing.assert_array_equal(
        indices, [[0, 1]]
    )


@pytest.mark.parametrize("k", [0, -1, 4, 1.5])
def test_invalid_k(k):
    engine = SpatialQueryEngine(
        [[0, 0, 0], [1, 1, 1]]
    )

    with pytest.raises(ValueError):
        engine.query_knn([[0, 0, 0]], k=k)


@pytest.mark.parametrize("radius", [0.05, 0.2, 0.5])
def test_radius_against_scipy(radius):

    rng = np.random.default_rng(42)

    points = rng.random((1000, 3))
    queries = rng.random((50, 3))

    engine = SpatialQueryEngine(points)

    actual = engine.query_radius(
        queries, radius
    )

    expected = cKDTree(points).query_ball_point(
        queries, radius
    )

    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(
            a, sorted(e)
        )


def test_radius_boundary():

    engine = SpatialQueryEngine([
        [0, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
    ], leaf_size=1)

    actual = engine.query_radius(
        [[0, 0, 0]], 1
    )

    np.testing.assert_array_equal(
        actual[0], [0, 1]
    )


def test_radius_zero():

    engine = SpatialQueryEngine([
        [0, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
    ])

    result = engine.query_radius(
        [[0, 0, 0]], 0
    )

    np.testing.assert_array_equal(
        result[0], [0, 1]
    )


def test_radius_empty_result():

    engine = SpatialQueryEngine([[0, 0, 0]])

    result = engine.query_radius(
        [[10, 10, 10]], 1
    )

    assert len(result[0]) == 0


@pytest.mark.parametrize(
    "radius", [-1, np.nan, np.inf]
)
def test_invalid_radius(radius):

    engine = SpatialQueryEngine([[0, 0, 0]])

    with pytest.raises(ValueError):
        engine.query_radius(
            [[0, 0, 0]], radius
        )


def test_range_against_brute_force():

    rng = np.random.default_rng(42)
    points = rng.random((1000, 3))

    lower = np.array([0.2, 0.3, 0.4])
    upper = np.array([0.7, 0.8, 0.9])

    engine = SpatialQueryEngine(points)

    actual = engine.query_range(lower, upper)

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


def test_range_boundary():

    engine = SpatialQueryEngine([
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
    ], leaf_size=1)

    actual = engine.query_range(
        [0, 0, 0], [1, 1, 1]
    )

    np.testing.assert_array_equal(
        actual, [0, 1]
    )


def test_invalid_range():

    engine = SpatialQueryEngine([[0, 0, 0]])

    with pytest.raises(ValueError):
        engine.query_range(
            [2, 2, 2], [1, 1, 1]
        )


def test_empty_queries():

    engine = SpatialQueryEngine([[0, 0, 0]])
    empty = np.empty((0, 3))

    d, i = engine.query_knn(empty, k=1)

    assert d.shape == (0, 1)
    assert i.shape == (0, 1)

    assert engine.query_radius(empty, 1) == []


def test_knn_all_points():

    engine = SpatialQueryEngine([
        [3, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
    ])

    d, i = engine.query_knn(
        [[0, 0, 0]], k=3
    )

    np.testing.assert_allclose(
        d, [[1, 2, 3]]
    )

    np.testing.assert_array_equal(
        i, [[1, 2, 0]]
    )
