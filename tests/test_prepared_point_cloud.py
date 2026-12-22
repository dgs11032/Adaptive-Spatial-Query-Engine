import gc
import weakref

import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    K_NEAREST,
    RADIUS,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    CalibrationObservation,
    CalibrationProfile,
    PreparedPointCloud,
)


def _assert_query_payload_equal(actual, expected, query_type):
    if query_type in {"nearest_neighbor", K_NEAREST}:
        np.testing.assert_allclose(
            actual.result["distances"],
            expected.result["distances"],
        )
        np.testing.assert_array_equal(
            actual.result["indices"],
            expected.result["indices"],
        )
        return
    if query_type == RADIUS:
        assert len(actual.result["indices"]) == len(expected.result["indices"])
        for actual_ids, expected_ids in zip(
            actual.result["indices"],
            expected.result["indices"],
        ):
            np.testing.assert_array_equal(actual_ids, expected_ids)
        return
    np.testing.assert_array_equal(
        actual.result["indices"],
        expected.result["indices"],
    )


def test_prepared_point_queries_match_legacy_results():
    rng = np.random.default_rng(201)
    points = rng.normal(size=(128, 3))
    queries = rng.normal(size=(11, 3))
    prepared = PreparedPointCloud(points)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    pairs = [
        (
            "nearest_neighbor",
            engine.nearest_neighbor(
                points,
                queries,
                backend="spatial_query_engine",
            ),
            engine.nearest_neighbor_prepared(
                prepared,
                queries,
                backend="spatial_query_engine",
            ),
        ),
        (
            K_NEAREST,
            engine.k_nearest_neighbors(
                points,
                queries,
                k=4,
                backend="spatial_query_engine",
            ),
            engine.k_nearest_neighbors_prepared(
                prepared,
                queries,
                k=4,
                backend="spatial_query_engine",
            ),
        ),
        (
            RADIUS,
            engine.radius_search(
                points,
                queries,
                radius=0.75,
                backend="spatial_hash",
            ),
            engine.radius_search_prepared(
                prepared,
                queries,
                radius=0.75,
                backend="spatial_hash",
            ),
        ),
        (
            "bounding_box_range_search",
            engine.bounding_box_range_search(
                points,
                lower=[-0.5, -0.5, -0.5],
                upper=[0.5, 0.5, 0.5],
                backend="octree",
            ),
            engine.bounding_box_range_search_prepared(
                prepared,
                lower=[-0.5, -0.5, -0.5],
                upper=[0.5, 0.5, 0.5],
                backend="octree",
            ),
        ),
    ]

    for query_type, legacy, prepared_execution in pairs:
        _assert_query_payload_equal(prepared_execution, legacy, query_type)
        assert prepared_execution.prepared_reference_identity == prepared.identity
        assert prepared_execution.reference_validation_time == 0.0
        assert prepared_execution.reference_statistics_time == 0.0
        assert prepared_execution.fingerprint_generation_time == 0.0
        assert prepared_execution.cache_lookup_time >= 0.0


def test_prepared_reference_owns_immutable_storage_and_isolates_caller_mutation():
    points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    prepared = PreparedPointCloud(points)
    points[0] = [100.0, 0.0, 0.0]

    exposed = prepared.coordinates
    assert exposed.flags.writeable is False
    with pytest.raises(ValueError):
        exposed[0] = [-5.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        prepared._internal_coordinates().setflags(write=True)

    # Even a caller-writable defensive copy cannot affect engine-owned storage.
    exposed.setflags(write=True)
    exposed[0] = [-5.0, 0.0, 0.0]
    result = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY).nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    np.testing.assert_array_equal(result.result["indices"], [0])
    np.testing.assert_array_equal(prepared.coordinates[0], [0.0, 0.0, 0.0])
    assert prepared.reference_storage_bytes == 2 * 3 * np.dtype(np.float64).itemsize


def test_preparation_calculates_fingerprint_and_statistics_once():
    rng = np.random.default_rng(202)
    prepared = PreparedPointCloud(rng.normal(size=(64, 3)))
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    engine.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    engine.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=3,
        backend="spatial_query_engine",
    )
    engine.radius_search_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        radius=0.5,
        backend="spatial_hash",
    )

    assert prepared.fingerprint_computation_count == 1
    assert prepared.reference_statistics_computation_count == 1
    assert prepared.reference_preparation_time >= (
        prepared.reference_validation_time
        + prepared.reference_statistics_time
        + prepared.fingerprint_generation_time
    )


def test_prepared_cache_keys_isolate_reference_identity_and_backend_parameters():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    first = PreparedPointCloud(points)
    second = PreparedPointCloud(points.copy())
    assert first.identity != second.identity
    assert first.fingerprint == second.fingerprint

    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    one = engine.nearest_neighbor_prepared(
        first,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    two = engine.nearest_neighbor_prepared(
        second,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    assert one.index_reused is False
    assert two.index_reused is False

    # Changing backend configuration produces a distinct index key even for the
    # same stable prepared identity.
    engine.leaf_size = 8
    changed_parameters = engine.nearest_neighbor_prepared(
        first,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    assert changed_parameters.index_reused is False
    assert engine.cache_size == 3


def test_cache_capacity_eviction_explicit_clear_and_reference_invalidation():
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    prepared = PreparedPointCloud(points)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY, cache_capacity=1)

    engine.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    engine.radius_search_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        radius=1.0,
        backend="spatial_hash",
    )
    assert engine.cache_size == 1
    assert engine.cache_statistics["evictions"] >= 1
    assert engine.cache_statistics["index_build_count"] == 2

    assert engine.invalidate_prepared(prepared) == 1
    assert engine.cache_size == 0
    engine.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    engine.clear_cache()
    assert engine.cache_size == 0
    assert engine.cache_statistics["clears"] == 1


def test_prepared_object_lifetime_does_not_enable_identity_collision_or_stale_reuse():
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    prepared = PreparedPointCloud([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    old_identity = prepared.identity
    engine.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    reference = weakref.ref(prepared)
    del prepared
    gc.collect()

    assert reference() is None
    assert engine.cache_statistics["entries"] == 0
    fresh = PreparedPointCloud([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert fresh.identity != old_identity
    result = engine.nearest_neighbor_prepared(
        fresh,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    assert result.index_reused is False


def test_prepared_empty_duplicate_tie_and_boundary_behavior():
    with pytest.raises(ValueError, match="Empty reference"):
        PreparedPointCloud(np.empty((0, 3)))

    prepared = PreparedPointCloud([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    empty = engine.radius_search_prepared(
        prepared,
        np.empty((0, 3)),
        radius=0.0,
        backend="spatial_query_engine",
    )
    assert empty.result["indices"] == []

    nearest = engine.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    np.testing.assert_array_equal(nearest.result["indices"], [0])
    neighbors = engine.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=2,
        backend="spatial_query_engine",
    )
    np.testing.assert_array_equal(neighbors.result["indices"], [[0, 1]])
    radius = engine.radius_search_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        radius=1.0,
        backend="spatial_hash",
    )
    np.testing.assert_array_equal(radius.result["indices"][0], [0, 1, 2, 3])
    bounded = engine.bounding_box_range_search_prepared(
        prepared,
        lower=[-1.0, 0.0, 0.0],
        upper=[1.0, 0.0, 0.0],
        backend="octree",
    )
    np.testing.assert_array_equal(bounded.result["indices"], [0, 1, 2, 3])


def test_prepared_queries_recompute_only_query_specific_characteristics():
    points = np.column_stack((np.arange(20), np.zeros(20), np.zeros(20))).astype(float)
    prepared = PreparedPointCloud(points)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    first = engine.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=2,
        backend="spatial_query_engine",
    )
    second = engine.k_nearest_neighbors_prepared(
        prepared,
        [[10.0, 0.0, 0.0]],
        k=5,
        backend="spatial_query_engine",
    )
    assert second.index_reused is True
    assert first.workload_characteristics.k == 2
    assert second.workload_characteristics.k == 5

    small_radius = engine.radius_search_prepared(
        prepared,
        [[10.0, 0.0, 0.0]],
        radius=0.0,
        backend="spatial_hash",
    )
    large_radius = engine.radius_search_prepared(
        prepared,
        [[10.0, 0.0, 0.0]],
        radius=2.0,
        backend="spatial_hash",
    )
    assert len(small_radius.result["indices"][0]) == 1
    assert len(large_radius.result["indices"][0]) == 5
    assert small_radius.workload_characteristics.query_radius == 0.0
    assert large_radius.workload_characteristics.query_radius == 2.0


def test_prepared_policy_mode_forced_backend_calibration_and_invalid_inputs():
    prepared = PreparedPointCloud([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    custom = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    forced = custom.nearest_neighbor_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        backend="spatial_query_engine",
    )
    assert forced.calibration_status == "FORCED_BACKEND"
    with pytest.raises(ValueError, match="unavailable"):
        custom.nearest_neighbor_prepared(
            prepared,
            [[0.0, 0.0, 0.0]],
            backend="scipy_kdtree",
        )
    with pytest.raises(ValueError, match="Invalid k"):
        custom.k_nearest_neighbors_prepared(
            prepared,
            [[0.0, 0.0, 0.0]],
            k=0,
        )
    with pytest.raises(ValueError, match="Invalid radius"):
        custom.radius_search_prepared(
            prepared,
            [[0.0, 0.0, 0.0]],
            radius=-1.0,
        )
    with pytest.raises(ValueError, match="Invalid range"):
        custom.bounding_box_range_search_prepared(
            prepared,
            lower=[1.0, 1.0, 1.0],
            upper=[0.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError, match="Non-finite points"):
        PreparedPointCloud([[0.0, 0.0, np.nan]])

    observations = [
        CalibrationObservation(
            query_type=K_NEAREST,
            backend=backend,
            reference_point_count=2,
            query_point_count=1,
            total_time=duration,
            k=1,
            policy_mode=UNRESTRICTED,
        )
        for backend, duration in {
            "spatial_query_engine": 0.2,
            "scipy_kdtree": 0.01,
        }.items()
    ]
    calibrated = AdaptiveSpatialQueryEngine(
        calibration=CalibrationProfile(observations),
    )
    result = calibrated.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=1,
        use_cache=False,
    )
    assert result.selected_backend == "scipy_kdtree"

    # A profile for a different policy mode cannot be reused as calibrated data.
    restricted = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    ).k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=1,
        use_cache=False,
    )
    assert restricted.calibration_status == "CALIBRATION_INCOMPLETE_HEURISTIC"


def test_prepared_results_match_independent_exact_reference_oracles():
    rng = np.random.default_rng(203)
    points = rng.uniform(-2.0, 2.0, size=(96, 3))
    queries = rng.uniform(-2.0, 2.0, size=(7, 3))
    prepared = PreparedPointCloud(points)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    nearest = engine.nearest_neighbor_prepared(
        prepared,
        queries,
        backend="spatial_query_engine",
    )
    expected_distances, expected_indices = cKDTree(points).query(queries, k=1)
    np.testing.assert_allclose(nearest.result["distances"], expected_distances)
    np.testing.assert_array_equal(nearest.result["indices"], expected_indices)

    radius = engine.radius_search_prepared(
        prepared,
        queries,
        radius=0.6,
        backend="spatial_hash",
    )
    expected_radius = cKDTree(points).query_ball_point(queries, 0.6)
    for actual_ids, expected_ids in zip(radius.result["indices"], expected_radius):
        np.testing.assert_array_equal(actual_ids, np.sort(expected_ids))

    lower = np.array([-0.5, -0.5, -0.5])
    upper = np.array([0.5, 0.5, 0.5])
    ranged = engine.bounding_box_range_search_prepared(
        prepared,
        lower=lower,
        upper=upper,
        backend="octree",
    )
    expected_range = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
    np.testing.assert_array_equal(ranged.result["indices"], expected_range)


def test_prepared_execution_recomputes_selection_when_calibration_profile_changes():
    prepared = PreparedPointCloud([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    def profile(spatial_time, scipy_time):
        return CalibrationProfile([
            CalibrationObservation(
                query_type=K_NEAREST,
                backend="spatial_query_engine",
                reference_point_count=2,
                query_point_count=1,
                total_time=spatial_time,
                k=1,
                policy_mode=UNRESTRICTED,
            ),
            CalibrationObservation(
                query_type=K_NEAREST,
                backend="scipy_kdtree",
                reference_point_count=2,
                query_point_count=1,
                total_time=scipy_time,
                k=1,
                policy_mode=UNRESTRICTED,
            ),
        ])

    engine = AdaptiveSpatialQueryEngine(calibration=profile(0.01, 1.0))
    first = engine.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=1,
        use_cache=False,
    )
    engine.selector.calibration = profile(1.0, 0.01)
    second = engine.k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=1,
        use_cache=False,
    )

    assert first.selected_backend == "spatial_query_engine"
    assert second.selected_backend == "scipy_kdtree"


def test_calibration_observations_do_not_cross_backend_parameter_changes():
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    prepared = PreparedPointCloud(points)
    source = AdaptiveSpatialQueryEngine(mode=UNRESTRICTED, leaf_size=64)
    observations = [
        CalibrationObservation.from_execution(
            source.k_nearest_neighbors_prepared(
                prepared,
                [[0.0, 0.0, 0.0]],
                k=1,
                backend=backend,
                use_cache=False,
            )
        )
        for backend in ("spatial_query_engine", "scipy_kdtree")
    ]
    changed = AdaptiveSpatialQueryEngine(
        mode=UNRESTRICTED,
        leaf_size=8,
        calibration=CalibrationProfile(observations),
    ).k_nearest_neighbors_prepared(
        prepared,
        [[0.0, 0.0, 0.0]],
        k=1,
        use_cache=False,
    )

    assert changed.calibration_status == "CALIBRATION_INCOMPLETE_HEURISTIC"
