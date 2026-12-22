from types import SimpleNamespace

import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    K_NEAREST,
    RADIUS,
    CalibrationObservation,
    CalibrationProfile,
    AdaptiveSpatialQueryEngine,
    BackendCapabilityRegistry,
    UNRESTRICTED,
)
from spatial_engine.brute_force import BruteForceIndex
from spatial_engine.tumor_vessel import (
    compute_tumor_vessel_distances,
)


def make_mask(data, affine=None, unit="mm"):
    return SimpleNamespace(
        data=data,
        affine=np.eye(4) if affine is None else affine,
        spatial_unit=unit,
    )


def test_nearest_neighbor_matches_brute_force_and_records_trace():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(200, 3))
    queries = rng.normal(size=(25, 3))

    actual = AdaptiveSpatialQueryEngine().nearest_neighbor(
        points,
        queries,
        backend="brute_force",
    )
    expected_distances, expected_indices = BruteForceIndex(points).query(queries)

    np.testing.assert_allclose(actual.result["distances"], expected_distances)
    np.testing.assert_array_equal(actual.result["indices"], expected_indices)
    assert actual.selected_backend == "brute_force"
    assert actual.build_time >= 0
    assert actual.query_time >= 0
    assert actual.total_time >= actual.query_time
    assert actual.workload_characteristics.reference_point_count == len(points)
    assert "spatial_hash" in actual.rejected_backends
    assert actual.decision_trace.selected_backend == actual.selected_backend


def test_knn_radius_and_range_match_reference_oracles():
    rng = np.random.default_rng(123)
    points = rng.uniform(-10, 10, size=(300, 3))
    queries = rng.uniform(-10, 10, size=(20, 3))
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    knn = engine.k_nearest_neighbors(
        points,
        queries,
        k=4,
        backend="spatial_query_engine",
    )
    expected_distances, expected_indices = cKDTree(points).query(queries, k=4)
    np.testing.assert_allclose(knn.result["distances"], expected_distances)
    np.testing.assert_array_equal(knn.result["indices"], expected_indices)

    radius = engine.radius_search(
        points,
        queries,
        radius=2.5,
        backend="spatial_hash",
    )
    expected_radius = cKDTree(points).query_ball_point(queries, 2.5)
    for actual_ids, expected_ids in zip(radius.result["indices"], expected_radius):
        np.testing.assert_array_equal(actual_ids, sorted(expected_ids))

    lower = np.array([-2.0, -3.0, -4.0])
    upper = np.array([5.0, 6.0, 7.0])
    result_range = engine.bounding_box_range_search(
        points,
        lower=lower,
        upper=upper,
        backend="octree",
    )
    expected_range = np.flatnonzero(
        np.all((points >= lower) & (points <= upper), axis=1)
    )
    np.testing.assert_array_equal(result_range.result["indices"], expected_range)


def test_capability_registry_rejects_unsupported_and_restricted_backends():
    registry = BackendCapabilityRegistry()
    eligible, rejected = registry.eligibility(K_NEAREST, CUSTOM_ONLY)

    assert [capability.name for capability in eligible] == [
        "spatial_query_engine"
    ]
    assert "spatial_hash" in rejected
    assert "scipy_kdtree" in rejected

    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    queries = np.array([[0, 0, 0]], dtype=float)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    with pytest.raises(ValueError, match="unavailable"):
        engine.k_nearest_neighbors(
            points,
            queries,
            k=1,
            backend="spatial_hash",
        )
    with pytest.raises(ValueError, match="unavailable"):
        engine.radius_search(
            points,
            queries,
            radius=1,
            backend="scipy_kdtree",
        )


def test_empty_inputs_duplicates_and_equal_distance_ties():
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    with pytest.raises(ValueError, match="Empty reference"):
        engine.nearest_neighbor(np.empty((0, 3)), np.empty((0, 3)))

    points = np.array([
        [0, 0, 0],
        [0, 0, 0],
        [-1, 0, 0],
        [1, 0, 0],
    ], dtype=float)
    empty = engine.radius_search(
        points,
        np.empty((0, 3)),
        radius=0,
        backend="spatial_query_engine",
    )
    assert empty.result["indices"] == []

    nearest = engine.nearest_neighbor(
        points,
        [[0, 0, 0]],
        backend="spatial_query_engine",
    )
    np.testing.assert_array_equal(nearest.result["indices"], [0])

    knn = engine.k_nearest_neighbors(
        points,
        [[0, 0, 0]],
        k=2,
        backend="spatial_query_engine",
    )
    np.testing.assert_array_equal(knn.result["indices"], [[0, 1]])


def test_invalid_query_arguments_are_rejected():
    engine = AdaptiveSpatialQueryEngine()
    points = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)

    with pytest.raises(ValueError, match="Invalid radius"):
        engine.radius_search(points, [[0, 0, 0]], radius=-1)
    with pytest.raises(ValueError, match="Invalid k"):
        engine.k_nearest_neighbors(points, [[0, 0, 0]], k=0)
    with pytest.raises(ValueError, match="Invalid range"):
        engine.bounding_box_range_search(
            points,
            lower=[1, 1, 1],
            upper=[0, 0, 0],
        )


def test_selection_is_consistent_and_uncalibrated_policy_is_explicit():
    rng = np.random.default_rng(44)
    points = rng.normal(size=(200, 3))
    queries = rng.normal(size=(20, 3))
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    first = engine.radius_search(points, queries, radius=0.5)
    second = engine.radius_search(points.copy(), queries.copy(), radius=0.5)

    assert first.selected_backend == second.selected_backend
    assert first.calibration_status == "UNCALIBRATED_HEURISTIC"
    assert "not asserted to be optimal" in first.selection_reason
    assert second.index_reused is True


def test_index_reuse_uses_content_fingerprint_and_prevents_stale_cache():
    points = np.array([
        [0, 0, 0],
        [5, 0, 0],
    ], dtype=float)
    queries = np.array([[0, 0, 0]], dtype=float)
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    first = engine.nearest_neighbor(
        points,
        queries,
        backend="spatial_query_engine",
    )
    second = engine.nearest_neighbor(
        points,
        queries,
        backend="spatial_query_engine",
    )
    points[0] = [10, 0, 0]
    third = engine.nearest_neighbor(
        points,
        queries,
        backend="spatial_query_engine",
    )

    assert first.index_reused is False
    assert second.index_reused is True
    assert third.index_reused is False
    np.testing.assert_array_equal(third.result["indices"], [1])
    assert engine.cache_size == 2


def test_calibrated_policy_uses_measured_complete_backend_coverage():
    observations = [
        CalibrationObservation(
            query_type=RADIUS,
            backend="spatial_query_engine",
            reference_point_count=100,
            query_point_count=10,
            query_radius=1.0,
            total_time=0.4,
        ),
        CalibrationObservation(
            query_type=RADIUS,
            backend="spatial_hash",
            reference_point_count=100,
            query_point_count=10,
            query_radius=1.0,
            total_time=0.1,
        ),
        CalibrationObservation(
            query_type=RADIUS,
            backend="octree",
            reference_point_count=100,
            query_point_count=10,
            query_radius=1.0,
            total_time=0.2,
        ),
    ]
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    )
    rng = np.random.default_rng(9)
    points = rng.random((100, 3))
    queries = rng.random((10, 3))

    result = engine.radius_search(points, queries, radius=1.0)

    assert result.calibration_status == "CALIBRATED_EXACT_WORKLOAD"
    assert result.selected_backend == "spatial_hash"
    assert "measured calibration" in result.selection_reason


def test_incomplete_calibration_falls_back_to_explicit_heuristic():
    calibration = CalibrationProfile([
        CalibrationObservation(
            query_type=RADIUS,
            backend="spatial_hash",
            reference_point_count=10,
            query_point_count=2,
            query_radius=1,
            total_time=0.01,
        )
    ])
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=calibration,
    )
    points = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)

    result = engine.radius_search(points, [[0, 0, 0]], radius=1)

    assert result.calibration_status == "CALIBRATION_INCOMPLETE_HEURISTIC"
    assert "initial analytic cost heuristic" in result.selection_reason


def test_tumor_vessel_analysis_uses_existing_backend_and_trace():
    data = np.zeros((12, 12, 12), dtype=np.uint8)
    data[2, 2, 2] = 2
    data[5, 6, 2] = 1
    mask = make_mask(data)
    engine = AdaptiveSpatialQueryEngine(mode=UNRESTRICTED)

    result = engine.tumor_to_vessel_distance_analysis(
        mask,
        backend="tumor_vessel_scipy_kdtree",
    )
    expected = compute_tumor_vessel_distances(
        mask,
        "Task08",
        method="scipy_kdtree",
    )

    np.testing.assert_allclose(
        result.result["distances_mm"],
        expected["distances_mm"],
    )
    assert result.selected_backend == "tumor_vessel_scipy_kdtree"
    assert result.index_reused is False
    assert result.workload_characteristics.estimated_edt_memory_bytes is not None


def test_edt_is_rejected_for_sheared_grid_and_point_queries():
    data = np.zeros((8, 8, 8), dtype=np.uint8)
    data[1, 1, 1] = 2
    data[3, 3, 3] = 1
    affine = np.eye(4)
    affine[0, 1] = 0.5

    result = AdaptiveSpatialQueryEngine().tumor_to_vessel_distance_analysis(
        make_mask(data, affine),
    )

    assert result.selected_backend != "edt"
    assert result.rejected_backends["edt"] == "EDT requires orthogonal voxel axes"

    radius_result = AdaptiveSpatialQueryEngine().radius_search(
        [[0, 0, 0], [1, 0, 0]],
        [[0, 0, 0]],
        radius=1,
    )
    assert "edt" in radius_result.rejected_backends
    assert "Does not support" in radius_result.rejected_backends["edt"]


def test_unified_execute_dispatches_and_exposes_required_metadata():
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    execution = engine.execute(
        RADIUS,
        reference_points=[[0, 0, 0], [2, 0, 0]],
        query_points=[[0, 0, 0]],
        radius=1,
        backend="spatial_query_engine",
    )
    payload = execution.to_dict()

    np.testing.assert_array_equal(payload["result"]["indices"][0], [0])
    for key in (
        "selected_backend",
        "selection_reason",
        "workload_characteristics",
        "eligible_backends",
        "rejected_backends",
        "build_time",
        "query_time",
        "total_time",
        "calibration_status",
        "index_reused",
    ):
        assert key in payload


def test_custom_only_tumor_vessel_mode_excludes_scipy_and_edt():
    data = np.zeros((8, 8, 8), dtype=np.uint8)
    data[1, 1, 1] = 2
    data[3, 3, 3] = 1

    result = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
    ).tumor_to_vessel_distance_analysis(make_mask(data))

    assert result.selected_backend == "tumor_vessel_custom_kdtree"
    assert result.rejected_backends["tumor_vessel_scipy_kdtree"] == (
        "Requires unrestricted mode"
    )
    assert result.rejected_backends["edt"] == "Requires unrestricted mode"


def test_scipy_cache_uses_private_copy_after_reference_mutation():
    points = np.array([[0, 0, 0], [5, 0, 0]], dtype=float)
    query = np.array([[0, 0, 0]], dtype=float)
    engine = AdaptiveSpatialQueryEngine(mode=UNRESTRICTED)

    first = engine.nearest_neighbor(
        points,
        query,
        backend="scipy_kdtree",
    )
    points[0] = [100, 0, 0]
    engine.nearest_neighbor(points, query, backend="scipy_kdtree")
    original_contents = np.array([[0, 0, 0], [5, 0, 0]], dtype=float)
    restored = engine.nearest_neighbor(
        original_contents,
        query,
        backend="scipy_kdtree",
    )

    assert first.index_reused is False
    assert restored.index_reused is True
    np.testing.assert_allclose(restored.result["distances"], [0])
    np.testing.assert_array_equal(restored.result["indices"], [0])


def test_edt_memory_budget_records_peak_estimate_and_rejects_unsafe_plan():
    data = np.zeros((8, 8, 8), dtype=np.uint8)
    data[1, 1, 1] = 2
    data[6, 6, 6] = 1
    engine = AdaptiveSpatialQueryEngine(max_edt_memory_bytes=1)

    result = engine.tumor_to_vessel_distance_analysis(make_mask(data))

    workload = result.workload_characteristics
    assert workload.estimated_edt_memory_bytes == (
        workload.crop_grid_voxels * 8
    )
    assert workload.estimated_edt_peak_memory_bytes == (
        workload.crop_grid_voxels * 64
    )
    assert workload.edt_memory_budget_bytes == 1
    assert "conservative peak-memory estimate" in result.rejected_backends["edt"]
    with pytest.raises(ValueError, match="unavailable"):
        engine.tumor_to_vessel_distance_analysis(make_mask(data), backend="edt")


def test_calibration_aggregates_repeated_measurements_by_median():
    observations = []
    for backend, samples in {
        "spatial_query_engine": [0.2, 0.2, 0.2],
        "spatial_hash": [5.0, 0.01, 0.01],
        "octree": [0.3, 0.3, 0.3],
    }.items():
        observations.extend(
            CalibrationObservation(
                query_type=RADIUS,
                backend=backend,
                reference_point_count=100,
                query_point_count=10,
                query_radius=1.0,
                total_time=sample,
            )
            for sample in samples
        )

    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    )
    rng = np.random.default_rng(17)
    result = engine.radius_search(
        rng.random((100, 3)),
        rng.random((10, 3)),
        radius=1.0,
    )

    assert result.selected_backend == "spatial_hash"
    assert result.calibration_status == "CALIBRATED_EXACT_WORKLOAD"
    assert "median measured calibration" in result.selection_reason


def test_calibration_marks_nonidentical_workload_as_extrapolated():
    observations = [
        CalibrationObservation(
            query_type=RADIUS,
            backend=backend,
            reference_point_count=100,
            query_point_count=10,
            query_radius=1.0,
            total_time=duration,
        )
        for backend, duration in {
            "spatial_query_engine": 0.3,
            "spatial_hash": 0.1,
            "octree": 0.2,
        }.items()
    ]
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    )
    rng = np.random.default_rng(18)

    result = engine.radius_search(
        rng.random((200, 3)),
        rng.random((20, 3)),
        radius=2.0,
    )

    assert result.calibration_status == "CALIBRATION_EXTRAPOLATED_WORKLOAD"
    assert "extrapolation penalty" in result.selection_reason


def test_range_heuristic_models_one_range_operation():
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    points = np.arange(90, dtype=float).reshape(30, 3)

    result = engine.bounding_box_range_search(
        points,
        lower=[0, 0, 0],
        upper=[100, 100, 100],
    )

    assert result.workload_characteristics.query_point_count == 1
    assert all(
        estimate > 0
        for estimate in result.decision_trace.estimated_costs.values()
    )


def test_edt_peak_memory_budget_rejects_boundary_above_old_estimate():
    data = np.zeros((100, 100, 100), dtype=np.uint8)
    data[0, 0, 0] = 2
    data[99, 99, 99] = 1
    engine = AdaptiveSpatialQueryEngine(max_edt_memory_bytes=45_000_000)

    result = engine.tumor_to_vessel_distance_analysis(make_mask(data))

    assert result.workload_characteristics.crop_grid_voxels == 1_000_000
    assert result.workload_characteristics.estimated_edt_peak_memory_bytes == 64_000_000
    assert "conservative peak-memory estimate" in result.rejected_backends["edt"]
    with pytest.raises(ValueError, match="unavailable"):
        engine.tumor_to_vessel_distance_analysis(make_mask(data), backend="edt")


def test_calibration_requires_matching_cache_state_for_every_candidate():
    observations = [
        CalibrationObservation(
            query_type=RADIUS,
            backend=backend,
            reference_point_count=100,
            query_point_count=10,
            query_radius=1.0,
            total_time=duration,
            index_reused=True,
        )
        for backend, duration in {
            "spatial_query_engine": 0.2,
            "spatial_hash": 0.1,
            "octree": 0.01,
        }.items()
    ]
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    )
    rng = np.random.default_rng(19)
    points = rng.random((100, 3))
    queries = rng.random((10, 3))

    engine.radius_search(
        points,
        queries,
        radius=1.0,
        backend="spatial_hash",
    )
    result = engine.radius_search(points, queries, radius=1.0)

    assert result.calibration_status == "CALIBRATION_INCOMPLETE_HEURISTIC"
    assert result.calibration_status != "CALIBRATED_EXACT_WORKLOAD"
