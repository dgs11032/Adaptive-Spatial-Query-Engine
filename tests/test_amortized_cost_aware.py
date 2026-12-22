from dataclasses import replace

import numpy as np
import pytest

from scipy.spatial import cKDTree

from spatial_engine.adaptive_engine import (
    AMORTIZED_COST_AWARE,
    AMORTIZED_EVIDENCE_EXTRAPOLATED,
    AMORTIZED_EVIDENCE_INSUFFICIENT,
    AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED,
    CUSTOM_ONLY,
    RADIUS,
    AdaptiveSpatialQueryEngine,
    AmortizedCalibrationObservation,
    AmortizedCalibrationProfile,
    CalibrationObservation,
    CalibrationProfile,
    CoverageAwareAmortizedCalibrationProfile,
    PreparedPointCloud,
)


def _with_cost(
    observation: AmortizedCalibrationObservation,
    *,
    build: float,
    query: float,
    management: float,
) -> AmortizedCalibrationObservation:
    return replace(
        observation,
        total_time=build + query + management,
        index_build_time=build,
        query_execution_time=query,
        query_management_overhead_time=management,
    )


def _prepared_radius_profile(costs):
    """Create parameter-qualified cold/warm observations with synthetic costs."""

    rng = np.random.default_rng(801)
    points = rng.normal(size=(96, 3))
    queries = rng.normal(size=(7, 3))
    radius = 0.75
    prepared = PreparedPointCloud(points)
    source = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    observations = []
    for backend, (cold_cost, warm_cost) in costs.items():
        cold_execution = source.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            backend=backend,
        )
        warm_execution = source.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            backend=backend,
        )
        assert cold_execution.index_reused is False
        assert warm_execution.index_reused is True
        observations.extend([
            _with_cost(
                AmortizedCalibrationObservation.from_execution(cold_execution),
                build=cold_cost[0],
                query=cold_cost[1],
                management=cold_cost[2],
            ),
            _with_cost(
                AmortizedCalibrationObservation.from_execution(warm_execution),
                build=warm_cost[0],
                query=warm_cost[1],
                management=warm_cost[2],
            ),
        ])
    return prepared, queries, radius, AmortizedCalibrationProfile(observations)


def _series_engine(profile, **kwargs):
    return AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        amortized_calibration=profile,
        selection_policy=AMORTIZED_COST_AWARE,
        **kwargs,
    )


def test_amortized_policy_uses_measured_cold_and_warm_components():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.010, 0.001, 0.000), (0.0, 0.010, 0.000)),
        "spatial_hash": ((0.100, 0.0001, 0.000), (0.0, 0.0001, 0.000)),
        "octree": ((0.050, 0.005, 0.000), (0.0, 0.005, 0.000)),
    })

    one = _series_engine(profile).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=1,
    )
    repeated_engine = _series_engine(profile)
    first_repeated = repeated_engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=20,
        amortized_series_id="repeat-series",
    )
    second_repeated = repeated_engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=19,
        amortized_series_id="repeat-series",
    )

    assert one.selected_backend == "spatial_query_engine"
    assert one.calibration_status == "AMORTIZED_CALIBRATED_EXACT_WORKLOAD"
    assert one.decision_trace.amortized_policy_applied is True
    assert one.decision_trace.predicted_series_costs["spatial_query_engine"] == pytest.approx(0.011)

    assert first_repeated.selected_backend == "spatial_hash"
    assert second_repeated.selected_backend == "spatial_hash"
    assert second_repeated.index_reused is True
    assert first_repeated.decision_trace.expected_query_count == 20
    assert "scipy_kdtree" in first_repeated.rejected_backends

    expected = cKDTree(prepared.coordinates).query_ball_point(queries, radius)
    for actual_ids, expected_ids in zip(
        first_repeated.result["indices"], expected
    ):
        np.testing.assert_array_equal(actual_ids, sorted(expected_ids))


def test_amortized_policy_does_not_assume_reuse_when_cache_is_disabled():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.100, 0.001, 0.000), (0.0, 0.001, 0.000)),
        "spatial_hash": ((0.010, 0.011, 0.000), (0.0, 0.011, 0.000)),
        "octree": ((0.300, 0.010, 0.000), (0.0, 0.010, 0.000)),
    })

    reusable = _series_engine(profile).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=10,
        amortized_series_id="reusable-series",
    )
    capacity_zero = _series_engine(profile, cache_capacity=0).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=10,
        amortized_series_id="zero-capacity-series",
    )
    no_cache = _series_engine(profile).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        use_cache=False,
        expected_query_count=10,
        amortized_series_id="no-cache-series",
    )

    assert reusable.selected_backend == "spatial_query_engine"
    assert capacity_zero.selected_backend == "spatial_hash"
    assert no_cache.selected_backend == "spatial_hash"
    assert capacity_zero.index_reused is False
    assert no_cache.index_reused is False


def test_amortized_profile_requires_parameter_mode_and_cache_safe_coverage():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.010, 0.001, 0.000), (0.0, 0.001, 0.000)),
        "spatial_hash": ((0.020, 0.001, 0.000), (0.0, 0.001, 0.000)),
        "octree": ((0.030, 0.001, 0.000), (0.0, 0.001, 0.000)),
    })

    changed_parameters = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        leaf_size=8,
        amortized_calibration=profile,
        selection_policy=AMORTIZED_COST_AWARE,
    ).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="changed-parameters",
    )
    assert changed_parameters.calibration_status.startswith(
        "AMORTIZED_CALIBRATION_INCOMPLETE_FALLBACK:"
    )

    engine = _series_engine(profile)
    warmed = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        backend="spatial_hash",
    )
    assert warmed.index_reused is False
    assert engine.invalidate_prepared(prepared) == 1
    after_invalidation = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
    )
    assert after_invalidation.index_reused is False


def test_amortized_fallback_preserves_existing_single_query_policy():
    normal_profile = CalibrationProfile([
        CalibrationObservation(
            query_type=RADIUS,
            backend=backend,
            reference_point_count=96,
            query_point_count=7,
            query_radius=0.75,
            total_time=duration,
        )
        for backend, duration in {
            "spatial_query_engine": 0.3,
            "spatial_hash": 0.01,
            "octree": 0.2,
        }.items()
    ])
    prepared, queries, radius, _ = _prepared_radius_profile({
        "spatial_query_engine": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
        "spatial_hash": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
        "octree": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
    })
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=normal_profile,
        selection_policy=AMORTIZED_COST_AWARE,
    )

    missing_count = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
    )
    incomplete = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="incomplete-series",
    )

    assert missing_count.selected_backend == "spatial_hash"
    assert missing_count.calibration_status.startswith(
        "AMORTIZED_EXPECTED_QUERY_COUNT_UNAVAILABLE_FALLBACK:"
    )
    assert incomplete.selected_backend == "spatial_hash"
    assert incomplete.calibration_status.startswith(
        "AMORTIZED_UNCALIBRATED_FALLBACK:"
    )
    assert incomplete.decision_trace.amortized_policy_applied is False


def test_amortized_observations_require_provenance_and_invalid_counts_fail_early():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
        "spatial_hash": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
        "octree": ((0.1, 0.1, 0.0), (0.0, 0.1, 0.0)),
    })
    sample = profile.observations[0]
    with pytest.raises(ValueError, match="parameter provenance"):
        replace(sample, backend_parameters=None)
    with pytest.raises(ValueError, match="execution-mode provenance"):
        replace(sample, policy_mode=None)

    engine = _series_engine(profile)
    with pytest.raises(ValueError, match="positive integer"):
        engine.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            backend="spatial_hash",
            expected_query_count=0,
        )


def test_existing_default_api_remains_single_query_compatible():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    query = np.array([[0.0, 0.0, 0.0]])
    engine = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)

    result = engine.nearest_neighbor(points, query)
    assert result.decision_trace.selection_policy == "single_query"
    assert result.decision_trace.expected_query_count is None
    np.testing.assert_array_equal(result.result["indices"], [0])

    with pytest.raises(ValueError, match="requires the amortized_cost_aware policy"):
        engine.nearest_neighbor(points, query, expected_query_count=1)


def test_one_request_series_uses_cold_only_evidence_but_repeats_do_not():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.010, 0.001, 0.000), (0.0, 0.010, 0.000)),
        "spatial_hash": ((0.100, 0.0001, 0.000), (0.0, 0.0001, 0.000)),
        "octree": ((0.050, 0.005, 0.000), (0.0, 0.005, 0.000)),
    })
    cold_only = AmortizedCalibrationProfile([
        observation
        for observation in profile.observations
        if not observation.index_reused
    ])

    one = _series_engine(cold_only).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=1,
    )
    repeated = _series_engine(cold_only).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=2,
        amortized_series_id="cold-only-repeated",
    )

    assert one.calibration_status == "AMORTIZED_CALIBRATED_EXACT_WORKLOAD"
    assert repeated.calibration_status.startswith(
        "AMORTIZED_CALIBRATION_INCOMPLETE_FALLBACK:"
    )


def test_amortized_series_id_pins_backend_and_rejects_invalidated_continuations():
    prepared, queries, radius, profile = _prepared_radius_profile({
        "spatial_query_engine": ((0.010, 0.001, 0.000), (0.0, 0.010, 0.000)),
        "spatial_hash": ((0.100, 0.0001, 0.000), (0.0, 0.0001, 0.000)),
        "octree": ((0.050, 0.005, 0.000), (0.0, 0.005, 0.000)),
    })
    engine = _series_engine(profile)

    without_context = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=3,
    )
    first = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=3,
        amortized_series_id="pinned-series",
    )
    second = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=2,
        amortized_series_id="pinned-series",
    )

    assert without_context.calibration_status.startswith(
        "AMORTIZED_SERIES_CONTEXT_UNAVAILABLE_FALLBACK:"
    )
    assert second.selected_backend == first.selected_backend
    assert second.calibration_status == "AMORTIZED_SERIES_PINNED"
    assert second.decision_trace.amortized_policy_applied is True

    invalidated = _series_engine(profile)
    invalidated.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=3,
        amortized_series_id="invalidated-series",
    )
    invalidated.invalidate_prepared(prepared)
    with pytest.raises(ValueError, match="invalidated"):
        invalidated.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            expected_query_count=2,
            amortized_series_id="invalidated-series",
        )


def _coverage_aware_radius_observations():
    """Create strict static evidence plus two spatial-hash cell-size samples."""

    rng = np.random.default_rng(901)
    points = rng.normal(scale=0.1, size=(96, 3))
    queries = rng.normal(scale=0.1, size=(7, 3))
    prepared = PreparedPointCloud(points)
    source = AdaptiveSpatialQueryEngine(mode=CUSTOM_ONLY)
    target_radius = 0.5
    observations = []
    signatures = {}

    def add_pair(backend, radius, cold, warm):
        first = source.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            backend=backend,
        )
        reused = source.radius_search_prepared(
            prepared,
            queries,
            radius=radius,
            backend=backend,
        )
        assert first.index_reused is False
        assert reused.index_reused is True
        signatures[(backend, radius)] = first.backend_parameter_signature
        observations.extend([
            _with_cost(
                AmortizedCalibrationObservation.from_execution(first),
                build=cold[0],
                query=cold[1],
                management=cold[2],
            ),
            _with_cost(
                AmortizedCalibrationObservation.from_execution(reused),
                build=warm[0],
                query=warm[1],
                management=warm[2],
            ),
        ])

    add_pair(
        "spatial_query_engine",
        target_radius,
        (0.50, 0.10, 0.0),
        (0.0, 0.25, 0.0),
    )
    add_pair(
        "octree",
        target_radius,
        (0.60, 0.10, 0.0),
        (0.0, 0.30, 0.0),
    )
    add_pair(
        "spatial_hash",
        0.25,
        (0.20, 0.01, 0.0),
        (0.0, 0.01, 0.0),
    )
    add_pair(
        "spatial_hash",
        1.0,
        (0.30, 0.03, 0.0),
        (0.0, 0.03, 0.0),
    )
    return prepared, queries, target_radius, observations, signatures


def test_coverage_aware_profile_interpolates_only_spatial_hash_cost_evidence():
    prepared, queries, radius, observations, signatures = (
        _coverage_aware_radius_observations()
    )
    profile = CoverageAwareAmortizedCalibrationProfile(observations)
    engine = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        amortized_calibration=profile,
        selection_policy=AMORTIZED_COST_AWARE,
    )

    first = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="coverage-interpolation",
    )
    second = engine.radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=4,
        amortized_series_id="coverage-interpolation",
    )

    assert first.selected_backend == "spatial_hash"
    assert first.decision_trace.amortized_policy_applied is True
    assert first.decision_trace.amortized_evidence_state == (
        AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED
    )
    details = first.decision_trace.amortized_evidence_details
    spatial_hash = details["backends"]["spatial_hash"]
    assert spatial_hash["dynamic_spatial_hash_cell_size_mismatch"] is True
    assert spatial_hash["evidence_state"] == AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED
    assert first.backend_parameter_signature not in {
        signatures[("spatial_hash", 0.25)],
        signatures[("spatial_hash", 1.0)],
    }
    # The selected target index is cached under the target signature, not any
    # calibration signature; only the second target request may reuse it.
    assert first.index_reused is False
    assert second.index_reused is True


def test_coverage_aware_profile_marks_bounded_extrapolation_and_low_evidence_fallback():
    prepared, queries, radius, observations, signatures = (
        _coverage_aware_radius_observations()
    )
    one_sided = [
        observation
        for observation in observations
        if observation.backend != "spatial_hash"
        or observation.backend_parameters != signatures[("spatial_hash", 1.0)]
    ]
    extrapolating = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        amortized_calibration=CoverageAwareAmortizedCalibrationProfile(
            one_sided,
            max_extrapolation_ratio=3.0,
        ),
        selection_policy=AMORTIZED_COST_AWARE,
    ).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="coverage-extrapolation",
    )
    assert extrapolating.decision_trace.amortized_evidence_state == (
        AMORTIZED_EVIDENCE_EXTRAPOLATED
    )

    changed_static_parameters = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        leaf_size=8,
        amortized_calibration=CoverageAwareAmortizedCalibrationProfile(observations),
        selection_policy=AMORTIZED_COST_AWARE,
    ).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="coverage-insufficient",
    )
    assert changed_static_parameters.decision_trace.amortized_policy_applied is False
    assert changed_static_parameters.decision_trace.amortized_evidence_state == (
        AMORTIZED_EVIDENCE_INSUFFICIENT
    )
    assert (
        changed_static_parameters.decision_trace.amortized_evidence_details[
            "backends"
        ]["spatial_query_engine"]["backend_parameter_signature_mismatch"]
        is True
    )


def test_coverage_aware_profile_rejects_reference_kind_mismatch():
    prepared, queries, radius, observations, _ = _coverage_aware_radius_observations()
    legacy_only = [
        replace(observation, reference_kind="legacy")
        for observation in observations
    ]
    result = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        amortized_calibration=CoverageAwareAmortizedCalibrationProfile(legacy_only),
        selection_policy=AMORTIZED_COST_AWARE,
    ).radius_search_prepared(
        prepared,
        queries,
        radius=radius,
        expected_query_count=5,
        amortized_series_id="coverage-reference-kind",
    )

    assert result.decision_trace.amortized_policy_applied is False
    assert result.decision_trace.amortized_evidence_state == (
        AMORTIZED_EVIDENCE_INSUFFICIENT
    )
    assert (
        result.decision_trace.amortized_evidence_details["backends"][
            "spatial_hash"
        ]["reference_kind_mismatch"]
        is True
    )
