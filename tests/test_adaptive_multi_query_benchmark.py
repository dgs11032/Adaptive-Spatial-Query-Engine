from dataclasses import asdict

import csv
import json

import numpy as np
import pytest

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    K_NEAREST,
    RANGE,
    RADIUS,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    CalibrationObservation,
    CalibrationProfile,
)
from spatial_engine.benchmarking import (
    BENCHMARK_SCHEMA_VERSION,
    COLD_CACHE,
    LARGE_SCALE,
    PHASE_CALIBRATION,
    PHASE_EVALUATION,
    POLICY_CALIBRATED,
    POLICY_CUSTOM_ONLY,
    POLICY_FIXED,
    POLICY_UNCALIBRATED,
    STANDARD,
    STATUS_FAILED_EXECUTION,
    STATUS_MEMORY_BUDGET_EXCEEDED,
    STATUS_NO_COMPARABLE_BASELINE,
    STATUS_PASS,
    WARM_CACHE,
    BenchmarkConfig,
    BenchmarkRunResult,
    BenchmarkRunner,
    MeasurementRequest,
    MeasurementSettings,
    WorkloadData,
    WorkloadSpec,
    apply_oracle_metrics,
    eligible_backend_names,
    make_backend_selection_rows,
    materialize_workload,
    run_measurement_request,
    run_measurement_request_direct,
    verify_execution_result,
    workload_matrix,
    write_artifacts,
)


def make_radius_workload(cache_seed=111):
    return WorkloadSpec(
        phase=PHASE_EVALUATION,
        workload_id=f"test-radius-{cache_seed}",
        query_type=RADIUS,
        distribution="voxel_grid",
        reference_point_count=128,
        query_point_count=8,
        seed=cache_seed,
        result_regime="sparse",
        radius_target_cardinality=4,
    )


def make_request(cache_condition, backend="spatial_hash"):
    return MeasurementRequest(
        workload=make_radius_workload(),
        mode=CUSTOM_ONLY,
        cache_condition=cache_condition,
        policy=POLICY_FIXED,
        backend_requested=backend,
        repeats=1,
    )


def test_workload_matrix_is_separated_and_covers_requested_shapes():
    standard = workload_matrix(STANDARD, seed=123)
    calibration = [
        workload for workload in standard if workload.phase == PHASE_CALIBRATION
    ]
    evaluation = [
        workload for workload in standard if workload.phase == PHASE_EVALUATION
    ]

    assert {workload.workload_id for workload in calibration}.isdisjoint(
        workload.workload_id for workload in evaluation
    )
    assert {workload.seed for workload in calibration}.isdisjoint(
        workload.seed for workload in evaluation
    )
    assert {workload.distribution for workload in standard} == {
        "uniform",
        "clustered",
        "tubular",
        "voxel_grid",
    }
    assert {workload.reference_point_count for workload in standard} == {
        1_000,
        10_000,
        100_000,
    }
    assert {
        workload.k
        for workload in standard
        if workload.query_type == K_NEAREST
    } == {5, 10, 32}

    large = workload_matrix(LARGE_SCALE, seed=123)
    assert any(
        workload.reference_point_count == 1_000_000
        for workload in large
    )

    quick = workload_matrix("quick", seed=123)
    calibration_grid = next(
        workload for workload in quick
        if workload.workload_id == "cal-knn-grid-1k-k5"
    )
    evaluation_grid = next(
        workload for workload in quick
        if workload.workload_id == "eval-radius-grid-1k-dense"
    )
    assert not np.array_equal(
        materialize_workload(calibration_grid).reference_points,
        materialize_workload(evaluation_grid).reference_points,
    )


def test_capabilities_filter_backend_matrix_without_forcing_unsupported_calls():
    assert eligible_backend_names(K_NEAREST, CUSTOM_ONLY) == [
        "spatial_query_engine"
    ]
    assert "scipy_kdtree" in eligible_backend_names(K_NEAREST, UNRESTRICTED)
    assert "spatial_hash" not in eligible_backend_names(K_NEAREST, UNRESTRICTED)
    assert "scipy_kdtree" not in eligible_backend_names(RANGE, UNRESTRICTED)
    assert eligible_backend_names(RADIUS, CUSTOM_ONLY) == [
        "spatial_query_engine",
        "spatial_hash",
        "octree",
    ]


def test_warm_and_cold_cache_conditions_are_fair_and_correct():
    settings = MeasurementSettings()
    cold = run_measurement_request_direct(
        make_request(COLD_CACHE),
        settings,
    )[0]
    warm = run_measurement_request_direct(
        make_request(WARM_CACHE),
        settings,
    )[0]

    assert cold["status"] == STATUS_PASS
    assert cold["correctness_status"] == STATUS_PASS
    assert cold["index_reused"] is False
    assert cold["primed_backends"] == []

    assert warm["status"] == STATUS_PASS
    assert warm["correctness_status"] == STATUS_PASS
    assert warm["index_reused"] is True
    assert set(warm["primed_backends"]) == set(
        eligible_backend_names(RADIUS, CUSTOM_ONLY)
    )
    assert warm["fingerprint_cache_lookup_ms"] is not None
    assert warm["fingerprint_cache_lookup_ms"] >= 0


def test_tie_aware_nearest_validation_and_radius_range_boundaries():
    points = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
    ])
    query = np.array([[0.0, 0.0, 0.0]])
    engine = AdaptiveSpatialQueryEngine(mode=UNRESTRICTED)

    knn_workload = WorkloadSpec(
        phase=PHASE_EVALUATION,
        workload_id="ties-knn",
        query_type=K_NEAREST,
        distribution="voxel_grid",
        reference_point_count=len(points),
        query_point_count=1,
        seed=7,
        k=2,
    )
    knn_data = WorkloadData(points, query, None, None, None)
    knn = engine.k_nearest_neighbors(
        points,
        query,
        k=2,
        backend="scipy_kdtree",
        use_cache=False,
    )
    verified_knn = verify_execution_result(
        knn_workload,
        knn_data,
        knn,
        chunk_size=2,
        query_limit=1,
    )
    assert verified_knn.verified_query_count == 1

    radius_workload = WorkloadSpec(
        phase=PHASE_EVALUATION,
        workload_id="boundary-radius",
        query_type=RADIUS,
        distribution="voxel_grid",
        reference_point_count=len(points),
        query_point_count=1,
        seed=8,
        result_regime="medium",
        radius_target_cardinality=4,
    )
    radius_data = WorkloadData(points, query, 1.0, None, None)
    radius = engine.radius_search(
        points,
        query,
        radius=1.0,
        backend="spatial_query_engine",
        use_cache=False,
    )
    verify_execution_result(
        radius_workload,
        radius_data,
        radius,
        chunk_size=2,
        query_limit=1,
    )

    range_workload = WorkloadSpec(
        phase=PHASE_EVALUATION,
        workload_id="boundary-range",
        query_type=RANGE,
        distribution="voxel_grid",
        reference_point_count=len(points),
        query_point_count=1,
        seed=9,
        result_regime="medium",
        range_selectivity_target=0.5,
    )
    range_data = WorkloadData(
        points,
        None,
        None,
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    result_range = engine.bounding_box_range_search(
        points,
        lower=range_data.lower,
        upper=range_data.upper,
        backend="octree",
        use_cache=False,
    )
    verify_execution_result(
        range_workload,
        range_data,
        result_range,
        chunk_size=2,
        query_limit=1,
    )


def test_calibration_profiles_ignore_evaluation_rows():
    runner = BenchmarkRunner(
        BenchmarkConfig(
            run_mode="quick",
            repeats=1,
            use_subprocess_peak_rss=False,
        )
    )
    observation = asdict(CalibrationObservation(
        query_type=RADIUS,
        backend="spatial_hash",
        reference_point_count=128,
        query_point_count=8,
        total_time=0.01,
        query_radius=1.0,
    ))
    rows = [
        {
            "phase": PHASE_CALIBRATION,
            "status": STATUS_PASS,
            "mode": CUSTOM_ONLY,
            "cache_condition": COLD_CACHE,
            "workload_id": "calibration-only",
            "eligible_backends": ["spatial_hash"],
            "backend_requested": "spatial_hash",
            "expected_repeats": 1,
            "_calibration_observation": observation,
        },
        {
            "phase": PHASE_EVALUATION,
            "status": STATUS_PASS,
            "mode": CUSTOM_ONLY,
            "cache_condition": COLD_CACHE,
            "workload_id": "evaluation-must-not-leak",
            "_calibration_observation": observation,
        },
    ]

    profiles, payload = runner._freeze_calibration_profiles(rows)

    profile = profiles[(CUSTOM_ONLY, COLD_CACHE)]
    assert len(profile.observations) == 1
    assert payload["profiles"]["calibrated_custom_only_cold"][
        "source_workload_ids"
    ] == ["calibration-only"]
    assert "evaluation-must-not-leak" not in json.dumps(payload)


def test_calibration_tracks_k_and_range_extent_for_selection():
    knn_observations = [
        CalibrationObservation(
            query_type=K_NEAREST,
            backend=backend,
            reference_point_count=100,
            query_point_count=4,
            total_time=duration,
            k=k,
        )
        for k, durations in {
            5: {"spatial_query_engine": 0.01, "scipy_kdtree": 0.2},
            32: {"spatial_query_engine": 0.2, "scipy_kdtree": 0.01},
        }.items()
        for backend, duration in durations.items()
    ]
    points = np.column_stack((np.arange(100), np.zeros(100), np.zeros(100)))
    queries = points[:4]
    knn = AdaptiveSpatialQueryEngine(
        calibration=CalibrationProfile(knn_observations),
    ).k_nearest_neighbors(points, queries, k=32, use_cache=False)
    assert knn.selected_backend == "scipy_kdtree"
    assert knn.workload_characteristics.k == 32

    legacy_knn = AdaptiveSpatialQueryEngine(
        calibration=CalibrationProfile([
            CalibrationObservation(
                query_type=K_NEAREST,
                backend=backend,
                reference_point_count=100,
                query_point_count=4,
                total_time=0.1,
            )
            for backend in ("spatial_query_engine", "scipy_kdtree")
        ]),
    ).k_nearest_neighbors(points, queries, k=32, use_cache=False)
    assert legacy_knn.calibration_status == "CALIBRATION_EXTRAPOLATED_WORKLOAD"

    range_observations = [
        CalibrationObservation(
            query_type=RANGE,
            backend=backend,
            reference_point_count=100,
            query_point_count=1,
            total_time=duration,
            range_extent=extent,
        )
        for extent, durations in {
            (4.0, 0.0, 0.0): {
                "spatial_query_engine": 0.01,
                "spatial_hash": 0.2,
                "octree": 0.3,
            },
            (20.0, 0.0, 0.0): {
                "spatial_query_engine": 0.2,
                "spatial_hash": 0.01,
                "octree": 0.3,
            },
        }.items()
        for backend, duration in durations.items()
    ]
    result_range = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(range_observations),
    ).bounding_box_range_search(
        points,
        lower=[10.0, 0.0, 0.0],
        upper=[30.0, 0.0, 0.0],
        use_cache=False,
    )
    assert result_range.selected_backend == "spatial_hash"
    assert result_range.workload_characteristics.range_extent == (20.0, 0.0, 0.0)


def test_calibration_observation_canonicalizes_json_vector_fields():
    observations = [
        CalibrationObservation(
            query_type=RANGE,
            backend=backend,
            reference_point_count=16,
            query_point_count=1,
            total_time=duration,
            range_extent=[2.0, 2.0, 2.0],
            range_center=[0.0, 0.0, 0.0],
        )
        for backend, duration in {
            "spatial_query_engine": 0.3,
            "spatial_hash": 0.1,
            "octree": 0.2,
        }.items()
    ]
    assert observations[0].range_extent == (2.0, 2.0, 2.0)
    assert observations[0].range_center == (0.0, 0.0, 0.0)

    points = np.array([[x, y, z] for x in range(3) for y in range(3) for z in range(3)], dtype=float)
    result = AdaptiveSpatialQueryEngine(
        mode=CUSTOM_ONLY,
        calibration=CalibrationProfile(observations),
    ).bounding_box_range_search(
        points,
        lower=[0.0, 0.0, 0.0],
        upper=[2.0, 2.0, 2.0],
        use_cache=False,
    )
    assert result.selected_backend == "spatial_hash"


def test_incomplete_calibration_workload_is_excluded_from_profile():
    runner = BenchmarkRunner(
        BenchmarkConfig(
            run_mode="quick",
            repeats=2,
            use_subprocess_peak_rss=False,
        )
    )
    observation = asdict(CalibrationObservation(
        query_type=RADIUS,
        backend="spatial_hash",
        reference_point_count=128,
        query_point_count=8,
        total_time=0.01,
        query_radius=1.0,
    ))
    rows = [
        {
            "phase": PHASE_CALIBRATION,
            "status": STATUS_PASS,
            "mode": CUSTOM_ONLY,
            "cache_condition": COLD_CACHE,
            "workload_id": "partial-calibration",
            "eligible_backends": ["spatial_hash"],
            "backend_requested": "spatial_hash",
            "expected_repeats": 2,
            "_calibration_observation": observation,
        },
        {
            "phase": PHASE_CALIBRATION,
            "status": STATUS_FAILED_EXECUTION,
            "mode": CUSTOM_ONLY,
            "cache_condition": COLD_CACHE,
            "workload_id": "partial-calibration",
            "eligible_backends": ["spatial_hash"],
            "backend_requested": "spatial_hash",
            "expected_repeats": 2,
        },
    ]

    profiles, payload = runner._freeze_calibration_profiles(rows)

    assert profiles[(CUSTOM_ONLY, COLD_CACHE)].observations == ()
    assert "partial-calibration" in payload["profiles"][
        "calibrated_custom_only_cold"
    ]["excluded_incomplete_workloads"]


def _oracle_row(
    *,
    policy,
    backend_requested,
    selected_backend,
    latency,
    status=STATUS_PASS,
):
    return {
        "phase": PHASE_EVALUATION,
        "workload_id": "oracle-workload",
        "mode": UNRESTRICTED,
        "cache_condition": COLD_CACHE,
        "policy": policy,
        "backend_requested": backend_requested,
        "selected_backend": selected_backend,
        "eligible_backends": ["fast", "slow"],
        "expected_repeats": 1,
        "status": status,
        "end_to_end_wall_clock_ms": latency,
        "actual_fastest_eligible_backend": None,
        "oracle_fixed_median_latency_ms": None,
        "oracle_status": None,
        "backend_selection_correct": None,
        "absolute_latency_regret_ms": None,
        "relative_latency_regret": None,
    }


def test_oracle_regret_uses_fixed_median_and_incomplete_baselines_stay_blank():
    rows = [
        _oracle_row(
            policy=POLICY_FIXED,
            backend_requested="slow",
            selected_backend="slow",
            latency=10.0,
        ),
        _oracle_row(
            policy=POLICY_FIXED,
            backend_requested="fast",
            selected_backend="fast",
            latency=5.0,
        ),
        _oracle_row(
            policy=POLICY_CALIBRATED,
            backend_requested=None,
            selected_backend="slow",
            latency=7.0,
        ),
    ]
    apply_oracle_metrics(rows)
    adaptive = rows[-1]
    assert adaptive["actual_fastest_eligible_backend"] == "fast"
    assert adaptive["backend_selection_correct"] is False
    assert adaptive["absolute_latency_regret_ms"] == 2.0
    assert adaptive["relative_latency_regret"] == 0.4

    incomplete = [
        _oracle_row(
            policy=POLICY_FIXED,
            backend_requested="slow",
            selected_backend="slow",
            latency=10.0,
        ),
        _oracle_row(
            policy=POLICY_FIXED,
            backend_requested="fast",
            selected_backend="fast",
            latency=None,
            status=STATUS_FAILED_EXECUTION,
        ),
        _oracle_row(
            policy=POLICY_UNCALIBRATED,
            backend_requested=None,
            selected_backend="slow",
            latency=7.0,
        ),
    ]
    apply_oracle_metrics(incomplete)
    assert incomplete[-1]["oracle_status"] == STATUS_NO_COMPARABLE_BASELINE
    assert incomplete[-1]["absolute_latency_regret_ms"] is None


def test_failed_and_memory_budget_conditions_do_not_report_latency():
    unsupported = run_measurement_request_direct(
        MeasurementRequest(
            workload=WorkloadSpec(
                phase=PHASE_EVALUATION,
                workload_id="unsupported-knn",
                query_type=K_NEAREST,
                distribution="uniform",
                reference_point_count=64,
                query_point_count=4,
                seed=44,
                k=5,
            ),
            mode=CUSTOM_ONLY,
            cache_condition=COLD_CACHE,
            policy=POLICY_FIXED,
            backend_requested="spatial_hash",
            repeats=1,
        ),
        MeasurementSettings(),
    )[0]
    assert unsupported["status"] == STATUS_FAILED_EXECUTION
    assert unsupported["end_to_end_wall_clock_ms"] is None

    memory_limited = run_measurement_request_direct(
        make_request(COLD_CACHE),
        MeasurementSettings(memory_budget_bytes=1),
    )[0]
    assert memory_limited["status"] == STATUS_MEMORY_BUDGET_EXCEEDED
    assert memory_limited["peak_process_rss_bytes"] is not None
    assert memory_limited["memory_budget_bytes"] == 1
    assert memory_limited["end_to_end_wall_clock_ms"] is None


def test_end_to_end_record_includes_engine_dispatch_scope():
    row = run_measurement_request_direct(
        make_request(WARM_CACHE),
        MeasurementSettings(),
    )[0]

    assert row["status"] == STATUS_PASS
    assert row["end_to_end_wall_clock_ms"] >= row["engine_total_ms"]
    assert row["workload_analysis_ms"] >= 0
    assert row["dispatch_ms"] >= 0
    assert row["fingerprint_cache_lookup_ms"] >= 0
    assert row["other_engine_overhead_ms"] >= 0


def test_backend_selection_rows_are_backend_specific_and_preserve_failures():
    rows = [
        {
            "phase": PHASE_EVALUATION,
            "workload_id": "selection-workload",
            "query_type": RADIUS,
            "policy": POLICY_CALIBRATED,
            "mode": UNRESTRICTED,
            "cache_condition": COLD_CACHE,
            "status": STATUS_PASS,
            "expected_repeats": 3,
            "selected_backend": "fast",
            "actual_fastest_eligible_backend": "fast",
            "oracle_status": "AVAILABLE",
        },
        {
            "phase": PHASE_EVALUATION,
            "workload_id": "selection-workload",
            "query_type": RADIUS,
            "policy": POLICY_CALIBRATED,
            "mode": UNRESTRICTED,
            "cache_condition": COLD_CACHE,
            "status": STATUS_PASS,
            "expected_repeats": 3,
            "selected_backend": "slow",
            "actual_fastest_eligible_backend": "fast",
            "oracle_status": "AVAILABLE",
        },
        {
            "phase": PHASE_EVALUATION,
            "workload_id": "selection-workload",
            "query_type": RADIUS,
            "policy": POLICY_CALIBRATED,
            "mode": UNRESTRICTED,
            "cache_condition": COLD_CACHE,
            "status": STATUS_FAILED_EXECUTION,
            "expected_repeats": 3,
            "selected_backend": None,
            "actual_fastest_eligible_backend": "fast",
            "oracle_status": "AVAILABLE",
        },
    ]

    summaries = make_backend_selection_rows(rows)
    by_backend = {row["selected_backend"]: row for row in summaries}

    assert by_backend["fast"]["correct_selection_count"] == 1
    assert by_backend["fast"]["backend_selection_accuracy"] == 1.0
    assert by_backend["slow"]["correct_selection_count"] == 0
    assert by_backend["slow"]["backend_selection_accuracy"] == 0.0
    assert by_backend["fast"]["status"] == "PARTIAL_FAILURE"
    assert by_backend["fast"]["failure_status_counts"] == {
        STATUS_FAILED_EXECUTION: 1
    }


def test_subprocess_measurements_isolate_each_repeat():
    request = MeasurementRequest(
        workload=make_radius_workload(cache_seed=333),
        mode=CUSTOM_ONLY,
        cache_condition=COLD_CACHE,
        policy=POLICY_FIXED,
        backend_requested="spatial_hash",
        repeats=2,
    )

    rows = run_measurement_request(
        request,
        MeasurementSettings(),
        use_subprocess=True,
        timeout_seconds=30.0,
    )

    assert len(rows) == 2
    assert all(row["status"] == STATUS_PASS for row in rows)
    assert all(row["expected_repeats"] == 2 for row in rows)
    assert all(row["peak_process_rss_bytes"] is not None for row in rows)


def test_timeout_status_has_no_performance_values():
    rows = run_measurement_request(
        make_request(COLD_CACHE),
        MeasurementSettings(),
        use_subprocess=True,
        timeout_seconds=0.000001,
    )

    assert len(rows) == 1
    assert rows[0]["status"] == "TIMEOUT"
    assert rows[0]["end_to_end_wall_clock_ms"] is None


def test_artifact_writer_rejects_nonempty_output_directory(tmp_path):
    result = BenchmarkRunResult(
        raw_rows=[],
        summary_rows=[],
        policy_comparison_rows=[],
        backend_selection_rows=[],
        workload_manifest={"schema_version": BENCHMARK_SCHEMA_VERSION},
        calibration_profile={"schema_version": BENCHMARK_SCHEMA_VERSION},
        environment={"schema_version": BENCHMARK_SCHEMA_VERSION},
        run_summary={"schema_version": BENCHMARK_SCHEMA_VERSION},
    )
    output = tmp_path / "run"
    write_artifacts(output, result)

    with pytest.raises(FileExistsError, match="new or empty"):
        write_artifacts(output, result)


def test_artifact_writer_emits_all_requested_files(tmp_path):
    result = BenchmarkRunResult(
        raw_rows=[],
        summary_rows=[],
        policy_comparison_rows=[],
        backend_selection_rows=[],
        workload_manifest={"schema_version": BENCHMARK_SCHEMA_VERSION},
        calibration_profile={"schema_version": BENCHMARK_SCHEMA_VERSION},
        environment={"schema_version": BENCHMARK_SCHEMA_VERSION},
        run_summary={"schema_version": BENCHMARK_SCHEMA_VERSION},
    )

    paths = write_artifacts(tmp_path / "multi-query-run", result)

    assert set(paths) == {
        "benchmark_raw_measurements.csv",
        "benchmark_summary.csv",
        "adaptive_policy_comparison.csv",
        "backend_selection_summary.csv",
        "workload_manifest.json",
        "calibration_profile.json",
        "benchmark_environment.json",
        "benchmark_run_summary.json",
    }
    with paths["benchmark_raw_measurements.csv"].open(
        newline="", encoding="utf-8"
    ) as handle:
        assert csv.DictReader(handle).fieldnames is not None
    assert json.loads(paths["workload_manifest.json"].read_text())[
        "schema_version"
    ] == BENCHMARK_SCHEMA_VERSION
