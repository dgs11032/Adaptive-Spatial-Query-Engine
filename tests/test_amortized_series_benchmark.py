import pytest

from spatial_engine.adaptive_engine import CUSTOM_ONLY
from spatial_engine.amortized_benchmarking import (
    COVERAGE_OPTIMIZED_VARIANT,
    DEFAULT_SERIES_LENGTHS,
    PATH_PREPARED,
    POLICY_EXISTING_CALIBRATED,
    POLICY_EXISTING_UNCALIBRATED,
    POLICY_FIXED,
    POLICY_PREPARED_AMORTIZED,
    POLICY_PREPARED_CALIBRATED,
    POLICY_PREPARED_COVERAGE_OPTIMIZED,
    POLICY_PREPARED_UNCALIBRATED,
    AmortizedSeriesBenchmarkConfig,
    AmortizedSeriesBenchmarkRunner,
    amortized_workload_sets,
    apply_series_oracle_metrics,
    controlled_query_series,
    controlled_series_matrix,
    write_amortized_series_artifacts,
)
from spatial_engine.benchmarking import (
    LARGE_SCALE,
    QUICK,
    STANDARD,
    materialize_workload,
)


def test_controlled_matrix_crosses_every_workload_with_each_series_length():
    cases = controlled_series_matrix(QUICK, seed=611)
    by_workload = {}
    for case in cases:
        by_workload.setdefault(case.workload.workload_id, set()).add(
            case.series_length
        )

    assert by_workload
    assert all(lengths == set(DEFAULT_SERIES_LENGTHS) for lengths in by_workload.values())

    radius_case = next(
        case for case in cases if case.workload.query_type == "radius_search"
    )
    data = materialize_workload(radius_case.workload)
    series = controlled_query_series(radius_case.workload, data, count=5)
    assert all(item_data.reference_points is data.reference_points for _, item_data in series)
    assert {item_data.radius for _, item_data in series} == {data.radius}
    assert {item_workload.k for item_workload, _ in series} == {radius_case.workload.k}


def test_amortized_benchmark_keeps_calibration_and_evaluation_separate(tmp_path):
    config = AmortizedSeriesBenchmarkConfig(
        run_mode=QUICK,
        seed=612,
        engine_mode=CUSTOM_ONLY,
        series_lengths=(1,),
        measurement_repeats=2,
        calibration_repeats=1,
    )
    result = AmortizedSeriesBenchmarkRunner(config).run()

    assert set(row["status"] for row in result.calibration_rows) == {"PASS"}
    assert set(row["status"] for row in result.raw_rows) == {"PASS"}
    assert {row["policy"] for row in result.raw_rows} == {
        POLICY_FIXED,
        POLICY_EXISTING_UNCALIBRATED,
        POLICY_EXISTING_CALIBRATED,
        POLICY_PREPARED_UNCALIBRATED,
        POLICY_PREPARED_CALIBRATED,
        POLICY_PREPARED_AMORTIZED,
    }
    assert {row["execution_path"] for row in result.raw_rows} >= {PATH_PREPARED}
    calibration_ids = set(result.calibration_profile["source_workload_ids"])
    evaluation_ids = {
        case["workload"]["workload_id"]
        for case in result.workload_manifest["cases"]
    }
    assert calibration_ids.isdisjoint(evaluation_ids)
    assert all(
        row["series_oracle_status"] == "AVAILABLE"
        for row in result.raw_rows
    )
    assert all(row["index_build_count"] is not None for row in result.raw_rows)
    assert all(row["policy_overhead_ms"] is not None for row in result.raw_rows)
    assert all(row["verification_scopes"] for row in result.raw_rows)
    assert len({row["execution_order"] for row in result.raw_rows}) == len(
        result.raw_rows
    )

    output = tmp_path / "amortized-series"
    artifacts = write_amortized_series_artifacts(output, result)
    assert set(artifacts) == {
        "amortized_series_calibration.csv",
        "amortized_series_raw_measurements.csv",
        "amortized_series_summary.csv",
        "amortized_series_calibration_profile.json",
        "amortized_series_workload_manifest.json",
        "amortized_series_run_summary.json",
        "amortized_series_environment.json",
    }
    assert artifacts["amortized_series_raw_measurements.csv"].exists()
    with pytest.raises(FileExistsError, match="new or empty"):
        write_amortized_series_artifacts(output, result)


def test_series_oracle_rejects_partial_fixed_repeat_coverage():
    def row(policy, backend, repeat, status="PASS", cost=1.0):
        return {
            "workload_id": "oracle-workload",
            "execution_path": "prepared_reuse",
            "engine_mode": "unrestricted",
            "series_length": 5,
            "eligible_backends": ["fast", "slow"],
            "policy": policy,
            "backend_requested": backend,
            "measurement_repeat_index": repeat,
            "status": status,
            "series_engine_total_ms": cost if status == "PASS" else None,
            "first_selected_backend": "fast",
            "series_oracle_status": None,
            "actual_fastest_eligible_backend": None,
            "series_oracle_cumulative_engine_cost_ms": None,
            "backend_selection_accuracy": None,
            "series_absolute_regret_ms": None,
            "series_relative_regret": None,
        }

    rows = [
        row(POLICY_FIXED, "fast", 0, cost=1.0),
        row(POLICY_FIXED, "fast", 1, cost=1.1),
        row(POLICY_FIXED, "slow", 0, cost=2.0),
        row(POLICY_FIXED, "slow", 1, status="FAILED_EXECUTION"),
        row(POLICY_PREPARED_AMORTIZED, None, 0, cost=1.2),
        row(POLICY_PREPARED_AMORTIZED, None, 1, cost=1.3),
    ]

    apply_series_oracle_metrics(rows)

    assert {item["series_oracle_status"] for item in rows} == {
        "INCOMPLETE_FIXED_ORACLE"
    }
    assert all(item["series_oracle_cumulative_engine_cost_ms"] is None for item in rows)


def test_coverage_optimized_variant_uses_independent_grid_and_reports_evidence(tmp_path):
    workload_sets = amortized_workload_sets(
        QUICK,
        seed=613,
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
    )
    calibration = (
        set(workload_sets.baseline_calibration)
        | set(workload_sets.coverage_calibration)
    )
    assert {item.workload_id for item in calibration}.isdisjoint(
        item.workload_id for item in workload_sets.evaluation
    )
    assert {item.seed for item in calibration}.isdisjoint(
        item.seed for item in workload_sets.evaluation
    )

    config = AmortizedSeriesBenchmarkConfig(
        run_mode=QUICK,
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
        seed=613,
        engine_mode=CUSTOM_ONLY,
        series_lengths=(1, 5),
        measurement_repeats=1,
        calibration_repeats=1,
    )
    result = AmortizedSeriesBenchmarkRunner(config).run()

    assert set(row["status"] for row in result.calibration_rows) == {"PASS"}
    assert set(row["status"] for row in result.raw_rows) == {"PASS"}
    assert {row["policy"] for row in result.raw_rows} == {
        POLICY_FIXED,
        POLICY_EXISTING_UNCALIBRATED,
        POLICY_PREPARED_UNCALIBRATED,
        POLICY_PREPARED_AMORTIZED,
        POLICY_PREPARED_COVERAGE_OPTIMIZED,
    }
    coverage_rows = [
        row
        for row in result.raw_rows
        if row["policy"] == POLICY_PREPARED_COVERAGE_OPTIMIZED
    ]
    assert coverage_rows
    assert all(row["amortized_policy_applied"] for row in coverage_rows)
    assert {
        row["query_type"] for row in coverage_rows
    } == {
        "nearest_neighbor",
        "k_nearest_neighbors",
        "radius_search",
        "bounding_box_range_search",
    }
    assert all(
        row["series_oracle_status"] == "AVAILABLE"
        for row in result.raw_rows
    )
    report = result.coverage_diagnostic
    assert report is not None
    assert report["calibration_construction_time_ms"] >= 0
    assert set(report["coverage_by_query_type"]) == {
        "nearest_neighbor",
        "k_nearest_neighbors",
        "radius_search",
        "bounding_box_range_search",
    }
    assert "spatial_hash" in report["backend_observation_diagnostics"][
        POLICY_PREPARED_COVERAGE_OPTIMIZED
    ]["radius_search"]
    strict_radius_hash = report["backend_observation_diagnostics"][
        POLICY_PREPARED_AMORTIZED
    ]["radius_search"]["spatial_hash"]
    assert strict_radius_hash["exclusion_reason_counts"][
        "dynamic_spatial_hash_cell_size_mismatch"
    ] > 0
    assert strict_radius_hash["exclusion_reason_counts"][
        "strict_exact_parameter_required"
    ] > 0

    output = tmp_path / "coverage-optimized"
    artifacts = write_amortized_series_artifacts(output, result)
    assert "amortized_series_coverage_diagnostic.json" in artifacts
    assert artifacts["amortized_series_coverage_diagnostic.json"].exists()
    with pytest.raises(FileExistsError, match="new or empty"):
        write_amortized_series_artifacts(output, result)


@pytest.mark.parametrize(
    ("run_mode", "expected_evaluation_count", "includes_one_million"),
    [
        (QUICK, 4, False),
        (STANDARD, 9, False),
        (LARGE_SCALE, 13, True),
    ],
)
def test_coverage_optimized_workload_sets_support_every_benchmark_mode(
    run_mode,
    expected_evaluation_count,
    includes_one_million,
):
    config = AmortizedSeriesBenchmarkConfig(
        run_mode=run_mode,
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
    )
    config.validate()
    workload_sets = amortized_workload_sets(
        run_mode,
        seed=614,
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
    )
    repeated = amortized_workload_sets(
        run_mode,
        seed=614,
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
    )

    assert len(workload_sets.baseline_calibration) == 4
    assert len(workload_sets.coverage_calibration) == expected_evaluation_count
    assert len(workload_sets.evaluation) == expected_evaluation_count
    assert workload_sets == repeated
    calibration = (
        set(workload_sets.baseline_calibration)
        | set(workload_sets.coverage_calibration)
    )
    assert {item.workload_id for item in calibration}.isdisjoint(
        item.workload_id for item in workload_sets.evaluation
    )
    assert {item.seed for item in calibration}.isdisjoint(
        item.seed for item in workload_sets.evaluation
    )
    assert {item.query_type for item in workload_sets.evaluation} == {
        "nearest_neighbor",
        "k_nearest_neighbors",
        "radius_search",
        "bounding_box_range_search",
    }
    assert any(
        item.reference_point_count == 1_000_000
        for item in workload_sets.evaluation
    ) is includes_one_million

    cases = controlled_series_matrix(
        run_mode,
        seed=614,
        series_lengths=(1, 5),
        benchmark_variant=COVERAGE_OPTIMIZED_VARIANT,
    )
    assert len(cases) == expected_evaluation_count * 2
    assert {
        case.workload.workload_id for case in cases
    } == {item.workload_id for item in workload_sets.evaluation}
