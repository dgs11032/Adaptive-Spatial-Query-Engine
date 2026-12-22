import pytest

from spatial_engine.benchmarking import (
    LARGE_SCALE,
    QUICK,
    STANDARD,
    materialize_workload,
)
from spatial_engine.prepared_benchmarking import (
    PATH_LEGACY,
    PATH_PREPARED_FIRST,
    PATH_PREPARED_REUSE,
    POLICY_ADAPTIVE,
    POLICY_FORCED,
    PreparedBenchmarkConfig,
    PreparedBenchmarkRunner,
    prepared_workload_matrix,
    repeated_query_series,
    write_prepared_artifacts,
)


def test_prepared_workload_matrix_is_representative_not_cartesian():
    quick = prepared_workload_matrix(QUICK, seed=91)
    assert {case.workload.query_type for case in quick} == {
        "nearest_neighbor",
        "k_nearest_neighbors",
        "radius_search",
        "bounding_box_range_search",
    }
    assert {case.workload.distribution for case in quick} == {
        "uniform",
        "clustered",
        "tubular",
        "voxel_grid",
    }
    assert {case.repeated_query_count for case in quick} == {1, 5, 20, 100}

    standard = prepared_workload_matrix(STANDARD, seed=91)
    assert {case.workload.reference_point_count for case in standard} == {
        1_000,
        10_000,
        100_000,
    }
    large = prepared_workload_matrix(LARGE_SCALE, seed=91)
    assert any(
        case.workload.reference_point_count == 1_000_000
        for case in large
    )


def test_repeated_series_keeps_reference_and_varies_query_characteristics():
    case = next(
        case
        for case in prepared_workload_matrix(QUICK, seed=92)
        if case.workload.query_type == "radius_search"
    )
    data = materialize_workload(case.workload)
    series = repeated_query_series(case.workload, data, count=4)

    assert all(item_data.reference_points is data.reference_points for _, item_data in series)
    assert len({item_data.radius for _, item_data in series}) > 1
    assert all(item_spec.query_type == case.workload.query_type for item_spec, _ in series)


def test_prepared_benchmark_records_separate_paths_and_required_metrics():
    result = PreparedBenchmarkRunner(
        PreparedBenchmarkConfig(
            run_mode=QUICK,
            seed=93,
            repeated_query_counts=(1,),
        )
    ).run()

    assert {row["path"] for row in result.raw_rows} == {
        PATH_LEGACY,
        PATH_PREPARED_FIRST,
        PATH_PREPARED_REUSE,
    }
    assert {row["policy"] for row in result.raw_rows} == {
        POLICY_FORCED,
        POLICY_ADAPTIVE,
    }
    assert all(row["status"] == "PASS" for row in result.raw_rows)
    assert all(row["correctness_status"] == "PASS" for row in result.raw_rows)
    assert all(row["warm_cache_priming_ms"] == 0.0 for row in result.raw_rows)
    reuse_rows = [
        row for row in result.raw_rows if row["path"] == PATH_PREPARED_REUSE
    ]
    assert all(row["reference_preparation_ms"] is not None for row in reuse_rows)
    assert all(row["fingerprint_computation_count"] == 1 for row in reuse_rows)
    assert all(row["reference_statistics_computation_count"] == 1 for row in reuse_rows)
    assert all(row["verification_scopes"] for row in reuse_rows)
    assert all(row["estimated_cached_reference_bytes"] >= 0 for row in reuse_rows)


def test_prepared_artifacts_are_distinct_and_refuse_nonempty_directory(tmp_path):
    result = PreparedBenchmarkRunner(
        PreparedBenchmarkConfig(run_mode=QUICK, repeated_query_counts=(1,))
    ).run()
    output = tmp_path / "prepared"
    paths = write_prepared_artifacts(output, result)
    assert set(paths) == {
        "prepared_engine_raw_measurements.csv",
        "prepared_engine_summary.csv",
        "prepared_engine_workload_manifest.json",
        "prepared_engine_run_summary.json",
        "prepared_engine_environment.json",
    }
    assert paths["prepared_engine_raw_measurements.csv"].exists()
    assert "prepared-versus-legacy" in paths[
        "prepared_engine_workload_manifest.json"
    ].read_text()

    with pytest.raises(FileExistsError, match="new or empty"):
        write_prepared_artifacts(output, result)
