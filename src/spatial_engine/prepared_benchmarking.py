"""Isolated benchmark support for prepared versus legacy point-query execution.

This module intentionally keeps its artifacts separate from the existing
adaptive multi-query benchmark.  It compares the legacy ndarray API, a
preparation-inclusive first prepared query, and repeated prepared-reference
reuse on deterministic, representative workloads.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    K_NEAREST,
    NEAREST,
    RADIUS,
    RANGE,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    CalibrationObservation,
    CalibrationProfile,
    PreparedPointCloud,
    QueryExecutionResult,
)
from spatial_engine.benchmarking import (
    PHASE_EVALUATION,
    QUICK,
    RUN_MODES,
    WorkloadData,
    WorkloadSpec,
    materialize_workload,
    peak_process_rss_bytes,
    verify_execution_result,
    workload_matrix,
)


PREPARED_BENCHMARK_SCHEMA_VERSION = "1.0"
PATH_LEGACY = "legacy_ndarray"
PATH_PREPARED_FIRST = "prepared_first_inclusive"
PATH_PREPARED_REUSE = "prepared_reuse"
PATHS = (PATH_LEGACY, PATH_PREPARED_FIRST, PATH_PREPARED_REUSE)
POLICY_FORCED = "forced_backend"
POLICY_ADAPTIVE = "adaptive_policy"
FORCED_BACKEND_SCOPES = frozenset({"representative", "all"})
DEFAULT_REPEATED_QUERY_COUNTS = (1, 5, 20, 100)
STATUS_PASS = "PASS"
STATUS_FAILED_EXECUTION = "FAILED_EXECUTION"
STATUS_FAILED_CORRECTNESS = "FAILED_CORRECTNESS"


PREPARED_RAW_FIELDS = (
    "schema_version",
    "run_id",
    "path",
    "policy",
    "backend_requested",
    "engine_mode",
    "calibration_policy",
    "calibration_observation_count",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "requested_repeated_query_count",
    "executed_query_count",
    "k_first",
    "radius_first",
    "range_lower_first",
    "range_upper_first",
    "reference_preparation_ms",
    "prepared_internal_reference_preparation_ms",
    "reference_validation_ms",
    "reference_statistics_ms",
    "fingerprint_generation_ms",
    "query_workload_analysis_ms",
    "dispatch_ms",
    "cache_lookup_ms",
    "index_build_ms",
    "query_ms",
    "end_to_end_wall_clock_ms",
    "first_query_latency_ms",
    "repeated_query_median_latency_ms",
    "amortized_end_to_end_latency_ms",
    "preparation_inclusive_cumulative_latency_ms",
    "warm_cache_priming_ms",
    "warm_cache_priming_strategy",
    "management_overhead_median_ms",
    "management_overhead_median_ratio",
    "fingerprint_computation_count",
    "reference_statistics_computation_count",
    "cache_hits",
    "cache_misses",
    "cache_evictions",
    "cache_invalidations",
    "index_build_count",
    "index_reuse_count",
    "estimated_cached_reference_bytes",
    "memory_accounting_note",
    "peak_process_rss_bytes",
    "eligible_backends",
    "selected_backends",
    "backend_selection_consistent",
    "backend_selection_consistency_ratio",
    "correctness_status",
    "verification_scopes",
    "verification_query_count",
    "verification_total_query_count",
    "legacy_first_query_latency_ms",
    "legacy_vs_prepared_first_inclusive_speedup",
    "legacy_vs_prepared_reuse_speedup",
    "status",
    "failure_detail",
)

PREPARED_SUMMARY_FIELDS = (
    "schema_version",
    "path",
    "policy",
    "backend_requested",
    "engine_mode",
    "query_type",
    "reference_point_count",
    "requested_repeated_query_count",
    "status",
    "measurement_count",
    "first_query_latency_median_ms",
    "repeated_query_latency_median_ms",
    "amortized_end_to_end_latency_median_ms",
    "preparation_inclusive_cumulative_latency_median_ms",
    "management_overhead_ratio_median",
    "legacy_vs_prepared_first_inclusive_speedup_median",
    "legacy_vs_prepared_reuse_speedup_median",
)


@dataclass(frozen=True)
class PreparedBenchmarkCase:
    """A representative source workload and its deterministic series length."""

    workload: WorkloadSpec
    repeated_query_count: int


@dataclass(frozen=True)
class PreparedBenchmarkConfig:
    """Configuration for the isolated prepared-engine comparison."""

    run_mode: str = QUICK
    seed: int = 20261217
    engine_mode: str = UNRESTRICTED
    repeated_query_counts: tuple[int, ...] = DEFAULT_REPEATED_QUERY_COUNTS
    forced_backend_scope: str = "representative"
    cache_capacity: int | None = None
    calibration_observations: tuple[CalibrationObservation, ...] = ()
    verification_chunk_size: int = 16_384
    verification_query_limit: int = 16

    def validate(self) -> None:
        if self.run_mode not in RUN_MODES:
            raise ValueError(f"Unsupported benchmark mode: {self.run_mode}")
        if self.engine_mode not in {CUSTOM_ONLY, UNRESTRICTED}:
            raise ValueError(f"Unsupported engine mode: {self.engine_mode}")
        if self.forced_backend_scope not in FORCED_BACKEND_SCOPES:
            raise ValueError("Unsupported forced_backend_scope")
        if not self.repeated_query_counts or any(
            not isinstance(count, int) or isinstance(count, bool) or count <= 0
            for count in self.repeated_query_counts
        ):
            raise ValueError("repeated_query_counts must contain positive integers")
        if self.cache_capacity is not None and (
            not isinstance(self.cache_capacity, int)
            or isinstance(self.cache_capacity, bool)
            or self.cache_capacity < 0
        ):
            raise ValueError("cache_capacity must be a non-negative integer or None")
        if self.verification_chunk_size <= 0 or self.verification_query_limit <= 0:
            raise ValueError("verification settings must be positive")

    @property
    def calibration_policy(self) -> str:
        return (
            "calibrated"
            if self.calibration_observations
            else "uncalibrated"
        )


@dataclass
class PreparedBenchmarkRunResult:
    raw_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    workload_manifest: dict[str, Any]
    run_summary: dict[str, Any]
    environment: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)


def prepared_workload_matrix(
    run_mode: str,
    seed: int,
    repeated_query_counts: Sequence[int] = DEFAULT_REPEATED_QUERY_COUNTS,
) -> list[PreparedBenchmarkCase]:
    """Return a representative non-Cartesian prepared-engine matrix.

    The source matrix provides all requested distributions and query families.
    Standard adds 1K, 10K, and 100K references; large-scale adds the existing
    selected 1M cases.  Repeated counts are deliberately assigned across cases
    rather than forming a full Cartesian product.
    """

    if run_mode not in RUN_MODES:
        raise ValueError(f"Unsupported benchmark mode: {run_mode}")
    if not repeated_query_counts:
        raise ValueError("repeated_query_counts cannot be empty")
    if any(
        not isinstance(count, int) or isinstance(count, bool) or count <= 0
        for count in repeated_query_counts
    ):
        raise ValueError("repeated_query_counts must contain positive integers")
    sources = [
        workload
        for workload in workload_matrix(run_mode, seed)
        if workload.phase == PHASE_EVALUATION
    ]
    return [
        PreparedBenchmarkCase(
            workload=workload,
            repeated_query_count=int(
                repeated_query_counts[index % len(repeated_query_counts)]
            ),
        )
        for index, workload in enumerate(sources)
    ]


def repeated_query_series(
    workload: WorkloadSpec,
    data: WorkloadData,
    count: int,
) -> list[tuple[WorkloadSpec, WorkloadData]]:
    """Create same-reference calls with deterministic changing query inputs."""

    if count <= 0:
        raise ValueError("count must be positive")
    series: list[tuple[WorkloadSpec, WorkloadData]] = []
    reference = data.reference_points
    reference_extent = np.ptp(reference, axis=0)
    scale = np.maximum(reference_extent, 1.0)

    for iteration in range(count):
        current = replace(
            workload,
            workload_id=f"{workload.workload_id}-series-{iteration:03d}",
        )
        if workload.query_type in {NEAREST, K_NEAREST, RADIUS}:
            assert data.query_points is not None
            queries = np.roll(
                data.query_points,
                iteration % max(len(data.query_points), 1),
                axis=0,
            ).copy()
            # Query positions are request-specific characteristics.  The first
            # request is unchanged; later requests move predictably but remain
            # close to the same reference cloud.
            if iteration:
                queries += ((iteration % 5) - 2) * scale * 1e-4
        else:
            queries = None

        if workload.query_type == K_NEAREST:
            assert workload.k is not None
            current_k = max(
                1,
                min(
                    len(reference),
                    workload.k + ((iteration % 3) - 1),
                ),
            )
            current = replace(current, k=current_k)
        if workload.query_type == RADIUS:
            assert data.radius is not None
            factors = (1.0, 0.75, 1.25, 1.5)
            radius = float(data.radius * factors[iteration % len(factors)])
            current_data = WorkloadData(reference, queries, radius, None, None)
        elif workload.query_type == RANGE:
            assert data.lower is not None and data.upper is not None
            shift = ((iteration % 3) - 1) * (data.upper - data.lower) * 0.1
            current_data = WorkloadData(
                reference,
                None,
                None,
                data.lower + shift,
                data.upper + shift,
            )
        else:
            current_data = WorkloadData(reference, queries, None, None, None)
        series.append((current, current_data))
    return series


class PreparedBenchmarkRunner:
    """Compare legacy and prepared execution without touching old artifacts."""

    def __init__(self, config: PreparedBenchmarkConfig) -> None:
        config.validate()
        self.config = config

    def run(
        self,
        output_dir: Path | None = None,
        *,
        repository_root: Path | None = None,
    ) -> PreparedBenchmarkRunResult:
        del repository_root  # Environment capture does not inspect repositories.
        started_at = datetime.now(timezone.utc)
        run_id = _run_id(self.config.seed, started_at)
        cases = prepared_workload_matrix(
            self.config.run_mode,
            self.config.seed,
            self.config.repeated_query_counts,
        )
        rows: list[dict[str, Any]] = []

        for case in cases:
            data = materialize_workload(case.workload)
            series = repeated_query_series(
                case.workload,
                data,
                case.repeated_query_count,
            )
            for policy, backend in self._policies_for(case.workload):
                path_rows = [
                    self._run_path(
                        path,
                        case,
                        series,
                        policy=policy,
                        backend=backend,
                        run_id=run_id,
                    )
                    for path in PATHS
                ]
                _attach_legacy_speedups(path_rows)
                rows.extend(path_rows)

        summary_rows = summarize_prepared_measurements(rows)
        finished_at = datetime.now(timezone.utc)
        result = PreparedBenchmarkRunResult(
            raw_rows=rows,
            summary_rows=summary_rows,
            workload_manifest=build_prepared_workload_manifest(self.config, cases),
            run_summary=build_prepared_run_summary(
                self.config,
                run_id,
                started_at,
                finished_at,
                rows,
                summary_rows,
            ),
            environment=prepared_environment(),
        )
        if output_dir is not None:
            result.artifacts = write_prepared_artifacts(output_dir, result)
        return result

    def _policies_for(
        self,
        workload: WorkloadSpec,
    ) -> list[tuple[str, str | None]]:
        probe = self._new_engine()
        eligible, _ = probe.registry.eligibility(
            workload.query_type,
            self.config.engine_mode,
        )
        eligible_names = [capability.name for capability in eligible]
        if self.config.forced_backend_scope == "all":
            forced = eligible_names
        else:
            representative = {
                NEAREST: "spatial_query_engine",
                K_NEAREST: "spatial_query_engine",
                RADIUS: "spatial_hash",
                RANGE: "octree",
            }[workload.query_type]
            forced = [
                representative
                if representative in eligible_names
                else eligible_names[0]
            ]
        return [
            (POLICY_FORCED, backend)
            for backend in forced
        ] + [(POLICY_ADAPTIVE, None)]

    def _new_engine(self) -> AdaptiveSpatialQueryEngine:
        return AdaptiveSpatialQueryEngine(
            mode=self.config.engine_mode,
            calibration=CalibrationProfile(self.config.calibration_observations),
            cache_capacity=self.config.cache_capacity,
        )

    def _run_path(
        self,
        path: str,
        case: PreparedBenchmarkCase,
        series: Sequence[tuple[WorkloadSpec, WorkloadData]],
        *,
        policy: str,
        backend: str | None,
        run_id: str,
    ) -> dict[str, Any]:
        engine = self._new_engine()
        first_workload, first_data = series[0]
        base = _base_row(
            run_id,
            path,
            policy,
            backend,
            self.config,
            case,
            first_workload,
            first_data,
            engine,
        )
        prepared: PreparedPointCloud | None = None
        preparation_elapsed = 0.0
        executions: list[QueryExecutionResult] = []
        latencies: list[float] = []
        overheads: list[float] = []
        verification_scopes: list[str] = []
        verified_query_count = 0
        verified_total_query_count = 0

        try:
            if path != PATH_LEGACY:
                preparation_started = time.perf_counter()
                prepared = engine.prepare_point_cloud(first_data.reference_points)
                preparation_elapsed = time.perf_counter() - preparation_started
            calls = series if path != PATH_PREPARED_FIRST else series[:1]
            for current_workload, current_data in calls:
                wall_clock_started = time.perf_counter()
                execution = _invoke(
                    engine,
                    current_workload,
                    current_data,
                    prepared=prepared,
                    backend=backend,
                )
                wall_clock_elapsed = time.perf_counter() - wall_clock_started
                verification = verify_execution_result(
                    current_workload,
                    current_data,
                    execution,
                    chunk_size=self.config.verification_chunk_size,
                    query_limit=self.config.verification_query_limit,
                )
                executions.append(execution)
                latencies.append(wall_clock_elapsed)
                overheads.append(
                    max(
                        0.0,
                        wall_clock_elapsed
                        - execution.build_time
                        - execution.query_time,
                    )
                )
                verification_scopes.append(verification.scope)
                verified_query_count += verification.verified_query_count
                verified_total_query_count += verification.total_query_count
        except AssertionError as exc:
            return _failure_row(
                base,
                STATUS_FAILED_CORRECTNESS,
                str(exc),
                preparation_elapsed,
            )
        except Exception as exc:
            return _failure_row(
                base,
                STATUS_FAILED_EXECUTION,
                f"{type(exc).__name__}: {exc}",
                preparation_elapsed,
            )

        assert executions and latencies
        stats = engine.cache_statistics
        repeated_latencies = latencies[1:]
        repeated_median = (
            None
            if path == PATH_PREPARED_FIRST
            else _median(repeated_latencies or latencies)
        )
        cumulative_query_latency = sum(latencies)
        preparation_inclusive = preparation_elapsed + cumulative_query_latency
        executed_count = len(executions)
        elapsed_ratios = [
            overhead / latency
            for overhead, latency in zip(overheads, latencies)
            if latency > 0
        ]
        selected_backends = [execution.selected_backend for execution in executions]
        selection_counts = Counter(selected_backends)
        most_common_count = max(selection_counts.values())
        fingerprint_count = (
            len(executions)
            if path == PATH_LEGACY
            else assert_prepared(prepared).fingerprint_computation_count
        )
        statistics_count = (
            len(executions)
            if path == PATH_LEGACY
            else assert_prepared(prepared).reference_statistics_computation_count
        )
        prepared_validation_ms = (
            0.0
            if prepared is None
            else prepared.reference_validation_time * 1_000.0
        )
        prepared_statistics_ms = (
            0.0
            if prepared is None
            else prepared.reference_statistics_time * 1_000.0
        )
        prepared_fingerprint_ms = (
            0.0
            if prepared is None
            else prepared.fingerprint_generation_time * 1_000.0
        )
        row = dict(base)
        row.update({
            "executed_query_count": executed_count,
            "reference_preparation_ms": preparation_elapsed * 1_000.0,
            "prepared_internal_reference_preparation_ms": (
                None
                if prepared is None
                else prepared.reference_preparation_time * 1_000.0
            ),
            "reference_validation_ms": (
                prepared_validation_ms
                + _sum_ms(
                    execution.reference_validation_time for execution in executions
                )
            ),
            "reference_statistics_ms": (
                prepared_statistics_ms
                + _sum_ms(
                    execution.reference_statistics_time for execution in executions
                )
            ),
            "fingerprint_generation_ms": (
                prepared_fingerprint_ms
                + _sum_ms(
                    execution.fingerprint_generation_time for execution in executions
                )
            ),
            "query_workload_analysis_ms": _sum_ms(
                execution.query_workload_analysis_time for execution in executions
            ),
            "dispatch_ms": _sum_ms(
                execution.dispatch_time for execution in executions
            ),
            "cache_lookup_ms": _sum_ms(
                execution.cache_lookup_time for execution in executions
            ),
            "index_build_ms": _sum_ms(
                execution.build_time for execution in executions
            ),
            "query_ms": _sum_ms(execution.query_time for execution in executions),
            "end_to_end_wall_clock_ms": cumulative_query_latency * 1_000.0,
            "first_query_latency_ms": latencies[0] * 1_000.0,
            "repeated_query_median_latency_ms": _to_ms(repeated_median),
            "amortized_end_to_end_latency_ms": (
                preparation_inclusive / executed_count * 1_000.0
            ),
            "preparation_inclusive_cumulative_latency_ms": (
                preparation_inclusive * 1_000.0
            ),
            # No cache priming is performed.  The measured first call builds
            # naturally, so setup cannot be hidden outside either path.
            "warm_cache_priming_ms": 0.0,
            "warm_cache_priming_strategy": (
                "none; the first measured call establishes any reusable index"
            ),
            "management_overhead_median_ms": _to_ms(_median(overheads)),
            "management_overhead_median_ratio": _median(elapsed_ratios),
            "fingerprint_computation_count": fingerprint_count,
            "reference_statistics_computation_count": statistics_count,
            "cache_hits": stats["hits"],
            "cache_misses": stats["misses"],
            "cache_evictions": stats["evictions"],
            "cache_invalidations": stats["invalidations"],
            "index_build_count": stats["index_build_count"],
            "index_reuse_count": stats["index_reuse_count"],
            "estimated_cached_reference_bytes": stats[
                "estimated_cached_reference_bytes"
            ],
            "memory_accounting_note": stats["memory_accounting_note"],
            "peak_process_rss_bytes": peak_process_rss_bytes(),
            "selected_backends": selected_backends,
            "backend_selection_consistent": len(selection_counts) == 1,
            "backend_selection_consistency_ratio": (
                most_common_count / len(selected_backends)
            ),
            "correctness_status": STATUS_PASS,
            "verification_scopes": sorted(set(verification_scopes)),
            "verification_query_count": verified_query_count,
            "verification_total_query_count": verified_total_query_count,
            "status": STATUS_PASS,
            "failure_detail": None,
        })
        return row


def assert_prepared(
    prepared: PreparedPointCloud | None,
) -> PreparedPointCloud:
    if prepared is None:  # pragma: no cover - invariant guard
        raise AssertionError("Expected a prepared reference")
    return prepared


def _invoke(
    engine: AdaptiveSpatialQueryEngine,
    workload: WorkloadSpec,
    data: WorkloadData,
    *,
    prepared: PreparedPointCloud | None,
    backend: str | None,
) -> QueryExecutionResult:
    reference: Any = data.reference_points if prepared is None else prepared
    if workload.query_type == NEAREST:
        assert data.query_points is not None
        return engine.nearest_neighbor(
            reference,
            data.query_points,
            backend=backend,
            use_cache=True,
        )
    if workload.query_type == K_NEAREST:
        assert data.query_points is not None and workload.k is not None
        return engine.k_nearest_neighbors(
            reference,
            data.query_points,
            k=workload.k,
            backend=backend,
            use_cache=True,
        )
    if workload.query_type == RADIUS:
        assert data.query_points is not None and data.radius is not None
        return engine.radius_search(
            reference,
            data.query_points,
            radius=data.radius,
            backend=backend,
            use_cache=True,
        )
    if workload.query_type == RANGE:
        assert data.lower is not None and data.upper is not None
        return engine.bounding_box_range_search(
            reference,
            lower=data.lower,
            upper=data.upper,
            backend=backend,
            use_cache=True,
        )
    raise ValueError(f"Unsupported benchmark query type: {workload.query_type}")


def _base_row(
    run_id: str,
    path: str,
    policy: str,
    backend: str | None,
    config: PreparedBenchmarkConfig,
    case: PreparedBenchmarkCase,
    first_workload: WorkloadSpec,
    first_data: WorkloadData,
    engine: AdaptiveSpatialQueryEngine,
) -> dict[str, Any]:
    eligible, _ = engine.registry.eligibility(
        first_workload.query_type,
        config.engine_mode,
    )
    resolved = first_data.resolved_parameters()
    return {
        "schema_version": PREPARED_BENCHMARK_SCHEMA_VERSION,
        "run_id": run_id,
        "path": path,
        "policy": policy,
        "backend_requested": backend,
        "engine_mode": config.engine_mode,
        "calibration_policy": config.calibration_policy,
        "calibration_observation_count": len(config.calibration_observations),
        "workload_id": case.workload.workload_id,
        "distribution": case.workload.distribution,
        "query_type": case.workload.query_type,
        "reference_point_count": case.workload.reference_point_count,
        "query_point_count": case.workload.query_point_count,
        "requested_repeated_query_count": case.repeated_query_count,
        "executed_query_count": None,
        "k_first": first_workload.k,
        "radius_first": resolved["radius"],
        "range_lower_first": resolved["range_lower"],
        "range_upper_first": resolved["range_upper"],
        "reference_preparation_ms": None,
        "prepared_internal_reference_preparation_ms": None,
        "reference_validation_ms": None,
        "reference_statistics_ms": None,
        "fingerprint_generation_ms": None,
        "query_workload_analysis_ms": None,
        "dispatch_ms": None,
        "cache_lookup_ms": None,
        "index_build_ms": None,
        "query_ms": None,
        "end_to_end_wall_clock_ms": None,
        "first_query_latency_ms": None,
        "repeated_query_median_latency_ms": None,
        "amortized_end_to_end_latency_ms": None,
        "preparation_inclusive_cumulative_latency_ms": None,
        "warm_cache_priming_ms": None,
        "warm_cache_priming_strategy": None,
        "management_overhead_median_ms": None,
        "management_overhead_median_ratio": None,
        "fingerprint_computation_count": None,
        "reference_statistics_computation_count": None,
        "cache_hits": None,
        "cache_misses": None,
        "cache_evictions": None,
        "cache_invalidations": None,
        "index_build_count": None,
        "index_reuse_count": None,
        "estimated_cached_reference_bytes": None,
        "memory_accounting_note": None,
        "peak_process_rss_bytes": None,
        "eligible_backends": [capability.name for capability in eligible],
        "selected_backends": [],
        "backend_selection_consistent": None,
        "backend_selection_consistency_ratio": None,
        "correctness_status": "NOT_RUN",
        "verification_scopes": [],
        "verification_query_count": None,
        "verification_total_query_count": None,
        "legacy_first_query_latency_ms": None,
        "legacy_vs_prepared_first_inclusive_speedup": None,
        "legacy_vs_prepared_reuse_speedup": None,
        "status": STATUS_FAILED_EXECUTION,
        "failure_detail": None,
    }


def _failure_row(
    base: dict[str, Any],
    status: str,
    detail: str,
    preparation_elapsed: float,
) -> dict[str, Any]:
    row = dict(base)
    row.update({
        "reference_preparation_ms": preparation_elapsed * 1_000.0,
        "correctness_status": (
            "FAIL" if status == STATUS_FAILED_CORRECTNESS else "NOT_RUN"
        ),
        "status": status,
        "failure_detail": detail,
    })
    return row


def _attach_legacy_speedups(rows: Sequence[dict[str, Any]]) -> None:
    legacy = next(row for row in rows if row["path"] == PATH_LEGACY)
    if legacy["status"] != STATUS_PASS:
        return
    legacy_first = legacy["first_query_latency_ms"]
    legacy_repeated = legacy["repeated_query_median_latency_ms"]
    for row in rows:
        row["legacy_first_query_latency_ms"] = legacy_first
        if row["status"] != STATUS_PASS:
            continue
        if row["path"] == PATH_PREPARED_FIRST:
            inclusive_first = row["preparation_inclusive_cumulative_latency_ms"]
            if inclusive_first and inclusive_first > 0:
                row["legacy_vs_prepared_first_inclusive_speedup"] = (
                    legacy_first / inclusive_first
                )
        if row["path"] == PATH_PREPARED_REUSE:
            repeated = row["repeated_query_median_latency_ms"]
            if legacy_repeated and repeated and repeated > 0:
                row["legacy_vs_prepared_reuse_speedup"] = (
                    legacy_repeated / repeated
                )


def summarize_prepared_measurements(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            row["path"],
            row["policy"],
            row["backend_requested"],
            row["engine_mode"],
            row["query_type"],
            row["reference_point_count"],
            row["requested_repeated_query_count"],
        )
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=lambda item: str(item[0])):
        passed = [row for row in group if row["status"] == STATUS_PASS]
        summaries.append({
            "schema_version": PREPARED_BENCHMARK_SCHEMA_VERSION,
            "path": key[0],
            "policy": key[1],
            "backend_requested": key[2],
            "engine_mode": key[3],
            "query_type": key[4],
            "reference_point_count": key[5],
            "requested_repeated_query_count": key[6],
            "status": STATUS_PASS if len(passed) == len(group) else "PARTIAL_FAILURE",
            "measurement_count": len(group),
            "first_query_latency_median_ms": _median_field(
                passed,
                "first_query_latency_ms",
            ),
            "repeated_query_latency_median_ms": _median_field(
                passed,
                "repeated_query_median_latency_ms",
            ),
            "amortized_end_to_end_latency_median_ms": _median_field(
                passed,
                "amortized_end_to_end_latency_ms",
            ),
            "preparation_inclusive_cumulative_latency_median_ms": _median_field(
                passed,
                "preparation_inclusive_cumulative_latency_ms",
            ),
            "management_overhead_ratio_median": _median_field(
                passed,
                "management_overhead_median_ratio",
            ),
            "legacy_vs_prepared_first_inclusive_speedup_median": _median_field(
                passed,
                "legacy_vs_prepared_first_inclusive_speedup",
            ),
            "legacy_vs_prepared_reuse_speedup_median": _median_field(
                passed,
                "legacy_vs_prepared_reuse_speedup",
            ),
        })
    return summaries


def build_prepared_workload_manifest(
    config: PreparedBenchmarkConfig,
    cases: Sequence[PreparedBenchmarkCase],
) -> dict[str, Any]:
    return {
        "schema_version": PREPARED_BENCHMARK_SCHEMA_VERSION,
        "benchmark_variant": "prepared-versus-legacy",
        "configuration": {
            "run_mode": config.run_mode,
            "seed": config.seed,
            "engine_mode": config.engine_mode,
            "repeated_query_counts": list(config.repeated_query_counts),
            "forced_backend_scope": config.forced_backend_scope,
            "cache_capacity": config.cache_capacity,
            "calibration_policy": config.calibration_policy,
            "calibration_observation_count": len(config.calibration_observations),
        },
        "workloads": [
            {
                "workload": asdict(case.workload),
                "repeated_query_count": case.repeated_query_count,
                "query_variation": (
                    "same immutable reference; query coordinates and, where "
                    "applicable, k, radius, or range center vary deterministically"
                ),
            }
            for case in cases
        ],
        "comparison_paths": {
            PATH_LEGACY: "Existing ndarray API for every series request.",
            PATH_PREPARED_FIRST: (
                "PreparedPointCloud construction plus exactly the first query."
            ),
            PATH_PREPARED_REUSE: (
                "One preparation followed by every request in the deterministic series."
            ),
        },
        "cache_condition": (
            "Every path starts with an empty engine cache. No all-backend warm-cache "
            "priming is performed; first-query index construction is measured."
        ),
        "memory_accounting": (
            "Cache byte counts estimate associated reference-coordinate storage only. "
            "They are not OS-level memory limits or complete index-memory measurements."
        ),
    }


def build_prepared_run_summary(
    config: PreparedBenchmarkConfig,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    rows: Sequence[Mapping[str, Any]],
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": PREPARED_BENCHMARK_SCHEMA_VERSION,
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "configuration": {
            "run_mode": config.run_mode,
            "seed": config.seed,
            "engine_mode": config.engine_mode,
            "repeated_query_counts": list(config.repeated_query_counts),
            "forced_backend_scope": config.forced_backend_scope,
            "cache_capacity": config.cache_capacity,
            "calibration_policy": config.calibration_policy,
        },
        "measurement_definitions": {
            "reference_preparation_ms": (
                "Outer wall-clock for PreparedPointCloud construction. It is zero for "
                "the legacy ndarray path and reported separately from query latency."
            ),
            "reference_validation_ms": (
                "Total reference validation cost. Prepared paths include the one-time "
                "validation performed during preparation; legacy paths sum each call."
            ),
            "reference_statistics_ms": (
                "Total reference-statistics cost. Prepared paths include one preparation "
                "calculation; legacy paths sum each call."
            ),
            "fingerprint_generation_ms": (
                "Total content-fingerprint cost. Prepared paths include one preparation "
                "hash; legacy paths sum each call."
            ),
            "query_workload_analysis_ms": (
                "Total query-specific workload analysis across measured calls."
            ),
            "cache_lookup_ms": "Total index-cache lookup time across measured calls.",
            "first_query_latency_ms": (
                "Outer wall-clock for the first query against an empty index cache."
            ),
            "repeated_query_median_latency_ms": (
                "Median outer wall-clock for calls after the first. It is null for the "
                "preparation-inclusive first-query path."
            ),
            "amortized_end_to_end_latency_ms": (
                "(one-time preparation + all measured query calls) / executed calls."
            ),
            "preparation_inclusive_cumulative_latency_ms": (
                "One-time preparation plus all measured query calls."
            ),
            "warm_cache_priming_ms": (
                "Explicit priming time. This benchmark records 0 because it does not "
                "perform hidden all-backend priming."
            ),
            "management_overhead_median_ms": (
                "Outer query wall-clock minus the engine-reported index-build and backend "
                "query intervals. It is a residual, not a sum of overlapping timers."
            ),
            "end_to_end_wall_clock_ms": (
                "Cumulative outer wall-clock across query calls only; preparation is "
                "reported separately and in preparation-inclusive fields."
            ),
            "correctness": (
                "Each call is verified outside timing with the independent bounded-memory "
                "oracle. References over 10K use deterministic sampled query verification, "
                "except range queries, which remain exact over the single box."
            ),
            "peak_process_rss_bytes": (
                "Current-process ru_maxrss high-water after a path. Quick in-process runs "
                "are not fresh-process RSS isolation measurements."
            ),
            "timing_overlap_note": (
                "reference_preparation_ms includes the one-time validation, statistics, "
                "and fingerprint component fields; preparation-inclusive cumulative latency "
                "includes reference_preparation_ms plus query latency. Do not sum roll-ups "
                "with their components."
            ),
        },
        "raw_measurement_status_counts": dict(
            sorted(Counter(str(row["status"]) for row in rows).items())
        ),
        "raw_measurement_count": len(rows),
        "summary_row_count": len(summaries),
    }


def prepared_environment() -> dict[str, Any]:
    return {
        "schema_version": PREPARED_BENCHMARK_SCHEMA_VERSION,
        "python_version": sys.version,
        "platform": sys.platform,
        "numpy_version": np.__version__,
    }


def write_prepared_artifacts(
    output_dir: Path,
    result: PreparedBenchmarkRunResult,
) -> dict[str, Path]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Prepared benchmark output directory must be new or empty: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "prepared_engine_raw_measurements.csv": (
            output_dir / "prepared_engine_raw_measurements.csv"
        ),
        "prepared_engine_summary.csv": output_dir / "prepared_engine_summary.csv",
        "prepared_engine_workload_manifest.json": (
            output_dir / "prepared_engine_workload_manifest.json"
        ),
        "prepared_engine_run_summary.json": (
            output_dir / "prepared_engine_run_summary.json"
        ),
        "prepared_engine_environment.json": (
            output_dir / "prepared_engine_environment.json"
        ),
    }
    _write_csv(paths["prepared_engine_raw_measurements.csv"], result.raw_rows, PREPARED_RAW_FIELDS)
    _write_csv(paths["prepared_engine_summary.csv"], result.summary_rows, PREPARED_SUMMARY_FIELDS)
    _write_json(paths["prepared_engine_workload_manifest.json"], result.workload_manifest)
    _write_json(paths["prepared_engine_run_summary.json"], result.run_summary)
    _write_json(paths["prepared_engine_environment.json"], result.environment)
    return paths


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                field_name: _csv_value(row.get(field_name))
                for field_name in fieldnames
            })


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_jsonable(value), sort_keys=True)
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _to_ms(value: float | None) -> float | None:
    return None if value is None else value * 1_000.0


def _sum_ms(values: Iterable[float]) -> float:
    return sum(values) * 1_000.0


def _median_field(
    rows: Iterable[Mapping[str, Any]],
    field_name: str,
) -> float | None:
    values = [
        float(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return _median(values)


def _run_id(seed: int, started_at: datetime) -> str:
    return (
        "prepared-engine-"
        f"{started_at.strftime('%Y%m%dT%H%M%SZ')}-seed{seed}"
    )
