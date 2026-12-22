"""Independent series benchmark for amortized backend selection.

The benchmark creates fresh calibration-only observations with separately
measured cold and reused calls. It never uses evaluation measurements as
calibration input. It compares legacy and prepared paths on the same
materialized deterministic request series, while series length is a controlled
factor rather than an attribute assigned to a workload.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from spatial_engine.adaptive_engine import (
    AMORTIZED_COST_AWARE,
    CUSTOM_ONLY,
    K_NEAREST,
    NEAREST,
    RANGE,
    RADIUS,
    SINGLE_QUERY,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    AmortizedCalibrationObservation,
    AmortizedCalibrationProfile,
    CalibrationObservation,
    CalibrationProfile,
    CoverageAwareAmortizedCalibrationProfile,
    DiagnosticAmortizedCalibrationProfile,
    PreparedPointCloud,
    QueryExecutionResult,
)
from spatial_engine.benchmarking import (
    LARGE_SCALE,
    PHASE_CALIBRATION,
    PHASE_EVALUATION,
    QUICK,
    RUN_MODES,
    STANDARD,
    WorkloadData,
    WorkloadSpec,
    eligible_backend_names,
    materialize_workload,
    peak_process_rss_bytes,
    verify_execution_result,
    workload_matrix,
)


AMORTIZED_SERIES_BENCHMARK_SCHEMA_VERSION = "1.0"
COVERAGE_OPTIMIZED_SCHEMA_VERSION = "1.1"
BASELINE_VARIANT = "baseline"
COVERAGE_OPTIMIZED_VARIANT = "coverage-optimized"
BENCHMARK_VARIANTS = frozenset({
    BASELINE_VARIANT,
    COVERAGE_OPTIMIZED_VARIANT,
})
PATH_LEGACY = "legacy_ndarray"
PATH_PREPARED = "prepared_reuse"

POLICY_FIXED = "fixed_backend"
POLICY_EXISTING_UNCALIBRATED = "existing_adaptive_uncalibrated"
POLICY_EXISTING_CALIBRATED = "existing_adaptive_calibrated"
POLICY_PREPARED_UNCALIBRATED = "prepared_uncalibrated"
POLICY_PREPARED_CALIBRATED = "prepared_calibrated"
POLICY_PREPARED_AMORTIZED = "prepared_amortized_cost_aware"
POLICY_PREPARED_COVERAGE_OPTIMIZED = (
    "prepared_coverage_optimized_amortized_cost_aware"
)

STATUS_PASS = "PASS"
STATUS_FAILED_EXECUTION = "FAILED_EXECUTION"
STATUS_FAILED_CORRECTNESS = "FAILED_CORRECTNESS"
STATUS_INCOMPLETE_ORACLE = "INCOMPLETE_FIXED_ORACLE"

DEFAULT_SERIES_LENGTHS = (1, 5, 20, 100)

RAW_FIELDS = (
    "schema_version",
    "run_id",
    "phase",
    "execution_order",
    "measurement_repeat_index",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "k",
    "radius",
    "range_lower",
    "range_upper",
    "series_length",
    "execution_path",
    "policy",
    "backend_requested",
    "engine_mode",
    "eligible_backends",
    "selected_backends",
    "first_selected_backend",
    "selected_backend_consistent",
    "selected_backend_consistency_ratio",
    "selection_statuses",
    "amortized_policy_applied",
    "calibration_observation_count",
    "amortized_calibration_observation_count",
    "reference_preparation_ms",
    "preparation_inclusive_cumulative_latency_ms",
    "amortized_latency_ms",
    "first_query_latency_ms",
    "repeated_query_median_latency_ms",
    "series_query_wall_clock_ms",
    "series_engine_total_ms",
    "index_build_ms",
    "backend_query_ms",
    "management_overhead_ms",
    "policy_overhead_ms",
    "index_build_count",
    "index_reuse_count",
    "cache_hits",
    "cache_misses",
    "cache_evictions",
    "cache_invalidations",
    "predicted_series_cost_ms",
    "predicted_vs_actual_series_cost_error_ms",
    "actual_fastest_eligible_backend",
    "series_oracle_cumulative_engine_cost_ms",
    "series_oracle_status",
    "backend_selection_accuracy",
    "series_absolute_regret_ms",
    "series_relative_regret",
    "correctness_status",
    "verification_scopes",
    "verification_query_count",
    "verification_total_query_count",
    "peak_process_rss_bytes",
    "status",
    "failure_detail",
)

SUMMARY_FIELDS = (
    "schema_version",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "series_length",
    "execution_path",
    "policy",
    "backend_requested",
    "engine_mode",
    "measurement_count",
    "successful_measurements",
    "status",
    "first_query_latency_median_ms",
    "repeated_query_median_latency_median_ms",
    "preparation_inclusive_cumulative_latency_median_ms",
    "amortized_latency_median_ms",
    "series_engine_total_median_ms",
    "policy_overhead_median_ms",
    "predicted_series_cost_median_ms",
    "predicted_vs_actual_series_cost_error_median_ms",
    "actual_fastest_eligible_backend",
    "series_oracle_cumulative_engine_cost_ms",
    "series_oracle_status",
    "backend_selection_accuracy",
    "series_absolute_regret_median_ms",
    "series_relative_regret_median",
)

CALIBRATION_FIELDS = (
    "schema_version",
    "calibration_execution_order",
    "measurement_repeat_index",
    "workload_id",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "execution_path",
    "backend",
    "status",
    "failure_detail",
    "cold_index_build_ms",
    "cold_query_execution_ms",
    "cold_management_overhead_ms",
    "warm_index_build_ms",
    "warm_query_execution_ms",
    "warm_management_overhead_ms",
    "backend_parameter_signature",
    "execution_mode",
    "correctness_scope",
)

COVERAGE_RAW_FIELDS = (
    "amortized_evidence_state",
    "amortized_evidence_states",
    "amortized_evidence_details",
    "amortized_fallback_reason",
)
COVERAGE_SUMMARY_FIELDS = (
    "amortized_policy_coverage",
    "amortized_evidence_state_counts",
    "amortized_fallback_reason_counts",
    "absolute_prediction_error_median_ms",
)
COVERAGE_CALIBRATION_FIELDS = ("calibration_set",)


@dataclass(frozen=True)
class ControlledSeriesCase:
    """One evaluation workload crossed with an explicit request-series length."""

    workload: WorkloadSpec
    series_length: int


@dataclass(frozen=True)
class SeriesRequest:
    """One independently measured policy/path/request-series combination."""

    case: ControlledSeriesCase
    execution_path: str
    policy: str
    backend_requested: str | None
    measurement_repeat_index: int


@dataclass(frozen=True)
class AmortizedSeriesBenchmarkConfig:
    """Configuration for the isolated amortized-policy comparison."""

    run_mode: str = QUICK
    benchmark_variant: str = BASELINE_VARIANT
    seed: int = 20261218
    engine_mode: str = UNRESTRICTED
    series_lengths: tuple[int, ...] = DEFAULT_SERIES_LENGTHS
    measurement_repeats: int | None = None
    calibration_repeats: int | None = None
    cache_capacity: int | None = None
    verification_chunk_size: int = 16_384
    verification_query_limit: int = 16

    @property
    def schema_version(self) -> str:
        return (
            COVERAGE_OPTIMIZED_SCHEMA_VERSION
            if self.benchmark_variant == COVERAGE_OPTIMIZED_VARIANT
            else AMORTIZED_SERIES_BENCHMARK_SCHEMA_VERSION
        )

    def effective_measurement_repeats(self) -> int:
        if self.measurement_repeats is not None:
            return self._positive_int(
                self.measurement_repeats,
                "measurement_repeats",
            )
        return 1 if self.run_mode == QUICK else 3

    def effective_calibration_repeats(self) -> int:
        if self.calibration_repeats is not None:
            return self._positive_int(
                self.calibration_repeats,
                "calibration_repeats",
            )
        return self.effective_measurement_repeats()

    def validate(self) -> None:
        if self.run_mode not in RUN_MODES:
            raise ValueError(f"Unsupported benchmark mode: {self.run_mode}")
        if self.benchmark_variant not in BENCHMARK_VARIANTS:
            raise ValueError(
                f"Unsupported benchmark variant: {self.benchmark_variant}"
            )
        if self.engine_mode not in {UNRESTRICTED, CUSTOM_ONLY}:
            raise ValueError(f"Unsupported engine mode: {self.engine_mode}")
        if not self.series_lengths or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in self.series_lengths
        ):
            raise ValueError("series_lengths must contain positive integers")
        self.effective_measurement_repeats()
        self.effective_calibration_repeats()
        if self.cache_capacity is not None and (
            not isinstance(self.cache_capacity, int)
            or isinstance(self.cache_capacity, bool)
            or self.cache_capacity < 0
        ):
            raise ValueError("cache_capacity must be a non-negative integer or None")
        if self.verification_chunk_size <= 0 or self.verification_query_limit <= 0:
            raise ValueError("verification settings must be positive")

    @staticmethod
    def _positive_int(value: int, label: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
        return value


@dataclass
class AmortizedSeriesBenchmarkResult:
    """All independent benchmark artifacts retained in memory before writing."""

    calibration_rows: list[dict[str, Any]]
    raw_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    calibration_profile: dict[str, Any]
    workload_manifest: dict[str, Any]
    run_summary: dict[str, Any]
    environment: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)
    schema_version: str = AMORTIZED_SERIES_BENCHMARK_SCHEMA_VERSION
    coverage_diagnostic: dict[str, Any] | None = None


@dataclass(frozen=True)
class _AmortizedWorkloadSets:
    """Independent calibration and held-out workload sets for one variant."""

    baseline_calibration: tuple[WorkloadSpec, ...]
    coverage_calibration: tuple[WorkloadSpec, ...]
    evaluation: tuple[WorkloadSpec, ...]


def _coverage_workload_spec(
    phase: str,
    prefix: str,
    template: Mapping[str, Any],
    seed: int,
) -> WorkloadSpec:
    slug = str(template["slug"])
    workload_id = f"{prefix}-{slug}"
    return WorkloadSpec(
        phase=phase,
        workload_id=workload_id,
        query_type=str(template["query_type"]),
        distribution=str(template["distribution"]),
        reference_point_count=int(template["reference_point_count"]),
        query_point_count=int(template["query_point_count"]),
        seed=_stable_seed(seed, workload_id),
        k=template.get("k"),
        result_regime=template.get("result_regime"),
        radius_target_cardinality=template.get("radius_target_cardinality"),
        range_selectivity_target=template.get("range_selectivity_target"),
        description=str(template["description"]),
    )


def _coverage_baseline_templates(run_mode: str) -> list[dict[str, Any]]:
    if run_mode == QUICK:
        return [
            {
                "slug": "nn-uniform-1k",
                "query_type": NEAREST,
                "distribution": "uniform",
                "reference_point_count": 1_000,
                "query_point_count": 16,
                "description": "Sparse baseline 1-NN calibration.",
            },
            {
                "slug": "knn-grid-1k-k5",
                "query_type": K_NEAREST,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000,
                "query_point_count": 16,
                "k": 5,
                "description": "Sparse baseline k-NN calibration.",
            },
            {
                "slug": "radius-clustered-1k-sparse",
                "query_type": RADIUS,
                "distribution": "clustered",
                "reference_point_count": 1_000,
                "query_point_count": 16,
                "result_regime": "sparse",
                "radius_target_cardinality": 4,
                "description": "Sparse baseline Radius calibration.",
            },
            {
                "slug": "range-tubular-1k-medium",
                "query_type": RANGE,
                "distribution": "tubular",
                "reference_point_count": 1_000,
                "query_point_count": 1,
                "result_regime": "medium",
                "range_selectivity_target": 0.05,
                "description": "Sparse baseline Range calibration.",
            },
        ]
    if run_mode not in {STANDARD, LARGE_SCALE}:
        raise ValueError(f"Unsupported coverage benchmark mode: {run_mode}")
    return [
        {
            "slug": "nn-uniform-10k",
            "query_type": NEAREST,
            "distribution": "uniform",
            "reference_point_count": 10_000,
            "query_point_count": 64,
            "description": "Sparse baseline 1-NN calibration.",
        },
        {
            "slug": "knn-clustered-10k-k10",
            "query_type": K_NEAREST,
            "distribution": "clustered",
            "reference_point_count": 10_000,
            "query_point_count": 64,
            "k": 10,
            "description": "Sparse baseline k-NN calibration.",
        },
        {
            "slug": "radius-tubular-100k-medium",
            "query_type": RADIUS,
            "distribution": "tubular",
            "reference_point_count": 100_000,
            "query_point_count": 32,
            "result_regime": "medium",
            "radius_target_cardinality": 32,
            "description": "Sparse baseline Radius calibration.",
        },
        {
            "slug": "range-grid-10k-medium",
            "query_type": RANGE,
            "distribution": "voxel_grid",
            "reference_point_count": 10_000,
            "query_point_count": 1,
            "result_regime": "medium",
            "range_selectivity_target": 0.05,
            "description": "Sparse baseline Range calibration.",
        },
    ]


def _coverage_target_templates(run_mode: str) -> list[dict[str, Any]]:
    if run_mode == QUICK:
        return [
            {
                "slug": "nn-tubular-1k",
                "query_type": NEAREST,
                "distribution": "tubular",
                "reference_point_count": 1_000,
                "query_point_count": 32,
                "description": "Held-out 1-NN coverage target.",
            },
            {
                "slug": "knn-uniform-1k-k10",
                "query_type": K_NEAREST,
                "distribution": "uniform",
                "reference_point_count": 1_000,
                "query_point_count": 32,
                "k": 10,
                "description": "Held-out k-NN coverage target.",
            },
            {
                "slug": "radius-grid-1k-dense",
                "query_type": RADIUS,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000,
                "query_point_count": 32,
                "result_regime": "dense",
                "radius_target_cardinality": 64,
                "description": "Held-out Radius coverage target on a common grid.",
            },
            {
                "slug": "range-grid-1k-sparse",
                "query_type": RANGE,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000,
                "query_point_count": 1,
                "result_regime": "sparse",
                "range_selectivity_target": 0.01,
                "description": "Held-out Range coverage target on a common grid.",
            },
        ]

    if run_mode not in {STANDARD, LARGE_SCALE}:
        raise ValueError(f"Unsupported coverage benchmark mode: {run_mode}")
    templates = [
        {
            "slug": "nn-uniform-1k",
            "query_type": NEAREST,
            "distribution": "uniform",
            "reference_point_count": 1_000,
            "query_point_count": 128,
            "description": "Held-out small-scale 1-NN target.",
        },
        {
            "slug": "nn-tubular-100k",
            "query_type": NEAREST,
            "distribution": "tubular",
            "reference_point_count": 100_000,
            "query_point_count": 32,
            "description": "Held-out upper-standard 1-NN target.",
        },
        {
            "slug": "knn-grid-1k-k5",
            "query_type": K_NEAREST,
            "distribution": "voxel_grid",
            "reference_point_count": 1_000,
            "query_point_count": 128,
            "k": 5,
            "description": "Held-out grid k-NN target.",
        },
        {
            "slug": "knn-clustered-10k-k10",
            "query_type": K_NEAREST,
            "distribution": "clustered",
            "reference_point_count": 10_000,
            "query_point_count": 64,
            "k": 10,
            "description": "Held-out clustered k-NN target.",
        },
        {
            "slug": "knn-tubular-100k-k32",
            "query_type": K_NEAREST,
            "distribution": "tubular",
            "reference_point_count": 100_000,
            "query_point_count": 32,
            "k": 32,
            "description": "Held-out upper-standard k-NN target.",
        },
        {
            "slug": "radius-grid-10k-sparse",
            "query_type": RADIUS,
            "distribution": "voxel_grid",
            "reference_point_count": 10_000,
            "query_point_count": 64,
            "result_regime": "sparse",
            "radius_target_cardinality": 4,
            "description": "Held-out sparse Radius target on a common grid.",
        },
        {
            "slug": "radius-grid-100k-dense",
            "query_type": RADIUS,
            "distribution": "voxel_grid",
            "reference_point_count": 100_000,
            "query_point_count": 32,
            "result_regime": "dense",
            "radius_target_cardinality": 128,
            "description": "Held-out dense Radius target on a common grid.",
        },
        {
            "slug": "range-grid-10k-sparse",
            "query_type": RANGE,
            "distribution": "voxel_grid",
            "reference_point_count": 10_000,
            "query_point_count": 1,
            "result_regime": "sparse",
            "range_selectivity_target": 0.01,
            "description": "Held-out sparse Range target on a common grid.",
        },
        {
            "slug": "range-grid-100k-dense",
            "query_type": RANGE,
            "distribution": "voxel_grid",
            "reference_point_count": 100_000,
            "query_point_count": 1,
            "result_regime": "dense",
            "range_selectivity_target": 0.15,
            "description": "Held-out dense Range target on a common grid.",
        },
    ]
    if run_mode == LARGE_SCALE:
        templates.extend([
            {
                "slug": "nn-clustered-1m",
                "query_type": NEAREST,
                "distribution": "clustered",
                "reference_point_count": 1_000_000,
                "query_point_count": 64,
                "description": "Held-out 1M 1-NN target.",
            },
            {
                "slug": "knn-grid-1m-k32",
                "query_type": K_NEAREST,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000_000,
                "query_point_count": 16,
                "k": 32,
                "description": "Held-out 1M grid k-NN target.",
            },
            {
                "slug": "radius-grid-1m-dense",
                "query_type": RADIUS,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000_000,
                "query_point_count": 16,
                "result_regime": "dense",
                "radius_target_cardinality": 256,
                "description": "Held-out 1M Radius target on a common grid.",
            },
            {
                "slug": "range-grid-1m-medium",
                "query_type": RANGE,
                "distribution": "voxel_grid",
                "reference_point_count": 1_000_000,
                "query_point_count": 1,
                "result_regime": "medium",
                "range_selectivity_target": 0.02,
                "description": "Held-out 1M Range target on a common grid.",
            },
        ])
    return templates


def amortized_workload_sets(
    run_mode: str,
    seed: int,
    *,
    benchmark_variant: str = BASELINE_VARIANT,
) -> _AmortizedWorkloadSets:
    """Return a baseline matrix or an independent coverage-oriented matrix."""

    if run_mode not in RUN_MODES:
        raise ValueError(f"Unsupported benchmark mode: {run_mode}")
    if benchmark_variant not in BENCHMARK_VARIANTS:
        raise ValueError(f"Unsupported benchmark variant: {benchmark_variant}")
    if benchmark_variant == BASELINE_VARIANT:
        workloads = workload_matrix(run_mode, seed)
        return _AmortizedWorkloadSets(
            baseline_calibration=tuple(
                workload
                for workload in workloads
                if workload.phase == PHASE_CALIBRATION
            ),
            coverage_calibration=(),
            evaluation=tuple(
                workload
                for workload in workloads
                if workload.phase == PHASE_EVALUATION
            ),
        )

    baseline_calibration = tuple(
        _coverage_workload_spec(
            PHASE_CALIBRATION,
            "coverage-baseline-cal",
            template,
            seed,
        )
        for template in _coverage_baseline_templates(run_mode)
    )
    coverage_calibration = tuple(
        _coverage_workload_spec(
            PHASE_CALIBRATION,
            "coverage-grid-cal",
            template,
            seed,
        )
        for template in _coverage_target_templates(run_mode)
    )
    evaluation = tuple(
        _coverage_workload_spec(
            PHASE_EVALUATION,
            "coverage-heldout-eval",
            template,
            seed,
        )
        for template in _coverage_target_templates(run_mode)
    )
    return _AmortizedWorkloadSets(
        baseline_calibration=baseline_calibration,
        coverage_calibration=coverage_calibration,
        evaluation=evaluation,
    )


def controlled_series_matrix(
    run_mode: str,
    seed: int,
    series_lengths: Sequence[int] = DEFAULT_SERIES_LENGTHS,
    *,
    benchmark_variant: str = BASELINE_VARIANT,
) -> list[ControlledSeriesCase]:
    """Cross every held-out evaluation workload with each requested length."""

    if run_mode not in RUN_MODES:
        raise ValueError(f"Unsupported benchmark mode: {run_mode}")
    if benchmark_variant not in BENCHMARK_VARIANTS:
        raise ValueError(f"Unsupported benchmark variant: {benchmark_variant}")
    if not series_lengths or any(
        not isinstance(length, int)
        or isinstance(length, bool)
        or length <= 0
        for length in series_lengths
    ):
        raise ValueError("series_lengths must contain positive integers")
    evaluations = amortized_workload_sets(
        run_mode,
        seed,
        benchmark_variant=benchmark_variant,
    ).evaluation
    return [
        ControlledSeriesCase(workload=workload, series_length=length)
        for workload in evaluations
        for length in series_lengths
    ]


def controlled_query_series(
    workload: WorkloadSpec,
    data: WorkloadData,
    count: int,
) -> list[tuple[WorkloadSpec, WorkloadData]]:
    """Make a cache-compatible deterministic series on one reference array.

    Query order changes deterministically for point-query families, while k,
    radius, range bounds, and backend plan parameters remain fixed. This avoids
    confounding a series-length experiment with intentional parameter changes.
    """

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("count must be a positive integer")
    series: list[tuple[WorkloadSpec, WorkloadData]] = []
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
            current_data = WorkloadData(
                data.reference_points,
                queries,
                data.radius,
                None,
                None,
            )
        else:
            assert data.lower is not None and data.upper is not None
            current_data = WorkloadData(
                data.reference_points,
                None,
                None,
                data.lower.copy(),
                data.upper.copy(),
            )
        series.append((current, current_data))
    return series


class AmortizedSeriesBenchmarkRunner:
    """Execute calibration and controlled evaluation without artifact reuse."""

    def __init__(self, config: AmortizedSeriesBenchmarkConfig) -> None:
        config.validate()
        self.config = config

    def run(
        self,
        output_dir: Path | None = None,
    ) -> AmortizedSeriesBenchmarkResult:
        started_at = datetime.now(timezone.utc)
        run_id = _run_id(self.config.seed, started_at)
        workload_sets = amortized_workload_sets(
            self.config.run_mode,
            self.config.seed,
            benchmark_variant=self.config.benchmark_variant,
        )
        calibration_workloads = tuple(
            workload_sets.baseline_calibration
        ) + tuple(workload_sets.coverage_calibration)
        evaluation_workloads = workload_sets.evaluation
        _assert_workload_separation(calibration_workloads, evaluation_workloads)

        (
            calibration_rows,
            legacy_profile,
            prepared_profile,
            amortized_profile,
            coverage_amortized_profile,
            calibration_payload,
        ) = self._run_calibration(
            workload_sets.baseline_calibration,
            workload_sets.coverage_calibration,
        )
        cases = [
            ControlledSeriesCase(workload=workload, series_length=length)
            for workload in evaluation_workloads
            for length in self.config.series_lengths
        ]
        requests = self._evaluation_requests(cases)
        ordered_requests = _deterministic_order(
            requests,
            self.config.seed,
            "amortized-series-evaluation",
        )
        raw_rows: list[dict[str, Any]] = []
        for execution_order, request in enumerate(ordered_requests):
            row = self._run_series(
                request,
                run_id=run_id,
                legacy_profile=legacy_profile,
                prepared_profile=prepared_profile,
                amortized_profile=amortized_profile,
                coverage_amortized_profile=coverage_amortized_profile,
            )
            row["execution_order"] = execution_order
            raw_rows.append(row)

        apply_series_oracle_metrics(raw_rows)
        summary_rows = summarize_series_measurements(raw_rows)
        coverage_diagnostic = (
            build_coverage_diagnostic(
                self.config,
                calibration_rows,
                raw_rows,
                calibration_payload,
            )
            if self.config.benchmark_variant == COVERAGE_OPTIMIZED_VARIANT
            else None
        )
        finished_at = datetime.now(timezone.utc)
        result = AmortizedSeriesBenchmarkResult(
            calibration_rows=calibration_rows,
            raw_rows=raw_rows,
            summary_rows=summary_rows,
            calibration_profile=calibration_payload,
            workload_manifest=build_workload_manifest(
                self.config,
                workload_sets.baseline_calibration,
                workload_sets.coverage_calibration,
                evaluation_workloads,
                cases,
                calibration_payload,
            ),
            run_summary=build_run_summary(
                self.config,
                run_id,
                started_at,
                finished_at,
                calibration_rows,
                raw_rows,
                summary_rows,
            ),
            environment=collect_environment(self.config.schema_version),
            schema_version=self.config.schema_version,
            coverage_diagnostic=coverage_diagnostic,
        )
        if output_dir is not None:
            result.artifacts = write_amortized_series_artifacts(output_dir, result)
        return result

    def _run_calibration(
        self,
        baseline_workloads: Sequence[WorkloadSpec],
        coverage_workloads: Sequence[WorkloadSpec] = (),
    ) -> tuple[
        list[dict[str, Any]],
        CalibrationProfile,
        CalibrationProfile,
        AmortizedCalibrationProfile,
        CoverageAwareAmortizedCalibrationProfile,
        dict[str, Any],
    ]:
        construction_started = time.perf_counter()
        groups: list[tuple[str, WorkloadSpec, str, str, int]] = []
        for calibration_set, workloads in (
            ("baseline", baseline_workloads),
            ("coverage_grid", coverage_workloads),
        ):
            for workload in workloads:
                backends = eligible_backend_names(
                    workload.query_type,
                    self.config.engine_mode,
                )
                for execution_path in (PATH_LEGACY, PATH_PREPARED):
                    for backend in backends:
                        for repeat_index in range(
                            self.config.effective_calibration_repeats()
                        ):
                            groups.append((
                                calibration_set,
                                workload,
                                execution_path,
                                backend,
                                repeat_index,
                            ))
        ordered_groups = _deterministic_order(
            groups,
            self.config.seed,
            "amortized-series-calibration",
        )
        rows: list[dict[str, Any]] = []
        legacy_observations: list[CalibrationObservation] = []
        prepared_observations: list[CalibrationObservation] = []
        amortized_observations: list[AmortizedCalibrationObservation] = []
        coverage_amortized_observations: list[AmortizedCalibrationObservation] = []
        source_ids: dict[str, set[str]] = {
            "baseline": set(),
            "coverage_grid": set(),
        }

        for order, (
            calibration_set,
            workload,
            execution_path,
            backend,
            repeat_index,
        ) in enumerate(ordered_groups):
            data = materialize_workload(workload)
            row = _calibration_base_row(
                workload,
                execution_path,
                backend,
                repeat_index,
                order,
                schema_version=self.config.schema_version,
                calibration_set=calibration_set,
            )
            engine = AdaptiveSpatialQueryEngine(
                mode=self.config.engine_mode,
                cache_capacity=None,
            )
            prepared: PreparedPointCloud | None = None
            try:
                if execution_path == PATH_PREPARED:
                    prepared = engine.prepare_point_cloud(data.reference_points)
                first = _invoke(
                    engine,
                    workload,
                    data,
                    prepared=prepared,
                    backend=backend,
                    expected_query_count=None,
                )
                first_verification = verify_execution_result(
                    workload,
                    data,
                    first,
                    chunk_size=self.config.verification_chunk_size,
                    query_limit=self.config.verification_query_limit,
                )
                warm = _invoke(
                    engine,
                    workload,
                    data,
                    prepared=prepared,
                    backend=backend,
                    expected_query_count=None,
                )
                warm_verification = verify_execution_result(
                    workload,
                    data,
                    warm,
                    chunk_size=self.config.verification_chunk_size,
                    query_limit=self.config.verification_query_limit,
                )
                if first.index_reused or not warm.index_reused:
                    raise AssertionError(
                        "Calibration must measure one cold and one reused request"
                    )
                observations = [
                    CalibrationObservation.from_execution(first),
                    CalibrationObservation.from_execution(warm),
                ]
                if execution_path == PATH_LEGACY:
                    if calibration_set == "baseline":
                        legacy_observations.extend(observations)
                else:
                    amortized_pair = [
                        AmortizedCalibrationObservation.from_execution(first),
                        AmortizedCalibrationObservation.from_execution(warm),
                    ]
                    if calibration_set == "baseline":
                        prepared_observations.extend(observations)
                        amortized_observations.extend(amortized_pair)
                    else:
                        coverage_amortized_observations.extend(amortized_pair)
                source_ids[calibration_set].add(workload.workload_id)
                row.update({
                    "status": STATUS_PASS,
                    "failure_detail": None,
                    "cold_index_build_ms": first.build_time * 1_000.0,
                    "cold_query_execution_ms": first.query_time * 1_000.0,
                    "cold_management_overhead_ms": _management_overhead_ms(first),
                    "warm_index_build_ms": warm.build_time * 1_000.0,
                    "warm_query_execution_ms": warm.query_time * 1_000.0,
                    "warm_management_overhead_ms": _management_overhead_ms(warm),
                    "backend_parameter_signature": first.backend_parameter_signature,
                    "execution_mode": first.execution_mode,
                    "correctness_scope": sorted({
                        first_verification.scope,
                        warm_verification.scope,
                    }),
                })
            except AssertionError as exc:
                row.update({
                    "status": STATUS_FAILED_CORRECTNESS,
                    "failure_detail": str(exc),
                })
            except Exception as exc:
                row.update({
                    "status": STATUS_FAILED_EXECUTION,
                    "failure_detail": f"{type(exc).__name__}: {exc}",
                })
            rows.append(row)

        legacy_profile = CalibrationProfile(legacy_observations)
        prepared_profile = CalibrationProfile(prepared_observations)
        amortized_profile = AmortizedCalibrationProfile(amortized_observations)
        coverage_amortized_profile = CoverageAwareAmortizedCalibrationProfile(
            coverage_amortized_observations
        )
        payload: dict[str, Any] = {
            "schema_version": self.config.schema_version,
            "source_phase": PHASE_CALIBRATION,
            "source_workload_ids": sorted(source_ids["baseline"]),
            "separation_guarantee": (
                "Only successful calibration-phase cold/reused pairs are converted "
                "into the profiles. Evaluation series never contribute observations."
            ),
            "legacy_calibration_observation_count": len(legacy_observations),
            "prepared_calibration_observation_count": len(prepared_observations),
            "amortized_calibration_observation_count": len(amortized_observations),
            "amortized_observations": [
                _jsonable(asdict(observation))
                for observation in amortized_observations
            ],
            "calibration_construction_time_ms": (
                time.perf_counter() - construction_started
            ) * 1_000.0,
        }
        if coverage_workloads:
            payload.update({
                "coverage_grid_source_workload_ids": sorted(
                    source_ids["coverage_grid"]
                ),
                "coverage_amortized_calibration_observation_count": len(
                    coverage_amortized_observations
                ),
                "coverage_amortized_observations": [
                    _jsonable(asdict(observation))
                    for observation in coverage_amortized_observations
                ],
                "coverage_matching_policy": {
                    "type": "parameter_aware_bounded",
                    "static_parameter_rule": (
                        "All static backend parameters must match exactly."
                    ),
                    "spatial_hash_rule": (
                        "Only cost estimates may interpolate or extrapolate bounded "
                        "cell sizes; cache and index reuse always require the exact "
                        "target signature."
                    ),
                    "max_workload_distance": (
                        coverage_amortized_profile.max_workload_distance
                    ),
                    "max_interpolation_ratio": (
                        coverage_amortized_profile.max_interpolation_ratio
                    ),
                    "max_extrapolation_ratio": (
                        coverage_amortized_profile.max_extrapolation_ratio
                    ),
                },
            })
        return (
            rows,
            legacy_profile,
            prepared_profile,
            amortized_profile,
            coverage_amortized_profile,
            payload,
        )

    def _evaluation_requests(
        self,
        cases: Sequence[ControlledSeriesCase],
    ) -> list[SeriesRequest]:
        requests: list[SeriesRequest] = []
        repeats = self.config.effective_measurement_repeats()
        for case in cases:
            eligible = eligible_backend_names(
                case.workload.query_type,
                self.config.engine_mode,
            )
            for repeat_index in range(repeats):
                for execution_path in (PATH_LEGACY, PATH_PREPARED):
                    for backend in eligible:
                        requests.append(SeriesRequest(
                            case=case,
                            execution_path=execution_path,
                            policy=POLICY_FIXED,
                            backend_requested=backend,
                            measurement_repeat_index=repeat_index,
                        ))
                comparison_policies = (
                    (
                        POLICY_EXISTING_UNCALIBRATED,
                        PATH_LEGACY,
                    ),
                    (
                        POLICY_PREPARED_UNCALIBRATED,
                        PATH_PREPARED,
                    ),
                    (
                        POLICY_PREPARED_AMORTIZED,
                        PATH_PREPARED,
                    ),
                    (
                        POLICY_PREPARED_COVERAGE_OPTIMIZED,
                        PATH_PREPARED,
                    ),
                ) if self.config.benchmark_variant == COVERAGE_OPTIMIZED_VARIANT else (
                    (
                        POLICY_EXISTING_UNCALIBRATED,
                        PATH_LEGACY,
                    ),
                    (
                        POLICY_EXISTING_CALIBRATED,
                        PATH_LEGACY,
                    ),
                    (
                        POLICY_PREPARED_UNCALIBRATED,
                        PATH_PREPARED,
                    ),
                    (
                        POLICY_PREPARED_CALIBRATED,
                        PATH_PREPARED,
                    ),
                    (
                        POLICY_PREPARED_AMORTIZED,
                        PATH_PREPARED,
                    ),
                )
                requests.extend(
                    SeriesRequest(
                        case=case,
                        execution_path=execution_path,
                        policy=policy,
                        backend_requested=None,
                        measurement_repeat_index=repeat_index,
                    )
                    for policy, execution_path in comparison_policies
                )
        return requests

    def _run_series(
        self,
        request: SeriesRequest,
        *,
        run_id: str,
        legacy_profile: CalibrationProfile,
        prepared_profile: CalibrationProfile,
        amortized_profile: AmortizedCalibrationProfile,
        coverage_amortized_profile: CoverageAwareAmortizedCalibrationProfile,
    ) -> dict[str, Any]:
        case = request.case
        workload = case.workload
        data = materialize_workload(workload)
        series = controlled_query_series(workload, data, case.series_length)
        amortized_series_id = (
            "benchmark-amortized-series"
            if request.policy in {
                POLICY_PREPARED_AMORTIZED,
                POLICY_PREPARED_COVERAGE_OPTIMIZED,
            }
            else None
        )
        engine = self._new_engine(
            request,
            legacy_profile,
            prepared_profile,
            amortized_profile,
            coverage_amortized_profile,
        )
        row = _series_base_row(
            run_id,
            request,
            engine,
            schema_version=self.config.schema_version,
        )
        prepared: PreparedPointCloud | None = None
        preparation_elapsed = 0.0
        executions: list[QueryExecutionResult] = []
        latencies: list[float] = []
        verification_scopes: list[str] = []
        verification_query_count = 0
        verification_total_query_count = 0

        try:
            if request.execution_path == PATH_PREPARED:
                preparation_started = time.perf_counter()
                prepared = engine.prepare_point_cloud(data.reference_points)
                preparation_elapsed = time.perf_counter() - preparation_started
            for index, (current_workload, current_data) in enumerate(series):
                remaining = len(series) - index
                expected_query_count = (
                    remaining
                    if request.policy in {
                        POLICY_PREPARED_AMORTIZED,
                        POLICY_PREPARED_COVERAGE_OPTIMIZED,
                    }
                    else None
                )
                started = time.perf_counter()
                execution = _invoke(
                    engine,
                    current_workload,
                    current_data,
                    prepared=prepared,
                    backend=request.backend_requested,
                    expected_query_count=expected_query_count,
                    amortized_series_id=amortized_series_id,
                )
                latencies.append(time.perf_counter() - started)
                verification = verify_execution_result(
                    current_workload,
                    current_data,
                    execution,
                    chunk_size=self.config.verification_chunk_size,
                    query_limit=self.config.verification_query_limit,
                )
                verification_scopes.append(verification.scope)
                verification_query_count += verification.verified_query_count
                verification_total_query_count += verification.total_query_count
                executions.append(execution)
        except AssertionError as exc:
            return _failed_series_row(
                row,
                STATUS_FAILED_CORRECTNESS,
                str(exc),
                preparation_elapsed,
                engine,
            )
        except Exception as exc:
            return _failed_series_row(
                row,
                STATUS_FAILED_EXECUTION,
                f"{type(exc).__name__}: {exc}",
                preparation_elapsed,
                engine,
            )

        assert executions and latencies
        stats = engine.cache_statistics
        selected_backends = [execution.selected_backend for execution in executions]
        selection_counts = Counter(selected_backends)
        first_execution = executions[0]
        amortized_evidence_details = (
            first_execution.decision_trace.amortized_evidence_details or {}
        )
        if request.policy == POLICY_PREPARED_AMORTIZED:
            assert prepared is not None
            amortized_evidence_details = _strict_amortized_diagnostic_details(
                engine,
                amortized_profile,
                workload,
                data,
                prepared,
                expected_query_count=case.series_length,
            )
        predicted_seconds = None
        if first_execution.decision_trace.amortized_policy_applied:
            predicted_seconds = first_execution.decision_trace.predicted_series_costs.get(
                first_execution.selected_backend
            )
        engine_total_seconds = sum(execution.total_time for execution in executions)
        query_wall_seconds = sum(latencies)
        repeated_latencies = latencies[1:]
        row.update({
            "status": STATUS_PASS,
            "failure_detail": None,
            "correctness_status": STATUS_PASS,
            "selected_backends": selected_backends,
            "first_selected_backend": selected_backends[0],
            "selected_backend_consistent": len(selection_counts) == 1,
            "selected_backend_consistency_ratio": (
                max(selection_counts.values()) / len(selected_backends)
            ),
            "selection_statuses": [
                execution.calibration_status for execution in executions
            ],
            "amortized_policy_applied": all(
                execution.decision_trace.amortized_policy_applied
                for execution in executions
            ),
            "amortized_evidence_state": (
                first_execution.decision_trace.amortized_evidence_state
            ),
            "amortized_evidence_states": [
                execution.decision_trace.amortized_evidence_state
                for execution in executions
            ],
            "amortized_evidence_details": amortized_evidence_details,
            "amortized_fallback_reason": (
                amortized_evidence_details.get("fallback_reason")
            ),
            "reference_preparation_ms": preparation_elapsed * 1_000.0,
            "preparation_inclusive_cumulative_latency_ms": (
                (preparation_elapsed + query_wall_seconds) * 1_000.0
            ),
            "amortized_latency_ms": (
                (preparation_elapsed + query_wall_seconds)
                / len(executions)
                * 1_000.0
            ),
            "first_query_latency_ms": latencies[0] * 1_000.0,
            "repeated_query_median_latency_ms": _to_ms(
                _median(repeated_latencies)
            ),
            "series_query_wall_clock_ms": query_wall_seconds * 1_000.0,
            "series_engine_total_ms": engine_total_seconds * 1_000.0,
            "index_build_ms": _sum_ms(
                execution.build_time for execution in executions
            ),
            "backend_query_ms": _sum_ms(
                execution.query_time for execution in executions
            ),
            "management_overhead_ms": sum(
                _management_overhead_ms(execution) for execution in executions
            ),
            "policy_overhead_ms": _sum_ms(
                execution.selection_time for execution in executions
            ),
            "index_build_count": stats["index_build_count"],
            "index_reuse_count": stats["index_reuse_count"],
            "cache_hits": stats["hits"],
            "cache_misses": stats["misses"],
            "cache_evictions": stats["evictions"],
            "cache_invalidations": stats["invalidations"],
            "predicted_series_cost_ms": _to_ms(predicted_seconds),
            "predicted_vs_actual_series_cost_error_ms": (
                None
                if predicted_seconds is None
                else (engine_total_seconds - predicted_seconds) * 1_000.0
            ),
            "correctness_status": STATUS_PASS,
            "verification_scopes": sorted(set(verification_scopes)),
            "verification_query_count": verification_query_count,
            "verification_total_query_count": verification_total_query_count,
            "peak_process_rss_bytes": peak_process_rss_bytes(),
        })
        return row

    def _new_engine(
        self,
        request: SeriesRequest,
        legacy_profile: CalibrationProfile,
        prepared_profile: CalibrationProfile,
        amortized_profile: AmortizedCalibrationProfile,
        coverage_amortized_profile: CoverageAwareAmortizedCalibrationProfile,
    ) -> AdaptiveSpatialQueryEngine:
        if request.execution_path == PATH_LEGACY:
            normal_profile = legacy_profile
        else:
            normal_profile = prepared_profile
        selection_policy = (
            AMORTIZED_COST_AWARE
            if request.policy in {
                POLICY_PREPARED_AMORTIZED,
                POLICY_PREPARED_COVERAGE_OPTIMIZED,
            }
            else SINGLE_QUERY
        )
        calibration = (
            CalibrationProfile()
            if request.policy in {
                POLICY_FIXED,
                POLICY_EXISTING_UNCALIBRATED,
                POLICY_PREPARED_UNCALIBRATED,
            }
            else normal_profile
        )
        selected_amortized_profile: AmortizedCalibrationProfile | None = None
        if request.policy == POLICY_PREPARED_AMORTIZED:
            selected_amortized_profile = amortized_profile
        elif request.policy == POLICY_PREPARED_COVERAGE_OPTIMIZED:
            selected_amortized_profile = coverage_amortized_profile
        return AdaptiveSpatialQueryEngine(
            mode=self.config.engine_mode,
            calibration=calibration,
            amortized_calibration=selected_amortized_profile,
            selection_policy=selection_policy,
            cache_capacity=self.config.cache_capacity,
        )


def _strict_amortized_diagnostic_details(
    engine: AdaptiveSpatialQueryEngine,
    profile: AmortizedCalibrationProfile,
    workload: WorkloadSpec,
    data: WorkloadData,
    prepared: PreparedPointCloud,
    *,
    expected_query_count: int,
) -> dict[str, Any]:
    """Explain a strict first decision outside its timed request path."""

    plans, _ = engine._prepared_execution_plans(
        workload.query_type,
        prepared,
        radius=data.radius,
    )
    parameter_signatures = {
        plan.backend: json.dumps(
            plan.parameter_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        for plan in plans
    }
    diagnostic_profile = DiagnosticAmortizedCalibrationProfile(
        profile.observations
    )
    _, _, _, _, _, details = diagnostic_profile.choose_with_evidence(
        engine.analyzer.analyze_prepared_points(
            workload.query_type,
            prepared,
            data.query_points,
            radius=data.radius,
            k=workload.k,
            lower=data.lower,
            upper=data.upper,
            index_reuse_available=False,
            query_points_validated=False,
        ),
        [plan.backend for plan in plans],
        cache_hits={plan.backend: False for plan in plans},
        plan_parameter_signatures=parameter_signatures,
        policy_mode=engine.mode,
        expected_query_count=expected_query_count,
        reference_kind="prepared",
        can_reuse_after_current_call=engine.cache_capacity != 0,
    )
    return details


def _invoke(
    engine: AdaptiveSpatialQueryEngine,
    workload: WorkloadSpec,
    data: WorkloadData,
    *,
    prepared: PreparedPointCloud | None,
    backend: str | None,
    expected_query_count: int | None,
    amortized_series_id: str | None = None,
) -> QueryExecutionResult:
    reference: Any = data.reference_points if prepared is None else prepared
    if workload.query_type == NEAREST:
        assert data.query_points is not None
        return engine.nearest_neighbor(
            reference,
            data.query_points,
            backend=backend,
            use_cache=True,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )
    if workload.query_type == K_NEAREST:
        assert data.query_points is not None and workload.k is not None
        return engine.k_nearest_neighbors(
            reference,
            data.query_points,
            k=workload.k,
            backend=backend,
            use_cache=True,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )
    if workload.query_type == RADIUS:
        assert data.query_points is not None and data.radius is not None
        return engine.radius_search(
            reference,
            data.query_points,
            radius=data.radius,
            backend=backend,
            use_cache=True,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )
    if workload.query_type == RANGE:
        assert data.lower is not None and data.upper is not None
        return engine.bounding_box_range_search(
            reference,
            lower=data.lower,
            upper=data.upper,
            backend=backend,
            use_cache=True,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )
    raise ValueError(f"Unsupported benchmark query type: {workload.query_type}")


def apply_series_oracle_metrics(rows: Sequence[dict[str, Any]]) -> None:
    """Attach a fixed-backend series oracle derived only from actual executions."""

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_oracle_key(row)].append(row)

    for group_rows in grouped.values():
        fixed_rows_by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
        eligible: set[str] = set()
        expected_repeat_indices = {
            int(row["measurement_repeat_index"])
            for row in group_rows
        }
        for row in group_rows:
            eligible.update(str(value) for value in row["eligible_backends"])
            if (
                row["policy"] == POLICY_FIXED
                and row["backend_requested"] is not None
            ):
                fixed_rows_by_backend[str(row["backend_requested"])].append(row)

        complete_fixed_coverage = all(
            {
                int(row["measurement_repeat_index"])
                for row in fixed_rows_by_backend.get(backend, [])
            } == expected_repeat_indices
            and len(fixed_rows_by_backend.get(backend, []))
            == len(expected_repeat_indices)
            and all(
                row["status"] == STATUS_PASS
                for row in fixed_rows_by_backend.get(backend, [])
            )
            for backend in eligible
        )
        if not complete_fixed_coverage:
            for row in group_rows:
                row.update({
                    "series_oracle_status": STATUS_INCOMPLETE_ORACLE,
                    "actual_fastest_eligible_backend": None,
                    "series_oracle_cumulative_engine_cost_ms": None,
                    "backend_selection_accuracy": None,
                    "series_absolute_regret_ms": None,
                    "series_relative_regret": None,
                })
            continue

        medians = {
            backend: float(statistics.median(
                float(row["series_engine_total_ms"])
                for row in fixed_rows_by_backend[backend]
            ))
            for backend in eligible
        }
        fastest_backend = min(sorted(eligible), key=lambda backend: medians[backend])
        oracle_cost = medians[fastest_backend]
        for row in group_rows:
            row["series_oracle_status"] = "AVAILABLE"
            row["actual_fastest_eligible_backend"] = fastest_backend
            row["series_oracle_cumulative_engine_cost_ms"] = oracle_cost
            if row["policy"] == POLICY_FIXED:
                row["backend_selection_accuracy"] = None
            else:
                row["backend_selection_accuracy"] = (
                    row.get("first_selected_backend") == fastest_backend
                )
            if row["status"] == STATUS_PASS:
                actual = float(row["series_engine_total_ms"])
                regret = actual - oracle_cost
                row["series_absolute_regret_ms"] = regret
                row["series_relative_regret"] = (
                    regret / oracle_cost if oracle_cost > 0 else None
                )
            else:
                row["series_absolute_regret_ms"] = None
                row["series_relative_regret"] = None


def summarize_series_measurements(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_summary_key(row)].append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped):
        group = grouped[key]
        passed = [row for row in group if row["status"] == STATUS_PASS]
        first = group[0]
        accuracy_values = [
            float(bool(row["backend_selection_accuracy"]))
            for row in passed
            if row.get("backend_selection_accuracy") is not None
        ]
        summaries.append({
            "schema_version": first["schema_version"],
            "workload_id": first["workload_id"],
            "distribution": first["distribution"],
            "query_type": first["query_type"],
            "reference_point_count": first["reference_point_count"],
            "query_point_count": first["query_point_count"],
            "series_length": first["series_length"],
            "execution_path": first["execution_path"],
            "policy": first["policy"],
            "backend_requested": first["backend_requested"],
            "engine_mode": first["engine_mode"],
            "measurement_count": len(group),
            "successful_measurements": len(passed),
            "status": (
                STATUS_PASS if len(passed) == len(group) else STATUS_FAILED_EXECUTION
            ),
            "first_query_latency_median_ms": _median_field(
                passed, "first_query_latency_ms"
            ),
            "repeated_query_median_latency_median_ms": _median_field(
                passed, "repeated_query_median_latency_ms"
            ),
            "preparation_inclusive_cumulative_latency_median_ms": _median_field(
                passed, "preparation_inclusive_cumulative_latency_ms"
            ),
            "amortized_latency_median_ms": _median_field(
                passed, "amortized_latency_ms"
            ),
            "series_engine_total_median_ms": _median_field(
                passed, "series_engine_total_ms"
            ),
            "policy_overhead_median_ms": _median_field(
                passed, "policy_overhead_ms"
            ),
            "predicted_series_cost_median_ms": _median_field(
                passed, "predicted_series_cost_ms"
            ),
            "predicted_vs_actual_series_cost_error_median_ms": _median_field(
                passed, "predicted_vs_actual_series_cost_error_ms"
            ),
            "actual_fastest_eligible_backend": _mode_text(
                row.get("actual_fastest_eligible_backend") for row in passed
            ),
            "series_oracle_cumulative_engine_cost_ms": _median_field(
                passed, "series_oracle_cumulative_engine_cost_ms"
            ),
            "series_oracle_status": _mode_text(
                row.get("series_oracle_status") for row in group
            ),
            "backend_selection_accuracy": _median(accuracy_values),
            "series_absolute_regret_median_ms": _median_field(
                passed, "series_absolute_regret_ms"
            ),
            "series_relative_regret_median": _median_field(
                passed, "series_relative_regret"
            ),
            "amortized_policy_coverage": _median([
                float(bool(row.get("amortized_policy_applied")))
                for row in passed
            ]),
            "amortized_evidence_state_counts": dict(sorted(Counter(
                str(row.get("amortized_evidence_state"))
                for row in passed
                if row.get("amortized_evidence_state") is not None
            ).items())),
            "amortized_fallback_reason_counts": dict(sorted(Counter(
                str(row.get("amortized_fallback_reason"))
                for row in passed
                if row.get("amortized_fallback_reason")
            ).items())),
            "absolute_prediction_error_median_ms": _median([
                abs(float(row["predicted_vs_actual_series_cost_error_ms"]))
                for row in passed
                if row.get("predicted_vs_actual_series_cost_error_ms") is not None
            ]),
        })
    return summaries


def build_coverage_diagnostic(
    config: AmortizedSeriesBenchmarkConfig,
    calibration_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    calibration_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate evidence, fallbacks, and measured outcomes for coverage runs."""

    compared_policies = {
        POLICY_EXISTING_UNCALIBRATED,
        POLICY_PREPARED_UNCALIBRATED,
        POLICY_PREPARED_AMORTIZED,
        POLICY_PREPARED_COVERAGE_OPTIMIZED,
    }
    coverage_rows = [
        row for row in raw_rows if row.get("policy") in compared_policies
    ]
    report: dict[str, Any] = {
        "schema_version": config.schema_version,
        "benchmark_variant": config.benchmark_variant,
        "calibration_construction_time_ms": calibration_payload.get(
            "calibration_construction_time_ms"
        ),
        "calibration_status_counts": dict(sorted(Counter(
            str(row.get("status")) for row in calibration_rows
        ).items())),
        "calibration_sets": {
            calibration_set: {
                "row_count": sum(
                    row.get("calibration_set") == calibration_set
                    for row in calibration_rows
                ),
                "status_counts": dict(sorted(Counter(
                    str(row.get("status"))
                    for row in calibration_rows
                    if row.get("calibration_set") == calibration_set
                ).items())),
            }
            for calibration_set in ("baseline", "coverage_grid")
        },
        "correctness_verification": {
            "raw_status_counts": dict(sorted(Counter(
                str(row.get("status")) for row in raw_rows
            ).items())),
            "correctness_status_counts": dict(sorted(Counter(
                str(row.get("correctness_status")) for row in raw_rows
            ).items())),
            "series_oracle_status_counts": dict(sorted(Counter(
                str(row.get("series_oracle_status")) for row in raw_rows
            ).items())),
        },
        "coverage_by_query_type": {},
        "fallback_reason_distribution": {},
        "backend_observation_diagnostics": {},
        "measurement_definitions": {
            "selection_accuracy": (
                "First selected backend equals the available path-specific "
                "fixed-backend series oracle."
            ),
            "series_oracle_regret": (
                "Measured cumulative engine-time difference from the available "
                "fixed-backend series oracle."
            ),
            "cost_prediction_error": (
                "First amortized estimate minus the measured series engine total."
            ),
            "policy_overhead": "Sum of selector invocation time across a series.",
        },
    }

    fallback_counts: Counter[str] = Counter()
    amortized_policies = {
        POLICY_PREPARED_AMORTIZED,
        POLICY_PREPARED_COVERAGE_OPTIMIZED,
    }
    for row in coverage_rows:
        if (
            row.get("policy") in amortized_policies
            and not row.get("amortized_policy_applied")
        ):
            fallback_counts[str(
                row.get("amortized_fallback_reason")
                or (row.get("selection_statuses") or ["unknown_fallback"])[0]
            )] += 1
    report["fallback_reason_distribution"] = dict(sorted(fallback_counts.items()))

    for query_type in sorted({str(row["query_type"]) for row in coverage_rows}):
        by_policy: dict[str, Any] = {}
        for policy in sorted(compared_policies):
            rows = [
                row
                for row in coverage_rows
                if row["query_type"] == query_type and row["policy"] == policy
            ]
            if not rows:
                continue
            passed = [row for row in rows if row.get("status") == STATUS_PASS]
            accuracy = [
                float(bool(row["backend_selection_accuracy"]))
                for row in passed
                if row.get("backend_selection_accuracy") is not None
            ]
            prediction_errors = [
                abs(float(row["predicted_vs_actual_series_cost_error_ms"]))
                for row in passed
                if row.get("predicted_vs_actual_series_cost_error_ms") is not None
            ]
            by_policy[policy] = {
                "measurement_count": len(rows),
                "successful_measurements": len(passed),
                "amortized_policy_applied_count": sum(
                    bool(row.get("amortized_policy_applied")) for row in passed
                ),
                "amortized_policy_coverage": _median([
                    float(bool(row.get("amortized_policy_applied")))
                    for row in passed
                ]),
                "evidence_state_counts": dict(sorted(Counter(
                    str(row.get("amortized_evidence_state"))
                    for row in passed
                    if row.get("amortized_evidence_state") is not None
                ).items())),
                "backend_selection_accuracy": _median(accuracy),
                "series_absolute_regret_median_ms": _median_field(
                    passed, "series_absolute_regret_ms"
                ),
                "series_relative_regret_median": _median_field(
                    passed, "series_relative_regret"
                ),
                "preparation_inclusive_cumulative_latency_median_ms": (
                    _median_field(
                        passed,
                        "preparation_inclusive_cumulative_latency_ms",
                    )
                ),
                "repeated_query_latency_median_ms": _median_field(
                    passed, "repeated_query_median_latency_ms"
                ),
                "absolute_cost_prediction_error_median_ms": _median(
                    prediction_errors
                ),
                "policy_overhead_median_ms": _median_field(
                    passed, "policy_overhead_ms"
                ),
            }
        report["coverage_by_query_type"][query_type] = by_policy

    diagnostics: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in coverage_rows:
        policy = str(row.get("policy"))
        if policy not in amortized_policies:
            continue
        query_type = str(row["query_type"])
        details = row.get("amortized_evidence_details") or {}
        for backend, detail in (details.get("backends") or {}).items():
            item = diagnostics[policy][query_type].setdefault(str(backend), {
                "target_series_count": 0,
                "evidence_state_counts": Counter(),
                "exclusion_reason_counts": Counter(),
                "minimum_workload_distances": [],
                "target_parameter_signatures": Counter(),
            })
            item["target_series_count"] += 1
            if detail.get("evidence_state") is not None:
                item["evidence_state_counts"][str(
                    detail["evidence_state"]
                )] += 1
            for reason in detail.get("exclusion_reasons", []):
                item["exclusion_reason_counts"][str(reason)] += 1
            if detail.get("minimum_workload_distance") is not None:
                item["minimum_workload_distances"].append(
                    float(detail["minimum_workload_distance"])
                )
            if detail.get("target_backend_parameter_signature") is not None:
                item["target_parameter_signatures"][str(
                    detail["target_backend_parameter_signature"]
                )] += 1

    report["backend_observation_diagnostics"] = {
        policy: {
            query_type: {
                backend: {
                    "target_series_count": item["target_series_count"],
                    "evidence_state_counts": dict(sorted(
                        item["evidence_state_counts"].items()
                    )),
                    "exclusion_reason_counts": dict(sorted(
                        item["exclusion_reason_counts"].items()
                    )),
                    "minimum_workload_distance_median": _median(
                        item["minimum_workload_distances"]
                    ),
                    "target_parameter_signature_counts": dict(sorted(
                        item["target_parameter_signatures"].items()
                    )),
                }
                for backend, item in sorted(backends.items())
            }
            for query_type, backends in sorted(query_types.items())
        }
        for policy, query_types in sorted(diagnostics.items())
    }
    return report


def build_workload_manifest(
    config: AmortizedSeriesBenchmarkConfig,
    baseline_calibration_workloads: Sequence[WorkloadSpec],
    coverage_calibration_workloads: Sequence[WorkloadSpec],
    evaluation_workloads: Sequence[WorkloadSpec],
    cases: Sequence[ControlledSeriesCase],
    calibration_payload: Mapping[str, Any],
) -> dict[str, Any]:
    coverage_variant = config.benchmark_variant == COVERAGE_OPTIMIZED_VARIANT
    configuration: dict[str, Any] = {
        "run_mode": config.run_mode,
        "seed": config.seed,
        "engine_mode": config.engine_mode,
        "series_lengths": list(config.series_lengths),
        "measurement_repeats": config.effective_measurement_repeats(),
        "calibration_repeats": config.effective_calibration_repeats(),
        "cache_capacity": config.cache_capacity,
    }
    if coverage_variant:
        configuration["benchmark_variant"] = config.benchmark_variant

    policy_definitions: dict[str, str] = {
        POLICY_FIXED: (
            "Every capability-eligible fixed backend, recorded for each legacy and "
            "prepared path to derive path-specific series oracles."
        ),
        POLICY_EXISTING_UNCALIBRATED: (
            "Existing adaptive selector on the ndarray API with no observations."
        ),
        POLICY_PREPARED_UNCALIBRATED: (
            "Existing adaptive selector on PreparedPointCloud with no observations."
        ),
        POLICY_PREPARED_AMORTIZED: (
            "Existing strict PreparedPointCloud amortized selector using paired "
            "first/reused measured cost components and remaining request count."
        ),
    }
    if coverage_variant:
        policy_definitions[POLICY_PREPARED_COVERAGE_OPTIMIZED] = (
            "PreparedPointCloud amortized selector that requires bounded evidence: "
            "exact compatible observations, bounded spatial-hash cell-size "
            "interpolation, bounded extrapolation, or a safe fallback."
        )
    else:
        policy_definitions[POLICY_EXISTING_CALIBRATED] = (
            "Existing single-request calibrated selector on the ndarray API."
        )
        policy_definitions[POLICY_PREPARED_CALIBRATED] = (
            "Existing single-request calibrated selector on PreparedPointCloud."
        )

    manifest: dict[str, Any] = {
        "schema_version": config.schema_version,
        "benchmark_variant": (
            "coverage-optimized-amortized-cost-aware-series-comparison"
            if coverage_variant
            else "amortized-cost-aware-series-comparison"
        ),
        "configuration": configuration,
        "calibration_workload_ids": [
            workload.workload_id for workload in baseline_calibration_workloads
        ],
        "evaluation_workload_ids": [
            workload.workload_id for workload in evaluation_workloads
        ],
        "calibration_evaluation_separation": calibration_payload[
            "separation_guarantee"
        ],
        "controlled_series_design": {
            "series_length_factor": (
                "Every evaluation workload is crossed with every requested series "
                "length, separating repeat count from query family and geometry."
            ),
            "cache_compatibility": (
                "Reference content, query family, query batch size, k, radius, range "
                "bounds, and backend plan parameters remain stable within each series."
            ),
            "amortized_series_contract": (
                "Prepared amortized rows use one stable amortized_series_id, pin the "
                "first measured backend, and pass the remaining request count on every "
                "continuation."
            ),
            "execution_order": (
                "Calibration groups and evaluation policy/path series are permuted by a "
                "deterministic seed. Every measurement repeat creates a fresh engine."
            ),
            "fixed_oracle": (
                "The series-level oracle is the lowest median cumulative engine time "
                "among complete eligible fixed-backend series on the same path."
            ),
        },
        "policy_definitions": policy_definitions,
        "metrics": {
            "preparation_inclusive_cumulative_latency_ms": (
                "PreparedPointCloud construction plus all outer query calls."
            ),
            "amortized_latency_ms": (
                "Preparation-inclusive cumulative latency divided by executed calls."
            ),
            "first_query_latency_ms": "Outer wall-clock for the first call.",
            "repeated_query_median_latency_ms": (
                "Median outer wall-clock of calls after the first; null for length one."
            ),
            "predicted_series_cost_ms": (
                "First amortized decision's measured component prediction, excluding "
                "common PreparedPointCloud construction."
            ),
            "policy_overhead_ms": (
                "Sum of selector invocation time across the measured request series."
            ),
            "correctness": (
                "Every call is verified outside timing with the independent bounded-memory "
                "oracle used by the established benchmark harness."
            ),
        },
        "cases": [
            {
                "workload": asdict(case.workload),
                "series_length": case.series_length,
            }
            for case in cases
        ],
    }
    if coverage_variant:
        manifest.update({
            "coverage_grid_calibration_workload_ids": [
                workload.workload_id for workload in coverage_calibration_workloads
            ],
            "coverage_definition": {
                "unit": (
                    "A prepared amortized target cell consists of query type, eligible "
                    "backend, reference kind, execution mode, cold/warm state, and "
                    "backend parameter evidence."
                ),
                "evidence_states": [
                    "EXACT_COMPATIBLE_OBSERVATION",
                    "PARAMETER_AWARE_INTERPOLATED",
                    "EXTRAPOLATED_ESTIMATE",
                    "INSUFFICIENT_EVIDENCE_FALLBACK",
                ],
                "cache_safety": calibration_payload.get(
                    "coverage_matching_policy", {}
                ),
                "held_out_design": (
                    "Coverage-grid calibration and held-out evaluation use different "
                    "workload IDs and deterministic seeds. Evaluation measurements are "
                    "never converted into calibration observations."
                ),
            },
        })
    return manifest


def build_run_summary(
    config: AmortizedSeriesBenchmarkConfig,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    calibration_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": config.schema_version,
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "configuration": {
            "run_mode": config.run_mode,
            "seed": config.seed,
            "engine_mode": config.engine_mode,
            "series_lengths": list(config.series_lengths),
            "measurement_repeats": config.effective_measurement_repeats(),
            "calibration_repeats": config.effective_calibration_repeats(),
            "cache_capacity": config.cache_capacity,
        },
        "calibration_status_counts": dict(sorted(Counter(
            str(row["status"]) for row in calibration_rows
        ).items())),
        "raw_measurement_status_counts": dict(sorted(Counter(
            str(row["status"]) for row in raw_rows
        ).items())),
        "calibration_measurement_count": len(calibration_rows),
        "raw_measurement_count": len(raw_rows),
        "summary_row_count": len(summary_rows),
    }
    if config.benchmark_variant == COVERAGE_OPTIMIZED_VARIANT:
        summary["configuration"]["benchmark_variant"] = config.benchmark_variant
    return summary


def collect_environment(schema_version: str) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "python_version": sys.version,
        "platform": sys.platform,
        "numpy_version": np.__version__,
    }


def write_amortized_series_artifacts(
    output_dir: Path,
    result: AmortizedSeriesBenchmarkResult,
) -> dict[str, Path]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Amortized benchmark output directory must be new or empty: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "amortized_series_calibration.csv": output_dir / "amortized_series_calibration.csv",
        "amortized_series_raw_measurements.csv": (
            output_dir / "amortized_series_raw_measurements.csv"
        ),
        "amortized_series_summary.csv": output_dir / "amortized_series_summary.csv",
        "amortized_series_calibration_profile.json": (
            output_dir / "amortized_series_calibration_profile.json"
        ),
        "amortized_series_workload_manifest.json": (
            output_dir / "amortized_series_workload_manifest.json"
        ),
        "amortized_series_run_summary.json": (
            output_dir / "amortized_series_run_summary.json"
        ),
        "amortized_series_environment.json": (
            output_dir / "amortized_series_environment.json"
        ),
    }
    if result.coverage_diagnostic is not None:
        paths["amortized_series_coverage_diagnostic.json"] = (
            output_dir / "amortized_series_coverage_diagnostic.json"
        )
    calibration_fields = (
        CALIBRATION_FIELDS + COVERAGE_CALIBRATION_FIELDS
        if result.coverage_diagnostic is not None
        else CALIBRATION_FIELDS
    )
    raw_fields = (
        RAW_FIELDS + COVERAGE_RAW_FIELDS
        if result.coverage_diagnostic is not None
        else RAW_FIELDS
    )
    summary_fields = (
        SUMMARY_FIELDS + COVERAGE_SUMMARY_FIELDS
        if result.coverage_diagnostic is not None
        else SUMMARY_FIELDS
    )
    _write_csv(
        paths["amortized_series_calibration.csv"],
        result.calibration_rows,
        calibration_fields,
    )
    _write_csv(
        paths["amortized_series_raw_measurements.csv"],
        result.raw_rows,
        raw_fields,
    )
    _write_csv(
        paths["amortized_series_summary.csv"],
        result.summary_rows,
        summary_fields,
    )
    _write_json(paths["amortized_series_calibration_profile.json"], result.calibration_profile)
    _write_json(paths["amortized_series_workload_manifest.json"], result.workload_manifest)
    _write_json(paths["amortized_series_run_summary.json"], result.run_summary)
    _write_json(paths["amortized_series_environment.json"], result.environment)
    if result.coverage_diagnostic is not None:
        _write_json(
            paths["amortized_series_coverage_diagnostic.json"],
            result.coverage_diagnostic,
        )
    return paths


def _series_base_row(
    run_id: str,
    request: SeriesRequest,
    engine: AdaptiveSpatialQueryEngine,
    *,
    schema_version: str,
) -> dict[str, Any]:
    workload = request.case.workload
    data = materialize_workload(workload)
    resolved = data.resolved_parameters()
    eligible = eligible_backend_names(workload.query_type, engine.mode)
    return {
        "schema_version": schema_version,
        "run_id": run_id,
        "phase": PHASE_EVALUATION,
        "execution_order": None,
        "measurement_repeat_index": request.measurement_repeat_index,
        "workload_id": workload.workload_id,
        "distribution": workload.distribution,
        "query_type": workload.query_type,
        "reference_point_count": workload.reference_point_count,
        "query_point_count": workload.query_point_count,
        "k": workload.k,
        "radius": resolved["radius"],
        "range_lower": resolved["range_lower"],
        "range_upper": resolved["range_upper"],
        "series_length": request.case.series_length,
        "execution_path": request.execution_path,
        "policy": request.policy,
        "backend_requested": request.backend_requested,
        "engine_mode": engine.mode,
        "eligible_backends": eligible,
        "selected_backends": [],
        "first_selected_backend": None,
        "selected_backend_consistent": None,
        "selected_backend_consistency_ratio": None,
        "selection_statuses": [],
        "amortized_policy_applied": False,
        "amortized_evidence_state": "NOT_APPLICABLE",
        "amortized_evidence_states": [],
        "amortized_evidence_details": {},
        "amortized_fallback_reason": None,
        "calibration_observation_count": len(engine.calibration.observations),
        "amortized_calibration_observation_count": len(
            engine.amortized_calibration.observations
        ),
        "reference_preparation_ms": None,
        "preparation_inclusive_cumulative_latency_ms": None,
        "amortized_latency_ms": None,
        "first_query_latency_ms": None,
        "repeated_query_median_latency_ms": None,
        "series_query_wall_clock_ms": None,
        "series_engine_total_ms": None,
        "index_build_ms": None,
        "backend_query_ms": None,
        "management_overhead_ms": None,
        "policy_overhead_ms": None,
        "index_build_count": None,
        "index_reuse_count": None,
        "cache_hits": None,
        "cache_misses": None,
        "cache_evictions": None,
        "cache_invalidations": None,
        "predicted_series_cost_ms": None,
        "predicted_vs_actual_series_cost_error_ms": None,
        "actual_fastest_eligible_backend": None,
        "series_oracle_cumulative_engine_cost_ms": None,
        "series_oracle_status": None,
        "backend_selection_accuracy": None,
        "series_absolute_regret_ms": None,
        "series_relative_regret": None,
        "correctness_status": "NOT_RUN",
        "verification_scopes": [],
        "verification_query_count": 0,
        "verification_total_query_count": 0,
        "peak_process_rss_bytes": None,
        "status": STATUS_FAILED_EXECUTION,
        "failure_detail": None,
    }


def _failed_series_row(
    row: dict[str, Any],
    status: str,
    detail: str,
    preparation_elapsed: float,
    engine: AdaptiveSpatialQueryEngine,
) -> dict[str, Any]:
    stats = engine.cache_statistics
    row.update({
        "status": status,
        "failure_detail": detail,
        "correctness_status": "FAIL" if status == STATUS_FAILED_CORRECTNESS else "NOT_RUN",
        "reference_preparation_ms": preparation_elapsed * 1_000.0,
        "index_build_count": stats["index_build_count"],
        "index_reuse_count": stats["index_reuse_count"],
        "cache_hits": stats["hits"],
        "cache_misses": stats["misses"],
        "cache_evictions": stats["evictions"],
        "cache_invalidations": stats["invalidations"],
        "peak_process_rss_bytes": peak_process_rss_bytes(),
    })
    return row


def _calibration_base_row(
    workload: WorkloadSpec,
    execution_path: str,
    backend: str,
    repeat_index: int,
    order: int,
    *,
    schema_version: str,
    calibration_set: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "calibration_set": calibration_set,
        "calibration_execution_order": order,
        "measurement_repeat_index": repeat_index,
        "workload_id": workload.workload_id,
        "query_type": workload.query_type,
        "reference_point_count": workload.reference_point_count,
        "query_point_count": workload.query_point_count,
        "execution_path": execution_path,
        "backend": backend,
        "status": STATUS_FAILED_EXECUTION,
        "failure_detail": None,
        "cold_index_build_ms": None,
        "cold_query_execution_ms": None,
        "cold_management_overhead_ms": None,
        "warm_index_build_ms": None,
        "warm_query_execution_ms": None,
        "warm_management_overhead_ms": None,
        "backend_parameter_signature": None,
        "execution_mode": None,
        "correctness_scope": [],
    }


def _assert_workload_separation(
    calibration_workloads: Sequence[WorkloadSpec],
    evaluation_workloads: Sequence[WorkloadSpec],
) -> None:
    calibration_ids = {workload.workload_id for workload in calibration_workloads}
    evaluation_ids = {workload.workload_id for workload in evaluation_workloads}
    if calibration_ids & evaluation_ids:
        raise ValueError("Calibration and evaluation workload IDs must be disjoint")
    calibration_seeds = {workload.seed for workload in calibration_workloads}
    evaluation_seeds = {workload.seed for workload in evaluation_workloads}
    if calibration_seeds & evaluation_seeds:
        raise ValueError("Calibration and evaluation workload seeds must be disjoint")


def _deterministic_order(
    values: Sequence[Any],
    seed: int,
    label: str,
) -> list[Any]:
    rng = np.random.default_rng(_stable_seed(seed, label))
    indices = list(range(len(values)))
    rng.shuffle(indices)
    return [values[index] for index in indices]


def _stable_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _oracle_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["workload_id"],
        row["execution_path"],
        row["engine_mode"],
        row["series_length"],
    )


def _summary_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["workload_id"],
        row["execution_path"],
        row["policy"],
        row["backend_requested"] or "",
        row["engine_mode"],
        row["series_length"],
    )


def _management_overhead_ms(execution: QueryExecutionResult) -> float:
    return max(
        0.0,
        execution.total_time - execution.build_time - execution.query_time,
    ) * 1_000.0


def _sum_ms(values: Iterable[float]) -> float:
    return sum(values) * 1_000.0


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _to_ms(value: float | None) -> float | None:
    return None if value is None else value * 1_000.0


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


def _mode_text(values: Iterable[Any]) -> str | None:
    texts = [str(value) for value in values if value is not None]
    if not texts:
        return None
    counts = Counter(texts)
    return min(
        (value for value, count in counts.items() if count == max(counts.values())),
        default=None,
    )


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
                field: _csv_value(row.get(field))
                for field in fieldnames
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


def _run_id(seed: int, started_at: datetime) -> str:
    return (
        "amortized-series-"
        f"{started_at.strftime('%Y%m%dT%H%M%SZ')}-seed{seed}"
    )
