"""Reusable multi-query benchmark support for the spatial engine.

This module intentionally invokes :class:`AdaptiveSpatialQueryEngine` rather
than reimplementing any spatial index.  It creates deterministic synthetic
workloads, measures only capability-eligible backends, validates results with
an independent bounded-memory oracle, and writes an auditable set of benchmark
artifacts through the thin CLI in ``benchmarks/benchmark_adaptive_multi_query.py``.

The cold and warm labels refer to the adaptive engine's in-memory index cache,
not to operating-system filesystem or CPU caches.  Warm requests prime every
eligible backend for the same workload before the measured call, so adaptive
selection sees an equally reusable cache state for each candidate.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as multiprocessing
import platform
try:
    import resource
except ImportError:
    resource = None
import subprocess
import sys
import time
import traceback

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import scipy

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    K_NEAREST,
    NEAREST,
    RADIUS,
    RANGE,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    BackendCapabilityRegistry,
    CalibrationObservation,
    CalibrationProfile,
    QueryExecutionResult,
)


BENCHMARK_SCHEMA_VERSION = "1.0"
QUICK = "quick"
STANDARD = "standard"
LARGE_SCALE = "large-scale"
RUN_MODES = frozenset({QUICK, STANDARD, LARGE_SCALE})

COLD_CACHE = "cold"
WARM_CACHE = "warm"
CACHE_CONDITIONS = (COLD_CACHE, WARM_CACHE)

PHASE_CALIBRATION = "calibration"
PHASE_EVALUATION = "evaluation"

POLICY_FIXED = "fixed_backend"
POLICY_UNCALIBRATED = "adaptive_uncalibrated"
POLICY_CALIBRATED = "adaptive_calibrated"
POLICY_CUSTOM_ONLY = "adaptive_custom_only"
POLICY_ORACLE = "oracle"

STATUS_PASS = "PASS"
STATUS_FAILED_EXECUTION = "FAILED_EXECUTION"
STATUS_FAILED_CORRECTNESS = "FAILED_CORRECTNESS"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_MEMORY_BUDGET_EXCEEDED = "MEMORY_BUDGET_EXCEEDED"
STATUS_SKIPPED_CAPABILITY = "SKIPPED_CAPABILITY"
STATUS_NO_COMPARABLE_BASELINE = "NO_COMPARABLE_BASELINE"
STATUS_PARTIAL_FAILURE = "PARTIAL_FAILURE"

FULL_VALIDATION_REFERENCE_LIMIT = 10_000
DEFAULT_VERIFICATION_QUERY_LIMIT = 16
DEFAULT_VERIFICATION_CHUNK_SIZE = 16_384


RAW_FIELDS = (
    "schema_version",
    "run_id",
    "phase",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "k",
    "radius",
    "range_lower",
    "range_upper",
    "result_regime",
    "radius_target_cardinality",
    "range_selectivity_target",
    "seed",
    "policy",
    "mode",
    "cache_condition",
    "repeat_index",
    "expected_repeats",
    "execution_order",
    "backend_requested",
    "selected_backend",
    "eligible_backends",
    "rejected_backends",
    "primed_backends",
    "calibration_profile_id",
    "calibration_observation_count",
    "calibration_status",
    "selection_reason",
    "index_reused",
    "status",
    "failure_detail",
    "correctness_status",
    "verification_scope",
    "verification_query_count",
    "verification_total_query_count",
    "reference_preparation_ms",
    "reference_validation_ms",
    "reference_statistics_ms",
    "fingerprint_generation_ms",
    "query_workload_analysis_ms",
    "cache_lookup_ms",
    "index_build_ms",
    "build_ms",
    "query_ms",
    "engine_total_ms",
    "end_to_end_wall_clock_ms",
    "workload_analysis_ms",
    "dispatch_ms",
    "fingerprint_cache_lookup_ms",
    "other_engine_overhead_ms",
    "throughput_operations_per_second",
    "result_cardinality_total",
    "result_cardinality_mean",
    "result_cardinality_p95",
    "result_cardinality_max",
    "peak_process_rss_bytes",
    "memory_budget_bytes",
    "actual_fastest_eligible_backend",
    "oracle_fixed_median_latency_ms",
    "oracle_status",
    "backend_selection_correct",
    "absolute_latency_regret_ms",
    "relative_latency_regret",
)

SUMMARY_FIELDS = (
    "schema_version",
    "phase",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "k",
    "radius",
    "result_regime",
    "policy",
    "mode",
    "cache_condition",
    "backend_requested",
    "selected_backend_mode",
    "selected_backend_counts",
    "status",
    "successful_repeats",
    "expected_repeats",
    "failure_status_counts",
    "build_median_ms",
    "query_median_ms",
    "engine_total_median_ms",
    "end_to_end_median_ms",
    "end_to_end_p95_ms",
    "throughput_median_operations_per_second",
    "result_cardinality_median",
    "peak_process_rss_bytes_max",
    "actual_fastest_eligible_backend",
    "oracle_fixed_median_latency_ms",
    "oracle_status",
    "backend_selection_accuracy",
    "absolute_latency_regret_median_ms",
    "relative_latency_regret_median",
)

POLICY_COMPARISON_FIELDS = (
    "schema_version",
    "measurement_source",
    "workload_id",
    "distribution",
    "query_type",
    "reference_point_count",
    "query_point_count",
    "k",
    "radius",
    "result_regime",
    "policy",
    "mode",
    "cache_condition",
    "backend_requested",
    "selected_backend_mode",
    "status",
    "successful_repeats",
    "expected_repeats",
    "end_to_end_median_ms",
    "end_to_end_p95_ms",
    "actual_fastest_eligible_backend",
    "oracle_fixed_median_latency_ms",
    "oracle_status",
    "backend_selection_accuracy",
    "absolute_latency_regret_median_ms",
    "relative_latency_regret_median",
)

BACKEND_SELECTION_FIELDS = (
    "schema_version",
    "workload_id",
    "query_type",
    "policy",
    "mode",
    "cache_condition",
    "selected_backend",
    "selection_count",
    "successful_repeats",
    "expected_repeats",
    "failure_status_counts",
    "selection_frequency",
    "actual_fastest_eligible_backend",
    "oracle_status",
    "correct_selection_count",
    "backend_selection_accuracy",
    "status",
    "rejection_reason",
)

PERFORMANCE_FIELDS = (
    "reference_preparation_ms",
    "reference_validation_ms",
    "reference_statistics_ms",
    "fingerprint_generation_ms",
    "query_workload_analysis_ms",
    "cache_lookup_ms",
    "index_build_ms",
    "build_ms",
    "query_ms",
    "engine_total_ms",
    "end_to_end_wall_clock_ms",
    "workload_analysis_ms",
    "dispatch_ms",
    "fingerprint_cache_lookup_ms",
    "other_engine_overhead_ms",
    "throughput_operations_per_second",
    "result_cardinality_total",
    "result_cardinality_mean",
    "result_cardinality_p95",
    "result_cardinality_max",
)


@dataclass(frozen=True)
class WorkloadSpec:
    """A deterministic synthetic workload definition without measured data."""

    phase: str
    workload_id: str
    query_type: str
    distribution: str
    reference_point_count: int
    query_point_count: int
    seed: int
    k: int | None = None
    result_regime: str | None = None
    radius_target_cardinality: int | None = None
    range_selectivity_target: float | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkloadData:
    """Materialized arrays and query parameters derived from a workload spec."""

    reference_points: np.ndarray
    query_points: np.ndarray | None
    radius: float | None
    lower: np.ndarray | None
    upper: np.ndarray | None

    def resolved_parameters(self) -> dict[str, Any]:
        return {
            "radius": self.radius,
            "range_lower": (
                None if self.lower is None else self.lower.tolist()
            ),
            "range_upper": (
                None if self.upper is None else self.upper.tolist()
            ),
        }


@dataclass(frozen=True)
class MeasurementRequest:
    """One homogeneous series of repeated measurements."""

    workload: WorkloadSpec
    mode: str
    cache_condition: str
    policy: str
    backend_requested: str | None
    calibration_observations: tuple[CalibrationObservation, ...] = ()
    calibration_profile_id: str | None = None
    repeats: int = 1


@dataclass(frozen=True)
class MeasurementSettings:
    """Controls that affect correctness scope and process isolation."""

    verification_chunk_size: int = DEFAULT_VERIFICATION_CHUNK_SIZE
    verification_query_limit: int = DEFAULT_VERIFICATION_QUERY_LIMIT
    memory_budget_bytes: int | None = None


@dataclass
class BenchmarkConfig:
    """Configuration for one complete benchmark invocation."""

    run_mode: str = QUICK
    seed: int = 20261217
    repeats: int | None = None
    timeout_seconds: float | None = 300.0
    use_subprocess_peak_rss: bool = True
    memory_budget_bytes: int | None = None
    verification_chunk_size: int = DEFAULT_VERIFICATION_CHUNK_SIZE
    verification_query_limit: int = DEFAULT_VERIFICATION_QUERY_LIMIT

    def effective_repeats(self) -> int:
        if self.repeats is not None:
            if self.repeats <= 0:
                raise ValueError("repeats must be positive")
            return self.repeats
        return 1 if self.run_mode == QUICK else 3

    def validate(self) -> None:
        if self.run_mode not in RUN_MODES:
            raise ValueError(f"Unsupported benchmark mode: {self.run_mode}")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive when configured")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes <= 0:
            raise ValueError("memory_budget_bytes must be positive when configured")
        if self.verification_chunk_size <= 0:
            raise ValueError("verification_chunk_size must be positive")
        if self.verification_query_limit <= 0:
            raise ValueError("verification_query_limit must be positive")
        self.effective_repeats()


@dataclass
class BenchmarkRunResult:
    """In-memory representation of the artifacts emitted by a benchmark run."""

    raw_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    policy_comparison_rows: list[dict[str, Any]]
    backend_selection_rows: list[dict[str, Any]]
    workload_manifest: dict[str, Any]
    calibration_profile: dict[str, Any]
    environment: dict[str, Any]
    run_summary: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationResult:
    """Result of a correctness check deliberately outside measured timing."""

    scope: str
    verified_query_count: int
    total_query_count: int


class BenchmarkRunner:
    """Run a capability-aware benchmark without changing existing algorithms."""

    def __init__(self, config: BenchmarkConfig) -> None:
        config.validate()
        self.config = config
        self.registry = BackendCapabilityRegistry()
        self._calibration_source_ids: dict[str, set[str]] = defaultdict(set)

    def run(
        self,
        output_dir: Path | None = None,
        *,
        repository_root: Path | None = None,
    ) -> BenchmarkRunResult:
        started_at = datetime.now(timezone.utc)
        run_id = _make_run_id(self.config.seed, started_at)
        workloads = workload_matrix(self.config.run_mode, self.config.seed)
        calibration_workloads = [
            workload
            for workload in workloads
            if workload.phase == PHASE_CALIBRATION
        ]
        evaluation_workloads = [
            workload
            for workload in workloads
            if workload.phase == PHASE_EVALUATION
        ]
        _assert_workload_separation(calibration_workloads, evaluation_workloads)

        raw_rows: list[dict[str, Any]] = []
        calibration_rows = self._run_calibration(calibration_workloads)
        raw_rows.extend(calibration_rows)
        frozen_profiles, profile_payload = self._freeze_calibration_profiles(
            calibration_rows
        )

        evaluation_rows = self._run_evaluation(
            evaluation_workloads,
            frozen_profiles,
        )
        raw_rows.extend(evaluation_rows)
        for row in raw_rows:
            row["schema_version"] = BENCHMARK_SCHEMA_VERSION
            row["run_id"] = run_id
            row.pop("_calibration_observation", None)

        apply_oracle_metrics(raw_rows)
        summary_rows = summarize_measurements(raw_rows)
        policy_comparison_rows = make_policy_comparison_rows(summary_rows)
        backend_selection_rows = make_backend_selection_rows(raw_rows)
        finished_at = datetime.now(timezone.utc)

        manifest = build_workload_manifest(
            self.config,
            workloads,
            profile_payload,
        )
        environment = collect_environment(repository_root)
        run_summary = build_run_summary(
            self.config,
            run_id,
            started_at,
            finished_at,
            raw_rows,
            summary_rows,
        )
        result = BenchmarkRunResult(
            raw_rows=raw_rows,
            summary_rows=summary_rows,
            policy_comparison_rows=policy_comparison_rows,
            backend_selection_rows=backend_selection_rows,
            workload_manifest=manifest,
            calibration_profile=profile_payload,
            environment=environment,
            run_summary=run_summary,
        )
        if output_dir is not None:
            result.artifacts = write_artifacts(output_dir, result)
        return result

    def _run_calibration(
        self,
        workloads: Sequence[WorkloadSpec],
    ) -> list[dict[str, Any]]:
        requests: list[MeasurementRequest] = []
        for workload in workloads:
            for cache_condition in CACHE_CONDITIONS:
                for mode in (UNRESTRICTED, CUSTOM_ONLY):
                    for backend in eligible_backend_names(
                        workload.query_type,
                        mode,
                        registry=self.registry,
                    ):
                        requests.append(
                            MeasurementRequest(
                                workload=workload,
                                mode=mode,
                                cache_condition=cache_condition,
                                policy=POLICY_FIXED,
                                backend_requested=backend,
                                repeats=self.config.effective_repeats(),
                            )
                        )
        return self._run_requests(requests, PHASE_CALIBRATION)

    def _freeze_calibration_profiles(
        self,
        calibration_rows: Sequence[dict[str, Any]],
    ) -> tuple[dict[tuple[str, str], CalibrationProfile], dict[str, Any]]:
        mutable_profiles: dict[tuple[str, str], CalibrationProfile] = {
            (mode, cache_condition): CalibrationProfile()
            for mode in (UNRESTRICTED, CUSTOM_ONLY)
            for cache_condition in CACHE_CONDITIONS
        }
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in calibration_rows:
            if row["phase"] == PHASE_CALIBRATION:
                grouped[(
                    str(row["mode"]),
                    str(row["cache_condition"]),
                    str(row["workload_id"]),
                )].append(row)

        source_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
        excluded: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
        for (mode, cache_condition, workload_id), workload_rows in grouped.items():
            key = (mode, cache_condition)
            expected_backends = set(
                workload_rows[0].get(
                    "eligible_backends",
                    [
                        row.get("backend_requested")
                        for row in workload_rows
                        if row.get("backend_requested") is not None
                    ],
                )
            )
            complete_rows: list[dict[str, Any]] = []
            incomplete = False
            for backend in expected_backends:
                backend_rows = [
                    row for row in workload_rows
                    if row.get("backend_requested") == backend
                ]
                expected_repeats = (
                    int(backend_rows[0].get("expected_repeats", 1))
                    if backend_rows
                    else 0
                )
                passed_rows = [
                    row for row in backend_rows
                    if row["status"] == STATUS_PASS
                    and isinstance(row.get("_calibration_observation"), Mapping)
                ]
                if (
                    len(backend_rows) != expected_repeats
                    or len(passed_rows) != expected_repeats
                ):
                    incomplete = True
                    continue
                complete_rows.extend(passed_rows)
            if incomplete or len(complete_rows) != (
                len(expected_backends)
                * int(workload_rows[0].get("expected_repeats", 1))
            ):
                excluded[key][workload_id] = {
                    "expected_backends": sorted(expected_backends),
                    "status_counts": dict(sorted(Counter(
                        str(row["status"]) for row in workload_rows
                    ).items())),
                }
                continue
            for row in complete_rows:
                observation_payload = row["_calibration_observation"]
                mutable_profiles[key].add(
                    calibration_observation_from_payload(observation_payload)
                )
            source_ids[key].add(workload_id)

        frozen = {
            key: CalibrationProfile(profile.observations)
            for key, profile in mutable_profiles.items()
        }
        payload_profiles: dict[str, Any] = {}
        for key, profile in frozen.items():
            mode, cache_condition = key
            profile_id = calibration_profile_id(mode, cache_condition)
            payload_profiles[profile_id] = {
                "mode": mode,
                "cache_condition": cache_condition,
                "source_phase": PHASE_CALIBRATION,
                "source_workload_ids": sorted(source_ids[key]),
                "excluded_incomplete_workloads": excluded[key],
                "observation_count": len(profile.observations),
                "observations": [
                    _jsonable(asdict(observation))
                    for observation in profile.observations
                ],
            }
        return frozen, {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "profiles": payload_profiles,
            "separation_guarantee": (
                "Only PASS rows whose phase is calibration are converted into "
                "CalibrationObservation records. Evaluation rows are never added."
            ),
        }

    def _run_evaluation(
        self,
        workloads: Sequence[WorkloadSpec],
        profiles: Mapping[tuple[str, str], CalibrationProfile],
    ) -> list[dict[str, Any]]:
        requests: list[MeasurementRequest] = []
        for workload in workloads:
            for cache_condition in CACHE_CONDITIONS:
                unrestricted_profile = profiles[(UNRESTRICTED, cache_condition)]
                custom_profile = profiles[(CUSTOM_ONLY, cache_condition)]
                for mode in (UNRESTRICTED, CUSTOM_ONLY):
                    for backend in eligible_backend_names(
                        workload.query_type,
                        mode,
                        registry=self.registry,
                    ):
                        requests.append(
                            MeasurementRequest(
                                workload=workload,
                                mode=mode,
                                cache_condition=cache_condition,
                                policy=POLICY_FIXED,
                                backend_requested=backend,
                                repeats=self.config.effective_repeats(),
                            )
                        )
                requests.extend([
                    MeasurementRequest(
                        workload=workload,
                        mode=UNRESTRICTED,
                        cache_condition=cache_condition,
                        policy=POLICY_UNCALIBRATED,
                        backend_requested=None,
                        repeats=self.config.effective_repeats(),
                    ),
                    MeasurementRequest(
                        workload=workload,
                        mode=UNRESTRICTED,
                        cache_condition=cache_condition,
                        policy=POLICY_CALIBRATED,
                        backend_requested=None,
                        calibration_observations=unrestricted_profile.observations,
                        calibration_profile_id=calibration_profile_id(
                            UNRESTRICTED,
                            cache_condition,
                        ),
                        repeats=self.config.effective_repeats(),
                    ),
                    MeasurementRequest(
                        workload=workload,
                        mode=CUSTOM_ONLY,
                        cache_condition=cache_condition,
                        policy=POLICY_CUSTOM_ONLY,
                        backend_requested=None,
                        calibration_observations=custom_profile.observations,
                        calibration_profile_id=calibration_profile_id(
                            CUSTOM_ONLY,
                            cache_condition,
                        ),
                        repeats=self.config.effective_repeats(),
                    ),
                ])
        return self._run_requests(requests, PHASE_EVALUATION)

    def _run_requests(
        self,
        requests: Sequence[MeasurementRequest],
        phase: str,
    ) -> list[dict[str, Any]]:
        ordered = _deterministic_permutation(
            requests,
            seed=_stable_seed(self.config.seed, phase),
        )
        rows: list[dict[str, Any]] = []
        settings = MeasurementSettings(
            verification_chunk_size=self.config.verification_chunk_size,
            verification_query_limit=self.config.verification_query_limit,
            memory_budget_bytes=self.config.memory_budget_bytes,
        )
        for group_order, request in enumerate(ordered):
            measurements = run_measurement_request(
                request,
                settings,
                use_subprocess=self.config.use_subprocess_peak_rss,
                timeout_seconds=self.config.timeout_seconds,
            )
            for repeat_index, row in enumerate(measurements):
                row["execution_order"] = group_order
                row["repeat_index"] = repeat_index
                rows.append(row)
        return rows


def calibration_observation_from_payload(
    payload: Mapping[str, Any],
) -> CalibrationObservation:
    """Rehydrate JSON-compatible calibration payloads without list cache keys."""

    values = dict(payload)
    for field_name in ("spatial_extent", "range_extent", "range_center"):
        value = values.get(field_name)
        if value is not None:
            values[field_name] = tuple(float(item) for item in value)
    return CalibrationObservation(**values)


def calibration_profile_id(mode: str, cache_condition: str) -> str:
    return f"calibrated_{mode}_{cache_condition}"


def workload_matrix(run_mode: str, seed: int) -> list[WorkloadSpec]:
    """Return a representative, intentionally non-Cartesian workload matrix."""

    if run_mode not in RUN_MODES:
        raise ValueError(f"Unsupported benchmark mode: {run_mode}")

    quick = [
        _spec(
            PHASE_CALIBRATION,
            "cal-nn-uniform-1k",
            NEAREST,
            "uniform",
            1_000,
            16,
            seed,
            description="1-NN calibration at a small uniform scale.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-knn-grid-1k-k5",
            K_NEAREST,
            "voxel_grid",
            1_000,
            16,
            seed,
            k=5,
            description="k-NN calibration with a regular voxel grid.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-radius-clustered-1k-sparse",
            RADIUS,
            "clustered",
            1_000,
            16,
            seed,
            result_regime="sparse",
            radius_target_cardinality=4,
            description="Sparse radius-search calibration near clusters.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-range-tubular-1k-medium",
            RANGE,
            "tubular",
            1_000,
            1,
            seed,
            result_regime="medium",
            range_selectivity_target=0.05,
            description="Medium-selectivity single bounding-box calibration.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-nn-tubular-1k",
            NEAREST,
            "tubular",
            1_000,
            32,
            seed,
            description="1-NN evaluation distinct from calibration.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-knn-uniform-1k-k10",
            K_NEAREST,
            "uniform",
            1_000,
            32,
            seed,
            k=10,
            description="k=10 evaluation distinct from calibration.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-radius-grid-1k-dense",
            RADIUS,
            "voxel_grid",
            1_000,
            32,
            seed,
            result_regime="dense",
            radius_target_cardinality=64,
            description="Dense radius result workload on a regular grid.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-range-clustered-1k-sparse",
            RANGE,
            "clustered",
            1_000,
            1,
            seed,
            result_regime="sparse",
            range_selectivity_target=0.01,
            description="Sparse bounding-box range evaluation.",
        ),
    ]
    if run_mode == QUICK:
        return quick

    standard = [
        _spec(
            PHASE_CALIBRATION,
            "cal-nn-uniform-10k",
            NEAREST,
            "uniform",
            10_000,
            64,
            seed,
            description="1-NN calibration at the middle reference scale.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-knn-clustered-10k-k10",
            K_NEAREST,
            "clustered",
            10_000,
            64,
            seed,
            k=10,
            description="k=10 calibration in nonuniform local density.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-radius-tubular-100k-medium",
            RADIUS,
            "tubular",
            100_000,
            32,
            seed,
            result_regime="medium",
            radius_target_cardinality=32,
            description="Medium-cardinality radius calibration at 100K.",
        ),
        _spec(
            PHASE_CALIBRATION,
            "cal-range-grid-10k-medium",
            RANGE,
            "voxel_grid",
            10_000,
            1,
            seed,
            result_regime="medium",
            range_selectivity_target=0.05,
            description="Medium-selectivity range calibration on a grid.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-nn-uniform-1k",
            NEAREST,
            "uniform",
            1_000,
            128,
            seed,
            description="Small 1-NN evaluation with a larger query batch.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-nn-tubular-100k",
            NEAREST,
            "tubular",
            100_000,
            32,
            seed,
            description="100K 1-NN evaluation over a tubular point cloud.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-knn-grid-1k-k5",
            K_NEAREST,
            "voxel_grid",
            1_000,
            128,
            seed,
            k=5,
            description="k=5 grid workload with duplicate and tie fixtures.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-knn-clustered-10k-k10",
            K_NEAREST,
            "clustered",
            10_000,
            64,
            seed,
            k=10,
            description="k=10 workload at varied local density.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-knn-tubular-100k-k32",
            K_NEAREST,
            "tubular",
            100_000,
            32,
            seed,
            k=32,
            description="k=32 workload at the upper standard scale.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-radius-uniform-10k-sparse",
            RADIUS,
            "uniform",
            10_000,
            64,
            seed,
            result_regime="sparse",
            radius_target_cardinality=4,
            description="Sparse radius workload with low expected cardinality.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-radius-clustered-100k-dense",
            RADIUS,
            "clustered",
            100_000,
            32,
            seed,
            result_regime="dense",
            radius_target_cardinality=128,
            description="Dense radius workload in clustered geometry.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-range-tubular-10k-sparse",
            RANGE,
            "tubular",
            10_000,
            1,
            seed,
            result_regime="sparse",
            range_selectivity_target=0.01,
            description="Sparse range query over a tubular cloud.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-range-grid-100k-dense",
            RANGE,
            "voxel_grid",
            100_000,
            1,
            seed,
            result_regime="dense",
            range_selectivity_target=0.15,
            description="Dense grid range query with inclusive bounds.",
        ),
    ]
    if run_mode == STANDARD:
        return standard

    large_extension = [
        _spec(
            PHASE_EVALUATION,
            "eval-nn-clustered-1m",
            NEAREST,
            "clustered",
            1_000_000,
            64,
            seed,
            description="1M-reference 1-NN evaluation.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-knn-grid-1m-k32",
            K_NEAREST,
            "voxel_grid",
            1_000_000,
            16,
            seed,
            k=32,
            description="1M-reference k=32 regular-grid evaluation.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-radius-tubular-1m-dense",
            RADIUS,
            "tubular",
            1_000_000,
            16,
            seed,
            result_regime="dense",
            radius_target_cardinality=256,
            description="1M-reference dense radius workload with limited queries.",
        ),
        _spec(
            PHASE_EVALUATION,
            "eval-range-uniform-1m-medium",
            RANGE,
            "uniform",
            1_000_000,
            1,
            seed,
            result_regime="medium",
            range_selectivity_target=0.02,
            description="1M-reference medium-selectivity range workload.",
        ),
    ]
    return standard + large_extension


def _spec(
    phase: str,
    workload_id: str,
    query_type: str,
    distribution: str,
    reference_point_count: int,
    query_point_count: int,
    base_seed: int,
    **kwargs: Any,
) -> WorkloadSpec:
    return WorkloadSpec(
        phase=phase,
        workload_id=workload_id,
        query_type=query_type,
        distribution=distribution,
        reference_point_count=reference_point_count,
        query_point_count=query_point_count,
        seed=_stable_seed(base_seed, workload_id),
        **kwargs,
    )


def materialize_workload(spec: WorkloadSpec) -> WorkloadData:
    """Build deterministic synthetic data outside every measured operation."""

    rng = np.random.default_rng(spec.seed)
    points = make_points(spec.distribution, spec.reference_point_count, rng)
    # Every point-query family includes a tiny deterministic duplicate/tie
    # fixture. It has negligible performance impact but keeps tie handling in
    # the ordinary benchmark path instead of a disconnected test-only path.
    if len(points) >= 2:
        points[1] = points[0]

    if spec.query_type == RANGE:
        lower, upper = make_range_bounds(
            points,
            spec.range_selectivity_target,
            rng,
        )
        return WorkloadData(
            reference_points=points,
            query_points=None,
            radius=None,
            lower=lower,
            upper=upper,
        )

    if spec.query_type == RADIUS:
        radius = radius_for_target_cardinality(
            points,
            spec.radius_target_cardinality,
        )
        queries = make_queries(points, spec.query_point_count, radius, rng)
        return WorkloadData(
            reference_points=points,
            query_points=queries,
            radius=radius,
            lower=None,
            upper=None,
        )

    queries = make_queries(
        points,
        spec.query_point_count,
        characteristic_spacing(points) * 0.25,
        rng,
    )
    return WorkloadData(
        reference_points=points,
        query_points=queries,
        radius=None,
        lower=None,
        upper=None,
    )


def make_points(
    distribution: str,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create one of the requested deterministic synthetic geometries."""

    if count <= 0:
        raise ValueError("count must be positive")
    if distribution == "uniform":
        return rng.uniform(0.0, 1_000.0, size=(count, 3)).astype(np.float64)
    if distribution == "clustered":
        centers = rng.uniform(120.0, 880.0, size=(8, 3))
        labels = rng.integers(0, len(centers), size=count)
        return (
            centers[labels] + rng.normal(0.0, 30.0, size=(count, 3))
        ).astype(np.float64)
    if distribution == "tubular":
        parameter = rng.uniform(0.0, 1_000.0, size=count)
        centerline = np.column_stack((
            500.0 + 180.0 * np.sin(parameter / 130.0),
            500.0 + 140.0 * np.cos(parameter / 110.0),
            parameter,
        ))
        return (
            centerline + rng.normal(0.0, 8.0, size=(count, 3))
        ).astype(np.float64)
    if distribution == "voxel_grid":
        side = int(math.ceil(count ** (1.0 / 3.0)))
        flat = np.arange(count, dtype=np.int64)
        plane = side * side
        grid = np.column_stack((
            flat // plane,
            (flat // side) % side,
            flat % side,
        )).astype(np.float64)
        # Preserve regular spacing while making calibration/evaluation point
        # contents distinct even when their grid counts are the same.
        return grid + rng.uniform(-0.25, 0.25, size=(1, 3))
    raise ValueError(f"Unsupported distribution: {distribution}")


def characteristic_spacing(points: np.ndarray) -> float:
    extent = np.ptp(points, axis=0)
    volume = float(np.prod(extent))
    if volume > 0:
        return float((volume / len(points)) ** (1.0 / 3.0))
    nonzero = extent[extent > 0]
    return float(nonzero.min()) if len(nonzero) else 1.0


def radius_for_target_cardinality(
    points: np.ndarray,
    target: int | None,
) -> float:
    if target is None or target <= 0:
        raise ValueError("radius workloads require a positive target cardinality")
    sphere_volume_factor = 4.0 * math.pi / 3.0
    return max(
        np.finfo(np.float64).eps,
        characteristic_spacing(points) * (target / sphere_volume_factor) ** (1.0 / 3.0),
    )


def make_queries(
    points: np.ndarray,
    count: int,
    jitter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 0:
        raise ValueError("query count must be positive")
    indices = rng.choice(len(points), size=count, replace=len(points) < count)
    queries = points[indices] + rng.normal(
        0.0,
        max(float(jitter), np.finfo(np.float64).eps),
        size=(count, 3),
    )
    # The first query makes the duplicate point pair an equal-distance tie.
    queries[0] = points[0]
    return np.asarray(queries, dtype=np.float64)


def make_range_bounds(
    points: np.ndarray,
    selectivity: float | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if selectivity is None or not 0 < selectivity <= 1:
        raise ValueError("range workloads require a selectivity in (0, 1]")
    lower_bound = points.min(axis=0)
    upper_bound = points.max(axis=0)
    extent = upper_bound - lower_bound
    center = points[int(rng.integers(0, len(points)))].copy()
    half_extent = extent * (selectivity ** (1.0 / 3.0)) / 2.0
    lower = np.maximum(lower_bound, center - half_extent)
    upper = np.minimum(upper_bound, center + half_extent)
    # Floating-point roundoff must not invert a degenerate grid axis.
    upper = np.maximum(upper, lower)
    return lower.astype(np.float64), upper.astype(np.float64)


def eligible_backend_names(
    query_type: str,
    mode: str,
    *,
    registry: BackendCapabilityRegistry | None = None,
) -> list[str]:
    active_registry = registry or BackendCapabilityRegistry()
    eligible, _ = active_registry.eligibility(query_type, mode)
    return [capability.name for capability in eligible]


def run_measurement_request(
    request: MeasurementRequest,
    settings: MeasurementSettings,
    *,
    use_subprocess: bool,
    timeout_seconds: float | None,
) -> list[dict[str, Any]]:
    """Run a request directly or in fresh processes for per-repeat RSS isolation."""

    if not use_subprocess:
        return run_measurement_request_direct(request, settings)

    records: list[dict[str, Any]] = []
    for _ in range(request.repeats):
        # ru_maxrss is monotonic. Use a new worker for every raw measurement so
        # an earlier repeat cannot become this repeat's apparent memory peak.
        repeat_request = replace(request, repeats=1)
        repeat_records = _run_measurement_request_subprocess(
            repeat_request,
            settings,
            timeout_seconds=timeout_seconds,
        )
        for record in repeat_records:
            record["expected_repeats"] = request.repeats
        records.extend(repeat_records)
    return records


def _run_measurement_request_subprocess(
    request: MeasurementRequest,
    settings: MeasurementSettings,
    *,
    timeout_seconds: float | None,
) -> list[dict[str, Any]]:
    receiver: Any | None = None
    sender: Any | None = None
    process: Any | None = None
    try:
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_measurement_worker,
            args=(sender, request, settings),
        )
        process.start()
        sender.close()
        sender = None
    except Exception as exc:
        if sender is not None:
            sender.close()
        if receiver is not None:
            receiver.close()
        if process is not None:
            try:
                process.close()
            except (ValueError, OSError):
                pass
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            f"Failed to start measurement subprocess: {type(exc).__name__}: {exc}",
            memory_budget_bytes=settings.memory_budget_bytes,
        )

    assert receiver is not None and process is not None
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        try:
            process.close()
        except (ValueError, OSError):
            pass
        receiver.close()
        return _status_rows_for_unstarted_request(
            request,
            STATUS_TIMEOUT,
            f"Measurement exceeded timeout_seconds={timeout_seconds}",
            memory_budget_bytes=settings.memory_budget_bytes,
        )

    payload: Mapping[str, Any] | None = None
    receive_error: Exception | None = None
    try:
        if receiver.poll():
            payload = receiver.recv()
    except (EOFError, OSError) as exc:
        receive_error = exc
    finally:
        receiver.close()
    exit_code = process.exitcode
    try:
        process.close()
    except (ValueError, OSError):
        pass
    if receive_error is not None:
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            f"Measurement subprocess communication failed: {receive_error}",
            memory_budget_bytes=settings.memory_budget_bytes,
        )
    if payload is None:
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            f"Measurement subprocess exited with code {exit_code} without a result",
            memory_budget_bytes=settings.memory_budget_bytes,
        )
    if payload.get("kind") == "error":
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            str(payload.get("detail", "Unknown worker failure")),
            memory_budget_bytes=settings.memory_budget_bytes,
        )
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != request.repeats:
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            "Measurement subprocess returned an incomplete or invalid payload",
            memory_budget_bytes=settings.memory_budget_bytes,
        )
    return [dict(record) for record in records]


def _measurement_worker(
    sender: Any,
    request: MeasurementRequest,
    settings: MeasurementSettings,
) -> None:
    try:
        sender.send({
            "kind": "ok",
            "records": run_measurement_request_direct(request, settings),
        })
    except BaseException:  # pragma: no cover - parent reports worker failures
        sender.send({
            "kind": "error",
            "detail": traceback.format_exc(limit=10),
        })
    finally:
        sender.close()


def run_measurement_request_direct(
    request: MeasurementRequest,
    settings: MeasurementSettings,
) -> list[dict[str, Any]]:
    """Measure repeated calls in the current process; primarily test support."""

    try:
        data = materialize_workload(request.workload)
    except Exception as exc:
        return _status_rows_for_unstarted_request(
            request,
            STATUS_FAILED_EXECUTION,
            f"Failed to materialize deterministic workload: {exc}",
            memory_budget_bytes=settings.memory_budget_bytes,
        )

    records: list[dict[str, Any]] = []
    for repeat_index in range(request.repeats):
        records.append(
            _run_one_measurement(request, settings, data, repeat_index)
        )
    return records


def _run_one_measurement(
    request: MeasurementRequest,
    settings: MeasurementSettings,
    data: WorkloadData,
    repeat_index: int,
) -> dict[str, Any]:
    profile = CalibrationProfile(request.calibration_observations)
    engine = AdaptiveSpatialQueryEngine(mode=request.mode, calibration=profile)
    base = _base_record(request, data)
    base["repeat_index"] = repeat_index
    base["memory_budget_bytes"] = settings.memory_budget_bytes
    use_cache = request.cache_condition == WARM_CACHE
    primed_backends: list[str] = []
    execution: QueryExecutionResult | None = None

    try:
        if use_cache:
            primed_backends = _prime_all_eligible_backends(
                engine,
                request,
                data,
                repeat_index,
            )
        # Warm-up is intentionally outside the measured operation. For cold
        # requests it builds with use_cache=False, so it cannot turn the actual
        # invocation into a warm index-cache measurement.
        _invoke_engine(
            engine,
            request.workload,
            data,
            backend=request.backend_requested,
            use_cache=use_cache,
        )

        wall_clock_started = time.perf_counter()
        execution = _invoke_engine(
            engine,
            request.workload,
            data,
            backend=request.backend_requested,
            use_cache=use_cache,
        )
        end_to_end_wall_clock = time.perf_counter() - wall_clock_started
        peak_rss = peak_process_rss_bytes()
        verification = verify_execution_result(
            request.workload,
            data,
            execution,
            chunk_size=settings.verification_chunk_size,
            query_limit=settings.verification_query_limit,
        )
        record = _execution_record(
            base,
            request,
            execution,
            end_to_end_wall_clock,
            peak_rss,
            primed_backends,
            verification,
        )
        if (
            settings.memory_budget_bytes is not None
            and peak_rss is not None
            and peak_rss > settings.memory_budget_bytes
        ):
            record["status"] = STATUS_MEMORY_BUDGET_EXCEEDED
            record["failure_detail"] = (
                "Fresh-process RSS high-water mark exceeded the configured "
                "post-execution inclusion budget"
            )
            _clear_performance_values(record)
        return record
    except AssertionError as exc:
        record = _base_record(request, data)
        record.update({
            "repeat_index": repeat_index,
            "status": STATUS_FAILED_CORRECTNESS,
            "failure_detail": str(exc),
            "correctness_status": "FAIL",
            "primed_backends": primed_backends,
            "selected_backend": (
                None if execution is None else execution.selected_backend
            ),
            "peak_process_rss_bytes": peak_process_rss_bytes(),
            "memory_budget_bytes": settings.memory_budget_bytes,
        })
        return record
    except Exception as exc:
        record = _base_record(request, data)
        record.update({
            "repeat_index": repeat_index,
            "status": STATUS_FAILED_EXECUTION,
            "failure_detail": f"{type(exc).__name__}: {exc}",
            "correctness_status": "NOT_RUN",
            "primed_backends": primed_backends,
            "selected_backend": (
                None if execution is None else execution.selected_backend
            ),
            "peak_process_rss_bytes": peak_process_rss_bytes(),
            "memory_budget_bytes": settings.memory_budget_bytes,
        })
        return record


def _prime_all_eligible_backends(
    engine: AdaptiveSpatialQueryEngine,
    request: MeasurementRequest,
    data: WorkloadData,
    repeat_index: int,
) -> list[str]:
    backends = eligible_backend_names(
        request.workload.query_type,
        request.mode,
        registry=engine.registry,
    )
    rotation = _stable_seed(
        request.workload.seed,
        f"{request.policy}:{request.mode}:{request.cache_condition}:{repeat_index}",
    ) % len(backends)
    ordered = backends[rotation:] + backends[:rotation]
    for backend in ordered:
        _invoke_engine(
            engine,
            request.workload,
            data,
            backend=backend,
            use_cache=True,
        )
    return ordered


def _invoke_engine(
    engine: AdaptiveSpatialQueryEngine,
    workload: WorkloadSpec,
    data: WorkloadData,
    *,
    backend: str | None,
    use_cache: bool,
) -> QueryExecutionResult:
    if workload.query_type == NEAREST:
        assert data.query_points is not None
        return engine.nearest_neighbor(
            data.reference_points,
            data.query_points,
            backend=backend,
            use_cache=use_cache,
        )
    if workload.query_type == K_NEAREST:
        assert data.query_points is not None and workload.k is not None
        return engine.k_nearest_neighbors(
            data.reference_points,
            data.query_points,
            k=workload.k,
            backend=backend,
            use_cache=use_cache,
        )
    if workload.query_type == RADIUS:
        assert data.query_points is not None and data.radius is not None
        return engine.radius_search(
            data.reference_points,
            data.query_points,
            radius=data.radius,
            backend=backend,
            use_cache=use_cache,
        )
    if workload.query_type == RANGE:
        assert data.lower is not None and data.upper is not None
        return engine.bounding_box_range_search(
            data.reference_points,
            lower=data.lower,
            upper=data.upper,
            backend=backend,
            use_cache=use_cache,
        )
    raise ValueError(f"Unsupported benchmark query type: {workload.query_type}")


def _base_record(
    request: MeasurementRequest,
    data: WorkloadData | None,
) -> dict[str, Any]:
    eligible, rejected = BackendCapabilityRegistry().eligibility(
        request.workload.query_type,
        request.mode,
    )
    resolved = {} if data is None else data.resolved_parameters()
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "run_id": None,
        "phase": request.workload.phase,
        "workload_id": request.workload.workload_id,
        "distribution": request.workload.distribution,
        "query_type": request.workload.query_type,
        "reference_point_count": request.workload.reference_point_count,
        "query_point_count": request.workload.query_point_count,
        "k": request.workload.k,
        "radius": resolved.get("radius"),
        "range_lower": resolved.get("range_lower"),
        "range_upper": resolved.get("range_upper"),
        "result_regime": request.workload.result_regime,
        "radius_target_cardinality": request.workload.radius_target_cardinality,
        "range_selectivity_target": request.workload.range_selectivity_target,
        "seed": request.workload.seed,
        "policy": request.policy,
        "mode": request.mode,
        "cache_condition": request.cache_condition,
        "repeat_index": None,
        "expected_repeats": request.repeats,
        "execution_order": None,
        "backend_requested": request.backend_requested,
        "selected_backend": None,
        "eligible_backends": [capability.name for capability in eligible],
        "rejected_backends": rejected,
        "primed_backends": [],
        "calibration_profile_id": request.calibration_profile_id,
        "calibration_observation_count": len(request.calibration_observations),
        "calibration_status": None,
        "selection_reason": None,
        "index_reused": None,
        "status": STATUS_FAILED_EXECUTION,
        "failure_detail": None,
        "correctness_status": "NOT_RUN",
        "verification_scope": None,
        "verification_query_count": None,
        "verification_total_query_count": None,
        "reference_preparation_ms": None,
        "reference_validation_ms": None,
        "reference_statistics_ms": None,
        "fingerprint_generation_ms": None,
        "query_workload_analysis_ms": None,
        "cache_lookup_ms": None,
        "index_build_ms": None,
        "build_ms": None,
        "query_ms": None,
        "engine_total_ms": None,
        "end_to_end_wall_clock_ms": None,
        "workload_analysis_ms": None,
        "dispatch_ms": None,
        "fingerprint_cache_lookup_ms": None,
        "other_engine_overhead_ms": None,
        "throughput_operations_per_second": None,
        "result_cardinality_total": None,
        "result_cardinality_mean": None,
        "result_cardinality_p95": None,
        "result_cardinality_max": None,
        "peak_process_rss_bytes": None,
        "memory_budget_bytes": None,
        "actual_fastest_eligible_backend": None,
        "oracle_fixed_median_latency_ms": None,
        "oracle_status": None,
        "backend_selection_correct": None,
        "absolute_latency_regret_ms": None,
        "relative_latency_regret": None,
    }


def _execution_record(
    base: dict[str, Any],
    request: MeasurementRequest,
    execution: QueryExecutionResult,
    end_to_end_wall_clock: float,
    peak_rss: int | None,
    primed_backends: list[str],
    verification: VerificationResult,
) -> dict[str, Any]:
    record = dict(base)
    engine_overhead = max(
        0.0,
        execution.total_time - execution.build_time - execution.query_time,
    )
    classified_overhead = (
        execution.workload_analysis_time
        + execution.dispatch_time
        + execution.fingerprint_cache_lookup_time
    )
    other_overhead = max(0.0, engine_overhead - classified_overhead)
    cardinality = result_cardinality(execution, request.workload)
    operation_count = request.workload.query_point_count
    throughput = (
        operation_count / end_to_end_wall_clock
        if end_to_end_wall_clock > 0
        else None
    )
    record.update({
        "status": STATUS_PASS,
        "failure_detail": None,
        "correctness_status": STATUS_PASS,
        "verification_scope": verification.scope,
        "verification_query_count": verification.verified_query_count,
        "verification_total_query_count": verification.total_query_count,
        "selected_backend": execution.selected_backend,
        "primed_backends": primed_backends,
        "calibration_status": execution.calibration_status,
        "selection_reason": execution.selection_reason,
        "index_reused": execution.index_reused,
        "reference_preparation_ms": execution.reference_preparation_time * 1_000.0,
        "reference_validation_ms": execution.reference_validation_time * 1_000.0,
        "reference_statistics_ms": execution.reference_statistics_time * 1_000.0,
        "fingerprint_generation_ms": execution.fingerprint_generation_time * 1_000.0,
        "query_workload_analysis_ms": (
            execution.query_workload_analysis_time * 1_000.0
        ),
        "cache_lookup_ms": execution.cache_lookup_time * 1_000.0,
        "index_build_ms": execution.build_time * 1_000.0,
        "build_ms": execution.build_time * 1_000.0,
        "query_ms": execution.query_time * 1_000.0,
        "engine_total_ms": execution.total_time * 1_000.0,
        "end_to_end_wall_clock_ms": end_to_end_wall_clock * 1_000.0,
        "workload_analysis_ms": execution.workload_analysis_time * 1_000.0,
        "dispatch_ms": execution.dispatch_time * 1_000.0,
        "fingerprint_cache_lookup_ms": (
            execution.fingerprint_cache_lookup_time * 1_000.0
        ),
        "other_engine_overhead_ms": other_overhead * 1_000.0,
        "throughput_operations_per_second": throughput,
        "result_cardinality_total": cardinality["total"],
        "result_cardinality_mean": cardinality["mean"],
        "result_cardinality_p95": cardinality["p95"],
        "result_cardinality_max": cardinality["max"],
        "peak_process_rss_bytes": peak_rss,
    })
    if request.workload.phase == PHASE_CALIBRATION:
        record["_calibration_observation"] = asdict(
            CalibrationObservation.from_execution(execution)
        )
    return record


def _clear_performance_values(record: dict[str, Any]) -> None:
    for field_name in PERFORMANCE_FIELDS:
        record[field_name] = None


def _status_rows_for_unstarted_request(
    request: MeasurementRequest,
    status: str,
    detail: str,
    *,
    memory_budget_bytes: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for repeat_index in range(request.repeats):
        row = _base_record(request, None)
        row.update({
            "repeat_index": repeat_index,
            "status": status,
            "failure_detail": detail,
            "correctness_status": "NOT_RUN",
            "memory_budget_bytes": memory_budget_bytes,
        })
        rows.append(row)
    return rows


def peak_process_rss_bytes() -> int | None:
    """Return the current process's high-water RSS in bytes when available."""

    if sys.platform == "win32":
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError):  # pragma: no cover - platform fallback
        return None
    # macOS reports bytes. Linux and common BSD variants report KiB.
    return raw if sys.platform == "darwin" else raw * 1_024


def verify_execution_result(
    workload: WorkloadSpec,
    data: WorkloadData,
    execution: QueryExecutionResult,
    *,
    chunk_size: int,
    query_limit: int,
) -> VerificationResult:
    """Validate exact results without using a candidate backend as the oracle."""

    if workload.query_type == RANGE:
        assert data.lower is not None and data.upper is not None
        expected = chunked_range_reference(
            data.reference_points,
            data.lower,
            data.upper,
            chunk_size,
        )
        actual = np.asarray(execution.result["indices"], dtype=np.int64)
        np.testing.assert_array_equal(actual, expected)
        return VerificationResult(
            scope="independent_chunked_exact_all_range_results",
            verified_query_count=1,
            total_query_count=1,
        )

    assert data.query_points is not None
    total_queries = len(data.query_points)
    query_indices = verification_query_indices(
        total_queries,
        workload.reference_point_count,
        query_limit,
    )
    queries = data.query_points[query_indices]
    if workload.query_type == NEAREST:
        expected_distances, _ = chunked_knn_reference(
            data.reference_points,
            queries,
            1,
            chunk_size,
        )
        actual_distances = np.asarray(execution.result["distances"], dtype=float)
        actual_indices = np.asarray(execution.result["indices"], dtype=np.int64)
        _assert_nearest_or_knn_matches(
            data.reference_points,
            queries,
            actual_distances[query_indices].reshape(-1, 1),
            actual_indices[query_indices].reshape(-1, 1),
            expected_distances,
        )
    elif workload.query_type == K_NEAREST:
        assert workload.k is not None
        expected_distances, _ = chunked_knn_reference(
            data.reference_points,
            queries,
            workload.k,
            chunk_size,
        )
        actual_distances = np.asarray(execution.result["distances"], dtype=float)
        actual_indices = np.asarray(execution.result["indices"], dtype=np.int64)
        _assert_nearest_or_knn_matches(
            data.reference_points,
            queries,
            actual_distances[query_indices],
            actual_indices[query_indices],
            expected_distances,
        )
    elif workload.query_type == RADIUS:
        assert data.radius is not None
        result_lists = execution.result["indices"]
        for output_index, query in zip(query_indices, queries):
            expected = chunked_radius_reference(
                data.reference_points,
                query,
                data.radius,
                chunk_size,
            )
            actual = np.asarray(result_lists[int(output_index)], dtype=np.int64)
            np.testing.assert_array_equal(np.sort(actual), expected)
    else:
        raise ValueError(f"Unsupported verification query type: {workload.query_type}")

    scope = (
        "independent_chunked_exact_all_queries"
        if len(query_indices) == total_queries
        else (
            "independent_chunked_exact_query_sample:"
            f"{len(query_indices)}/{total_queries}"
        )
    )
    return VerificationResult(
        scope=scope,
        verified_query_count=len(query_indices),
        total_query_count=total_queries,
    )


def verification_query_indices(
    total_queries: int,
    reference_count: int,
    query_limit: int,
) -> np.ndarray:
    if total_queries <= 0:
        return np.empty(0, dtype=np.int64)
    if reference_count <= FULL_VALIDATION_REFERENCE_LIMIT:
        return np.arange(total_queries, dtype=np.int64)
    count = min(total_queries, query_limit)
    return np.unique(
        np.linspace(0, total_queries - 1, count, dtype=np.int64)
    )


def _assert_nearest_or_knn_matches(
    reference_points: np.ndarray,
    queries: np.ndarray,
    actual_distances: np.ndarray,
    actual_indices: np.ndarray,
    expected_distances: np.ndarray,
) -> None:
    if actual_distances.shape != expected_distances.shape:
        raise AssertionError(
            f"Distance shape mismatch: {actual_distances.shape} != {expected_distances.shape}"
        )
    if actual_indices.shape != expected_distances.shape:
        raise AssertionError(
            f"Index shape mismatch: {actual_indices.shape} != {expected_distances.shape}"
        )
    if np.any(actual_indices < 0) or np.any(actual_indices >= len(reference_points)):
        raise AssertionError("A nearest-neighbor result contains an invalid index")
    if any(len(np.unique(row)) != len(row) for row in actual_indices):
        raise AssertionError("A k-NN result contains duplicate indices")
    actual_geometry_distances = np.linalg.norm(
        reference_points[actual_indices] - queries[:, None, :],
        axis=2,
    )
    np.testing.assert_allclose(
        actual_distances,
        actual_geometry_distances,
        rtol=1e-10,
        atol=1e-10,
    )
    # Equal-distance ties may legally return different point IDs. Compare the
    # ordered distance multiset and each reported ID's own geometric distance.
    np.testing.assert_allclose(
        np.sort(actual_distances, axis=1),
        np.sort(expected_distances, axis=1),
        rtol=1e-10,
        atol=1e-10,
    )


def chunked_knn_reference(
    reference_points: np.ndarray,
    queries: np.ndarray,
    k: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded-memory exact KNN oracle with deterministic index tie ordering."""

    if not 1 <= k <= len(reference_points):
        raise ValueError("Invalid reference k")
    distances = np.empty((len(queries), k), dtype=np.float64)
    indices = np.empty((len(queries), k), dtype=np.int64)
    for query_index, query in enumerate(queries):
        best_distances = np.full(k, np.inf, dtype=np.float64)
        best_indices = np.full(k, -1, dtype=np.int64)
        for start in range(0, len(reference_points), chunk_size):
            stop = min(start + chunk_size, len(reference_points))
            block = reference_points[start:stop]
            squared = np.einsum("ij,ij->i", block - query, block - query)
            take = min(k, len(squared))
            local = np.argpartition(squared, take - 1)[:take]
            candidate_distances = np.concatenate((
                best_distances,
                squared[local],
            ))
            candidate_indices = np.concatenate((
                best_indices,
                start + local.astype(np.int64),
            ))
            order = np.lexsort((candidate_indices, candidate_distances))[:k]
            best_distances = candidate_distances[order]
            best_indices = candidate_indices[order]
        distances[query_index] = np.sqrt(best_distances)
        indices[query_index] = best_indices
    return distances, indices


def chunked_radius_reference(
    reference_points: np.ndarray,
    query: np.ndarray,
    radius: float,
    chunk_size: int,
) -> np.ndarray:
    matches: list[np.ndarray] = []
    radius_squared = radius * radius
    for start in range(0, len(reference_points), chunk_size):
        stop = min(start + chunk_size, len(reference_points))
        block = reference_points[start:stop]
        squared = np.einsum("ij,ij->i", block - query, block - query)
        local = np.flatnonzero(squared <= radius_squared)
        if len(local):
            matches.append(start + local.astype(np.int64))
    if not matches:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(matches)


def chunked_range_reference(
    reference_points: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    matches: list[np.ndarray] = []
    for start in range(0, len(reference_points), chunk_size):
        stop = min(start + chunk_size, len(reference_points))
        block = reference_points[start:stop]
        local = np.flatnonzero(np.all(
            (block >= lower) & (block <= upper),
            axis=1,
        ))
        if len(local):
            matches.append(start + local.astype(np.int64))
    if not matches:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(matches)


def result_cardinality(
    execution: QueryExecutionResult,
    workload: WorkloadSpec,
) -> dict[str, float | int]:
    if workload.query_type == NEAREST:
        counts = np.ones(len(execution.result["indices"]), dtype=np.int64)
    elif workload.query_type == K_NEAREST:
        indices = np.asarray(execution.result["indices"])
        counts = np.full(len(indices), indices.shape[1], dtype=np.int64)
    elif workload.query_type == RADIUS:
        counts = np.asarray(
            [len(ids) for ids in execution.result["indices"]],
            dtype=np.int64,
        )
    elif workload.query_type == RANGE:
        counts = np.asarray([len(execution.result["indices"])], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported cardinality query type: {workload.query_type}")
    return {
        "total": int(counts.sum()),
        "mean": float(counts.mean()) if len(counts) else 0.0,
        "p95": float(np.percentile(counts, 95)) if len(counts) else 0.0,
        "max": int(counts.max()) if len(counts) else 0,
    }


def apply_oracle_metrics(rows: list[dict[str, Any]]) -> None:
    """Attach oracle and regret fields without fabricating incomplete baselines."""

    baselines: dict[tuple[str, str, str], dict[str, float]] = {}
    baseline_status: dict[tuple[str, str, str], str] = {}
    grouped_fixed: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if (
            row["phase"] == PHASE_EVALUATION
            and row["policy"] == POLICY_FIXED
        ):
            grouped_fixed[_oracle_group_key(row)].append(row)

    for key, fixed_rows in grouped_fixed.items():
        expected_backends = set(fixed_rows[0]["eligible_backends"])
        median_by_backend: dict[str, float] = {}
        complete = True
        for backend in expected_backends:
            candidates = [
                row for row in fixed_rows
                if row["backend_requested"] == backend
            ]
            expected_repeats = candidates[0]["expected_repeats"] if candidates else 0
            passed = [
                row for row in candidates
                if row["status"] == STATUS_PASS
                and row["end_to_end_wall_clock_ms"] is not None
            ]
            if len(candidates) != expected_repeats or len(passed) != expected_repeats:
                complete = False
                continue
            median_by_backend[backend] = median(
                [float(row["end_to_end_wall_clock_ms"]) for row in passed]
            )
        if complete and set(median_by_backend) == expected_backends:
            baselines[key] = median_by_backend
            baseline_status[key] = "AVAILABLE"
        else:
            baseline_status[key] = STATUS_NO_COMPARABLE_BASELINE

    for row in rows:
        if row["phase"] != PHASE_EVALUATION:
            continue
        key = _oracle_group_key(row)
        status = baseline_status.get(key, STATUS_NO_COMPARABLE_BASELINE)
        row["oracle_status"] = status
        if status != "AVAILABLE":
            continue
        candidates = baselines[key]
        oracle_backend = min(candidates, key=lambda name: (candidates[name], name))
        oracle_latency = candidates[oracle_backend]
        row["actual_fastest_eligible_backend"] = oracle_backend
        row["oracle_fixed_median_latency_ms"] = oracle_latency
        if row["status"] != STATUS_PASS:
            continue
        latency = row["end_to_end_wall_clock_ms"]
        if latency is None:
            continue
        regret = max(0.0, float(latency) - oracle_latency)
        row["absolute_latency_regret_ms"] = regret
        row["relative_latency_regret"] = (
            regret / oracle_latency if oracle_latency > 0 else None
        )
        if row["policy"] in {
            POLICY_UNCALIBRATED,
            POLICY_CALIBRATED,
            POLICY_CUSTOM_ONLY,
        }:
            row["backend_selection_correct"] = (
                row["selected_backend"] == oracle_backend
            )


def _oracle_group_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(row["workload_id"]),
        str(row["mode"]),
        str(row["cache_condition"]),
    )


def summarize_measurements(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["phase"],
            row["workload_id"],
            row["policy"],
            row["mode"],
            row["cache_condition"],
            row["backend_requested"],
        )
        grouped[key].append(row)

    summaries: list[dict[str, Any]] = []
    for group_rows in grouped.values():
        first = group_rows[0]
        passed = [row for row in group_rows if row["status"] == STATUS_PASS]
        expected = int(first["expected_repeats"])
        successful = len(passed)
        failures = Counter(
            str(row["status"])
            for row in group_rows
            if row["status"] != STATUS_PASS
        )
        status = (
            STATUS_PASS
            if successful == expected and len(group_rows) == expected
            else (
                STATUS_PARTIAL_FAILURE
                if successful
                else next(iter(failures), STATUS_FAILED_EXECUTION)
            )
        )
        selected = Counter(
            str(row["selected_backend"])
            for row in passed
            if row["selected_backend"] is not None
        )
        summary = {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "phase": first["phase"],
            "workload_id": first["workload_id"],
            "distribution": first["distribution"],
            "query_type": first["query_type"],
            "reference_point_count": first["reference_point_count"],
            "query_point_count": first["query_point_count"],
            "k": first["k"],
            "radius": first["radius"],
            "result_regime": first["result_regime"],
            "policy": first["policy"],
            "mode": first["mode"],
            "cache_condition": first["cache_condition"],
            "backend_requested": first["backend_requested"],
            "selected_backend_mode": _counter_mode(selected),
            "selected_backend_counts": dict(sorted(selected.items())),
            "status": status,
            "successful_repeats": successful,
            "expected_repeats": expected,
            "failure_status_counts": dict(sorted(failures.items())),
            "build_median_ms": None,
            "query_median_ms": None,
            "engine_total_median_ms": None,
            "end_to_end_median_ms": None,
            "end_to_end_p95_ms": None,
            "throughput_median_operations_per_second": None,
            "result_cardinality_median": None,
            "peak_process_rss_bytes_max": None,
            "actual_fastest_eligible_backend": first.get(
                "actual_fastest_eligible_backend"
            ),
            "oracle_fixed_median_latency_ms": first.get(
                "oracle_fixed_median_latency_ms"
            ),
            "oracle_status": first.get("oracle_status"),
            "backend_selection_accuracy": None,
            "absolute_latency_regret_median_ms": None,
            "relative_latency_regret_median": None,
        }
        # A summary group only gets performance aggregates if every requested
        # repeat is valid. Failed or unrun conditions never receive invented
        # aggregate timings.
        if status == STATUS_PASS:
            summary.update({
                "build_median_ms": median_values(passed, "build_ms"),
                "query_median_ms": median_values(passed, "query_ms"),
                "engine_total_median_ms": median_values(passed, "engine_total_ms"),
                "end_to_end_median_ms": median_values(
                    passed,
                    "end_to_end_wall_clock_ms",
                ),
                "end_to_end_p95_ms": percentile_values(
                    passed,
                    "end_to_end_wall_clock_ms",
                    95,
                ),
                "throughput_median_operations_per_second": median_values(
                    passed,
                    "throughput_operations_per_second",
                ),
                "result_cardinality_median": median_values(
                    passed,
                    "result_cardinality_total",
                ),
                "peak_process_rss_bytes_max": _max_value(
                    passed,
                    "peak_process_rss_bytes",
                ),
                "backend_selection_accuracy": _mean_bool(
                    passed,
                    "backend_selection_correct",
                ),
                "absolute_latency_regret_median_ms": median_values(
                    passed,
                    "absolute_latency_regret_ms",
                ),
                "relative_latency_regret_median": median_values(
                    passed,
                    "relative_latency_regret",
                ),
            })
        summaries.append(summary)
    return sorted(
        summaries,
        key=lambda row: (
            str(row["phase"]),
            str(row["workload_id"]),
            str(row["mode"]),
            str(row["cache_condition"]),
            str(row["policy"]),
            str(row["backend_requested"]),
        ),
    )


def make_policy_comparison_rows(
    summary_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    oracle_seen: set[tuple[str, str, str]] = set()
    for summary in summary_rows:
        if summary["phase"] != PHASE_EVALUATION:
            continue
        rows.append({
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "measurement_source": "measured",
            "workload_id": summary["workload_id"],
            "distribution": summary["distribution"],
            "query_type": summary["query_type"],
            "reference_point_count": summary["reference_point_count"],
            "query_point_count": summary["query_point_count"],
            "k": summary["k"],
            "radius": summary["radius"],
            "result_regime": summary["result_regime"],
            "policy": summary["policy"],
            "mode": summary["mode"],
            "cache_condition": summary["cache_condition"],
            "backend_requested": summary["backend_requested"],
            "selected_backend_mode": summary["selected_backend_mode"],
            "status": summary["status"],
            "successful_repeats": summary["successful_repeats"],
            "expected_repeats": summary["expected_repeats"],
            "end_to_end_median_ms": summary["end_to_end_median_ms"],
            "end_to_end_p95_ms": summary["end_to_end_p95_ms"],
            "actual_fastest_eligible_backend": summary[
                "actual_fastest_eligible_backend"
            ],
            "oracle_fixed_median_latency_ms": summary[
                "oracle_fixed_median_latency_ms"
            ],
            "oracle_status": summary["oracle_status"],
            "backend_selection_accuracy": summary["backend_selection_accuracy"],
            "absolute_latency_regret_median_ms": summary[
                "absolute_latency_regret_median_ms"
            ],
            "relative_latency_regret_median": summary[
                "relative_latency_regret_median"
            ],
        })
        oracle_key = (
            str(summary["workload_id"]),
            str(summary["mode"]),
            str(summary["cache_condition"]),
        )
        if oracle_key in oracle_seen:
            continue
        oracle_seen.add(oracle_key)
        available = summary["oracle_status"] == "AVAILABLE"
        rows.append({
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "measurement_source": "derived_from_measured_fixed_medians",
            "workload_id": summary["workload_id"],
            "distribution": summary["distribution"],
            "query_type": summary["query_type"],
            "reference_point_count": summary["reference_point_count"],
            "query_point_count": summary["query_point_count"],
            "k": summary["k"],
            "radius": summary["radius"],
            "result_regime": summary["result_regime"],
            "policy": POLICY_ORACLE,
            "mode": summary["mode"],
            "cache_condition": summary["cache_condition"],
            "backend_requested": summary["actual_fastest_eligible_backend"],
            "selected_backend_mode": summary["actual_fastest_eligible_backend"],
            "status": STATUS_PASS if available else STATUS_NO_COMPARABLE_BASELINE,
            "successful_repeats": None,
            "expected_repeats": None,
            "end_to_end_median_ms": (
                summary["oracle_fixed_median_latency_ms"] if available else None
            ),
            "end_to_end_p95_ms": None,
            "actual_fastest_eligible_backend": summary[
                "actual_fastest_eligible_backend"
            ],
            "oracle_fixed_median_latency_ms": summary[
                "oracle_fixed_median_latency_ms"
            ],
            "oracle_status": summary["oracle_status"],
            "backend_selection_accuracy": 1.0 if available else None,
            "absolute_latency_regret_median_ms": 0.0 if available else None,
            "relative_latency_regret_median": 0.0 if available else None,
        })
    return sorted(
        rows,
        key=lambda row: (
            str(row["workload_id"]),
            str(row["mode"]),
            str(row["cache_condition"]),
            str(row["policy"]),
            str(row["backend_requested"]),
        ),
    )


def make_backend_selection_rows(
    raw_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    adaptive_policies = {
        POLICY_UNCALIBRATED,
        POLICY_CALIBRATED,
        POLICY_CUSTOM_ONLY,
    }
    groups: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        if (
            row["phase"] == PHASE_EVALUATION
            and row["policy"] in adaptive_policies
        ):
            groups[(
                str(row["workload_id"]),
                str(row["query_type"]),
                str(row["policy"]),
                str(row["mode"]),
                str(row["cache_condition"]),
            )].append(row)
    summary: list[dict[str, Any]] = []
    for key, rows in groups.items():
        passed = [row for row in rows if row["status"] == STATUS_PASS]
        total = len(passed)
        expected = int(rows[0]["expected_repeats"])
        failures = Counter(
            str(row["status"])
            for row in rows
            if row["status"] != STATUS_PASS
        )
        group_status = (
            STATUS_PASS
            if total == expected and len(rows) == expected
            else (
                STATUS_PARTIAL_FAILURE
                if total
                else next(iter(failures), STATUS_FAILED_EXECUTION)
            )
        )
        selected = Counter(
            str(row["selected_backend"])
            for row in passed
            if row["selected_backend"] is not None
        )
        first = rows[0]
        selected_items: list[tuple[str | None, int]] = (
            sorted(selected.items()) if selected else [(None, 0)]
        )
        for backend, count in selected_items:
            selected_rows = [
                row for row in passed
                if row["selected_backend"] == backend
            ]
            comparable = [
                row for row in selected_rows
                if row["actual_fastest_eligible_backend"] is not None
            ]
            correct = sum(
                row["selected_backend"] == row["actual_fastest_eligible_backend"]
                for row in comparable
            )
            summary.append({
                "schema_version": BENCHMARK_SCHEMA_VERSION,
                "workload_id": key[0],
                "query_type": key[1],
                "policy": key[2],
                "mode": key[3],
                "cache_condition": key[4],
                "selected_backend": backend,
                "selection_count": count,
                "successful_repeats": total,
                "expected_repeats": expected,
                "failure_status_counts": dict(sorted(failures.items())),
                "selection_frequency": count / total if total else None,
                "actual_fastest_eligible_backend": first.get(
                    "actual_fastest_eligible_backend"
                ),
                "oracle_status": first.get("oracle_status"),
                "correct_selection_count": correct,
                "backend_selection_accuracy": (
                    correct / len(comparable) if comparable else None
                ),
                "status": group_status,
                "rejection_reason": None,
            })
    return summary


def median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def median_values(rows: Sequence[Mapping[str, Any]], field_name: str) -> float | None:
    values = [
        float(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return median(values) if values else None


def percentile_values(
    rows: Sequence[Mapping[str, Any]],
    field_name: str,
    percentile: float,
) -> float | None:
    values = [
        float(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return float(np.percentile(values, percentile)) if values else None


def _max_value(rows: Sequence[Mapping[str, Any]], field_name: str) -> int | None:
    values = [
        int(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return max(values) if values else None


def _mean_bool(rows: Sequence[Mapping[str, Any]], field_name: str) -> float | None:
    values = [
        bool(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return float(np.mean(values)) if values else None


def _counter_mode(values: Counter[str]) -> str | None:
    if not values:
        return None
    return min(values, key=lambda value: (-values[value], value))


def build_workload_manifest(
    config: BenchmarkConfig,
    workloads: Sequence[WorkloadSpec],
    calibration_profile: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "seed": config.seed,
        "run_mode": config.run_mode,
        "effective_repeats": config.effective_repeats(),
        "workloads": [workload.to_dict() for workload in workloads],
        "calibration_workload_ids": [
            workload.workload_id
            for workload in workloads
            if workload.phase == PHASE_CALIBRATION
        ],
        "evaluation_workload_ids": [
            workload.workload_id
            for workload in workloads
            if workload.phase == PHASE_EVALUATION
        ],
        "matrix_design": {
            "selection": (
                "Representative matrix, not a Cartesian product. It covers the "
                "four distributions, 1K/10K/100K standard reference scales, "
                "and adds selected 1M workloads only in large-scale mode."
            ),
            "query_families": {
                "nearest_neighbor": "1-NN point batches",
                "k_nearest_neighbors": "k=5, 10, and 32 in standard/large-scale",
                "radius_search": "sparse, medium, and dense target cardinalities",
                "bounding_box_range_search": "single API-supported box with varying selectivity",
            },
            "tie_fixture": (
                "The first two reference points are duplicated and the first point "
                "query is exact, so nearest/k-NN correctness accepts equal-distance "
                "ties by distances rather than forcing one point ID."
            ),
            "excluded_query_types": {
                "tumor_to_vessel_distance_analysis": (
                    "EDT and tumor-to-vessel methods are intentionally excluded from "
                    "this point-cloud benchmark and remain for their dedicated study."
                ),
            },
            "calibration_evaluation_separation": calibration_profile[
                "separation_guarantee"
            ],
        },
        "cache_fairness": {
            "cold": (
                "Fresh engine instance, use_cache=False, and a non-measured warm-up "
                "that cannot populate the index cache."
            ),
            "warm": (
                "Fresh engine instance per repeat; every capability-eligible backend "
                "is primed before warm-up and the measured operation."
            ),
        },
        "policy_definitions": {
            POLICY_FIXED: "Forced eligible backend; used to establish measured baselines.",
            POLICY_UNCALIBRATED: (
                "Unrestricted adaptive selector with no calibration observations."
            ),
            POLICY_CALIBRATED: (
                "Unrestricted adaptive selector using frozen calibration-only observations."
            ),
            POLICY_CUSTOM_ONLY: (
                "Adaptive selector restricted to custom implementations and using its "
                "separate custom-only calibration-only profile."
            ),
            POLICY_ORACLE: (
                "Derived from the lowest measured median among complete eligible fixed "
                "baselines; never independently executed."
            ),
        },
        "validation_scope": {
            "method": "independent chunked exact NumPy scan",
            "full_reference_limit": FULL_VALIDATION_REFERENCE_LIMIT,
            "large_reference_query_limit": config.verification_query_limit,
            "chunk_size": config.verification_chunk_size,
            "note": (
                "For reference clouds over the full-reference limit, a deterministic "
                "query sample is validated exactly. This bounds 1M brute-force oracle "
                "memory and is recorded per raw row."
            ),
        },
    }


def collect_environment(repository_root: Path | None) -> dict[str, Any]:
    root = find_repository_root(repository_root)
    commit = None
    dirty = None
    if root is not None:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            dirty = bool(subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip())
        except (OSError, subprocess.SubprocessError):
            commit = None
            dirty = None
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "git_commit": commit,
        "git_worktree_dirty": dirty,
        "peak_rss_method": (
            "fresh spawned subprocess per raw repeat "
            "Windows peak working set in bytes or Unix ru_maxrss "
            "(bytes on macOS, KiB converted elsewhere)"
        ),
    }


def find_repository_root(start: Path | None) -> Path | None:
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def build_run_summary(
    config: BenchmarkConfig,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    raw_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    raw_status_counts = Counter(str(row["status"]) for row in raw_rows)
    summary_status_counts = Counter(str(row["status"]) for row in summary_rows)
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "configuration": {
            "run_mode": config.run_mode,
            "seed": config.seed,
            "repeats": config.effective_repeats(),
            "timeout_seconds": config.timeout_seconds,
            "use_subprocess_peak_rss": config.use_subprocess_peak_rss,
            "memory_budget_bytes": config.memory_budget_bytes,
        },
        "measurement_definitions": {
            "reference_preparation_ms": (
                "Preparation work performed inside the measured call. Legacy ndarray "
                "calls report zero because they do not create PreparedPointCloud objects."
            ),
            "reference_validation_ms": "Reference-array validation inside engine_total_ms.",
            "reference_statistics_ms": (
                "Reference bounding-box, extent, volume, and density calculation "
                "inside engine_total_ms."
            ),
            "fingerprint_generation_ms": (
                "Single content-fingerprint calculation inside the legacy call; zero "
                "for prepared execution because it happened during preparation."
            ),
            "query_workload_analysis_ms": (
                "Query-specific WorkloadCharacteristics calculation inside engine_total_ms."
            ),
            "cache_lookup_ms": "Index-cache probes inside engine_total_ms.",
            "index_build_ms": "Alias of build_ms for the explicit timing taxonomy.",
            "build_ms": "Adaptive engine index construction only; zero on cache reuse.",
            "query_ms": "Backend query dispatch and computation only.",
            "engine_total_ms": (
                "Adaptive engine operation from validation through selection, cache "
                "inspection, index build/reuse, and query completion."
            ),
            "end_to_end_wall_clock_ms": (
                "Wall-clock around the measured public engine call; excludes workload "
                "generation, cache priming, warm-up, correctness validation, process "
                "launch, and artifact serialization."
            ),
            "workload_analysis_ms": (
                "Legacy-compatible workload-analysis roll-up inside engine_total_ms. "
                "For ndarray calls it includes reference-statistics derivation plus "
                "query-specific analysis; for prepared calls it is query-specific only "
                "because reference statistics were paid at preparation."
            ),
            "dispatch_ms": "Capability/plan and selector dispatch inside engine_total_ms.",
            "fingerprint_cache_lookup_ms": (
                "Content fingerprint generation and cache probes for eligible plans; "
                "included in end-to-end timing for warm-cache adaptive calls."
            ),
            "peak_process_rss_bytes": (
                "Process high-water memory after the call (shared across repeats in in-process mode). "
                "It includes materialized points and warm-cache priming of every "
                "eligible backend, but excludes independent correctness validation."
            ),
            "p95": "numpy.percentile with its installed NumPy default interpolation.",
            "throughput_operations_per_second": (
                "Point-query batch size or one range-box operation divided by measured "
                "end-to-end wall-clock latency."
            ),
            "oracle": (
                "Derived only when every eligible fixed backend completed all repeats "
                "for the same workload, policy mode, and cache condition."
            ),
            "timing_overlap_note": (
                "workload_analysis_ms is a backwards-compatible roll-up and includes "
                "reference_statistics_ms for legacy calls; fingerprint_cache_lookup_ms "
                "is the roll-up of fingerprint_generation_ms plus cache_lookup_ms. "
                "Do not add roll-ups to their component fields."
            ),
        },
        "raw_measurement_status_counts": dict(sorted(raw_status_counts.items())),
        "summary_status_counts": dict(sorted(summary_status_counts.items())),
        "raw_measurement_count": len(raw_rows),
        "summary_row_count": len(summary_rows),
    }


def write_artifacts(
    output_dir: Path,
    result: BenchmarkRunResult,
) -> dict[str, Path]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Benchmark output directory must be new or empty: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "benchmark_raw_measurements.csv": output_dir / "benchmark_raw_measurements.csv",
        "benchmark_summary.csv": output_dir / "benchmark_summary.csv",
        "adaptive_policy_comparison.csv": output_dir / "adaptive_policy_comparison.csv",
        "backend_selection_summary.csv": output_dir / "backend_selection_summary.csv",
        "workload_manifest.json": output_dir / "workload_manifest.json",
        "calibration_profile.json": output_dir / "calibration_profile.json",
        "benchmark_environment.json": output_dir / "benchmark_environment.json",
        "benchmark_run_summary.json": output_dir / "benchmark_run_summary.json",
    }
    write_csv(paths["benchmark_raw_measurements.csv"], result.raw_rows, RAW_FIELDS)
    write_csv(paths["benchmark_summary.csv"], result.summary_rows, SUMMARY_FIELDS)
    write_csv(
        paths["adaptive_policy_comparison.csv"],
        result.policy_comparison_rows,
        POLICY_COMPARISON_FIELDS,
    )
    write_csv(
        paths["backend_selection_summary.csv"],
        result.backend_selection_rows,
        BACKEND_SELECTION_FIELDS,
    )
    write_json(paths["workload_manifest.json"], result.workload_manifest)
    write_json(paths["calibration_profile.json"], result.calibration_profile)
    write_json(paths["benchmark_environment.json"], result.environment)
    write_json(paths["benchmark_run_summary.json"], result.run_summary)
    return paths


def write_csv(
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


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _deterministic_permutation(
    requests: Sequence[MeasurementRequest],
    *,
    seed: int,
) -> list[MeasurementRequest]:
    indices = np.random.default_rng(seed).permutation(len(requests))
    return [requests[int(index)] for index in indices]


def _stable_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _make_run_id(seed: int, started_at: datetime) -> str:
    return (
        f"multi-query-{started_at.strftime('%Y%m%dT%H%M%SZ')}-"
        f"seed{seed}"
    )


def _assert_workload_separation(
    calibration: Sequence[WorkloadSpec],
    evaluation: Sequence[WorkloadSpec],
) -> None:
    calibration_ids = {workload.workload_id for workload in calibration}
    evaluation_ids = {workload.workload_id for workload in evaluation}
    overlap = calibration_ids & evaluation_ids
    if overlap:
        raise ValueError(
            f"Calibration and evaluation workload IDs overlap: {sorted(overlap)}"
        )
    calibration_seeds = {workload.seed for workload in calibration}
    evaluation_seeds = {workload.seed for workload in evaluation}
    if calibration_seeds & evaluation_seeds:
        raise ValueError("Calibration and evaluation workload seeds must be distinct")
