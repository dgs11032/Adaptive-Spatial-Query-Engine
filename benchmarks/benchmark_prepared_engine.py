#!/usr/bin/env python3
"""Compare legacy ndarray and PreparedPointCloud spatial-query execution."""

from __future__ import annotations

import argparse
import json
import sys

from datetime import datetime, timezone
from pathlib import Path

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    UNRESTRICTED,
    CalibrationObservation,
)
from spatial_engine.benchmarking import (
    LARGE_SCALE,
    QUICK,
    STANDARD,
)
from spatial_engine.prepared_benchmarking import (
    PreparedBenchmarkConfig,
    PreparedBenchmarkRunner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare legacy ndarray execution with first-use and repeated-reuse "
            "PreparedPointCloud execution on deterministic point-query workloads."
        )
    )
    parser.add_argument(
        "--mode",
        choices=[QUICK, STANDARD, LARGE_SCALE],
        default=QUICK,
        help="Representative workload matrix: quick, standard, or selected 1M cases.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "New or empty output directory. Defaults under the ignored "
            "benchmark_runs/ directory."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261217,
        help="Deterministic workload and repeated-query seed.",
    )
    parser.add_argument(
        "--engine-mode",
        choices=[UNRESTRICTED, CUSTOM_ONLY],
        default=UNRESTRICTED,
        help="Capability policy shared by every comparison path.",
    )
    parser.add_argument(
        "--forced-backends",
        choices=["representative", "all"],
        default="representative",
        help=(
            "Run one representative forced backend per workload, or all eligible "
            "forced backends. Adaptive-policy rows are always recorded separately."
        ),
    )
    parser.add_argument(
        "--repeated-query-counts",
        default="1,5,20,100",
        help=(
            "Comma-separated positive request-series lengths. The default covers "
            "1, 5, 20, and 100 without a Cartesian workload expansion."
        ),
    )
    parser.add_argument(
        "--cache-capacity",
        type=int,
        default=None,
        help="Optional non-negative LRU index-cache entry capacity.",
    )
    parser.add_argument(
        "--calibration-observations",
        type=Path,
        default=None,
        help=(
            "Optional JSON file containing a list of CalibrationObservation objects, "
            "or an object with an observations list. The identical frozen profile is "
            "used by all comparison paths."
        ),
    )
    return parser.parse_args()


def parse_repeated_query_counts(value: str) -> tuple[int, ...]:
    try:
        counts = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError("--repeated-query-counts must be comma-separated integers") from exc
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("--repeated-query-counts must contain positive integers")
    return counts


def load_calibration_observations(path: Path | None) -> tuple[CalibrationObservation, ...]:
    if path is None:
        return ()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("observations")
    if not isinstance(payload, list):
        raise ValueError(
            "--calibration-observations must contain a list or an observations list"
        )
    observations = []
    for value in payload:
        if not isinstance(value, dict):
            raise ValueError("Calibration observations must be JSON objects")
        normalized = dict(value)
        for field in ("spatial_extent", "range_extent", "range_center"):
            if normalized.get(field) is not None:
                normalized[field] = tuple(float(item) for item in normalized[field])
        observations.append(CalibrationObservation(**normalized))
    return tuple(observations)


def default_output_dir(mode: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(__file__).resolve().parents[1]
        / "benchmark_runs"
        / f"prepared-engine-{mode}-{timestamp}"
    )


def main() -> int:
    args = parse_args()
    try:
        repeated_counts = parse_repeated_query_counts(args.repeated_query_counts)
        observations = load_calibration_observations(args.calibration_observations)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.cache_capacity is not None and args.cache_capacity < 0:
        raise SystemExit("--cache-capacity must be non-negative")

    output_dir = args.out_dir or default_output_dir(args.mode)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"--out-dir must be a new or empty directory: {output_dir}"
        )
    config = PreparedBenchmarkConfig(
        run_mode=args.mode,
        seed=args.seed,
        engine_mode=args.engine_mode,
        repeated_query_counts=repeated_counts,
        forced_backend_scope=args.forced_backends,
        cache_capacity=args.cache_capacity,
        calibration_observations=observations,
    )
    print(
        f"Running {args.mode} prepared-engine benchmark into {output_dir}",
        flush=True,
    )
    result = PreparedBenchmarkRunner(config).run(output_dir)
    print(
        "Raw measurement statuses:",
        result.run_summary["raw_measurement_status_counts"],
        flush=True,
    )
    print("Artifacts:", flush=True)
    for name, path in result.artifacts.items():
        print(f"  {name}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
