#!/usr/bin/env python3
"""Run the independent amortized backend-selection benchmark."""

from __future__ import annotations

import argparse
import sys

from datetime import datetime, timezone
from pathlib import Path

from spatial_engine.adaptive_engine import CUSTOM_ONLY, UNRESTRICTED
from spatial_engine.amortized_benchmarking import (
    BASELINE_VARIANT,
    BENCHMARK_VARIANTS,
    COVERAGE_OPTIMIZED_VARIANT,
    AmortizedSeriesBenchmarkConfig,
    AmortizedSeriesBenchmarkRunner,
)
from spatial_engine.benchmarking import LARGE_SCALE, QUICK, STANDARD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed, existing adaptive, prepared, and opt-in amortized "
            "backend policies on controlled deterministic request series."
        )
    )
    parser.add_argument(
        "--mode",
        choices=[QUICK, STANDARD, LARGE_SCALE],
        default=QUICK,
        help="Workload matrix: quick smoke, standard, or selected 1M extension.",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(BENCHMARK_VARIANTS),
        default=BASELINE_VARIANT,
        help=(
            "baseline preserves the existing matrix; coverage-optimized uses "
            "separate baseline/grid calibration and held-out evaluation workloads."
        ),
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
        default=20261218,
        help="Deterministic seed for workloads and execution-order permutation.",
    )
    parser.add_argument(
        "--engine-mode",
        choices=[UNRESTRICTED, CUSTOM_ONLY],
        default=UNRESTRICTED,
        help="Capability policy shared by all fixed and adaptive comparisons.",
    )
    parser.add_argument(
        "--series-lengths",
        default="1,5,20,100",
        help=(
            "Comma-separated positive series lengths. Each evaluation workload is "
            "crossed with every supplied length."
        ),
    )
    parser.add_argument(
        "--measurement-repeats",
        type=int,
        default=None,
        help="Independent fresh-engine repeats per policy/path series.",
    )
    parser.add_argument(
        "--calibration-repeats",
        type=int,
        default=None,
        help="Independent cold/reused calibration pairs per backend/workload/path.",
    )
    parser.add_argument(
        "--cache-capacity",
        type=int,
        default=None,
        help="Optional non-negative LRU index-cache capacity for evaluation paths.",
    )
    return parser.parse_args()


def parse_series_lengths(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(
            int(item.strip())
            for item in value.split(",")
            if item.strip()
        )
    except ValueError as exc:
        raise ValueError("--series-lengths must contain comma-separated integers") from exc
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("--series-lengths must contain positive integers")
    return lengths


def default_output_dir(mode: str, variant: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_prefix = (
        "amortized-coverage-optimized"
        if variant == COVERAGE_OPTIMIZED_VARIANT
        else "amortized-series"
    )
    return (
        Path(__file__).resolve().parents[1]
        / "benchmark_runs"
        / f"{run_prefix}-{mode}-{timestamp}"
    )


def main() -> int:
    args = parse_args()
    try:
        series_lengths = parse_series_lengths(args.series_lengths)
        config = AmortizedSeriesBenchmarkConfig(
            run_mode=args.mode,
            benchmark_variant=args.variant,
            seed=args.seed,
            engine_mode=args.engine_mode,
            series_lengths=series_lengths,
            measurement_repeats=args.measurement_repeats,
            calibration_repeats=args.calibration_repeats,
            cache_capacity=args.cache_capacity,
        )
        config.validate()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output_dir = args.out_dir or default_output_dir(args.mode, args.variant)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"--out-dir must be a new or empty directory: {output_dir}"
        )
    print(
        f"Running {args.variant} {args.mode} amortized-series benchmark into "
        f"{output_dir}",
        flush=True,
    )
    result = AmortizedSeriesBenchmarkRunner(config).run(output_dir)
    print(
        "Calibration statuses:",
        result.run_summary["calibration_status_counts"],
        flush=True,
    )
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
