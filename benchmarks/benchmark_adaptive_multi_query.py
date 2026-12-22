"""Run the adaptive-engine multi-query benchmark.

The benchmark is intentionally opt-in. It writes a fresh artifact directory and
never contacts AWS, S3, SageMaker, or any remote service.
"""

from __future__ import annotations

import argparse
import sys

from datetime import datetime, timezone
from pathlib import Path

from spatial_engine.benchmarking import (
    LARGE_SCALE,
    QUICK,
    STANDARD,
    BenchmarkConfig,
    BenchmarkRunner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark capability-eligible spatial backends across 1-NN, "
            "k-NN, radius, and bounding-box range workloads."
        )
    )
    parser.add_argument(
        "--mode",
        choices=[QUICK, STANDARD, LARGE_SCALE],
        default=QUICK,
        help="Workload matrix: quick smoke run, standard, or selected 1M extension.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "New or empty directory for benchmark artifacts. Defaults under the "
            "ignored benchmark_runs/ directory."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Measurements per request. Defaults to 1 for quick and 3 otherwise.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261217,
        help="Deterministic base seed for workload generation and execution order.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=300.0,
        help="Per raw measurement timeout; records TIMEOUT rather than fabricating data.",
    )
    parser.add_argument(
        "--memory-budget-mb",
        type=float,
        default=None,
        help=(
            "Optional fresh-process RSS inclusion budget in MiB. Exceeded requests "
            "are recorded separately without latency values."
        ),
    )
    parser.add_argument(
        "--no-subprocess-peak-rss",
        action="store_true",
        help=(
            "Measure in this process instead of fresh subprocesses. This is faster "
            "but cannot isolate RSS high-water marks between workload groups."
        ),
    )
    return parser.parse_args()


def default_output_dir(mode: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(__file__).resolve().parents[1]
        / "benchmark_runs"
        / f"{mode}-{timestamp}"
    )


def main() -> int:
    args = parse_args()
    if args.repeats is not None and args.repeats <= 0:
        raise SystemExit("--repeats must be positive")
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        raise SystemExit("--timeout-seconds must be positive")
    if args.memory_budget_mb is not None and args.memory_budget_mb <= 0:
        raise SystemExit("--memory-budget-mb must be positive")

    output_dir = args.out_dir or default_output_dir(args.mode)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"--out-dir must be a new or empty directory: {output_dir}"
        )
    memory_budget_bytes = (
        None
        if args.memory_budget_mb is None
        else int(args.memory_budget_mb * 1024 * 1024)
    )
    config = BenchmarkConfig(
        run_mode=args.mode,
        seed=args.seed,
        repeats=args.repeats,
        timeout_seconds=args.timeout_seconds,
        use_subprocess_peak_rss=not args.no_subprocess_peak_rss,
        memory_budget_bytes=memory_budget_bytes,
    )
    print(
        f"Running {args.mode} multi-query benchmark into {output_dir}",
        flush=True,
    )
    result = BenchmarkRunner(config).run(
        output_dir,
        repository_root=Path.cwd(),
    )
    status_counts = result.run_summary["raw_measurement_status_counts"]
    print("Raw measurement statuses:", status_counts, flush=True)
    print("Artifacts:", flush=True)
    for name, path in result.artifacts.items():
        print(f"  {name}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
