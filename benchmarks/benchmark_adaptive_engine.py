"""Measure fixed spatial backends against the adaptive radius-query policy.

Calibration workloads and evaluation workloads are deliberately distinct.  The
script writes only measurements made during this invocation; it does not ship
or synthesize benchmark outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from spatial_engine.adaptive_engine import (
    CUSTOM_ONLY,
    RADIUS,
    UNRESTRICTED,
    AdaptiveSpatialQueryEngine,
    CalibrationObservation,
    CalibrationProfile,
)


@dataclass(frozen=True)
class RadiusWorkload:
    phase: str
    workload_id: str
    distribution: str
    reference_points: int
    query_points: int
    radius: float
    seed: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure fixed radius-query backends and the adaptive policy using "
            "separate calibration and evaluation workloads."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=(
            Path.home()
            / "spatial_benchmarks"
            / "adaptive_engine_comparison.csv"
        ),
        help="CSV path written with measurements from this invocation",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Independent measurements per backend/workload",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced synthetic workload sizes for a smoke benchmark",
    )
    parser.add_argument(
        "--mode",
        choices=[CUSTOM_ONLY, UNRESTRICTED],
        default=UNRESTRICTED,
        help="Backend policy mode to compare",
    )
    return parser.parse_args()


def make_points(kind: str, count: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "uniform":
        return rng.uniform(0, 500, size=(count, 3))

    if kind == "clustered":
        centers = rng.uniform(50, 450, size=(8, 3))
        ids = rng.integers(0, len(centers), size=count)
        return centers[ids] + rng.normal(0, 15, size=(count, 3))

    if kind == "tubular":
        parameter = rng.uniform(0, 500, size=count)
        centerline = np.column_stack([
            250 + 80 * np.sin(parameter / 80),
            250 + 60 * np.cos(parameter / 70),
            parameter,
        ])
        return centerline + rng.normal(0, 3, size=(count, 3))

    if kind == "voxel_grid":
        side = int(np.ceil(count ** (1.0 / 3.0)))
        coordinates = np.indices((side, side, side)).reshape(3, -1).T
        return coordinates[:count].astype(np.float64)

    raise ValueError(f"Unknown distribution: {kind}")


def make_queries(
    points: np.ndarray,
    count: int,
    radius: float,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = rng.choice(len(points), size=count, replace=len(points) < count)
    # Queries remain near populated regions while their perturbation changes
    # with the radius being benchmarked.
    return points[chosen] + rng.normal(0, max(radius / 2.0, 0.25), size=(count, 3))


def calibration_workloads(quick: bool) -> list[RadiusWorkload]:
    scale = 1 if quick else 5
    return [
        RadiusWorkload("calibration", "cal-u", "uniform", 800 * scale, 40 * scale, 4, 1001),
        RadiusWorkload("calibration", "cal-c", "clustered", 1100 * scale, 50 * scale, 12, 1002),
        RadiusWorkload("calibration", "cal-t", "tubular", 1400 * scale, 60 * scale, 8, 1003),
        RadiusWorkload("calibration", "cal-g", "voxel_grid", 1000 * scale, 45 * scale, 2, 1004),
    ]


def evaluation_workloads(quick: bool) -> list[RadiusWorkload]:
    scale = 1 if quick else 5
    workloads: list[RadiusWorkload] = []
    for distribution, seed in [
        ("uniform", 2001),
        ("clustered", 2002),
        ("tubular", 2003),
        ("voxel_grid", 2004),
    ]:
        workloads.extend([
            RadiusWorkload(
                "evaluation",
                f"eval-{distribution}-small",
                distribution,
                1200 * scale,
                50 * scale,
                3,
                seed,
            ),
            RadiusWorkload(
                "evaluation",
                f"eval-{distribution}-large",
                distribution,
                3500 * scale,
                120 * scale,
                18,
                seed + 100,
            ),
        ])
    return workloads


def validate_radius_result(
    result,
    expected: list[list[int]],
) -> None:
    actual = result.result["indices"]
    assert len(actual) == len(expected)
    for actual_ids, expected_ids in zip(actual, expected):
        np.testing.assert_array_equal(actual_ids, np.asarray(sorted(expected_ids)))


def run_fixed_backend(
    backend: str,
    points: np.ndarray,
    queries: np.ndarray,
    radius: float,
    expected: list[list[int]],
    *,
    mode: str,
    repeats: int,
):
    executions = []
    for _ in range(repeats):
        engine = AdaptiveSpatialQueryEngine(mode=mode)
        execution = engine.radius_search(
            points,
            queries,
            radius=radius,
            backend=backend,
            use_cache=False,
        )
        validate_radius_result(execution, expected)
        executions.append(execution)
    return executions


def run_adaptive_policy(
    calibration: CalibrationProfile,
    points: np.ndarray,
    queries: np.ndarray,
    radius: float,
    expected: list[list[int]],
    *,
    mode: str,
    repeats: int,
):
    executions = []
    for _ in range(repeats):
        engine = AdaptiveSpatialQueryEngine(
            mode=mode,
            calibration=calibration,
        )
        execution = engine.radius_search(
            points,
            queries,
            radius=radius,
            use_cache=False,
        )
        validate_radius_result(execution, expected)
        executions.append(execution)
    return executions


def measured_row(
    workload: RadiusWorkload,
    policy: str,
    backend: str,
    executions,
) -> dict[str, object]:
    representative = executions[0]
    return {
        "phase": workload.phase,
        "workload_id": workload.workload_id,
        "distribution": workload.distribution,
        "reference_points": workload.reference_points,
        "query_points": workload.query_points,
        "radius": workload.radius,
        "policy": policy,
        "selected_backend": backend,
        "selection_reason": representative.selection_reason,
        "calibration_status": representative.calibration_status,
        "build_ms": statistics.median(item.build_time for item in executions) * 1000,
        "query_ms": statistics.median(item.query_time for item in executions) * 1000,
        "total_ms": statistics.median(item.total_time for item in executions) * 1000,
        "index_reused": all(item.index_reused for item in executions),
        "eligible_backends": json.dumps(representative.eligible_backends),
        "rejected_backends": json.dumps(
            representative.rejected_backends,
            sort_keys=True,
        ),
        "workload_characteristics": json.dumps(
            representative.workload_characteristics.to_dict(),
            sort_keys=True,
        ),
        "accuracy": "PASS",
        "latency_regret_ms": "",
        "actual_optimal_backend": "",
        "backend_selection_frequency": "",
    }


def points_and_expected(workload: RadiusWorkload):
    rng = np.random.default_rng(workload.seed)
    points = make_points(workload.distribution, workload.reference_points, rng)
    queries = make_queries(points, workload.query_points, workload.radius, rng)
    expected = cKDTree(points).query_ball_point(
        queries,
        workload.radius,
        return_sorted=True,
    )
    return points, queries, expected


def main() -> None:
    args = parse_args()
    if args.repeats <= 0:
        raise SystemExit("--repeats must be positive")

    probe = AdaptiveSpatialQueryEngine(mode=args.mode)
    capabilities, _ = probe.registry.eligibility(RADIUS, args.mode)
    fixed_backends = [capability.name for capability in capabilities]
    calibration = CalibrationProfile()
    rows: list[dict[str, object]] = []

    print("=== Calibration workloads ===", flush=True)
    for workload in calibration_workloads(args.quick):
        points, queries, expected = points_and_expected(workload)
        for backend in fixed_backends:
            executions = run_fixed_backend(
                backend,
                points,
                queries,
                workload.radius,
                expected,
                mode=args.mode,
                repeats=args.repeats,
            )
            for execution in executions:
                calibration.add(CalibrationObservation.from_execution(execution))
            row = measured_row(workload, "fixed", backend, executions)
            rows.append(row)
            print(
                f"{workload.workload_id:22} {backend:22} "
                f"Total={float(row['total_ms']):9.3f}ms PASS",
                flush=True,
            )

    selection_counts: Counter[str] = Counter()
    print("\n=== Evaluation workloads ===", flush=True)
    for workload in evaluation_workloads(args.quick):
        points, queries, expected = points_and_expected(workload)
        fixed_rows: list[dict[str, object]] = []
        for backend in fixed_backends:
            executions = run_fixed_backend(
                backend,
                points,
                queries,
                workload.radius,
                expected,
                mode=args.mode,
                repeats=args.repeats,
            )
            row = measured_row(workload, "fixed", backend, executions)
            fixed_rows.append(row)
            rows.append(row)

        optimal = min(fixed_rows, key=lambda row: float(row["total_ms"]))
        for row in fixed_rows:
            row["actual_optimal_backend"] = optimal["selected_backend"]
            row["latency_regret_ms"] = max(
                0.0,
                float(row["total_ms"]) - float(optimal["total_ms"]),
            )

        adaptive_executions = run_adaptive_policy(
            calibration,
            points,
            queries,
            workload.radius,
            expected,
            mode=args.mode,
            repeats=args.repeats,
        )
        selected = adaptive_executions[0].selected_backend
        selection_counts.update(item.selected_backend for item in adaptive_executions)
        adaptive_row = measured_row(
            workload,
            "adaptive",
            selected,
            adaptive_executions,
        )
        adaptive_row["actual_optimal_backend"] = optimal["selected_backend"]
        adaptive_row["latency_regret_ms"] = max(
            0.0,
            float(adaptive_row["total_ms"]) - float(optimal["total_ms"]),
        )
        rows.append(adaptive_row)

        print(
            f"{workload.workload_id:22} adaptive->{selected:12} "
            f"Total={float(adaptive_row['total_ms']):9.3f}ms "
            f"Regret={float(adaptive_row['latency_regret_ms']):8.3f}ms PASS",
            flush=True,
        )

    total_adaptive = sum(selection_counts.values())
    for row in rows:
        if row["policy"] == "adaptive" and total_adaptive:
            selected = str(row["selected_backend"])
            row["backend_selection_frequency"] = (
                selection_counts[selected] / total_adaptive
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nCalibration and evaluation workloads were separate.")
    print("Adaptive backend selection frequency:")
    for backend, count in sorted(selection_counts.items()):
        print(f"  {backend}: {count}/{total_adaptive}")
    print("Saved measured results:", args.out)


if __name__ == "__main__":
    main()
