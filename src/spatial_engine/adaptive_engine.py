"""Adaptive dispatch for the existing spatial query backends.

The module composes immutable existing indexes instead of changing their
algorithms.  It records why a backend was selected, keeps cache identity tied
to the complete reference-point contents, and distinguishes a provisional
cost heuristic from benchmark-calibrated selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
import weakref

from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from typing import Any

import numpy as np

from scipy.spatial import cKDTree

from spatial_engine.brute_force import BruteForceIndex
from spatial_engine.geometry import validate_affine, validate_points
from spatial_engine.kdtree import KDTreeIndex
from spatial_engine.kdtree_optimized import LeafKDTreeIndex
from spatial_engine.octree import OctreeIndex
from spatial_engine.queries import SpatialQueryEngine
from spatial_engine.spatial_hash import SpatialHashIndex
from spatial_engine.tumor_vessel import (
    compute_tumor_vessel_distances,
)


NEAREST = "nearest_neighbor"
K_NEAREST = "k_nearest_neighbors"
RADIUS = "radius_search"
RANGE = "bounding_box_range_search"
TUMOR_VESSEL = "tumor_to_vessel_distance_analysis"
SUPPORTED_QUERY_TYPES = frozenset(
    {NEAREST, K_NEAREST, RADIUS, RANGE, TUMOR_VESSEL}
)
CUSTOM_ONLY = "custom_only"
UNRESTRICTED = "unrestricted"
SUPPORTED_MODES = frozenset({CUSTOM_ONLY, UNRESTRICTED})
SINGLE_QUERY = "single_query"
AMORTIZED_COST_AWARE = "amortized_cost_aware"
SUPPORTED_SELECTION_POLICIES = frozenset({
    SINGLE_QUERY,
    AMORTIZED_COST_AWARE,
})
REFERENCE_KIND_LEGACY = "legacy"
REFERENCE_KIND_PREPARED = "prepared"
SUPPORTED_REFERENCE_KINDS = frozenset({
    REFERENCE_KIND_LEGACY,
    REFERENCE_KIND_PREPARED,
})

# Amortized evidence is recorded separately from the legacy calibration status
# so callers can distinguish a safe cost estimate from a policy fallback.
AMORTIZED_EVIDENCE_NOT_APPLICABLE = "NOT_APPLICABLE"
AMORTIZED_EVIDENCE_EXACT_COMPATIBLE = "EXACT_COMPATIBLE_OBSERVATION"
AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED = "PARAMETER_AWARE_INTERPOLATED"
AMORTIZED_EVIDENCE_EXTRAPOLATED = "EXTRAPOLATED_ESTIMATE"
AMORTIZED_EVIDENCE_INSUFFICIENT = "INSUFFICIENT_EVIDENCE_FALLBACK"
AMORTIZED_EVIDENCE_SERIES_PINNED = "SERIES_PINNED"
AMORTIZED_EVIDENCE_FORCED = "FORCED_BACKEND"

EDT_DISTANCE_FIELD_BYTES_PER_VOXEL = np.dtype(np.float64).itemsize
# SciPy EDT may retain a float distance field, feature-transform buffers, and
# temporary arrays concurrently. This 64-byte value includes allocator headroom
# above the distance field and feature-transform representation. It is a
# configurable safety estimate, not a performance threshold or exact peak RSS.
EDT_CONSERVATIVE_PEAK_BYTES_PER_VOXEL = 64
DEFAULT_MAX_EDT_MEMORY_BYTES = 512 * 1024 * 1024


_PREPARED_ID_SEQUENCE = count(1)


@dataclass(frozen=True)
class _ReferenceSpatialStatistics:
    """Reference-only geometry calculated once for a prepared cloud."""

    point_count: int
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    extent: tuple[float, float, float]
    spatial_volume: float | None
    point_density: float | None


def _reference_spatial_statistics(
    reference: np.ndarray,
) -> _ReferenceSpatialStatistics:
    """Compute the reference-only measurements shared by point queries."""

    lower_array = np.min(reference, axis=0)
    upper_array = np.max(reference, axis=0)
    extent_array = upper_array - lower_array
    raw_volume = float(np.prod(extent_array))
    spatial_volume = raw_volume if raw_volume > 0 else None
    point_density = (
        float(len(reference) / raw_volume)
        if raw_volume > 0
        else None
    )
    return _ReferenceSpatialStatistics(
        point_count=int(len(reference)),
        lower=tuple(float(value) for value in lower_array),
        upper=tuple(float(value) for value in upper_array),
        extent=tuple(float(value) for value in extent_array),
        spatial_volume=spatial_volume,
        point_density=point_density,
    )


class PreparedPointCloud:
    """An immutable, independently owned reference point cloud.

    Preparation validates once, canonicalizes coordinates to contiguous float64,
    copies them into an immutable byte buffer, and calculates reference-only
    geometry and a content fingerprint.  Public coordinate access always returns
    a defensive copy.  The private storage is byte-backed so changing an array's
    write flag cannot make the prepared reference writable.
    """

    __slots__ = (
        "_coordinates",
        "_storage",
        "_statistics",
        "_fingerprint",
        "_identity",
        "_preparation_time",
        "_validation_time",
        "_statistics_time",
        "_fingerprint_time",
        "_sealed",
        "__weakref__",
    )

    def __init__(self, reference_points: Any) -> None:
        started = time.perf_counter()
        validation_started = time.perf_counter()
        validated = validate_points(reference_points)
        if len(validated) == 0:
            raise ValueError("Empty reference points")
        validation_time = time.perf_counter() - validation_started

        # `tobytes` deliberately creates private immutable storage.  Keeping a
        # read-only view of a caller array would not isolate future mutations.
        canonical = np.ascontiguousarray(validated, dtype=np.float64)
        storage = canonical.tobytes(order="C")
        coordinates = np.frombuffer(
            storage,
            dtype=np.float64,
            count=canonical.size,
        ).reshape(canonical.shape)
        coordinates.setflags(write=False)

        statistics_started = time.perf_counter()
        statistics = _reference_spatial_statistics(coordinates)
        statistics_time = time.perf_counter() - statistics_started

        fingerprint_started = time.perf_counter()
        fingerprint = _point_fingerprint(coordinates)
        fingerprint_time = time.perf_counter() - fingerprint_started

        object.__setattr__(self, "_coordinates", coordinates)
        object.__setattr__(self, "_storage", storage)
        object.__setattr__(self, "_statistics", statistics)
        object.__setattr__(self, "_fingerprint", fingerprint)
        object.__setattr__(
            self,
            "_identity",
            f"prepared-point-cloud-v1-{next(_PREPARED_ID_SEQUENCE)}",
        )
        object.__setattr__(
            self,
            "_preparation_time",
            time.perf_counter() - started,
        )
        object.__setattr__(self, "_validation_time", validation_time)
        object.__setattr__(self, "_statistics_time", statistics_time)
        object.__setattr__(self, "_fingerprint_time", fingerprint_time)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("PreparedPointCloud instances are immutable")
        object.__setattr__(self, name, value)

    @classmethod
    def from_points(cls, reference_points: Any) -> "PreparedPointCloud":
        """Prepare a cloud through an explicit, readable constructor."""

        return cls(reference_points)

    @property
    def identity(self) -> str:
        """Stable per-preparation identity, never derived from ``id()``."""

        return self._identity

    @property
    def prepared_identity(self) -> str:
        """Alias that makes cache and invalidation provenance explicit."""

        return self._identity

    @property
    def prepared_id(self) -> str:
        """Short alias for :attr:`prepared_identity`."""

        return self._identity

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def point_count(self) -> int:
        return self._statistics.point_count

    @property
    def coordinates(self) -> np.ndarray:
        """Return an immutable defensive copy of canonical coordinates."""

        copy = self._coordinates.copy(order="C")
        copy.setflags(write=False)
        return copy

    @property
    def canonical_coordinates(self) -> np.ndarray:
        """Alias for :attr:`coordinates` without exposing internal storage."""

        return self.coordinates

    @property
    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self._statistics.lower, self._statistics.upper

    @property
    def bounding_box_lower(self) -> tuple[float, float, float]:
        return self._statistics.lower

    @property
    def bbox_lower(self) -> tuple[float, float, float]:
        return self._statistics.lower

    @property
    def bounding_box_upper(self) -> tuple[float, float, float]:
        return self._statistics.upper

    @property
    def bbox_upper(self) -> tuple[float, float, float]:
        return self._statistics.upper

    @property
    def spatial_extent(self) -> tuple[float, float, float]:
        return self._statistics.extent

    @property
    def extent(self) -> tuple[float, float, float]:
        """Short alias for :attr:`spatial_extent`."""

        return self._statistics.extent

    @property
    def spatial_volume(self) -> float | None:
        return self._statistics.spatial_volume

    @property
    def volume(self) -> float | None:
        """Short alias for :attr:`spatial_volume`."""

        return self._statistics.spatial_volume

    @property
    def point_density(self) -> float | None:
        return self._statistics.point_density

    @property
    def density(self) -> float | None:
        """Short alias for :attr:`point_density`."""

        return self._statistics.point_density

    @property
    def reference_storage_bytes(self) -> int:
        """Exact byte count of the internally owned float64 coordinate buffer."""

        return len(self._storage)

    @property
    def storage_bytes(self) -> int:
        """Short alias for :attr:`reference_storage_bytes`."""

        return len(self._storage)

    @property
    def preparation_time(self) -> float:
        return self._preparation_time

    @property
    def reference_preparation_time(self) -> float:
        return self._preparation_time

    @property
    def reference_validation_time(self) -> float:
        return self._validation_time

    @property
    def reference_statistics_time(self) -> float:
        return self._statistics_time

    @property
    def fingerprint_generation_time(self) -> float:
        return self._fingerprint_time

    @property
    def fingerprint_computation_count(self) -> int:
        return 1

    @property
    def reference_statistics_computation_count(self) -> int:
        return 1

    def _internal_coordinates(self) -> np.ndarray:
        """Private engine-only access to byte-backed immutable coordinates."""

        return self._coordinates

    def to_dict(self) -> dict[str, Any]:
        """Return serializable preparation metadata without coordinate storage."""

        return {
            "prepared_identity": self.identity,
            "fingerprint": self.fingerprint,
            "point_count": self.point_count,
            "bounding_box": self.bounding_box,
            "spatial_extent": self.spatial_extent,
            "spatial_volume": self.spatial_volume,
            "point_density": self.point_density,
            "reference_preparation_time": self.reference_preparation_time,
            "reference_validation_time": self.reference_validation_time,
            "reference_statistics_time": self.reference_statistics_time,
            "fingerprint_generation_time": self.fingerprint_generation_time,
            "reference_storage_bytes": self.reference_storage_bytes,
            "fingerprint_computation_count": self.fingerprint_computation_count,
            "reference_statistics_computation_count": (
                self.reference_statistics_computation_count
            ),
        }

    def __repr__(self) -> str:
        return (
            "PreparedPointCloud("
            f"point_count={self.point_count}, identity={self.identity!r})"
        )


def prepare_point_cloud(reference_points: Any) -> PreparedPointCloud:
    """Prepare a reusable immutable point cloud without constructing an engine."""

    return PreparedPointCloud(reference_points)


@dataclass
class _IndexCacheEntry:
    """An index plus the metadata needed for safe prepared-cache reuse."""

    index: Any
    reference_identity: str | None
    reference_fingerprint: str
    reference_storage_bytes: int
    prepared_reference: weakref.ReferenceType[PreparedPointCloud] | None = None

    def matches_prepared(self, prepared: PreparedPointCloud) -> bool:
        if self.reference_identity != prepared.identity:
            return False
        if self.reference_fingerprint != prepared.fingerprint:
            return False
        if self.prepared_reference is None:
            return False
        return self.prepared_reference() is prepared

    @property
    def prepared_reference_is_stale(self) -> bool:
        return (
            self.prepared_reference is not None
            and self.prepared_reference() is None
        )


@dataclass(frozen=True)
class _AmortizedSeriesContract:
    """A pinned compatible backend for one declared amortized request series."""

    query_type: str
    reference_kind: str
    reference_identity: str
    workload_signature: tuple[Any, ...]
    backend: str
    backend_parameter_signature: str
    execution_mode: str
    remaining_query_count: int
    expects_reuse: bool


@dataclass(frozen=True)
class BackendCapability:
    """A backend's actual public operations and execution constraints."""

    name: str
    query_types: frozenset[str]
    custom_implementation: bool
    supports_index_reuse: bool
    description: str


class BackendCapabilityRegistry:
    """Registry that prevents dispatch to unsupported backend/query pairs."""

    def __init__(
        self,
        capabilities: Iterable[BackendCapability] | None = None,
    ) -> None:
        definitions = tuple(
            _default_capabilities()
            if capabilities is None
            else capabilities
        )
        self._capabilities = {item.name: item for item in definitions}
        if len(self._capabilities) != len(definitions):
            raise ValueError("Backend capability names must be unique")

    @property
    def capabilities(self) -> Mapping[str, BackendCapability]:
        return dict(self._capabilities)

    def get(self, backend: str) -> BackendCapability:
        try:
            return self._capabilities[backend]
        except KeyError as exc:
            raise ValueError(f"Unknown backend: {backend}") from exc

    def eligibility(
        self,
        query_type: str,
        mode: str,
    ) -> tuple[list[BackendCapability], dict[str, str]]:
        if query_type not in SUPPORTED_QUERY_TYPES:
            raise ValueError(f"Unsupported query type: {query_type}")
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported execution mode: {mode}")

        eligible: list[BackendCapability] = []
        rejected: dict[str, str] = {}
        for capability in self._capabilities.values():
            if query_type not in capability.query_types:
                rejected[capability.name] = (
                    f"Does not support {query_type}"
                )
            elif mode == CUSTOM_ONLY and not capability.custom_implementation:
                rejected[capability.name] = (
                    "Requires unrestricted mode"
                )
            else:
                eligible.append(capability)
        return eligible, rejected


@dataclass(frozen=True)
class WorkloadCharacteristics:
    """Input shape and geometry information used by a strategy decision."""

    query_type: str
    reference_point_count: int | None
    query_point_count: int | None
    spatial_extent: tuple[float, float, float] | None
    spatial_volume: float | None
    point_density: float | None
    query_radius: float | None
    expected_result_size: float | None
    k: int | None
    range_extent: tuple[float, float, float] | None
    index_reuse_available: bool
    range_center: tuple[float, float, float] | None = None
    grid_shape: tuple[int, int, int] | None = None
    grid_voxels: int | None = None
    crop_grid_voxels: int | None = None
    estimated_edt_memory_bytes: int | None = None
    estimated_edt_peak_memory_bytes: int | None = None
    edt_memory_budget_bytes: int | None = None
    edt_geometry_compatible: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "reference_point_count": self.reference_point_count,
            "query_point_count": self.query_point_count,
            "spatial_extent": self.spatial_extent,
            "spatial_volume": self.spatial_volume,
            "point_density": self.point_density,
            "query_radius": self.query_radius,
            "expected_result_size": self.expected_result_size,
            "k": self.k,
            "range_extent": self.range_extent,
            "range_center": self.range_center,
            "index_reuse_available": self.index_reuse_available,
            "grid_shape": self.grid_shape,
            "grid_voxels": self.grid_voxels,
            "crop_grid_voxels": self.crop_grid_voxels,
            "estimated_edt_memory_bytes": self.estimated_edt_memory_bytes,
            "estimated_edt_peak_memory_bytes": self.estimated_edt_peak_memory_bytes,
            "edt_memory_budget_bytes": self.edt_memory_budget_bytes,
            "edt_geometry_compatible": self.edt_geometry_compatible,
        }


class WorkloadAnalyzer:
    """Derives observed workload characteristics without selecting a backend."""

    def analyze_points(
        self,
        query_type: str,
        reference_points: np.ndarray,
        query_points: np.ndarray | None,
        *,
        radius: float | None = None,
        k: int | None = None,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
        index_reuse_available: bool = False,
    ) -> WorkloadCharacteristics:
        """Analyze an ndarray reference for backwards-compatible callers."""

        reference = validate_points(reference_points)
        if len(reference) == 0:
            raise ValueError("Empty reference points")
        queries = (
            validate_points(query_points)
            if query_points is not None
            else None
        )
        return self._analyze_reference_statistics(
            query_type,
            _reference_spatial_statistics(reference),
            queries,
            radius=radius,
            k=k,
            lower=lower,
            upper=upper,
            index_reuse_available=index_reuse_available,
        )

    def analyze_prepared_points(
        self,
        query_type: str,
        prepared: PreparedPointCloud,
        query_points: np.ndarray | None,
        *,
        radius: float | None = None,
        k: int | None = None,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
        index_reuse_available: bool = False,
        query_points_validated: bool = False,
    ) -> WorkloadCharacteristics:
        """Analyze only query-specific properties for an immutable reference."""

        if not isinstance(prepared, PreparedPointCloud):
            raise TypeError("prepared must be a PreparedPointCloud")
        queries = query_points
        if queries is not None and not query_points_validated:
            queries = validate_points(queries)
        return self._analyze_reference_statistics(
            query_type,
            prepared._statistics,
            queries,
            radius=radius,
            k=k,
            lower=lower,
            upper=upper,
            index_reuse_available=index_reuse_available,
        )

    @staticmethod
    def _analyze_reference_statistics(
        query_type: str,
        reference: _ReferenceSpatialStatistics,
        queries: np.ndarray | None,
        *,
        radius: float | None,
        k: int | None,
        lower: np.ndarray | None,
        upper: np.ndarray | None,
        index_reuse_available: bool,
    ) -> WorkloadCharacteristics:
        expected_result_size: float | None
        range_extent: tuple[float, float, float] | None = None
        range_center: tuple[float, float, float] | None = None

        if query_type == NEAREST:
            expected_result_size = 1.0
        elif query_type == K_NEAREST:
            expected_result_size = float(k) if k is not None else None
        elif query_type == RADIUS:
            if reference.point_density is None or radius is None:
                expected_result_size = None
            else:
                expected_result_size = min(
                    float(reference.point_count),
                    reference.point_density * (4.0 / 3.0) * math.pi * radius**3,
                )
        elif query_type == RANGE:
            if lower is None or upper is None:
                expected_result_size = None
            else:
                range_vector = upper - lower
                range_extent = tuple(float(value) for value in range_vector)
                range_center = tuple(
                    float(value) for value in (lower + upper) / 2.0
                )
                if reference.point_density is None:
                    expected_result_size = None
                else:
                    expected_result_size = min(
                        float(reference.point_count),
                        reference.point_density * float(np.prod(range_vector)),
                    )
        else:
            expected_result_size = None

        return WorkloadCharacteristics(
            query_type=query_type,
            reference_point_count=reference.point_count,
            query_point_count=(
                int(len(queries))
                if queries is not None
                else (1 if query_type == RANGE else None)
            ),
            spatial_extent=reference.extent,
            spatial_volume=reference.spatial_volume,
            point_density=reference.point_density,
            query_radius=radius,
            expected_result_size=expected_result_size,
            k=k,
            range_extent=range_extent,
            range_center=range_center,
            index_reuse_available=index_reuse_available,
        )

    def analyze_tumor_vessel(
        self,
        mask: Any,
        dataset: str,
        *,
        index_reuse_available: bool = False,
        edt_memory_budget_bytes: int = DEFAULT_MAX_EDT_MEMORY_BYTES,
    ) -> WorkloadCharacteristics:
        if (
            not isinstance(edt_memory_budget_bytes, int)
            or isinstance(edt_memory_budget_bytes, bool)
            or edt_memory_budget_bytes <= 0
        ):
            raise ValueError("Invalid EDT memory budget")
        if dataset != "Task08":
            raise ValueError("Vessel analysis requires Task08")
        if getattr(mask, "spatial_unit", None) != "mm":
            raise ValueError("Spatial unit not confirmed")

        data = np.asarray(getattr(mask, "data", None))
        if data.ndim != 3:
            raise ValueError("Expected 3D mask")
        affine = validate_affine(getattr(mask, "affine", None))

        tumor = np.argwhere(data == 2)
        vessel = np.argwhere(data == 1)
        if len(tumor) == 0:
            raise ValueError("No tumor region")
        if len(vessel) == 0:
            raise ValueError("No vessel region")

        lower = np.minimum(tumor.min(axis=0), vessel.min(axis=0))
        upper = np.maximum(tumor.max(axis=0), vessel.max(axis=0)) + 1
        crop_shape = tuple(int(value) for value in upper - lower)
        crop_voxels = int(np.prod(crop_shape))

        linear = affine[:3, :3]
        spacing = np.linalg.norm(linear, axis=0)
        direction = linear / spacing
        edt_compatible = bool(
            np.allclose(
                direction.T @ direction,
                np.eye(3),
                atol=1e-6,
                rtol=0,
            )
        )

        world_extent = np.ptp(vessel, axis=0) * spacing
        raw_volume = float(np.prod(world_extent))
        density = (
            float(len(vessel) / raw_volume)
            if raw_volume > 0
            else None
        )
        return WorkloadCharacteristics(
            query_type=TUMOR_VESSEL,
            reference_point_count=int(len(vessel)),
            query_point_count=int(len(tumor)),
            spatial_extent=tuple(float(value) for value in world_extent),
            spatial_volume=raw_volume if raw_volume > 0 else None,
            point_density=density,
            query_radius=None,
            expected_result_size=1.0,
            k=1,
            range_extent=None,
            range_center=None,
            index_reuse_available=index_reuse_available,
            grid_shape=tuple(int(value) for value in data.shape),
            grid_voxels=int(data.size),
            crop_grid_voxels=crop_voxels,
            estimated_edt_memory_bytes=int(
                crop_voxels * EDT_DISTANCE_FIELD_BYTES_PER_VOXEL
            ),
            estimated_edt_peak_memory_bytes=int(
                crop_voxels * EDT_CONSERVATIVE_PEAK_BYTES_PER_VOXEL
            ),
            edt_memory_budget_bytes=int(edt_memory_budget_bytes),
            edt_geometry_compatible=edt_compatible,
        )


@dataclass(frozen=True)
class CalibrationObservation:
    """One measured backend timing from a calibration-only workload."""

    query_type: str
    backend: str
    reference_point_count: int
    query_point_count: int
    total_time: float
    query_radius: float | None = None
    expected_result_size: float | None = None
    spatial_extent: tuple[float, float, float] | None = None
    point_density: float | None = None
    k: int | None = None
    range_extent: tuple[float, float, float] | None = None
    range_center: tuple[float, float, float] | None = None
    index_reused: bool = False
    backend_parameters: str | None = None
    policy_mode: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spatial_extent",
            _canonical_optional_vector(self.spatial_extent, nonnegative=True),
        )
        object.__setattr__(
            self,
            "range_extent",
            _canonical_optional_vector(self.range_extent, nonnegative=True),
        )
        object.__setattr__(
            self,
            "range_center",
            _canonical_optional_vector(self.range_center, nonnegative=False),
        )
        if self.backend_parameters is not None and not isinstance(
            self.backend_parameters,
            str,
        ):
            raise ValueError("Invalid calibration backend parameters")
        if self.policy_mode is not None and self.policy_mode not in SUPPORTED_MODES:
            raise ValueError("Invalid calibration policy mode")

    @classmethod
    def from_execution(
        cls,
        execution: "QueryExecutionResult",
    ) -> "CalibrationObservation":
        workload = execution.workload_characteristics
        if (
            workload.reference_point_count is None
            or workload.query_point_count is None
        ):
            raise ValueError("Calibration requires point-count characteristics")
        return cls(
            query_type=workload.query_type,
            backend=execution.selected_backend,
            reference_point_count=workload.reference_point_count,
            query_point_count=workload.query_point_count,
            total_time=execution.total_time,
            query_radius=workload.query_radius,
            expected_result_size=workload.expected_result_size,
            spatial_extent=workload.spatial_extent,
            point_density=workload.point_density,
            k=workload.k,
            range_extent=workload.range_extent,
            range_center=workload.range_center,
            index_reused=execution.index_reused,
            backend_parameters=execution.backend_parameter_signature,
            policy_mode=execution.execution_mode,
        )


class CalibrationProfile:
    """Measured calibration data, never a claim that a heuristic is optimal."""

    def __init__(
        self,
        observations: Iterable[CalibrationObservation] = (),
    ) -> None:
        self._observations = list(observations)
        for observation in self._observations:
            self._validate_observation(observation)

    @property
    def observations(self) -> tuple[CalibrationObservation, ...]:
        return tuple(self._observations)

    def add(self, observation: CalibrationObservation) -> None:
        self._validate_observation(observation)
        self._observations.append(observation)

    def choose(
        self,
        workload: WorkloadCharacteristics,
        eligible_backends: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str] | None = None,
        policy_mode: str | None = None,
    ) -> tuple[str | None, str]:
        if not self._observations:
            return None, "UNCALIBRATED_HEURISTIC"

        parameter_signatures = plan_parameter_signatures or {}
        candidates = [
            observation
            for observation in self._observations
            if observation.query_type == workload.query_type
            and observation.backend in eligible_backends
            and (
                observation.backend_parameters is None
                or observation.backend_parameters
                == parameter_signatures.get(observation.backend)
            )
            and (
                observation.policy_mode is None
                or observation.policy_mode == policy_mode
            )
        ]
        candidates = self._aggregate(candidates)
        matching_by_backend = {
            backend: [
                observation
                for observation in candidates
                if observation.backend == backend
                and observation.index_reused == cache_hits.get(backend, False)
            ]
            for backend in eligible_backends
        }
        if any(not matching_by_backend[backend] for backend in eligible_backends):
            return None, "CALIBRATION_INCOMPLETE_HEURISTIC"

        score_by_backend: dict[str, tuple[float, float]] = {}
        for backend in eligible_backends:
            backend_observations = matching_by_backend[backend]
            closest = min(
                backend_observations,
                key=lambda observation: self._distance(
                    observation,
                    workload,
                    index_reused=cache_hits.get(backend, False),
                ),
            )
            distance = self._distance(
                closest,
                workload,
                index_reused=cache_hits.get(backend, False),
            )
            # Use the measured latency as the primary calibration signal.  The
            # distance term is only a transparent penalty for extrapolating to
            # a less similar workload; it does not assert a performance model.
            score_by_backend[backend] = (
                closest.total_time * (1.0 + distance),
                distance,
            )

        selected = min(
            eligible_backends,
            key=lambda backend: score_by_backend[backend],
        )
        selected_distance = score_by_backend[selected][1]
        status = (
            "CALIBRATED_EXACT_WORKLOAD"
            if math.isclose(selected_distance, 0.0, abs_tol=1e-12)
            else "CALIBRATION_EXTRAPOLATED_WORKLOAD"
        )
        return selected, status

    @staticmethod
    def _validate_observation(observation: CalibrationObservation) -> None:
        if observation.query_type not in SUPPORTED_QUERY_TYPES:
            raise ValueError("Invalid calibration query type")
        if not observation.backend:
            raise ValueError("Invalid calibration backend")
        if (
            observation.reference_point_count <= 0
            or observation.query_point_count < 0
            or not math.isfinite(observation.total_time)
            or observation.total_time < 0
            or (
                observation.query_radius is not None
                and (
                    not math.isfinite(observation.query_radius)
                    or observation.query_radius < 0
                )
            )
            or (
                observation.expected_result_size is not None
                and (
                    not math.isfinite(observation.expected_result_size)
                    or observation.expected_result_size < 0
                )
            )
            or (
                observation.point_density is not None
                and (
                    not math.isfinite(observation.point_density)
                    or observation.point_density < 0
                )
            )
            or (
                observation.k is not None
                and (
                    not isinstance(observation.k, int)
                    or isinstance(observation.k, bool)
                    or observation.k <= 0
                )
            )
            or not _valid_optional_extent(observation.range_extent)
            or not _valid_optional_vector(observation.range_center)
        ):
            raise ValueError("Invalid calibration observation")

    @staticmethod
    def _distance(
        observation: CalibrationObservation,
        workload: WorkloadCharacteristics,
        *,
        index_reused: bool,
    ) -> float:
        reference = workload.reference_point_count or 1
        query = workload.query_point_count or 1
        distance = abs(
            math.log((observation.reference_point_count + 1) / (reference + 1))
        ) + abs(
            math.log((observation.query_point_count + 1) / (query + 1))
        )
        if observation.query_radius is not None and workload.query_radius is not None:
            distance += abs(
                math.log(
                    (observation.query_radius + 1e-12)
                    / (workload.query_radius + 1e-12)
                )
            )
        distance += _optional_log_distance(
            observation.expected_result_size,
            workload.expected_result_size,
        )
        distance += _optional_log_distance(
            observation.point_density,
            workload.point_density,
        )
        distance += _optional_feature_log_distance(observation.k, workload.k)
        if (
            observation.spatial_extent is not None
            and workload.spatial_extent is not None
        ):
            distance += sum(
                _optional_log_distance(observed, current)
                for observed, current in zip(
                    observation.spatial_extent,
                    workload.spatial_extent,
                )
            ) / 3.0
        distance += _optional_feature_vector_log_distance(
            observation.range_extent,
            workload.range_extent,
        )
        distance += _optional_feature_vector_relative_distance(
            observation.range_center,
            workload.range_center,
        )
        if observation.index_reused != index_reused:
            distance += 1.0
        return distance

    @staticmethod
    def _aggregate(
        observations: Sequence[CalibrationObservation],
    ) -> list[CalibrationObservation]:
        groups: dict[tuple[Any, ...], list[CalibrationObservation]] = defaultdict(list)
        for observation in observations:
            groups[CalibrationProfile._signature(observation)].append(observation)

        aggregated: list[CalibrationObservation] = []
        for group in groups.values():
            first = group[0]
            aggregated.append(
                CalibrationObservation(
                    query_type=first.query_type,
                    backend=first.backend,
                    reference_point_count=first.reference_point_count,
                    query_point_count=first.query_point_count,
                    total_time=float(statistics.median(
                        observation.total_time for observation in group
                    )),
                    query_radius=first.query_radius,
                    expected_result_size=first.expected_result_size,
                    spatial_extent=first.spatial_extent,
                    point_density=first.point_density,
                    k=first.k,
                    range_extent=first.range_extent,
                    range_center=first.range_center,
                    index_reused=first.index_reused,
                    backend_parameters=first.backend_parameters,
                    policy_mode=first.policy_mode,
                )
            )
        return aggregated

    @staticmethod
    def _signature(observation: CalibrationObservation) -> tuple[Any, ...]:
        return (
            observation.query_type,
            observation.backend,
            observation.reference_point_count,
            observation.query_point_count,
            observation.query_radius,
            observation.expected_result_size,
            observation.spatial_extent,
            observation.point_density,
            observation.k,
            observation.range_extent,
            observation.range_center,
            observation.index_reused,
            observation.backend_parameters,
            observation.policy_mode,
        )


@dataclass(frozen=True)
class AmortizedCalibrationObservation(CalibrationObservation):
    """A calibration observation with separately measured series-cost terms.

    ``index_build_time`` is measured only for the first cold request.
    ``query_execution_time`` is the selected backend's query interval, and
    ``query_management_overhead_time`` is the directly measured residual of the
    end-to-end request after build and query intervals.  The residual includes
    request validation, workload analysis, cache probing, selection, and other
    engine orchestration that remains in the measured request path.
    """

    index_build_time: float | None = None
    query_execution_time: float | None = None
    query_management_overhead_time: float | None = None
    reference_kind: str = REFERENCE_KIND_LEGACY

    def __post_init__(self) -> None:
        CalibrationObservation.__post_init__(self)
        components = (
            self.index_build_time,
            self.query_execution_time,
            self.query_management_overhead_time,
        )
        if any(
            value is None
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0
            for value in components
        ):
            raise ValueError("Invalid amortized calibration timing component")
        if self.backend_parameters is None:
            raise ValueError(
                "Amortized calibration requires backend parameter provenance"
            )
        if self.policy_mode not in SUPPORTED_MODES:
            raise ValueError("Amortized calibration requires execution-mode provenance")
        if self.reference_kind not in SUPPORTED_REFERENCE_KINDS:
            raise ValueError("Invalid amortized calibration reference kind")
        component_total = sum(float(value) for value in components)
        if not math.isclose(
            self.total_time,
            component_total,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Amortized calibration components must account for total measured time"
            )
        if self.index_reused and float(self.index_build_time) > 1e-12:
            raise ValueError(
                "Reused amortized calibration observations cannot include build time"
            )

    @classmethod
    def from_execution(
        cls,
        execution: "QueryExecutionResult",
    ) -> "AmortizedCalibrationObservation":
        workload = execution.workload_characteristics
        if (
            workload.reference_point_count is None
            or workload.query_point_count is None
        ):
            raise ValueError("Calibration requires point-count characteristics")
        management_overhead = (
            execution.total_time - execution.build_time - execution.query_time
        )
        if management_overhead < -1e-12:
            raise ValueError(
                "Execution timing components exceed total measured time"
            )
        return cls(
            query_type=workload.query_type,
            backend=execution.selected_backend,
            reference_point_count=workload.reference_point_count,
            query_point_count=workload.query_point_count,
            total_time=execution.total_time,
            query_radius=workload.query_radius,
            expected_result_size=workload.expected_result_size,
            spatial_extent=workload.spatial_extent,
            point_density=workload.point_density,
            k=workload.k,
            range_extent=workload.range_extent,
            range_center=workload.range_center,
            index_reused=execution.index_reused,
            backend_parameters=execution.backend_parameter_signature,
            policy_mode=execution.execution_mode,
            index_build_time=execution.build_time,
            query_execution_time=execution.query_time,
            query_management_overhead_time=max(0.0, management_overhead),
            reference_kind=(
                REFERENCE_KIND_PREPARED
                if execution.prepared_reference_identity is not None
                else REFERENCE_KIND_LEGACY
            ),
        )


@dataclass(frozen=True)
class _AmortizedObservationAggregate:
    """Median timing components without synthesizing a new observation."""

    representative: AmortizedCalibrationObservation
    total_time: float
    index_build_time: float
    query_execution_time: float
    query_management_overhead_time: float


class AmortizedCalibrationProfile:
    """Measured cold and reused costs for opt-in request-series selection.

    This profile deliberately does not infer setup or reuse costs from legacy
    ``CalibrationObservation.total_time`` values. A cold candidate requires a
    paired cold and warm observation only when the declared series can reuse a
    compatible index after the current call. Calibration residual overhead is
    retained for total-cost reporting but is not attributed to a backend during
    ranking because validation, candidate probing, and selection are shared
    request-path work rather than backend implementation work.
    """

    def __init__(
        self,
        observations: Iterable[AmortizedCalibrationObservation] = (),
    ) -> None:
        self._observations = list(observations)
        for observation in self._observations:
            self._validate_observation(observation)

    @property
    def observations(self) -> tuple[AmortizedCalibrationObservation, ...]:
        return tuple(self._observations)

    def add(self, observation: AmortizedCalibrationObservation) -> None:
        self._validate_observation(observation)
        self._observations.append(observation)

    def choose(
        self,
        workload: WorkloadCharacteristics,
        eligible_backends: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str] | None,
        policy_mode: str | None,
        expected_query_count: int,
        reference_kind: str,
        can_reuse_after_current_call: bool,
    ) -> tuple[str | None, str, dict[str, float], dict[str, float]]:
        """Return a measured series-cost choice or an explicit incomplete status."""

        self._validate_expected_query_count(expected_query_count)
        if reference_kind not in SUPPORTED_REFERENCE_KINDS:
            raise ValueError("Invalid amortized calibration reference kind")
        if not self._observations:
            return None, "AMORTIZED_UNCALIBRATED_FALLBACK", {}, {}

        parameter_signatures = plan_parameter_signatures or {}
        candidates = [
            observation
            for observation in self._observations
            if observation.query_type == workload.query_type
            and observation.backend in eligible_backends
            and observation.reference_kind == reference_kind
            and observation.backend_parameters
            == parameter_signatures.get(observation.backend)
            and observation.policy_mode == policy_mode
        ]
        candidates = self._aggregate(candidates)
        predicted_costs: dict[str, float] = {}
        selection_scores: dict[str, float] = {}
        distances: dict[str, float] = {}

        for backend in eligible_backends:
            backend_observations = [
                observation
                for observation in candidates
                if observation.representative.backend == backend
            ]
            if cache_hits.get(backend, False):
                warm = [
                    observation
                    for observation in backend_observations
                    if observation.representative.index_reused
                ]
                if not warm:
                    return (
                        None,
                        "AMORTIZED_CALIBRATION_INCOMPLETE_FALLBACK",
                        {},
                        {},
                    )
                selected_warm = min(
                    warm,
                    key=lambda observation: self._distance(
                        observation,
                        workload,
                        index_reused=True,
                    ),
                )
                distance = self._distance(
                    selected_warm,
                    workload,
                    index_reused=True,
                )
                backend_cost = expected_query_count * self._reused_backend_cost(
                    selected_warm
                )
                management_cost = expected_query_count * self._reused_management_cost(
                    selected_warm
                )
            else:
                cold = [
                    observation
                    for observation in backend_observations
                    if not observation.representative.index_reused
                ]
                if not cold:
                    return (
                        None,
                        "AMORTIZED_CALIBRATION_INCOMPLETE_FALLBACK",
                        {},
                        {},
                    )
                if (
                    expected_query_count > 1
                    and can_reuse_after_current_call
                ):
                    pairs = self._cold_warm_pairs(backend_observations)
                    if not pairs:
                        return (
                            None,
                            "AMORTIZED_CALIBRATION_INCOMPLETE_FALLBACK",
                            {},
                            {},
                        )
                    selected_cold, selected_warm = min(
                        pairs,
                        key=lambda pair: self._distance(
                            pair[0],
                            workload,
                            index_reused=False,
                        ),
                    )
                    distance = self._distance(
                        selected_cold,
                        workload,
                        index_reused=False,
                    )
                    backend_cost = self._first_backend_cost(selected_cold) + (
                        expected_query_count - 1
                    ) * self._reused_backend_cost(selected_warm)
                    management_cost = self._first_management_cost(selected_cold) + (
                        expected_query_count - 1
                    ) * self._reused_management_cost(selected_warm)
                else:
                    selected_cold = min(
                        cold,
                        key=lambda observation: self._distance(
                            observation,
                            workload,
                            index_reused=False,
                        ),
                    )
                    distance = self._distance(
                        selected_cold,
                        workload,
                        index_reused=False,
                    )
                    backend_cost = expected_query_count * self._first_backend_cost(
                        selected_cold
                    )
                    management_cost = (
                        expected_query_count
                        * self._first_management_cost(selected_cold)
                    )

            predicted_costs[backend] = backend_cost + management_cost
            # The management residual remains part of the predicted total, but
            # is not treated as a backend-specific property in the ranking.
            selection_scores[backend] = backend_cost * (1.0 + distance)
            distances[backend] = distance

        selected = min(
            eligible_backends,
            key=lambda backend: selection_scores[backend],
        )
        status = (
            "AMORTIZED_CALIBRATED_EXACT_WORKLOAD"
            if math.isclose(distances[selected], 0.0, abs_tol=1e-12)
            else "AMORTIZED_CALIBRATION_EXTRAPOLATED_WORKLOAD"
        )
        return selected, status, predicted_costs, selection_scores

    @staticmethod
    def _validate_observation(
        observation: AmortizedCalibrationObservation,
    ) -> None:
        if not isinstance(observation, AmortizedCalibrationObservation):
            raise ValueError("Invalid amortized calibration observation")
        CalibrationProfile._validate_observation(observation)

    @staticmethod
    def _validate_expected_query_count(value: int) -> None:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError("expected_query_count must be a positive integer")

    @staticmethod
    def _distance(
        observation: _AmortizedObservationAggregate,
        workload: WorkloadCharacteristics,
        *,
        index_reused: bool,
    ) -> float:
        return CalibrationProfile._distance(
            observation.representative,
            workload,
            index_reused=index_reused,
        )

    @staticmethod
    def _first_backend_cost(
        observation: _AmortizedObservationAggregate,
    ) -> float:
        return observation.index_build_time + observation.query_execution_time

    @staticmethod
    def _reused_backend_cost(
        observation: _AmortizedObservationAggregate,
    ) -> float:
        return observation.query_execution_time

    @staticmethod
    def _first_management_cost(
        observation: _AmortizedObservationAggregate,
    ) -> float:
        return observation.query_management_overhead_time

    @staticmethod
    def _reused_management_cost(
        observation: _AmortizedObservationAggregate,
    ) -> float:
        return observation.query_management_overhead_time

    @classmethod
    def _cold_warm_pairs(
        cls,
        observations: Sequence[_AmortizedObservationAggregate],
    ) -> list[
        tuple[_AmortizedObservationAggregate, _AmortizedObservationAggregate]
    ]:
        grouped: dict[
            tuple[Any, ...],
            dict[bool, _AmortizedObservationAggregate],
        ] = defaultdict(dict)
        for observation in observations:
            grouped[cls._base_signature(observation.representative)][
                observation.representative.index_reused
            ] = observation
        return [
            (states[False], states[True])
            for states in grouped.values()
            if False in states and True in states
        ]

    @classmethod
    def _aggregate(
        cls,
        observations: Sequence[AmortizedCalibrationObservation],
    ) -> list[_AmortizedObservationAggregate]:
        groups: dict[
            tuple[Any, ...],
            list[AmortizedCalibrationObservation],
        ] = defaultdict(list)
        for observation in observations:
            groups[cls._signature(observation)].append(observation)

        return [
            _AmortizedObservationAggregate(
                representative=group[0],
                total_time=float(statistics.median(
                    observation.total_time for observation in group
                )),
                index_build_time=float(statistics.median(
                    float(observation.index_build_time)
                    for observation in group
                    if observation.index_build_time is not None
                )),
                query_execution_time=float(statistics.median(
                    float(observation.query_execution_time)
                    for observation in group
                    if observation.query_execution_time is not None
                )),
                query_management_overhead_time=float(statistics.median(
                    float(observation.query_management_overhead_time)
                    for observation in group
                    if observation.query_management_overhead_time is not None
                )),
            )
            for group in groups.values()
        ]

    @staticmethod
    def _signature(
        observation: AmortizedCalibrationObservation,
    ) -> tuple[Any, ...]:
        return CalibrationProfile._signature(observation)

    @staticmethod
    def _base_signature(
        observation: AmortizedCalibrationObservation,
    ) -> tuple[Any, ...]:
        return (
            observation.query_type,
            observation.backend,
            observation.reference_point_count,
            observation.query_point_count,
            observation.query_radius,
            observation.expected_result_size,
            observation.spatial_extent,
            observation.point_density,
            observation.k,
            observation.range_extent,
            observation.range_center,
            observation.backend_parameters,
            observation.policy_mode,
            observation.reference_kind,
        )


@dataclass(frozen=True)
class _CoverageCostEstimate:
    """One bounded cost estimate used by the opt-in coverage-aware policy."""

    backend: str
    backend_cost: float
    management_cost: float
    workload_distance: float
    parameter_distance: float
    evidence_state: str
    source_cell_sizes: tuple[float, ...] = ()

    @property
    def predicted_cost(self) -> float:
        return self.backend_cost + self.management_cost

    @property
    def selection_score(self) -> float:
        return self.backend_cost * (
            1.0 + self.workload_distance + self.parameter_distance
        )


class CoverageAwareAmortizedCalibrationProfile(AmortizedCalibrationProfile):
    """Opt-in, parameter-aware evidence for amortized backend selection.

    The base amortized profile intentionally requires exact backend parameter
    signatures. This profile keeps that rule for every static backend setting
    and only estimates *costs* across bounded spatial-hash ``cell_size``
    observations. It never changes a backend plan, cache key, or index-reuse
    decision. A target index is always built or reused only under its exact
    parameter signature.
    """

    def __init__(
        self,
        observations: Iterable[AmortizedCalibrationObservation] = (),
        *,
        max_workload_distance: float = 3.0,
        max_interpolation_ratio: float = 4.0,
        max_extrapolation_ratio: float = 1.5,
    ) -> None:
        super().__init__(observations)
        self.max_workload_distance = self._positive_finite(
            max_workload_distance,
            "max_workload_distance",
        )
        self.max_interpolation_ratio = self._positive_finite(
            max_interpolation_ratio,
            "max_interpolation_ratio",
        )
        self.max_extrapolation_ratio = self._positive_finite(
            max_extrapolation_ratio,
            "max_extrapolation_ratio",
        )
        if self.max_interpolation_ratio < 1.0:
            raise ValueError("max_interpolation_ratio must be at least one")
        if self.max_extrapolation_ratio < 1.0:
            raise ValueError("max_extrapolation_ratio must be at least one")

    @staticmethod
    def _positive_finite(value: float, label: str) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be positive and finite") from exc
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"{label} must be positive and finite")
        return parsed

    def choose(
        self,
        workload: WorkloadCharacteristics,
        eligible_backends: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str] | None,
        policy_mode: str | None,
        expected_query_count: int,
        reference_kind: str,
        can_reuse_after_current_call: bool,
    ) -> tuple[str | None, str, dict[str, float], dict[str, float]]:
        """Keep the base profile's public return shape for direct callers."""

        selected, status, costs, scores, _, _ = self.choose_with_evidence(
            workload,
            eligible_backends,
            cache_hits=cache_hits,
            plan_parameter_signatures=plan_parameter_signatures,
            policy_mode=policy_mode,
            expected_query_count=expected_query_count,
            reference_kind=reference_kind,
            can_reuse_after_current_call=can_reuse_after_current_call,
        )
        return selected, status, costs, scores

    def choose_with_evidence(
        self,
        workload: WorkloadCharacteristics,
        eligible_backends: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str] | None,
        policy_mode: str | None,
        expected_query_count: int,
        reference_kind: str,
        can_reuse_after_current_call: bool,
    ) -> tuple[
        str | None,
        str,
        dict[str, float],
        dict[str, float],
        str,
        dict[str, Any],
    ]:
        """Choose only when every eligible backend has bounded evidence.

        Cost components remain separate until after a candidate has been chosen:
        cold build/first-query terms are accounted for once and warm query terms
        for the remaining requests. This mirrors the strict profile's model.
        """

        self._validate_expected_query_count(expected_query_count)
        if reference_kind not in SUPPORTED_REFERENCE_KINDS:
            raise ValueError("Invalid amortized calibration reference kind")

        parameter_signatures = plan_parameter_signatures or {}
        diagnostics: dict[str, Any] = {
            "matching_policy": "coverage_aware",
            "query_type": workload.query_type,
            "reference_kind": reference_kind,
            "execution_mode": policy_mode,
            "expected_query_count": expected_query_count,
            "can_reuse_after_current_call": can_reuse_after_current_call,
            "backends": {},
        }
        if not self._observations:
            diagnostics["fallback_reason"] = "missing_amortized_observations"
            return (
                None,
                "AMORTIZED_COVERAGE_INSUFFICIENT_EVIDENCE_FALLBACK",
                {},
                {},
                AMORTIZED_EVIDENCE_INSUFFICIENT,
                diagnostics,
            )

        filtered = self._aggregate([
            observation
            for observation in self._observations
            if observation.query_type == workload.query_type
            and observation.backend in eligible_backends
            and observation.reference_kind == reference_kind
            and observation.policy_mode == policy_mode
        ])
        estimates: dict[str, _CoverageCostEstimate] = {}
        missing_backends: list[str] = []
        for backend in eligible_backends:
            target_signature = parameter_signatures.get(backend)
            diagnostic, exact, static_spatial_hash = self._backend_diagnostic(
                workload,
                backend,
                target_signature=target_signature,
                reference_kind=reference_kind,
                policy_mode=policy_mode,
                expected_query_count=expected_query_count,
                cache_hit=cache_hits.get(backend, False),
                can_reuse_after_current_call=can_reuse_after_current_call,
            )
            backend_observations = [
                observation
                for observation in filtered
                if observation.representative.backend == backend
            ]
            estimate = self._estimate_from_aggregates(
                backend,
                exact,
                workload,
                cache_hit=cache_hits.get(backend, False),
                expected_query_count=expected_query_count,
                can_reuse_after_current_call=can_reuse_after_current_call,
                parameter_distance=0.0,
                source_cell_sizes=(),
            )
            # Only a spatial-hash cell size is allowed to vary, and only for
            # calibration cost estimation. All index/cache compatibility remains
            # governed by the exact target signature elsewhere in the engine.
            if (
                estimate is None
                and not exact
                and backend == "spatial_hash"
            ):
                estimate = self._parameter_aware_spatial_hash_estimate(
                    backend_observations,
                    target_signature,
                    workload,
                    cache_hit=cache_hits.get(backend, False),
                    expected_query_count=expected_query_count,
                    can_reuse_after_current_call=can_reuse_after_current_call,
                )

            if estimate is None:
                diagnostic["calibration_workload_coverage_insufficient"] = True
                missing_backends.append(backend)
            else:
                diagnostic.update({
                    "evidence_state": estimate.evidence_state,
                    "workload_distance": estimate.workload_distance,
                    "parameter_distance": estimate.parameter_distance,
                    "source_cell_sizes": list(estimate.source_cell_sizes),
                })
                estimates[backend] = estimate
            self._finalize_backend_diagnostic(diagnostic)
            diagnostics["backends"][backend] = diagnostic

        if missing_backends:
            diagnostics["fallback_reason"] = (
                "bounded_evidence_unavailable_for:" + ",".join(missing_backends)
            )
            diagnostics["missing_eligible_backends"] = missing_backends
            return (
                None,
                "AMORTIZED_COVERAGE_INSUFFICIENT_EVIDENCE_FALLBACK",
                {},
                {},
                AMORTIZED_EVIDENCE_INSUFFICIENT,
                diagnostics,
            )

        predicted_costs = {
            backend: estimate.predicted_cost
            for backend, estimate in estimates.items()
        }
        selection_scores = {
            backend: estimate.selection_score
            for backend, estimate in estimates.items()
        }
        selected = min(
            eligible_backends,
            key=lambda backend: selection_scores[backend],
        )
        selected_estimate = estimates[selected]
        evidence_state = selected_estimate.evidence_state
        status = {
            AMORTIZED_EVIDENCE_EXACT_COMPATIBLE: (
                "AMORTIZED_COVERAGE_EXACT_COMPATIBLE"
            ),
            AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED: (
                "AMORTIZED_COVERAGE_PARAMETER_AWARE_INTERPOLATED"
            ),
            AMORTIZED_EVIDENCE_EXTRAPOLATED: (
                "AMORTIZED_COVERAGE_EXTRAPOLATED_ESTIMATE"
            ),
        }[evidence_state]
        diagnostics.update({
            "selected_backend": selected,
            "selected_evidence_state": evidence_state,
            "selected_workload_distance": selected_estimate.workload_distance,
            "selected_parameter_distance": selected_estimate.parameter_distance,
            "selected_source_cell_sizes": list(
                selected_estimate.source_cell_sizes
            ),
        })
        return (
            selected,
            status,
            predicted_costs,
            selection_scores,
            evidence_state,
            diagnostics,
        )

    def _backend_diagnostic(
        self,
        workload: WorkloadCharacteristics,
        backend: str,
        *,
        target_signature: str | None,
        reference_kind: str,
        policy_mode: str | None,
        expected_query_count: int,
        cache_hit: bool,
        can_reuse_after_current_call: bool,
    ) -> tuple[
        dict[str, Any],
        list[_AmortizedObservationAggregate],
        list[_AmortizedObservationAggregate],
    ]:
        all_backend = [
            observation
            for observation in self._observations
            if observation.query_type == workload.query_type
            and observation.backend == backend
        ]
        matching_reference = [
            observation
            for observation in all_backend
            if observation.reference_kind == reference_kind
        ]
        matching_mode = [
            observation
            for observation in matching_reference
            if observation.policy_mode == policy_mode
        ]
        exact_raw = [
            observation
            for observation in matching_mode
            if observation.backend_parameters == target_signature
        ]
        static_spatial_hash_raw = [
            observation
            for observation in matching_mode
            if backend == "spatial_hash"
            and self._spatial_hash_cell_size(observation.backend_parameters)
            is not None
        ]
        exact = self._aggregate(exact_raw)
        static_spatial_hash = self._aggregate(static_spatial_hash_raw)
        pairing_pool = exact or static_spatial_hash
        pairs = self._cold_warm_pairs(pairing_pool)
        requires_pair = (
            not cache_hit
            and expected_query_count > 1
            and can_reuse_after_current_call
        )
        target_cell_size = self._spatial_hash_cell_size(target_signature)
        distances = [
            self._distance(
                observation,
                workload,
                index_reused=cache_hit,
            )
            for observation in (exact or static_spatial_hash)
        ]
        diagnostic: dict[str, Any] = {
            "target_backend_parameter_signature": target_signature,
            "target_spatial_hash_cell_size": target_cell_size,
            "observation_counts": {
                "query_type_and_backend": len(all_backend),
                "matching_reference_kind": len(matching_reference),
                "matching_execution_mode": len(matching_mode),
                "exact_parameter_signature": len(exact_raw),
                "static_spatial_hash_parameter_compatible": len(
                    static_spatial_hash_raw
                ),
                "cold": sum(
                    not observation.index_reused for observation in exact_raw
                ),
                "warm": sum(
                    observation.index_reused for observation in exact_raw
                ),
                "cold_warm_pairs": len(pairs),
            },
            "observed_backend_parameter_signatures": sorted({
                observation.backend_parameters for observation in matching_mode
            }),
            "observed_spatial_hash_cell_sizes": sorted({
                cell_size
                for cell_size in (
                    self._spatial_hash_cell_size(
                        observation.backend_parameters
                    )
                    for observation in matching_mode
                )
                if cell_size is not None
            }),
            "missing_backend_observations": not all_backend,
            "reference_kind_mismatch": bool(
                all_backend and not matching_reference
            ),
            "execution_mode_mismatch": bool(
                matching_reference and not matching_mode
            ),
            "backend_parameter_signature_mismatch": bool(
                matching_mode and not exact_raw
            ),
            "dynamic_spatial_hash_cell_size_mismatch": bool(
                backend == "spatial_hash"
                and matching_mode
                and not exact_raw
                and static_spatial_hash_raw
            ),
            "cold_warm_pairing_failure": bool(
                requires_pair and pairing_pool and not pairs
            ),
            "minimum_workload_distance": (
                min(distances) if distances else None
            ),
            "calibration_workload_coverage_insufficient": False,
        }
        return diagnostic, exact, static_spatial_hash

    def _estimate_from_aggregates(
        self,
        backend: str,
        observations: Sequence[_AmortizedObservationAggregate],
        workload: WorkloadCharacteristics,
        *,
        cache_hit: bool,
        expected_query_count: int,
        can_reuse_after_current_call: bool,
        parameter_distance: float,
        source_cell_sizes: tuple[float, ...],
    ) -> _CoverageCostEstimate | None:
        if not observations:
            return None
        if cache_hit:
            warm = [
                observation
                for observation in observations
                if observation.representative.index_reused
            ]
            if not warm:
                return None
            selected = min(
                warm,
                key=lambda observation: self._distance(
                    observation,
                    workload,
                    index_reused=True,
                ),
            )
            distance = self._distance(selected, workload, index_reused=True)
            backend_cost = (
                expected_query_count * self._reused_backend_cost(selected)
            )
            management_cost = (
                expected_query_count * self._reused_management_cost(selected)
            )
        else:
            cold = [
                observation
                for observation in observations
                if not observation.representative.index_reused
            ]
            if not cold:
                return None
            if expected_query_count > 1 and can_reuse_after_current_call:
                pairs = self._cold_warm_pairs(observations)
                if not pairs:
                    return None
                selected_cold, selected_warm = min(
                    pairs,
                    key=lambda pair: self._distance(
                        pair[0],
                        workload,
                        index_reused=False,
                    ),
                )
                distance = self._distance(
                    selected_cold,
                    workload,
                    index_reused=False,
                )
                backend_cost = self._first_backend_cost(selected_cold) + (
                    expected_query_count - 1
                ) * self._reused_backend_cost(selected_warm)
                management_cost = self._first_management_cost(selected_cold) + (
                    expected_query_count - 1
                ) * self._reused_management_cost(selected_warm)
            else:
                selected = min(
                    cold,
                    key=lambda observation: self._distance(
                        observation,
                        workload,
                        index_reused=False,
                    ),
                )
                distance = self._distance(selected, workload, index_reused=False)
                backend_cost = expected_query_count * self._first_backend_cost(
                    selected
                )
                management_cost = expected_query_count * self._first_management_cost(
                    selected
                )

        if distance > self.max_workload_distance:
            return None
        evidence_state = (
            AMORTIZED_EVIDENCE_EXACT_COMPATIBLE
            if math.isclose(distance, 0.0, abs_tol=1e-12)
            and math.isclose(parameter_distance, 0.0, abs_tol=1e-12)
            else AMORTIZED_EVIDENCE_EXTRAPOLATED
        )
        return _CoverageCostEstimate(
            backend=backend,
            backend_cost=backend_cost,
            management_cost=management_cost,
            workload_distance=distance,
            parameter_distance=parameter_distance,
            evidence_state=evidence_state,
            source_cell_sizes=source_cell_sizes,
        )

    def _parameter_aware_spatial_hash_estimate(
        self,
        observations: Sequence[_AmortizedObservationAggregate],
        target_signature: str | None,
        workload: WorkloadCharacteristics,
        *,
        cache_hit: bool,
        expected_query_count: int,
        can_reuse_after_current_call: bool,
    ) -> _CoverageCostEstimate | None:
        target_cell_size = self._spatial_hash_cell_size(target_signature)
        if target_cell_size is None:
            return None

        by_signature: dict[str, list[_AmortizedObservationAggregate]] = (
            defaultdict(list)
        )
        for observation in observations:
            signature = observation.representative.backend_parameters
            if self._spatial_hash_cell_size(signature) is not None:
                by_signature[str(signature)].append(observation)

        sources: dict[float, _CoverageCostEstimate] = {}
        for signature, grouped in by_signature.items():
            cell_size = self._spatial_hash_cell_size(signature)
            if cell_size is None:
                continue
            estimate = self._estimate_from_aggregates(
                "spatial_hash",
                grouped,
                workload,
                cache_hit=cache_hit,
                expected_query_count=expected_query_count,
                can_reuse_after_current_call=can_reuse_after_current_call,
                parameter_distance=0.0,
                source_cell_sizes=(cell_size,),
            )
            if estimate is None:
                continue
            current = sources.get(cell_size)
            if (
                current is None
                or estimate.workload_distance < current.workload_distance
            ):
                sources[cell_size] = estimate
        if not sources:
            return None

        lower = max(
            (cell_size for cell_size in sources if cell_size < target_cell_size),
            default=None,
        )
        upper = min(
            (cell_size for cell_size in sources if cell_size > target_cell_size),
            default=None,
        )
        if lower is not None and upper is not None:
            lower_ratio = target_cell_size / lower
            upper_ratio = upper / target_cell_size
            if (
                lower_ratio <= self.max_interpolation_ratio
                and upper_ratio <= self.max_interpolation_ratio
            ):
                lower_estimate = sources[lower]
                upper_estimate = sources[upper]
                weight = math.log(target_cell_size / lower) / math.log(
                    upper / lower
                )
                return _CoverageCostEstimate(
                    backend="spatial_hash",
                    backend_cost=(
                        lower_estimate.backend_cost * (1.0 - weight)
                        + upper_estimate.backend_cost * weight
                    ),
                    management_cost=(
                        lower_estimate.management_cost * (1.0 - weight)
                        + upper_estimate.management_cost * weight
                    ),
                    workload_distance=(
                        lower_estimate.workload_distance * (1.0 - weight)
                        + upper_estimate.workload_distance * weight
                    ),
                    parameter_distance=0.0,
                    evidence_state=AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED,
                    source_cell_sizes=(lower, upper),
                )

        nearest_cell_size = min(
            sources,
            key=lambda cell_size: (
                abs(math.log(cell_size / target_cell_size)),
                sources[cell_size].workload_distance,
                cell_size,
            ),
        )
        ratio = max(
            target_cell_size / nearest_cell_size,
            nearest_cell_size / target_cell_size,
        )
        if ratio > self.max_extrapolation_ratio:
            return None
        source = sources[nearest_cell_size]
        return _CoverageCostEstimate(
            backend="spatial_hash",
            backend_cost=source.backend_cost,
            management_cost=source.management_cost,
            workload_distance=source.workload_distance,
            parameter_distance=abs(
                math.log(nearest_cell_size / target_cell_size)
            ),
            evidence_state=AMORTIZED_EVIDENCE_EXTRAPOLATED,
            source_cell_sizes=(nearest_cell_size,),
        )

    @staticmethod
    def _spatial_hash_cell_size(signature: str | None) -> float | None:
        if signature is None:
            return None
        try:
            parameters = json.loads(signature)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(parameters, dict) or set(parameters) != {"cell_size"}:
            return None
        try:
            cell_size = float(parameters["cell_size"])
        except (TypeError, ValueError):
            return None
        return cell_size if math.isfinite(cell_size) and cell_size > 0 else None

    @staticmethod
    def _finalize_backend_diagnostic(diagnostic: dict[str, Any]) -> None:
        reason_keys = (
            "missing_backend_observations",
            "reference_kind_mismatch",
            "execution_mode_mismatch",
            "backend_parameter_signature_mismatch",
            "dynamic_spatial_hash_cell_size_mismatch",
            "cold_warm_pairing_failure",
            "calibration_workload_coverage_insufficient",
        )
        diagnostic["exclusion_reasons"] = [
            key for key in reason_keys if diagnostic.get(key)
        ]


class DiagnosticAmortizedCalibrationProfile(AmortizedCalibrationProfile):
    """Strict profile with structured exclusion diagnostics for benchmarking.

    It delegates the actual choice to the unchanged strict profile. A temporary
    coverage-aware view is used only to explain which observations would be
    excluded by strict parameter matching; it cannot affect selection, cache
    reuse, or public default behavior.
    """

    def choose_with_evidence(
        self,
        workload: WorkloadCharacteristics,
        eligible_backends: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str] | None,
        policy_mode: str | None,
        expected_query_count: int,
        reference_kind: str,
        can_reuse_after_current_call: bool,
    ) -> tuple[
        str | None,
        str,
        dict[str, float],
        dict[str, float],
        str,
        dict[str, Any],
    ]:
        selected, status, costs, scores = super().choose(
            workload,
            eligible_backends,
            cache_hits=cache_hits,
            plan_parameter_signatures=plan_parameter_signatures,
            policy_mode=policy_mode,
            expected_query_count=expected_query_count,
            reference_kind=reference_kind,
            can_reuse_after_current_call=can_reuse_after_current_call,
        )
        diagnostic_view = CoverageAwareAmortizedCalibrationProfile(
            self.observations
        )
        _, _, _, _, _, details = diagnostic_view.choose_with_evidence(
            workload,
            eligible_backends,
            cache_hits=cache_hits,
            plan_parameter_signatures=plan_parameter_signatures,
            policy_mode=policy_mode,
            expected_query_count=expected_query_count,
            reference_kind=reference_kind,
            can_reuse_after_current_call=can_reuse_after_current_call,
        )
        details["matching_policy"] = "strict_exact_parameter"
        details["strict_calibration_status"] = status
        details["strict_exact_parameter_requirement"] = (
            "Every eligible backend requires its exact backend parameter signature."
        )
        for backend_detail in (details.get("backends") or {}).values():
            exact_signature_count = int(
                (backend_detail.get("observation_counts") or {}).get(
                    "exact_parameter_signature",
                    0,
                )
            )
            backend_detail["strict_parameter_compatible"] = (
                exact_signature_count > 0
            )
            if exact_signature_count > 0:
                # The strict profile permits workload extrapolation after exact
                # parameter matching. The bounded coverage view must not label
                # that strictly compatible observation as excluded.
                backend_detail["calibration_workload_coverage_insufficient"] = False
                reasons = backend_detail.setdefault("exclusion_reasons", [])
                if "calibration_workload_coverage_insufficient" in reasons:
                    reasons.remove("calibration_workload_coverage_insufficient")
            if backend_detail.get("backend_parameter_signature_mismatch"):
                backend_detail["strict_exact_parameter_excluded"] = True
                reasons = backend_detail.setdefault("exclusion_reasons", [])
                if "strict_exact_parameter_required" not in reasons:
                    reasons.append("strict_exact_parameter_required")
        if selected is None:
            details["fallback_reason"] = status
        return (
            selected,
            status,
            costs,
            scores,
            _amortized_evidence_state_from_status(status),
            details,
        )


def _amortized_evidence_state_from_status(status: str) -> str:
    if status == "AMORTIZED_CALIBRATED_EXACT_WORKLOAD":
        return AMORTIZED_EVIDENCE_EXACT_COMPATIBLE
    if status == "AMORTIZED_CALIBRATION_EXTRAPOLATED_WORKLOAD":
        return AMORTIZED_EVIDENCE_EXTRAPOLATED
    return AMORTIZED_EVIDENCE_INSUFFICIENT


@dataclass
class StrategyDecisionTrace:
    """Auditable strategy-decision record included in every execution result."""

    selected_backend: str
    selection_reason: str
    workload_characteristics: WorkloadCharacteristics
    eligible_backends: list[str]
    rejected_backends: dict[str, str]
    calibration_status: str
    estimated_costs: dict[str, float]
    index_reused: bool = False
    selection_policy: str = SINGLE_QUERY
    expected_query_count: int | None = None
    predicted_series_costs: dict[str, float] | None = None
    amortized_selection_scores: dict[str, float] | None = None
    amortized_policy_applied: bool = False
    amortized_evidence_state: str = AMORTIZED_EVIDENCE_NOT_APPLICABLE
    amortized_evidence_details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_backend": self.selected_backend,
            "selection_reason": self.selection_reason,
            "workload_characteristics": self.workload_characteristics.to_dict(),
            "eligible_backends": list(self.eligible_backends),
            "rejected_backends": dict(self.rejected_backends),
            "calibration_status": self.calibration_status,
            "estimated_costs": dict(self.estimated_costs),
            "index_reused": self.index_reused,
            "selection_policy": self.selection_policy,
            "expected_query_count": self.expected_query_count,
            "predicted_series_costs": dict(self.predicted_series_costs or {}),
            "amortized_selection_scores": dict(
                self.amortized_selection_scores or {}
            ),
            "amortized_policy_applied": self.amortized_policy_applied,
            "amortized_evidence_state": self.amortized_evidence_state,
            "amortized_evidence_details": dict(
                self.amortized_evidence_details or {}
            ),
        }


@dataclass
class QueryExecutionResult:
    """Unified query payload plus mandatory selection and timing provenance."""

    result: Mapping[str, Any]
    selected_backend: str
    selection_reason: str
    workload_characteristics: WorkloadCharacteristics
    eligible_backends: list[str]
    rejected_backends: dict[str, str]
    build_time: float
    query_time: float
    total_time: float
    calibration_status: str
    index_reused: bool
    decision_trace: StrategyDecisionTrace
    workload_analysis_time: float = 0.0
    query_workload_analysis_time: float = 0.0
    dispatch_time: float = 0.0
    fingerprint_cache_lookup_time: float = 0.0
    reference_preparation_time: float = 0.0
    reference_validation_time: float = 0.0
    reference_statistics_time: float = 0.0
    fingerprint_generation_time: float = 0.0
    cache_lookup_time: float = 0.0
    backend_parameter_signature: str | None = None
    execution_mode: str | None = None
    prepared_reference_identity: str | None = None
    reference_storage_bytes: int | None = None
    selection_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": dict(self.result),
            "selected_backend": self.selected_backend,
            "selection_reason": self.selection_reason,
            "workload_characteristics": self.workload_characteristics.to_dict(),
            "eligible_backends": list(self.eligible_backends),
            "rejected_backends": dict(self.rejected_backends),
            "build_time": self.build_time,
            "query_time": self.query_time,
            "total_time": self.total_time,
            "calibration_status": self.calibration_status,
            "index_reused": self.index_reused,
            "workload_analysis_time": self.workload_analysis_time,
            "dispatch_time": self.dispatch_time,
            "selection_time": self.selection_time,
            "fingerprint_cache_lookup_time": (
                self.fingerprint_cache_lookup_time
            ),
            "reference_preparation_time": self.reference_preparation_time,
            "reference_validation_time": self.reference_validation_time,
            "reference_statistics_time": self.reference_statistics_time,
            "fingerprint_generation_time": self.fingerprint_generation_time,
            "query_workload_analysis_time": self.query_workload_analysis_time,
            "cache_lookup_time": self.cache_lookup_time,
            "index_build_time": self.build_time,
            "end_to_end_wall_clock_time": self.total_time,
            "backend_parameter_signature": self.backend_parameter_signature,
            "execution_mode": self.execution_mode,
            "prepared_reference_identity": self.prepared_reference_identity,
            "reference_storage_bytes": self.reference_storage_bytes,
            "strategy_decision_trace": self.decision_trace.to_dict(),
        }


@dataclass(frozen=True)
class _BackendPlan:
    backend: str
    parameters: tuple[tuple[str, Any], ...] = ()

    def parameter_dict(self) -> dict[str, Any]:
        return dict(self.parameters)


def _backend_parameter_signature(plan: _BackendPlan) -> str:
    """Canonical backend settings used by cache and calibration safety checks."""

    return json.dumps(
        plan.parameter_dict(),
        sort_keys=True,
        separators=(",", ":"),
    )


class CostAwareStrategySelector:
    """Select only eligible plans using a default or opt-in cost objective."""

    def __init__(
        self,
        calibration: CalibrationProfile | None = None,
        amortized_calibration: AmortizedCalibrationProfile | None = None,
        selection_policy: str = SINGLE_QUERY,
    ) -> None:
        if selection_policy not in SUPPORTED_SELECTION_POLICIES:
            raise ValueError(f"Unsupported selection policy: {selection_policy}")
        self.calibration = calibration or CalibrationProfile()
        self.amortized_calibration = (
            amortized_calibration or AmortizedCalibrationProfile()
        )
        self.selection_policy = selection_policy

    def select(
        self,
        workload: WorkloadCharacteristics,
        plans: Sequence[_BackendPlan],
        rejected_backends: Mapping[str, str],
        *,
        cache_hits: Mapping[str, bool],
        forced_backend: str | None = None,
        policy_mode: str | None = None,
        expected_query_count: int | None = None,
        reference_kind: str = REFERENCE_KIND_LEGACY,
        can_reuse_after_current_call: bool = False,
        pinned_backend: str | None = None,
        series_contract_available: bool = False,
    ) -> StrategyDecisionTrace:
        if expected_query_count is not None:
            if self.selection_policy != AMORTIZED_COST_AWARE:
                raise ValueError(
                    "expected_query_count requires the amortized_cost_aware policy"
                )
            AmortizedCalibrationProfile._validate_expected_query_count(
                expected_query_count
            )
        if not plans:
            raise ValueError(
                f"No eligible backend supports {workload.query_type}"
            )

        names = [plan.backend for plan in plans]
        parameter_signatures = {
            plan.backend: _backend_parameter_signature(plan)
            for plan in plans
        }
        estimated = {
            plan.backend: self._estimated_total_cost(
                plan.backend,
                workload,
                reused=cache_hits.get(plan.backend, False),
            )
            for plan in plans
        }
        predicted_series_costs: dict[str, float] | None = None
        amortized_selection_scores: dict[str, float] | None = None
        amortized_policy_applied = False
        amortized_evidence_state = AMORTIZED_EVIDENCE_NOT_APPLICABLE
        amortized_evidence_details: dict[str, Any] | None = None

        if pinned_backend is not None:
            if pinned_backend not in names:
                raise ValueError(
                    "Pinned amortized series backend is no longer eligible"
                )
            selected = pinned_backend
            calibration_status = "AMORTIZED_SERIES_PINNED"
            reason = (
                "Selected backend is pinned by the compatible amortized request "
                "series contract."
            )
            amortized_policy_applied = True
            amortized_evidence_state = AMORTIZED_EVIDENCE_SERIES_PINNED
        elif forced_backend is not None:
            if forced_backend not in names:
                reason = rejected_backends.get(
                    forced_backend,
                    "Not an eligible backend for this workload",
                )
                raise ValueError(
                    f"Backend {forced_backend!r} is unavailable: {reason}"
                )
            selected = forced_backend
            calibration_status = "FORCED_BACKEND"
            reason = "Backend was explicitly requested after capability validation."
            amortized_evidence_state = AMORTIZED_EVIDENCE_FORCED
        elif self.selection_policy == AMORTIZED_COST_AWARE:
            (
                selected,
                amortized_status,
                predicted_series_costs,
                amortized_selection_scores,
                amortized_evidence_state,
                amortized_evidence_details,
            ) = self._amortized_choice(
                workload,
                names,
                cache_hits=cache_hits,
                plan_parameter_signatures=parameter_signatures,
                policy_mode=policy_mode,
                expected_query_count=expected_query_count,
                reference_kind=reference_kind,
                can_reuse_after_current_call=can_reuse_after_current_call,
                series_contract_available=series_contract_available,
            )
            if selected is not None:
                amortized_policy_applied = True
                calibration_status = amortized_status
                if amortized_evidence_state == AMORTIZED_EVIDENCE_EXACT_COMPATIBLE:
                    reason = (
                        "Selected from separately measured index-build, first-query, "
                        "and reused-query request-series costs for exact compatible "
                        "calibration evidence; it is not a claim of global optimality."
                    )
                elif (
                    amortized_evidence_state
                    == AMORTIZED_EVIDENCE_PARAMETER_INTERPOLATED
                ):
                    reason = (
                        "Selected from bounded parameter-aware interpolation of "
                        "separately measured cold and warm request-series costs; "
                        "the target index still uses its exact cache signature."
                    )
                else:
                    reason = (
                        "Selected from separately measured request-series costs with "
                        "bounded workload or parameter extrapolation; it is not a "
                        "claim of global optimality."
                    )
            else:
                (
                    selected,
                    single_status,
                    single_reason,
                ) = self._single_query_choice(
                    workload,
                    names,
                    cache_hits=cache_hits,
                    plan_parameter_signatures=parameter_signatures,
                    policy_mode=policy_mode,
                    estimated=estimated,
                )
                calibration_status = f"{amortized_status}:{single_status}"
                reason = (
                    "Amortized series-cost selection was not used because its measured "
                    f"evidence is unavailable ({amortized_status}). Falling back to "
                    f"the existing single-query policy: {single_reason}"
                )
        else:
            (
                selected,
                calibration_status,
                reason,
            ) = self._single_query_choice(
                workload,
                names,
                cache_hits=cache_hits,
                plan_parameter_signatures=parameter_signatures,
                policy_mode=policy_mode,
                estimated=estimated,
            )

        return StrategyDecisionTrace(
            selected_backend=selected,
            selection_reason=reason,
            workload_characteristics=workload,
            eligible_backends=names,
            rejected_backends=dict(rejected_backends),
            calibration_status=calibration_status,
            estimated_costs=estimated,
            selection_policy=self.selection_policy,
            expected_query_count=(
                expected_query_count
                if self.selection_policy == AMORTIZED_COST_AWARE
                else None
            ),
            predicted_series_costs=predicted_series_costs,
            amortized_selection_scores=amortized_selection_scores,
            amortized_policy_applied=amortized_policy_applied,
            amortized_evidence_state=amortized_evidence_state,
            amortized_evidence_details=amortized_evidence_details,
        )

    def _amortized_choice(
        self,
        workload: WorkloadCharacteristics,
        names: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str],
        policy_mode: str | None,
        expected_query_count: int | None,
        reference_kind: str,
        can_reuse_after_current_call: bool,
        series_contract_available: bool,
    ) -> tuple[
        str | None,
        str,
        dict[str, float],
        dict[str, float],
        str,
        dict[str, Any],
    ]:
        if expected_query_count is None:
            return (
                None,
                "AMORTIZED_EXPECTED_QUERY_COUNT_UNAVAILABLE_FALLBACK",
                {},
                {},
                AMORTIZED_EVIDENCE_INSUFFICIENT,
                {"fallback_reason": "expected_query_count_unavailable"},
            )
        AmortizedCalibrationProfile._validate_expected_query_count(
            expected_query_count
        )
        if expected_query_count > 1 and not series_contract_available:
            return (
                None,
                "AMORTIZED_SERIES_CONTEXT_UNAVAILABLE_FALLBACK",
                {},
                {},
                AMORTIZED_EVIDENCE_INSUFFICIENT,
                {"fallback_reason": "amortized_series_context_unavailable"},
            )
        if isinstance(
            self.amortized_calibration,
            (
                CoverageAwareAmortizedCalibrationProfile,
                DiagnosticAmortizedCalibrationProfile,
            ),
        ):
            return self.amortized_calibration.choose_with_evidence(
                workload,
                names,
                cache_hits=cache_hits,
                plan_parameter_signatures=plan_parameter_signatures,
                policy_mode=policy_mode,
                expected_query_count=expected_query_count,
                reference_kind=reference_kind,
                can_reuse_after_current_call=can_reuse_after_current_call,
            )
        selected, status, costs, scores = self.amortized_calibration.choose(
            workload,
            names,
            cache_hits=cache_hits,
            plan_parameter_signatures=plan_parameter_signatures,
            policy_mode=policy_mode,
            expected_query_count=expected_query_count,
            reference_kind=reference_kind,
            can_reuse_after_current_call=can_reuse_after_current_call,
        )
        return (
            selected,
            status,
            costs,
            scores,
            _amortized_evidence_state_from_status(status),
            {},
        )

    def _single_query_choice(
        self,
        workload: WorkloadCharacteristics,
        names: Sequence[str],
        *,
        cache_hits: Mapping[str, bool],
        plan_parameter_signatures: Mapping[str, str],
        policy_mode: str | None,
        estimated: Mapping[str, float],
    ) -> tuple[str, str, str]:
        calibrated, calibration_status = self.calibration.choose(
            workload,
            names,
            cache_hits=cache_hits,
            plan_parameter_signatures=plan_parameter_signatures,
            policy_mode=policy_mode,
        )
        if calibrated is not None:
            if calibration_status == "CALIBRATED_EXACT_WORKLOAD":
                reason = (
                    "Selected from median measured calibration timings for an exact "
                    "workload signature; it is not a claim of global optimality."
                )
            else:
                reason = (
                    "Selected from median measured calibration timings with an "
                    "explicit workload-distance extrapolation penalty; it is not a "
                    "claim of global optimality."
                )
            return calibrated, calibration_status, reason

        selected = min(names, key=lambda name: estimated[name])
        return (
            selected,
            calibration_status,
            "Selected by an initial analytic cost heuristic because sufficient "
            "benchmark calibration is unavailable; this policy is not asserted to "
            "be optimal.",
        )

    @staticmethod
    def _estimated_total_cost(
        backend: str,
        workload: WorkloadCharacteristics,
        *,
        reused: bool,
    ) -> float:
        reference = float(workload.reference_point_count or 1)
        queries = float(
            1 if workload.query_type == RANGE else workload.query_point_count or 0
        )
        logarithmic = math.log2(max(reference, 2.0))
        expected = workload.expected_result_size
        expected = 1.0 if expected is None else max(expected, 0.0)
        build = 0.0 if reused else reference

        if backend == "brute_force":
            return queries * reference
        if backend == "kd_tree":
            return build * logarithmic + queries * logarithmic
        if backend == "leaf_kd_tree":
            return 0.8 * build * logarithmic + queries * (logarithmic + 16.0)
        if backend == "spatial_query_engine":
            query_factor = {
                NEAREST: logarithmic + 16.0,
                K_NEAREST: logarithmic + expected * math.log2(max(expected, 2.0)),
                RADIUS: logarithmic + expected,
                RANGE: logarithmic + expected,
            }.get(workload.query_type, logarithmic + expected)
            return 0.75 * build * logarithmic + queries * query_factor
        if backend == "spatial_hash":
            radius_factor = 1.0
            if workload.query_radius is not None:
                radius_factor += workload.query_radius
            return build + queries * (radius_factor + expected)
        if backend == "octree":
            return 0.9 * build * logarithmic + queries * (logarithmic + expected)
        if backend == "scipy_kdtree":
            query_factor = logarithmic + (
                expected if workload.query_type != K_NEAREST else expected * 0.5
            )
            return 0.55 * build * logarithmic + queries * query_factor
        if backend == "tumor_vessel_custom_kdtree":
            return 0.75 * build * logarithmic + queries * (logarithmic + 16.0)
        if backend == "tumor_vessel_scipy_kdtree":
            return 0.55 * build * logarithmic + queries * logarithmic
        if backend == "edt":
            grid = float(workload.crop_grid_voxels or 1)
            return grid + queries
        raise ValueError(f"No cost model for backend: {backend}")


class AdaptiveSpatialQueryEngine:
    """Unified adaptive interface for existing point and tumor-vessel queries.

    The default heuristic is deliberately provisional. Supply a
    :class:`CalibrationProfile` built from distinct calibration workloads to
    use measurement-guided single-request selection. To opt in to amortized
    selection, supply :class:`AmortizedCalibrationProfile`, set
    ``selection_policy=AMORTIZED_COST_AWARE``, and provide
    ``expected_query_count`` on each reusable point request. For a series longer
    than one request, also pass one stable ``amortized_series_id``. The count
    includes the current request and must equal the remaining count on later
    requests. The series models only an uninterrupted, same-reference,
    same-backend-parameter sequence that does not clear, invalidate, or evict
    the selected index. The engine pins the first amortized backend and rejects
    a continuation whose cache/reference contract is no longer valid.
    """

    def __init__(
        self,
        *,
        mode: str = UNRESTRICTED,
        calibration: CalibrationProfile | None = None,
        amortized_calibration: AmortizedCalibrationProfile | None = None,
        selection_policy: str = SINGLE_QUERY,
        registry: BackendCapabilityRegistry | None = None,
        leaf_size: int = 64,
        octree_leaf_size: int = 64,
        octree_max_depth: int = 24,
        max_edt_memory_bytes: int = DEFAULT_MAX_EDT_MEMORY_BYTES,
        cache_capacity: int | None = None,
    ) -> None:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported execution mode: {mode}")
        if (
            not isinstance(leaf_size, int)
            or isinstance(leaf_size, bool)
            or leaf_size <= 0
        ):
            raise ValueError("Invalid leaf size")
        if (
            not isinstance(octree_leaf_size, int)
            or isinstance(octree_leaf_size, bool)
            or octree_leaf_size <= 0
        ):
            raise ValueError("Invalid octree leaf size")
        if (
            not isinstance(octree_max_depth, int)
            or isinstance(octree_max_depth, bool)
            or octree_max_depth <= 0
        ):
            raise ValueError("Invalid octree max depth")
        if (
            not isinstance(max_edt_memory_bytes, int)
            or isinstance(max_edt_memory_bytes, bool)
            or max_edt_memory_bytes <= 0
        ):
            raise ValueError("Invalid EDT memory budget")
        _validate_cache_capacity(cache_capacity)

        self.mode = mode
        self.registry = registry or BackendCapabilityRegistry()
        self.analyzer = WorkloadAnalyzer()
        self.selector = CostAwareStrategySelector(
            calibration,
            amortized_calibration,
            selection_policy,
        )
        self.leaf_size = leaf_size
        self.octree_leaf_size = octree_leaf_size
        self.octree_max_depth = octree_max_depth
        self.max_edt_memory_bytes = max_edt_memory_bytes
        self.cache_capacity = cache_capacity
        self._index_cache: OrderedDict[tuple[Any, ...], _IndexCacheEntry] = (
            OrderedDict()
        )
        self._prepared_plan_cache: dict[tuple[Any, ...], tuple[_BackendPlan, ...]] = {}
        self._prepared_plan_references: dict[
            str,
            weakref.ReferenceType[PreparedPointCloud],
        ] = {}
        self._cache_counters: defaultdict[str, int] = defaultdict(int)
        self._amortized_series_contracts: dict[str, _AmortizedSeriesContract] = {}
        self._aborted_amortized_series_ids: set[str] = set()

    @property
    def calibration(self) -> CalibrationProfile:
        return self.selector.calibration

    @property
    def amortized_calibration(self) -> AmortizedCalibrationProfile:
        """Measured components used only by the opt-in amortized policy."""

        return self.selector.amortized_calibration

    @property
    def selection_policy(self) -> str:
        """The engine-wide objective used when no backend is forced."""

        return self.selector.selection_policy

    @property
    def cache_size(self) -> int:
        self._purge_stale_prepared_entries()
        return len(self._index_cache)

    @property
    def cache_statistics(self) -> dict[str, Any]:
        """Return cache/index lifecycle counters and clearly labeled estimates."""

        self._purge_stale_prepared_entries()
        return {
            "capacity": self.cache_capacity,
            "entries": len(self._index_cache),
            "hits": self._cache_counters["hits"],
            "misses": self._cache_counters["misses"],
            "evictions": self._cache_counters["evictions"],
            "invalidations": self._cache_counters["invalidations"],
            "clears": self._cache_counters["clears"],
            "cleared_entries": self._cache_counters["cleared_entries"],
            "stale_reference_purges": self._cache_counters[
                "stale_reference_purges"
            ],
            "stale_prepared_plan_purges": self._cache_counters[
                "stale_prepared_plan_purges"
            ],
            "index_build_count": self._cache_counters["index_build_count"],
            "index_reuse_count": self._cache_counters["index_reuse_count"],
            "prepared_plan_cache_entries": len(self._prepared_plan_cache),
            "prepared_plan_cache_hits": self._cache_counters[
                "prepared_plan_cache_hits"
            ],
            "prepared_plan_cache_misses": self._cache_counters[
                "prepared_plan_cache_misses"
            ],
            "estimated_cached_reference_bytes": sum(
                entry.reference_storage_bytes
                for entry in self._index_cache.values()
            ),
            "memory_accounting_note": (
                "estimated_cached_reference_bytes counts only the reference "
                "coordinate bytes associated with cache entries. It is not an "
                "OS-level memory limit or a complete index-memory measurement."
            ),
        }

    @property
    def cache_stats(self) -> dict[str, Any]:
        """Short alias for :attr:`cache_statistics`."""

        return self.cache_statistics

    def clear_cache(self) -> None:
        """Clear all reusable point indexes and prepared execution plans."""

        removed = len(self._index_cache)
        self._abort_all_amortized_series()
        self._index_cache.clear()
        self._prepared_plan_cache.clear()
        self._prepared_plan_references.clear()
        self._cache_counters["clears"] += 1
        self._cache_counters["cleared_entries"] += removed

    def invalidate_prepared(self, prepared: PreparedPointCloud) -> int:
        """Remove indexes and plans associated with one prepared reference."""

        if not isinstance(prepared, PreparedPointCloud):
            raise TypeError("prepared must be a PreparedPointCloud")
        self._abort_amortized_series_for_prepared(prepared)
        keys = [
            key
            for key, entry in self._index_cache.items()
            if entry.reference_identity == prepared.identity
        ]
        for key in keys:
            self._index_cache.pop(key, None)
        plan_keys = [
            key
            for key in self._prepared_plan_cache
            if key[0] == prepared.identity
        ]
        for key in plan_keys:
            self._prepared_plan_cache.pop(key, None)
        self._prepared_plan_references.pop(prepared.identity, None)
        self._cache_counters["invalidations"] += len(keys)
        return len(keys)

    def invalidate_reference(self, prepared: PreparedPointCloud) -> int:
        """Alias for :meth:`invalidate_prepared`."""

        return self.invalidate_prepared(prepared)

    def clear_prepared_cache(self, prepared: PreparedPointCloud) -> int:
        """Alias for reference-specific prepared cache invalidation."""

        return self.invalidate_prepared(prepared)

    def set_cache_capacity(self, cache_capacity: int | None) -> None:
        """Set the LRU entry capacity; ``None`` keeps the cache unbounded."""

        _validate_cache_capacity(cache_capacity)
        if cache_capacity != self.cache_capacity:
            self._abort_all_amortized_series()
        self.cache_capacity = cache_capacity
        self._enforce_cache_capacity()

    @staticmethod
    def _validate_amortized_series_id(value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("amortized_series_id must be a non-empty string")
        return value

    @staticmethod
    def _prepared_series_reference_identity(
        prepared: PreparedPointCloud,
    ) -> str:
        return f"{prepared.identity}:{prepared.fingerprint}"

    @staticmethod
    def _amortized_workload_signature(
        workload: WorkloadCharacteristics,
    ) -> tuple[Any, ...]:
        """Features whose change invalidates a declared homogeneous series."""

        return (
            workload.query_type,
            workload.query_point_count,
            workload.k,
            workload.query_radius,
            workload.expected_result_size,
            workload.range_extent,
            workload.range_center,
        )

    def _existing_amortized_series_contract(
        self,
        amortized_series_id: str | None,
        *,
        query_type: str,
        reference_kind: str,
        reference_identity: str,
        workload_signature: tuple[Any, ...],
        expected_query_count: int | None,
        plans: Sequence[_BackendPlan],
        cache_hits: Mapping[str, bool],
    ) -> _AmortizedSeriesContract | None:
        series_id = self._validate_amortized_series_id(amortized_series_id)
        if series_id is None:
            return None
        if expected_query_count is not None:
            AmortizedCalibrationProfile._validate_expected_query_count(
                expected_query_count
            )
        if series_id in self._aborted_amortized_series_ids:
            raise ValueError(
                "Amortized series was invalidated; begin a new series with a new ID"
            )
        contract = self._amortized_series_contracts.get(series_id)
        if contract is None:
            return None
        if expected_query_count != contract.remaining_query_count:
            self._abort_amortized_series(series_id)
            raise ValueError(
                "Amortized series expected_query_count must equal the remaining "
                "request count"
            )
        if (
            contract.query_type != query_type
            or contract.reference_kind != reference_kind
            or contract.reference_identity != reference_identity
            or contract.workload_signature != workload_signature
            or contract.execution_mode != self.mode
        ):
            self._abort_amortized_series(series_id)
            raise ValueError(
                "Amortized series reference, workload, query type, or execution mode "
                "changed"
            )
        matching_plan = next(
            (
                plan
                for plan in plans
                if plan.backend == contract.backend
                and _backend_parameter_signature(plan)
                == contract.backend_parameter_signature
            ),
            None,
        )
        if matching_plan is None:
            self._abort_amortized_series(series_id)
            raise ValueError(
                "Amortized series backend parameters are no longer compatible"
            )
        if contract.expects_reuse and not cache_hits.get(contract.backend, False):
            self._abort_amortized_series(series_id)
            raise ValueError(
                "Amortized series index reuse is no longer available"
            )
        return contract

    def _advance_amortized_series(
        self,
        amortized_series_id: str | None,
        *,
        trace: StrategyDecisionTrace,
        query_type: str,
        reference_kind: str,
        reference_identity: str,
        workload_signature: tuple[Any, ...],
        plan: _BackendPlan,
        expected_query_count: int | None,
        can_reuse_after_current_call: bool,
    ) -> None:
        series_id = self._validate_amortized_series_id(amortized_series_id)
        if series_id is None or not trace.amortized_policy_applied:
            return
        if expected_query_count is None:
            return
        existing = self._amortized_series_contracts.get(series_id)
        if existing is not None:
            if existing.remaining_query_count <= 1:
                self._amortized_series_contracts.pop(series_id, None)
            else:
                self._amortized_series_contracts[series_id] = (
                    _AmortizedSeriesContract(
                        query_type=existing.query_type,
                        reference_kind=existing.reference_kind,
                        reference_identity=existing.reference_identity,
                        workload_signature=existing.workload_signature,
                        backend=existing.backend,
                        backend_parameter_signature=(
                            existing.backend_parameter_signature
                        ),
                        execution_mode=existing.execution_mode,
                        remaining_query_count=(
                            existing.remaining_query_count - 1
                        ),
                        expects_reuse=existing.expects_reuse,
                    )
                )
            return
        if expected_query_count <= 1:
            return
        self._amortized_series_contracts[series_id] = _AmortizedSeriesContract(
            query_type=query_type,
            reference_kind=reference_kind,
            reference_identity=reference_identity,
            workload_signature=workload_signature,
            backend=plan.backend,
            backend_parameter_signature=_backend_parameter_signature(plan),
            execution_mode=self.mode,
            remaining_query_count=expected_query_count - 1,
            expects_reuse=can_reuse_after_current_call,
        )

    def _abort_amortized_series(self, series_id: str) -> None:
        self._amortized_series_contracts.pop(series_id, None)
        self._aborted_amortized_series_ids.add(series_id)

    def _abort_all_amortized_series(self) -> None:
        self._aborted_amortized_series_ids.update(
            self._amortized_series_contracts
        )
        self._amortized_series_contracts.clear()

    def _abort_amortized_series_for_prepared(
        self,
        prepared: PreparedPointCloud,
    ) -> None:
        reference_identity = self._prepared_series_reference_identity(prepared)
        for series_id, contract in tuple(
            self._amortized_series_contracts.items()
        ):
            if contract.reference_identity == reference_identity:
                self._abort_amortized_series(series_id)

    def prepare_point_cloud(self, reference_points: Any) -> PreparedPointCloud:
        """Create an independently owned immutable reference for reuse."""

        return PreparedPointCloud(reference_points)

    def prepare_reference(self, reference_points: Any) -> PreparedPointCloud:
        """Alias for :meth:`prepare_point_cloud`."""

        return self.prepare_point_cloud(reference_points)

    def execute(
        self,
        query_type: str,
        *,
        reference_points: Any | None = None,
        query_points: Any | None = None,
        k: int | None = None,
        radius: float | None = None,
        lower: Any | None = None,
        upper: Any | None = None,
        mask: Any | None = None,
        dataset: str = "Task08",
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        if query_type == NEAREST:
            return self.nearest_neighbor(
                reference_points,
                query_points,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == K_NEAREST:
            return self.k_nearest_neighbors(
                reference_points,
                query_points,
                k=k,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == RADIUS:
            return self.radius_search(
                reference_points,
                query_points,
                radius=radius,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == RANGE:
            return self.bounding_box_range_search(
                reference_points,
                lower=lower,
                upper=upper,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == TUMOR_VESSEL:
            if expected_query_count is not None or amortized_series_id is not None:
                raise ValueError(
                    "Amortized series inputs are supported only for reusable point queries"
                )
            return self.tumor_to_vessel_distance_analysis(
                mask,
                dataset=dataset,
                backend=backend,
            )
        raise ValueError(f"Unsupported query type: {query_type}")

    def nearest_neighbor(
        self,
        reference_points: Any,
        query_points: Any,
        *,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        if isinstance(reference_points, PreparedPointCloud):
            return self.nearest_neighbor_prepared(
                reference_points,
                query_points,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        return self._execute_point_query(
            NEAREST,
            reference_points,
            query_points,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def k_nearest_neighbors(
        self,
        reference_points: Any,
        query_points: Any,
        *,
        k: int | None,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        if isinstance(reference_points, PreparedPointCloud):
            return self.k_nearest_neighbors_prepared(
                reference_points,
                query_points,
                k=k,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        return self._execute_point_query(
            K_NEAREST,
            reference_points,
            query_points,
            k=k,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def radius_search(
        self,
        reference_points: Any,
        query_points: Any,
        *,
        radius: float | None,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        if isinstance(reference_points, PreparedPointCloud):
            return self.radius_search_prepared(
                reference_points,
                query_points,
                radius=radius,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        return self._execute_point_query(
            RADIUS,
            reference_points,
            query_points,
            radius=radius,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def bounding_box_range_search(
        self,
        reference_points: Any,
        *,
        lower: Any,
        upper: Any,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        if isinstance(reference_points, PreparedPointCloud):
            return self.bounding_box_range_search_prepared(
                reference_points,
                lower=lower,
                upper=upper,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        return self._execute_point_query(
            RANGE,
            reference_points,
            None,
            lower=lower,
            upper=upper,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def execute_prepared(
        self,
        query_type: str,
        prepared: PreparedPointCloud,
        *,
        query_points: Any | None = None,
        k: int | None = None,
        radius: float | None = None,
        lower: Any | None = None,
        upper: Any | None = None,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        """Execute one supported point query against a prepared reference."""

        if query_type == NEAREST:
            return self.nearest_neighbor_prepared(
                prepared,
                query_points,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == K_NEAREST:
            return self.k_nearest_neighbors_prepared(
                prepared,
                query_points,
                k=k,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == RADIUS:
            return self.radius_search_prepared(
                prepared,
                query_points,
                radius=radius,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        if query_type == RANGE:
            return self.bounding_box_range_search_prepared(
                prepared,
                lower=lower,
                upper=upper,
                backend=backend,
                use_cache=use_cache,
                expected_query_count=expected_query_count,
                amortized_series_id=amortized_series_id,
            )
        raise ValueError(
            "PreparedPointCloud supports nearest, k-nearest, radius, and "
            "bounding-box range queries only"
        )

    def nearest_neighbor_prepared(
        self,
        prepared: PreparedPointCloud,
        query_points: Any,
        *,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        return self._execute_prepared_point_query(
            NEAREST,
            prepared,
            query_points,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def k_nearest_neighbors_prepared(
        self,
        prepared: PreparedPointCloud,
        query_points: Any,
        *,
        k: int | None,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        return self._execute_prepared_point_query(
            K_NEAREST,
            prepared,
            query_points,
            k=k,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def radius_search_prepared(
        self,
        prepared: PreparedPointCloud,
        query_points: Any,
        *,
        radius: float | None,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        return self._execute_prepared_point_query(
            RADIUS,
            prepared,
            query_points,
            radius=radius,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def bounding_box_range_search_prepared(
        self,
        prepared: PreparedPointCloud,
        *,
        lower: Any,
        upper: Any,
        backend: str | None = None,
        use_cache: bool = True,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        return self._execute_prepared_point_query(
            RANGE,
            prepared,
            None,
            lower=lower,
            upper=upper,
            backend=backend,
            use_cache=use_cache,
            expected_query_count=expected_query_count,
            amortized_series_id=amortized_series_id,
        )

    def tumor_to_vessel_distance_analysis(
        self,
        mask: Any,
        *,
        dataset: str = "Task08",
        backend: str | None = None,
    ) -> QueryExecutionResult:
        started = time.perf_counter()
        workload = self.analyzer.analyze_tumor_vessel(
            mask,
            dataset,
            edt_memory_budget_bytes=self.max_edt_memory_bytes,
        )
        eligible, rejected = self.registry.eligibility(TUMOR_VESSEL, self.mode)

        plans: list[_BackendPlan] = []
        for capability in eligible:
            if capability.name == "edt":
                if workload.edt_geometry_compatible is not True:
                    rejected[capability.name] = (
                        "EDT requires orthogonal voxel axes"
                    )
                    continue
                if (
                    workload.estimated_edt_peak_memory_bytes is not None
                    and workload.edt_memory_budget_bytes is not None
                    and workload.estimated_edt_peak_memory_bytes
                    > workload.edt_memory_budget_bytes
                ):
                    rejected[capability.name] = (
                        "EDT conservative peak-memory estimate "
                        f"({workload.estimated_edt_peak_memory_bytes} bytes) "
                        "exceeds configured safety budget "
                        f"({workload.edt_memory_budget_bytes} bytes)"
                    )
                    continue
            plans.append(_BackendPlan(capability.name))

        trace = self.selector.select(
            workload,
            plans,
            rejected,
            cache_hits={plan.backend: False for plan in plans},
            forced_backend=backend,
            policy_mode=self.mode,
        )
        method = {
            "tumor_vessel_custom_kdtree": "custom_kdtree",
            "tumor_vessel_scipy_kdtree": "scipy_kdtree",
            "edt": "edt",
        }[trace.selected_backend]

        analysis = compute_tumor_vessel_distances(
            mask,
            dataset,
            method=method,
            leaf_size=self.leaf_size,
        )
        total_time = time.perf_counter() - started
        trace.index_reused = False
        return QueryExecutionResult(
            result=analysis,
            selected_backend=trace.selected_backend,
            selection_reason=trace.selection_reason,
            workload_characteristics=workload,
            eligible_backends=trace.eligible_backends,
            rejected_backends=trace.rejected_backends,
            build_time=float(analysis["build_seconds"]),
            query_time=float(analysis["query_seconds"]),
            total_time=total_time,
            calibration_status=trace.calibration_status,
            index_reused=False,
            decision_trace=trace,
        )

    def _execute_prepared_point_query(
        self,
        query_type: str,
        prepared: PreparedPointCloud,
        query_points: Any | None,
        *,
        k: int | None = None,
        radius: float | None = None,
        lower: Any | None = None,
        upper: Any | None = None,
        backend: str | None = None,
        use_cache: bool,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        """Execute a point query without revalidating or rescanning reference data."""

        if not isinstance(prepared, PreparedPointCloud):
            raise TypeError("prepared must be a PreparedPointCloud")
        started = time.perf_counter()
        reference = prepared._internal_coordinates()

        queries: np.ndarray | None = None
        bounds_lower: np.ndarray | None = None
        bounds_upper: np.ndarray | None = None
        if query_type in {NEAREST, K_NEAREST, RADIUS}:
            queries = validate_points(query_points)
        if query_type == K_NEAREST:
            k = _validate_k(k, prepared.point_count)
        if query_type == RADIUS:
            radius = _validate_radius(radius)
        if query_type == RANGE:
            bounds_lower, bounds_upper = _validate_range(lower, upper)

        dispatch_started = time.perf_counter()
        plans, rejected = self._prepared_execution_plans(
            query_type,
            prepared,
            radius=radius,
        )
        before_cache_probe = time.perf_counter()

        cache_keys: dict[str, tuple[Any, ...]] = {}
        cache_entries: dict[str, _IndexCacheEntry | None] = {}
        cache_hits: dict[str, bool] = {}
        cache_lookup_started = time.perf_counter()
        if use_cache:
            self._purge_stale_prepared_entries()
            for candidate in plans:
                cache_key = self._prepared_cache_key(candidate, prepared)
                cache_keys[candidate.backend] = cache_key
                entry = self._lookup_index_cache(cache_key, prepared=prepared)
                cache_entries[candidate.backend] = entry
                cache_hits[candidate.backend] = entry is not None
        else:
            cache_hits = {candidate.backend: False for candidate in plans}
        cache_lookup_time = time.perf_counter() - cache_lookup_started

        analysis_started = time.perf_counter()
        workload = self.analyzer.analyze_prepared_points(
            query_type,
            prepared,
            queries,
            radius=radius,
            k=k,
            lower=bounds_lower,
            upper=bounds_upper,
            index_reuse_available=any(cache_hits.values()),
            query_points_validated=True,
        )
        workload_analysis_time = time.perf_counter() - analysis_started
        query_workload_analysis_time = workload_analysis_time

        series_reference_identity = self._prepared_series_reference_identity(
            prepared
        )
        series_contract = self._existing_amortized_series_contract(
            amortized_series_id,
            query_type=query_type,
            reference_kind=REFERENCE_KIND_PREPARED,
            reference_identity=series_reference_identity,
            workload_signature=self._amortized_workload_signature(workload),
            expected_query_count=expected_query_count,
            plans=plans,
            cache_hits=cache_hits,
        )
        selection_started = time.perf_counter()
        trace = self.selector.select(
            workload,
            plans,
            rejected,
            cache_hits=cache_hits,
            forced_backend=backend,
            policy_mode=self.mode,
            expected_query_count=expected_query_count,
            reference_kind=REFERENCE_KIND_PREPARED,
            can_reuse_after_current_call=(
                use_cache and self.cache_capacity != 0
            ),
            pinned_backend=(
                None if series_contract is None else series_contract.backend
            ),
            series_contract_available=amortized_series_id is not None,
        )
        selection_time = time.perf_counter() - selection_started
        plan = next(
            candidate
            for candidate in plans
            if candidate.backend == trace.selected_backend
        )
        dispatch_time = (before_cache_probe - dispatch_started) + selection_time
        index, build_time, index_reused = self._get_index(
            plan,
            reference,
            use_cache=use_cache,
            cache_key=cache_keys.get(plan.backend),
            cached_entry=cache_entries.get(plan.backend),
            prepared=prepared,
        )

        query_started = time.perf_counter()
        payload = self._execute_backend_query(
            query_type,
            index,
            plan.backend,
            queries,
            k=k,
            radius=radius,
            lower=bounds_lower,
            upper=bounds_upper,
        )
        query_time = time.perf_counter() - query_started
        total_time = time.perf_counter() - started

        self._advance_amortized_series(
            amortized_series_id,
            trace=trace,
            query_type=query_type,
            reference_kind=REFERENCE_KIND_PREPARED,
            reference_identity=series_reference_identity,
            workload_signature=self._amortized_workload_signature(workload),
            plan=plan,
            expected_query_count=expected_query_count,
            can_reuse_after_current_call=(
                use_cache and self.cache_capacity != 0
            ),
        )
        trace.index_reused = index_reused
        return QueryExecutionResult(
            result=payload,
            selected_backend=plan.backend,
            selection_reason=trace.selection_reason,
            workload_characteristics=workload,
            eligible_backends=trace.eligible_backends,
            rejected_backends=trace.rejected_backends,
            build_time=build_time,
            query_time=query_time,
            total_time=total_time,
            calibration_status=trace.calibration_status,
            index_reused=index_reused,
            decision_trace=trace,
            workload_analysis_time=workload_analysis_time,
            query_workload_analysis_time=query_workload_analysis_time,
            dispatch_time=dispatch_time,
            selection_time=selection_time,
            fingerprint_cache_lookup_time=cache_lookup_time,
            cache_lookup_time=cache_lookup_time,
            backend_parameter_signature=_backend_parameter_signature(plan),
            execution_mode=self.mode,
            prepared_reference_identity=prepared.identity,
            reference_storage_bytes=prepared.reference_storage_bytes,
        )

    def _execute_point_query(
        self,
        query_type: str,
        reference_points: Any,
        query_points: Any | None,
        *,
        k: int | None = None,
        radius: float | None = None,
        lower: Any | None = None,
        upper: Any | None = None,
        backend: str | None = None,
        use_cache: bool,
        expected_query_count: int | None = None,
        amortized_series_id: str | None = None,
    ) -> QueryExecutionResult:
        """Execute the backwards-compatible ndarray path.

        It retains content-addressed cache reuse but now calculates a reference
        fingerprint only once per call and keeps reference statistics separate
        from query-specific workload analysis.
        """

        started = time.perf_counter()
        reference_validation_started = time.perf_counter()
        reference = validate_points(reference_points)
        if len(reference) == 0:
            raise ValueError("Empty reference points")
        reference_validation_time = (
            time.perf_counter() - reference_validation_started
        )

        queries: np.ndarray | None = None
        bounds_lower: np.ndarray | None = None
        bounds_upper: np.ndarray | None = None
        if query_type in {NEAREST, K_NEAREST, RADIUS}:
            queries = validate_points(query_points)
        if query_type == K_NEAREST:
            k = _validate_k(k, len(reference))
        if query_type == RADIUS:
            radius = _validate_radius(radius)
        if query_type == RANGE:
            bounds_lower, bounds_upper = _validate_range(lower, upper)

        reference_statistics_started = time.perf_counter()
        reference_statistics = _reference_spatial_statistics(reference)
        reference_statistics_time = (
            time.perf_counter() - reference_statistics_started
        )

        dispatch_started = time.perf_counter()
        eligible, rejected = self.registry.eligibility(query_type, self.mode)
        plans = self._point_backend_plans_from_statistics(
            query_type,
            reference_statistics,
            radius=radius,
        )
        allowed = {capability.name for capability in eligible}
        plans = [plan for plan in plans if plan.backend in allowed]
        before_cache_probe = time.perf_counter()

        cache_keys: dict[str, tuple[Any, ...]] = {}
        cache_entries: dict[str, _IndexCacheEntry | None] = {}
        cache_hits: dict[str, bool] = {}
        fingerprint_generation_time = 0.0
        fingerprint: str | None = None
        cache_lookup_time = 0.0
        if use_cache:
            self._purge_stale_prepared_entries()
            fingerprint_started = time.perf_counter()
            fingerprint = _point_fingerprint(reference)
            fingerprint_generation_time = time.perf_counter() - fingerprint_started
            cache_lookup_started = time.perf_counter()
            for candidate in plans:
                cache_key = self._cache_key_from_fingerprint(
                    candidate,
                    fingerprint,
                )
                cache_keys[candidate.backend] = cache_key
                entry = self._lookup_index_cache(cache_key)
                cache_entries[candidate.backend] = entry
                cache_hits[candidate.backend] = entry is not None
            cache_lookup_time = time.perf_counter() - cache_lookup_started
        else:
            cache_hits = {candidate.backend: False for candidate in plans}
        fingerprint_cache_lookup_time = (
            fingerprint_generation_time + cache_lookup_time
        )

        analysis_started = time.perf_counter()
        workload = self.analyzer._analyze_reference_statistics(
            query_type,
            reference_statistics,
            queries,
            radius=radius,
            k=k,
            lower=bounds_lower,
            upper=bounds_upper,
            index_reuse_available=any(cache_hits.values()),
        )
        query_workload_analysis_time = time.perf_counter() - analysis_started
        # Keep the longstanding workload-analysis field as a roll-up while
        # exposing the reference-only and query-only portions separately.
        workload_analysis_time = (
            reference_statistics_time + query_workload_analysis_time
        )
        series_reference_identity = ""
        if amortized_series_id is not None:
            if fingerprint is None:
                series_fingerprint_started = time.perf_counter()
                fingerprint = _point_fingerprint(reference)
                fingerprint_generation_time += (
                    time.perf_counter() - series_fingerprint_started
                )
                fingerprint_cache_lookup_time = (
                    fingerprint_generation_time + cache_lookup_time
                )
            series_reference_identity = fingerprint
        series_contract = self._existing_amortized_series_contract(
            amortized_series_id,
            query_type=query_type,
            reference_kind=REFERENCE_KIND_LEGACY,
            reference_identity=series_reference_identity,
            workload_signature=self._amortized_workload_signature(workload),
            expected_query_count=expected_query_count,
            plans=plans,
            cache_hits=cache_hits,
        )
        selection_started = time.perf_counter()
        trace = self.selector.select(
            workload,
            plans,
            rejected,
            cache_hits=cache_hits,
            forced_backend=backend,
            policy_mode=self.mode,
            expected_query_count=expected_query_count,
            reference_kind=REFERENCE_KIND_LEGACY,
            can_reuse_after_current_call=(
                use_cache and self.cache_capacity != 0
            ),
            pinned_backend=(
                None if series_contract is None else series_contract.backend
            ),
            series_contract_available=amortized_series_id is not None,
        )
        selection_time = time.perf_counter() - selection_started
        plan = next(
            candidate
            for candidate in plans
            if candidate.backend == trace.selected_backend
        )
        dispatch_time = (before_cache_probe - dispatch_started) + selection_time
        index, build_time, index_reused = self._get_index(
            plan,
            reference,
            use_cache=use_cache,
            cache_key=cache_keys.get(plan.backend),
            cached_entry=cache_entries.get(plan.backend),
            reference_fingerprint=(
                None if not use_cache else fingerprint
            ),
        )

        query_started = time.perf_counter()
        payload = self._execute_backend_query(
            query_type,
            index,
            plan.backend,
            queries,
            k=k,
            radius=radius,
            lower=bounds_lower,
            upper=bounds_upper,
        )
        query_time = time.perf_counter() - query_started
        total_time = time.perf_counter() - started

        self._advance_amortized_series(
            amortized_series_id,
            trace=trace,
            query_type=query_type,
            reference_kind=REFERENCE_KIND_LEGACY,
            reference_identity=series_reference_identity,
            workload_signature=self._amortized_workload_signature(workload),
            plan=plan,
            expected_query_count=expected_query_count,
            can_reuse_after_current_call=(
                use_cache and self.cache_capacity != 0
            ),
        )
        trace.index_reused = index_reused
        return QueryExecutionResult(
            result=payload,
            selected_backend=plan.backend,
            selection_reason=trace.selection_reason,
            workload_characteristics=workload,
            eligible_backends=trace.eligible_backends,
            rejected_backends=trace.rejected_backends,
            build_time=build_time,
            query_time=query_time,
            total_time=total_time,
            calibration_status=trace.calibration_status,
            index_reused=index_reused,
            decision_trace=trace,
            workload_analysis_time=workload_analysis_time,
            query_workload_analysis_time=query_workload_analysis_time,
            dispatch_time=dispatch_time,
            selection_time=selection_time,
            fingerprint_cache_lookup_time=fingerprint_cache_lookup_time,
            reference_validation_time=reference_validation_time,
            reference_statistics_time=reference_statistics_time,
            fingerprint_generation_time=fingerprint_generation_time,
            cache_lookup_time=cache_lookup_time,
            backend_parameter_signature=_backend_parameter_signature(plan),
            execution_mode=self.mode,
            reference_storage_bytes=int(reference.nbytes),
        )

    def _point_backend_plans(
        self,
        query_type: str,
        reference: np.ndarray,
        *,
        radius: float | None,
    ) -> list[_BackendPlan]:
        """Build legacy plans from observed reference geometry."""

        return self._point_backend_plans_from_statistics(
            query_type,
            _reference_spatial_statistics(reference),
            radius=radius,
        )

    def _point_backend_plans_from_statistics(
        self,
        query_type: str,
        reference: _ReferenceSpatialStatistics,
        *,
        radius: float | None,
    ) -> list[_BackendPlan]:
        if query_type == NEAREST:
            return [
                _BackendPlan("brute_force"),
                _BackendPlan("kd_tree"),
                _BackendPlan("leaf_kd_tree", (("leaf_size", self.leaf_size),)),
                _BackendPlan(
                    "spatial_query_engine",
                    (("leaf_size", self.leaf_size),),
                ),
                _BackendPlan("scipy_kdtree"),
            ]
        if query_type == K_NEAREST:
            return [
                _BackendPlan(
                    "spatial_query_engine",
                    (("leaf_size", self.leaf_size),),
                ),
                _BackendPlan("scipy_kdtree"),
            ]
        if query_type == RADIUS:
            cell_size = _adaptive_cell_size_from_statistics(reference, radius)
            return [
                _BackendPlan(
                    "spatial_query_engine",
                    (("leaf_size", self.leaf_size),),
                ),
                _BackendPlan("spatial_hash", (("cell_size", cell_size),)),
                _BackendPlan(
                    "octree",
                    (
                        ("leaf_size", self.octree_leaf_size),
                        ("max_depth", self.octree_max_depth),
                    ),
                ),
                _BackendPlan("scipy_kdtree"),
            ]
        if query_type == RANGE:
            cell_size = _adaptive_cell_size_from_statistics(reference, radius=None)
            return [
                _BackendPlan(
                    "spatial_query_engine",
                    (("leaf_size", self.leaf_size),),
                ),
                _BackendPlan("spatial_hash", (("cell_size", cell_size),)),
                _BackendPlan(
                    "octree",
                    (
                        ("leaf_size", self.octree_leaf_size),
                        ("max_depth", self.octree_max_depth),
                    ),
                ),
            ]
        raise ValueError(f"Unsupported point query type: {query_type}")

    def _prepared_execution_plans(
        self,
        query_type: str,
        prepared: PreparedPointCloud,
        *,
        radius: float | None,
    ) -> tuple[list[_BackendPlan], dict[str, str]]:
        """Reuse reference-dependent backend parameters without query staleness."""

        self._purge_stale_prepared_entries()
        eligible, rejected = self.registry.eligibility(query_type, self.mode)
        key = (
            prepared.identity,
            prepared.fingerprint,
            query_type,
            radius,
            self.mode,
            self.leaf_size,
            self.octree_leaf_size,
            self.octree_max_depth,
        )
        cached = self._prepared_plan_cache.get(key)
        if cached is not None:
            self._cache_counters["prepared_plan_cache_hits"] += 1
            return list(cached), rejected

        self._cache_counters["prepared_plan_cache_misses"] += 1
        allowed = {capability.name for capability in eligible}
        plans = [
            plan
            for plan in self._point_backend_plans_from_statistics(
                query_type,
                prepared._statistics,
                radius=radius,
            )
            if plan.backend in allowed
        ]
        self._prepared_plan_cache[key] = tuple(plans)
        self._prepared_plan_references[prepared.identity] = weakref.ref(prepared)
        return plans, rejected

    def _get_index(
        self,
        plan: _BackendPlan,
        reference: np.ndarray,
        *,
        use_cache: bool,
        cache_key: tuple[Any, ...] | None = None,
        cached_entry: _IndexCacheEntry | None = None,
        prepared: PreparedPointCloud | None = None,
        reference_fingerprint: str | None = None,
    ) -> tuple[Any, float, bool]:
        if use_cache:
            if cache_key is None:
                if prepared is not None:
                    cache_key = self._prepared_cache_key(plan, prepared)
                else:
                    cache_key = self._cache_key(plan, reference)
            if cached_entry is None:
                cached_entry = self._lookup_index_cache(
                    cache_key,
                    prepared=prepared,
                )
            if cached_entry is not None:
                self._cache_counters["index_reuse_count"] += 1
                return cached_entry.index, 0.0, True

        started = time.perf_counter()
        index = self._build_index(plan, reference)
        build_time = time.perf_counter() - started
        self._cache_counters["index_build_count"] += 1
        if use_cache:
            assert cache_key is not None
            fingerprint = (
                prepared.fingerprint
                if prepared is not None
                else reference_fingerprint or _point_fingerprint(reference)
            )
            self._store_index_cache(
                cache_key,
                _IndexCacheEntry(
                    index=index,
                    reference_identity=(
                        None if prepared is None else prepared.identity
                    ),
                    reference_fingerprint=fingerprint,
                    reference_storage_bytes=(
                        int(reference.nbytes)
                        if prepared is None
                        else prepared.reference_storage_bytes
                    ),
                    prepared_reference=(
                        None
                        if prepared is None
                        else weakref.ref(prepared)
                    ),
                ),
            )
        return index, build_time, False

    def _cache_key(
        self,
        plan: _BackendPlan,
        reference: np.ndarray,
    ) -> tuple[Any, ...]:
        return self._cache_key_from_fingerprint(
            plan,
            _point_fingerprint(reference),
        )

    @staticmethod
    def _cache_key_from_fingerprint(
        plan: _BackendPlan,
        fingerprint: str,
    ) -> tuple[Any, ...]:
        return (
            plan.backend,
            _backend_parameter_signature(plan),
            "legacy-content-v1",
            fingerprint,
        )

    @staticmethod
    def _prepared_cache_key(
        plan: _BackendPlan,
        prepared: PreparedPointCloud,
    ) -> tuple[Any, ...]:
        return (
            plan.backend,
            _backend_parameter_signature(plan),
            "prepared-v1",
            prepared.identity,
            prepared.fingerprint,
        )

    def _lookup_index_cache(
        self,
        cache_key: tuple[Any, ...],
        *,
        prepared: PreparedPointCloud | None = None,
    ) -> _IndexCacheEntry | None:
        entry = self._index_cache.get(cache_key)
        if entry is None:
            self._cache_counters["misses"] += 1
            return None
        if entry.prepared_reference_is_stale or (
            prepared is not None and not entry.matches_prepared(prepared)
        ):
            self._index_cache.pop(cache_key, None)
            self._cache_counters["stale_reference_purges"] += 1
            self._cache_counters["misses"] += 1
            return None
        self._index_cache.move_to_end(cache_key)
        self._cache_counters["hits"] += 1
        return entry

    def _store_index_cache(
        self,
        cache_key: tuple[Any, ...],
        entry: _IndexCacheEntry,
    ) -> None:
        if self.cache_capacity == 0:
            return
        self._index_cache[cache_key] = entry
        self._index_cache.move_to_end(cache_key)
        self._enforce_cache_capacity()

    def _enforce_cache_capacity(self) -> None:
        if self.cache_capacity is None:
            return
        while len(self._index_cache) > self.cache_capacity:
            self._index_cache.popitem(last=False)
            self._cache_counters["evictions"] += 1

    def _purge_stale_prepared_entries(self) -> int:
        stale_identities = {
            identity
            for identity, reference in self._prepared_plan_references.items()
            if reference() is None
        }
        stale = [
            key
            for key, entry in self._index_cache.items()
            if entry.prepared_reference_is_stale
        ]
        for key in stale:
            self._index_cache.pop(key, None)
        if stale:
            self._cache_counters["stale_reference_purges"] += len(stale)

        stale_plan_keys = [
            key
            for key in self._prepared_plan_cache
            if key[0] in stale_identities
        ]
        for key in stale_plan_keys:
            self._prepared_plan_cache.pop(key, None)
        for identity in stale_identities:
            self._prepared_plan_references.pop(identity, None)
        if stale_plan_keys:
            self._cache_counters["stale_prepared_plan_purges"] += len(
                stale_plan_keys
            )
        return len(stale) + len(stale_plan_keys)

    @staticmethod
    def _build_index(plan: _BackendPlan, reference: np.ndarray) -> Any:
        parameters = plan.parameter_dict()
        if plan.backend == "brute_force":
            return BruteForceIndex(reference)
        if plan.backend == "kd_tree":
            return KDTreeIndex(reference)
        if plan.backend == "leaf_kd_tree":
            return LeafKDTreeIndex(reference, **parameters)
        if plan.backend == "spatial_query_engine":
            return SpatialQueryEngine(reference, **parameters)
        if plan.backend == "spatial_hash":
            return SpatialHashIndex(reference, **parameters)
        if plan.backend == "octree":
            return OctreeIndex(reference, **parameters)
        if plan.backend == "scipy_kdtree":
            # cKDTree may otherwise retain a view of a mutable caller array.
            # The cache stores the immutable private copy, so a later mutation
            # cannot invalidate a fingerprint-identical cache entry.
            return cKDTree(reference.copy())
        raise ValueError(f"Unsupported point backend: {plan.backend}")

    def _execute_backend_query(
        self,
        query_type: str,
        index: Any,
        backend: str,
        queries: np.ndarray | None,
        *,
        k: int | None,
        radius: float | None,
        lower: np.ndarray | None,
        upper: np.ndarray | None,
    ) -> Mapping[str, Any]:
        if query_type == NEAREST:
            assert queries is not None
            distances, indices = self._nearest(index, backend, queries)
            return {"distances": distances, "indices": indices}
        if query_type == K_NEAREST:
            assert queries is not None and k is not None
            distances, indices = self._knn(index, backend, queries, k)
            return {"distances": distances, "indices": indices}
        if query_type == RADIUS:
            assert queries is not None and radius is not None
            return {"indices": self._radius(index, backend, queries, radius)}
        if query_type == RANGE:
            assert lower is not None and upper is not None
            return {"indices": self._range(index, backend, lower, upper)}
        raise ValueError(f"Unsupported point query type: {query_type}")

    @staticmethod
    def _nearest(
        index: Any,
        backend: str,
        queries: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if backend == "scipy_kdtree":
            distances, indices = index.query(queries, k=1)
            return (
                np.asarray(distances, dtype=np.float64).reshape(-1),
                np.asarray(indices, dtype=np.int64).reshape(-1),
            )
        distances, indices = index.query(queries)
        return (
            np.asarray(distances, dtype=np.float64),
            np.asarray(indices, dtype=np.int64),
        )

    @staticmethod
    def _knn(
        index: Any,
        backend: str,
        queries: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if backend == "scipy_kdtree":
            distances, indices = index.query(queries, k=k)
            return (
                np.asarray(distances, dtype=np.float64).reshape(len(queries), k),
                np.asarray(indices, dtype=np.int64).reshape(len(queries), k),
            )
        return index.query_knn(queries, k=k)

    @staticmethod
    def _radius(
        index: Any,
        backend: str,
        queries: np.ndarray,
        radius: float,
    ) -> list[np.ndarray]:
        if backend == "scipy_kdtree":
            result = index.query_ball_point(
                queries,
                radius,
                return_sorted=True,
            )
            return [np.asarray(ids, dtype=np.int64) for ids in result]
        return index.query_radius(queries, radius)

    @staticmethod
    def _range(
        index: Any,
        backend: str,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        if backend == "scipy_kdtree":
            raise ValueError("SciPy KD-tree does not expose a range-query backend")
        return index.query_range(lower, upper)


def _canonical_optional_vector(
    value: Any,
    *,
    nonnegative: bool,
) -> tuple[float, float, float] | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid calibration vector") from exc
    if (
        vector.shape != (3,)
        or not np.isfinite(vector).all()
        or (nonnegative and np.any(vector < 0))
    ):
        raise ValueError("Invalid calibration vector")
    return tuple(float(item) for item in vector)


def _valid_optional_extent(value: tuple[float, float, float] | None) -> bool:
    try:
        _canonical_optional_vector(value, nonnegative=True)
    except ValueError:
        return False
    return True


def _valid_optional_vector(value: tuple[float, float, float] | None) -> bool:
    try:
        _canonical_optional_vector(value, nonnegative=False)
    except ValueError:
        return False
    return True


def _optional_log_distance(
    observed: float | None,
    current: float | None,
) -> float:
    if observed is None or current is None:
        return 0.0
    return abs(math.log((observed + 1e-12) / (current + 1e-12)))


def _optional_feature_log_distance(
    observed: float | None,
    current: float | None,
) -> float:
    if observed is None and current is None:
        return 0.0
    if observed is None or current is None:
        return 1.0
    return _optional_log_distance(observed, current)


def _optional_feature_vector_log_distance(
    observed: tuple[float, float, float] | None,
    current: tuple[float, float, float] | None,
) -> float:
    if observed is None and current is None:
        return 0.0
    if observed is None or current is None:
        return 1.0
    return sum(
        _optional_log_distance(observed_value, current_value)
        for observed_value, current_value in zip(observed, current)
    ) / 3.0


def _optional_feature_vector_relative_distance(
    observed: tuple[float, float, float] | None,
    current: tuple[float, float, float] | None,
) -> float:
    if observed is None and current is None:
        return 0.0
    if observed is None or current is None:
        return 1.0
    return sum(
        abs(observed_value - current_value)
        / max(abs(observed_value), abs(current_value), 1.0)
        for observed_value, current_value in zip(observed, current)
    ) / 3.0


def _default_capabilities() -> tuple[BackendCapability, ...]:
    return (
        BackendCapability(
            "brute_force",
            frozenset({NEAREST}),
            True,
            True,
            "Blocked exact one-nearest-neighbor scan.",
        ),
        BackendCapability(
            "kd_tree",
            frozenset({NEAREST}),
            True,
            True,
            "Median-point custom KD-tree one-nearest-neighbor search.",
        ),
        BackendCapability(
            "leaf_kd_tree",
            frozenset({NEAREST}),
            True,
            True,
            "Leaf custom KD-tree one-nearest-neighbor search.",
        ),
        BackendCapability(
            "spatial_query_engine",
            frozenset({NEAREST, K_NEAREST, RADIUS, RANGE}),
            True,
            True,
            "Custom leaf KD-tree query engine.",
        ),
        BackendCapability(
            "spatial_hash",
            frozenset({RADIUS, RANGE}),
            True,
            True,
            "Custom grid hash radius and range search.",
        ),
        BackendCapability(
            "octree",
            frozenset({RADIUS, RANGE}),
            True,
            True,
            "Custom octree radius and range search.",
        ),
        BackendCapability(
            "scipy_kdtree",
            frozenset({NEAREST, K_NEAREST, RADIUS}),
            False,
            True,
            "SciPy cKDTree exact point queries.",
        ),
        BackendCapability(
            "tumor_vessel_custom_kdtree",
            frozenset({TUMOR_VESSEL}),
            True,
            False,
            "Existing custom tumor-to-vessel KD-tree analysis.",
        ),
        BackendCapability(
            "tumor_vessel_scipy_kdtree",
            frozenset({TUMOR_VESSEL}),
            False,
            False,
            "Existing SciPy tumor-to-vessel KD-tree analysis.",
        ),
        BackendCapability(
            "edt",
            frozenset({TUMOR_VESSEL}),
            False,
            False,
            "Voxel-grid EDT only for compatible tumor-vessel masks.",
        ),
    )


def _validate_k(value: int | None, reference_count: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= reference_count
    ):
        raise ValueError("Invalid k")
    return value


def _validate_radius(value: float | None) -> float:
    try:
        radius = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid radius") from exc
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Invalid radius")
    return radius


def _validate_range(
    lower: Any,
    upper: Any,
) -> tuple[np.ndarray, np.ndarray]:
    bounds = validate_points([lower, upper])
    lower_array, upper_array = bounds
    if np.any(lower_array > upper_array):
        raise ValueError("Invalid range bounds")
    return lower_array, upper_array


def _adaptive_cell_size(
    reference: np.ndarray,
    radius: float | None,
) -> float:
    """Legacy convenience wrapper for reference-statistics-based planning."""

    return _adaptive_cell_size_from_statistics(
        _reference_spatial_statistics(reference),
        radius,
    )


def _adaptive_cell_size_from_statistics(
    reference: _ReferenceSpatialStatistics,
    radius: float | None,
) -> float:
    extent = np.asarray(reference.extent, dtype=np.float64)
    if reference.spatial_volume is not None:
        characteristic_spacing = (
            reference.spatial_volume / reference.point_count
        ) ** (1.0 / 3.0)
    else:
        nonzero = extent[extent > 0]
        characteristic_spacing = float(nonzero.min()) if len(nonzero) else 1.0
    if radius is None or radius == 0:
        return max(float(characteristic_spacing), np.finfo(np.float64).eps)
    return max(float(radius), float(characteristic_spacing))


def _validate_cache_capacity(cache_capacity: int | None) -> None:
    if cache_capacity is None:
        return
    if (
        not isinstance(cache_capacity, int)
        or isinstance(cache_capacity, bool)
        or cache_capacity < 0
    ):
        raise ValueError("cache_capacity must be a non-negative integer or None")


def _point_fingerprint(points: np.ndarray) -> str:
    """Hash canonical coordinates without allocating a separate byte string."""

    canonical = np.ascontiguousarray(points, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(canonical.shape).encode("ascii"))
    digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()
