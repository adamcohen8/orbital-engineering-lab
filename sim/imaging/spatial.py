"""Spatial indexing and scene sampling for retrospective imaging products.

The scientific imaging evaluator works at literal WGS84 points.  This module
supplies the post-processing layer around it.  It creates equal-area HEALPix
grids without materializing a global high-order array, indexes sparse
collection candidates, and samples either a uniform or georeferenced surface
scene.  Geometry remains owned by the imaging evaluator.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from sim.analysis.healpix import (
    HEALPIX_GRID_ID,
    WGS84_SURFACE_AREA_KM2,
    cached_healpix_wgs84_centers,
    healpix_npix,
)


class SpatialResourceError(ValueError):
    """Raised before a requested spatial product exceeds its resource bound."""


class SpatialInputError(ValueError):
    """Raised for malformed spatial selection or scene data."""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SpatialInputError(f"{name} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpatialInputError(f"{name} must be a finite number.") from exc
    if not np.isfinite(result):
        raise SpatialInputError(f"{name} must be a finite number.")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise SpatialInputError(f"{name} must be an integer.")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpatialInputError(f"{name} must be an integer.") from exc
    if result != value:
        raise SpatialInputError(f"{name} must be an integer.")
    return result


@dataclass(frozen=True)
class SpatialBounds:
    """Inclusive geodetic center-selection bounds.

    A longitude interval whose lower bound exceeds its upper bound crosses the
    antimeridian.  Bounds select cell centers, matching OEL's sampled coverage
    semantics.  They do not claim polygon intersection or exact area.
    """

    latitude_min_deg: float
    latitude_max_deg: float
    longitude_min_deg: float = -180.0
    longitude_max_deg: float = 180.0

    def __post_init__(self) -> None:
        lat_min = _finite(self.latitude_min_deg, "latitude_min_deg")
        lat_max = _finite(self.latitude_max_deg, "latitude_max_deg")
        lon_min = _finite(self.longitude_min_deg, "longitude_min_deg")
        lon_max = _finite(self.longitude_max_deg, "longitude_max_deg")
        if lat_min < -90.0 or lat_max > 90.0 or lat_min > lat_max:
            raise SpatialInputError("Latitude bounds must satisfy -90 <= min <= max <= 90.")
        if lon_min < -180.0 or lon_min > 180.0 or lon_max < -180.0 or lon_max > 180.0:
            raise SpatialInputError("Longitude bounds must lie within [-180, 180].")
        object.__setattr__(self, "latitude_min_deg", lat_min)
        object.__setattr__(self, "latitude_max_deg", lat_max)
        object.__setattr__(self, "longitude_min_deg", lon_min)
        object.__setattr__(self, "longitude_max_deg", lon_max)

    @property
    def crosses_antimeridian(self) -> bool:
        return self.longitude_min_deg > self.longitude_max_deg

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SpatialBounds:
        if not isinstance(value, Mapping):
            raise SpatialInputError("bounds must be a mapping.")
        aliases = {
            "lat_min_deg": "latitude_min_deg",
            "lat_max_deg": "latitude_max_deg",
            "lon_min_deg": "longitude_min_deg",
            "lon_max_deg": "longitude_max_deg",
        }
        values = {aliases.get(key, key): item for key, item in value.items()}
        allowed = {
            "latitude_min_deg", "latitude_max_deg", "longitude_min_deg", "longitude_max_deg",
        }
        unknown = set(values) - allowed
        if unknown:
            raise SpatialInputError(f"Unknown spatial bound fields: {sorted(unknown)}")
        return cls(**values)

    def contains(self, latitude_deg: Any, longitude_deg: Any) -> np.ndarray | bool:
        lat, lon = np.broadcast_arrays(
            np.asarray(latitude_deg, dtype=float), np.asarray(longitude_deg, dtype=float),
        )
        if np.any(~np.isfinite(lat)) or np.any(~np.isfinite(lon)):
            raise SpatialInputError("Spatial coordinates must be finite.")
        if np.any(np.abs(lat) > 90.0):
            raise SpatialInputError("Latitude must lie within [-90, 90].")
        normalized_lon = ((lon + 180.0) % 360.0) - 180.0
        if self.crosses_antimeridian:
            longitude_ok = (normalized_lon >= self.longitude_min_deg) | (normalized_lon <= self.longitude_max_deg)
        else:
            longitude_ok = (normalized_lon >= self.longitude_min_deg) & (normalized_lon <= self.longitude_max_deg)
            # ``+180`` and ``-180`` are the same WGS84 meridian, but the
            # canonical normalization above chooses ``-180``.  Preserve the
            # inclusive meaning of a bound ending at ``+180``; otherwise a
            # perfectly valid point on the eastern edge of ``[170, 180]``
            # (and the degenerate ``[180, 180]`` meridian) is rejected while
            # the same physical point written as ``-180`` is accepted by a
            # bound beginning at ``-180``.
            if self.longitude_max_deg == 180.0:
                longitude_ok |= (normalized_lon == -180.0)
        result = (lat >= self.latitude_min_deg) & (lat <= self.latitude_max_deg) & longitude_ok
        return bool(result) if result.ndim == 0 else result

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "latitude_min_deg": self.latitude_min_deg,
            "latitude_max_deg": self.latitude_max_deg,
            "longitude_min_deg": self.longitude_min_deg,
            "longitude_max_deg": self.longitude_max_deg,
            "crosses_antimeridian": self.crosses_antimeridian,
        }


@dataclass(frozen=True)
class SpatialGridConfig:
    """Bounded selection for a WGS84 authalic HEALPix grid."""

    order: int = 6
    bounds: SpatialBounds | None = None
    cell_indices: tuple[int, ...] | None = None
    max_cells: int = 2_000_000
    chunk_size: int = 65_536
    allow_full: bool = False

    def __post_init__(self) -> None:
        order = _integer(self.order, "order")
        if not 0 <= order <= 29:
            raise SpatialInputError("order must lie within [0, 29].")
        max_cells = _integer(self.max_cells, "max_cells")
        chunk_size = _integer(self.chunk_size, "chunk_size")
        if max_cells <= 0 or chunk_size <= 0:
            raise SpatialInputError("max_cells and chunk_size must be positive.")
        bounds = self.bounds
        if isinstance(bounds, Mapping):
            bounds = SpatialBounds.from_mapping(bounds)
        if bounds is not None and not isinstance(bounds, SpatialBounds):
            raise SpatialInputError("bounds must be SpatialBounds or a mapping.")
        indices = None
        if self.cell_indices is not None:
            raw = np.asarray(self.cell_indices)
            if raw.ndim != 1 or raw.dtype.kind not in {"i", "u"}:
                raise SpatialInputError("cell_indices must be one-dimensional integers.")
            values = raw.astype(np.int64, copy=False)
            if values.size and (np.any(values < 0) or np.any(values >= healpix_npix(order))):
                raise SpatialInputError("cell_indices contains a value outside the selected HEALPix grid.")
            if values.size > 1 and np.any(values[1:] <= values[:-1]):
                raise SpatialInputError("cell_indices must be sorted and unique.")
            indices = tuple(int(item) for item in values)
        if bounds is not None and indices is not None:
            raise SpatialInputError("Declare bounds or cell_indices, not both.")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "cell_indices", indices)
        object.__setattr__(self, "max_cells", max_cells)
        object.__setattr__(self, "chunk_size", chunk_size)


@dataclass(frozen=True)
class SpatialResourceEstimate:
    order: int
    selected_cells: int
    total_cells: int
    chunk_size: int
    peak_bytes: int
    full_materialization: bool
    selection_kind: str

    def to_dict(self) -> dict[str, int | bool | str]:
        return {
            "order": self.order, "selected_cells": self.selected_cells,
            "total_cells": self.total_cells, "chunk_size": self.chunk_size,
            "peak_bytes": self.peak_bytes, "full_materialization": self.full_materialization,
            "selection_kind": self.selection_kind,
        }


@dataclass(frozen=True)
class SpatialGridChunk:
    """One immutable chunk of WGS84 HEALPix centers."""

    order: int
    cell_index: np.ndarray
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    ecef_km: np.ndarray
    outward_normal_ecef: np.ndarray
    cell_area_km2: float

    @property
    def size(self) -> int:
        return int(self.cell_index.size)


@dataclass(frozen=True)
class SpatialGrid:
    """A materialized bounded grid. High-order selections remain sparse."""

    config: SpatialGridConfig
    cell_index: np.ndarray
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    ecef_km: np.ndarray
    outward_normal_ecef: np.ndarray
    cell_area_km2: float
    provenance: Mapping[str, Any]

    @property
    def size(self) -> int:
        return int(self.cell_index.size)

    @property
    def area_km2(self) -> float:
        return self.size * self.cell_area_km2

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[SpatialGridChunk]:
        step = self.config.chunk_size if chunk_size is None else _integer(chunk_size, "chunk_size")
        if step <= 0:
            raise SpatialInputError("chunk_size must be positive.")
        for start in range(0, self.size, step):
            end = min(start + step, self.size)
            yield SpatialGridChunk(
                order=self.config.order,
                cell_index=self.cell_index[start:end],
                latitude_deg=self.latitude_deg[start:end],
                longitude_deg=self.longitude_deg[start:end],
                ecef_km=self.ecef_km[start:end],
                outward_normal_ecef=self.outward_normal_ecef[start:end],
                cell_area_km2=self.cell_area_km2,
            )


def _bound_distance_to_region(latitude_deg: float, longitude_deg: float, bounds: SpatialBounds) -> float:
    """Conservative angular lower bound from a center to a rectangular region.

    This value is used only to prune HEALPix parents.  A coordinate-wise
    Manhattan distance is tempting here, but it can exceed a great-circle
    distance and incorrectly prune a parent near a wide antimeridian-crossing
    interval.  The latitude separation and a spherical horizontal-chord bound
    are each lower bounds on the true distance, so their maximum remains safe.
    """

    lat = math.radians(latitude_deg)
    lon = math.radians(longitude_deg)
    lat_clamped = min(max(lat, math.radians(bounds.latitude_min_deg)), math.radians(bounds.latitude_max_deg))
    normalized_longitude = (longitude_deg + 180.0) % 360.0 - 180.0
    if bounds.crosses_antimeridian:
        longitude_in_bounds = (
            normalized_longitude >= bounds.longitude_min_deg
            or normalized_longitude <= bounds.longitude_max_deg
        )
    else:
        longitude_in_bounds = (
            normalized_longitude >= bounds.longitude_min_deg
            and normalized_longitude <= bounds.longitude_max_deg
        )
        if bounds.longitude_max_deg == 180.0 and normalized_longitude == -180.0:
            longitude_in_bounds = True
    if longitude_in_bounds:
        lon_clamped = lon
    else:
        candidates = [math.radians(bounds.longitude_min_deg), math.radians(bounds.longitude_max_deg)]
        lon_clamped = min(candidates, key=lambda x: abs(math.atan2(math.sin(lon - x), math.cos(lon - x))))
    latitude_distance = abs(lat - lat_clamped)
    longitude_distance = abs(math.atan2(math.sin(lon - lon_clamped), math.cos(lon - lon_clamped)))
    maximum_abs_latitude = max(
        abs(lat),
        math.radians(abs(bounds.latitude_min_deg)),
        math.radians(abs(bounds.latitude_max_deg)),
    )
    horizontal_chord = 2.0 * math.asin(
        min(1.0, abs(math.sin(longitude_distance / 2.0)) * math.cos(maximum_abs_latitude))
    )
    return max(latitude_distance, horizontal_chord)


def _select_indices_by_bounds(config: SpatialGridConfig) -> np.ndarray:
    """Select sampled cell centers using a conservative nested traversal."""

    if config.bounds is None:
        return np.arange(healpix_npix(config.order), dtype=np.int64)
    bounds = config.bounds
    target_order = config.order
    # Each node radius is deliberately generous. It is a pruning bound only,
    # and every target-level center is checked against the exact bounds.
    frontier = np.arange(12, dtype=np.int64)
    for level in range(target_order):
        parent_centers = cached_healpix_wgs84_centers(level, frontier)
        radius = math.pi * (2.0 ** (-level))
        keep = np.array([
            _bound_distance_to_region(float(np.degrees(lat)), float(np.degrees(lon)), bounds) <= radius
            for lat, lon in zip(parent_centers.geodetic_latitude_rad, parent_centers.longitude_rad)
        ], dtype=bool)
        frontier = frontier[keep]
        if frontier.size == 0:
            return frontier
        if frontier.size * 4 > config.max_cells * 16 and level + 1 < target_order:
            raise SpatialResourceError(
                "Regional HEALPix traversal exceeds the configured candidate bound. "
                "Use a lower order or explicit cell_indices."
            )
        frontier = (frontier[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]).reshape(-1)
    centers = cached_healpix_wgs84_centers(target_order, np.sort(frontier))
    lat = np.degrees(centers.geodetic_latitude_rad)
    lon = np.degrees(centers.longitude_rad)
    selected = np.asarray(bounds.contains(lat, lon), dtype=bool)
    indices = centers.cell_index[selected]
    if indices.size > config.max_cells:
        raise SpatialResourceError("Selected regional grid exceeds max_cells.")
    return indices


def select_cell_indices(config: SpatialGridConfig) -> np.ndarray:
    """Resolve one bounded, sorted cell-index vector without hidden global allocation."""

    if config.cell_indices is not None:
        indices = np.asarray(config.cell_indices, dtype=np.int64)
    elif config.bounds is not None:
        indices = _select_indices_by_bounds(config)
    else:
        total = healpix_npix(config.order)
        if total > config.max_cells:
            raise SpatialResourceError(
                f"Full HEALPix order {config.order} has {total} cells, over max_cells={config.max_cells}. "
                "Supply bounds/cell_indices or use iter_healpix_grid with allow_full for streaming."
            )
        indices = np.arange(total, dtype=np.int64)
    if indices.size > config.max_cells:
        raise SpatialResourceError("Selected grid exceeds max_cells.")
    return indices


def estimate_grid_resources(config: SpatialGridConfig, *, selected_cells: int | None = None) -> SpatialResourceEstimate:
    """Estimate peak memory before materializing a spatial grid."""

    total = healpix_npix(config.order)
    if selected_cells is None:
        if config.cell_indices is None and config.bounds is None and config.allow_full:
            selected_cells = total
        else:
            selected_cells = int(select_cell_indices(config).size)
    selected_cells = _integer(selected_cells, "selected_cells")
    if selected_cells < 0 or (selected_cells > config.max_cells and not (config.allow_full and config.bounds is None and config.cell_indices is None)):
        raise SpatialResourceError("selected_cells is outside the configured bound.")
    # Index + two angular arrays + ECEF position + ellipsoid normal.
    per_cell = 8 + 8 + 8 + 24 + 24
    peak_cells = min(selected_cells, config.chunk_size)
    peak_bytes = int(peak_cells * per_cell + 4096)
    selection = "cells" if config.cell_indices is not None else "bounds" if config.bounds is not None else "full"
    return SpatialResourceEstimate(
        order=config.order, selected_cells=selected_cells, total_cells=total,
        chunk_size=config.chunk_size, peak_bytes=peak_bytes,
        full_materialization=selected_cells == total, selection_kind=selection,
    )


def iter_healpix_grid(config: SpatialGridConfig) -> Iterator[SpatialGridChunk]:
    """Stream bounded WGS84 HEALPix centers in deterministic index order."""

    if config.cell_indices is None and config.bounds is None and config.allow_full and healpix_npix(config.order) > config.max_cells:
        total = healpix_npix(config.order)
        for start in range(0, total, config.chunk_size):
            chunk_indices = np.arange(start, min(start + config.chunk_size, total), dtype=np.int64)
            centers = cached_healpix_wgs84_centers(config.order, chunk_indices)
            yield SpatialGridChunk(
                order=config.order,
                cell_index=centers.cell_index,
                latitude_deg=np.degrees(centers.geodetic_latitude_rad),
                longitude_deg=np.degrees(centers.longitude_rad),
                ecef_km=centers.ecef_km,
                outward_normal_ecef=centers.outward_normal_ecef,
                cell_area_km2=WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order),
            )
        return
    indices = select_cell_indices(config)
    for start in range(0, indices.size, config.chunk_size):
        chunk_indices = indices[start:start + config.chunk_size]
        centers = cached_healpix_wgs84_centers(config.order, chunk_indices)
        yield SpatialGridChunk(
            order=config.order,
            cell_index=centers.cell_index,
            latitude_deg=np.degrees(centers.geodetic_latitude_rad),
            longitude_deg=np.degrees(centers.longitude_rad),
            ecef_km=centers.ecef_km,
            outward_normal_ecef=centers.outward_normal_ecef,
            cell_area_km2=WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order),
        )


def materialize_healpix_grid(config: SpatialGridConfig) -> SpatialGrid:
    """Materialize a bounded grid after preflight; use iter_healpix_grid for huge maps."""

    indices = select_cell_indices(config)
    estimate = estimate_grid_resources(config, selected_cells=int(indices.size))
    if estimate.full_materialization and indices.size > config.max_cells:
        raise SpatialResourceError("Full grid materialization exceeds max_cells.")
    chunks = list(iter_healpix_grid(config))
    if not chunks:
        empty = np.empty(0, dtype=np.int64)
        return SpatialGrid(config, empty, empty.astype(float), empty.astype(float), np.empty((0, 3)), np.empty((0, 3)), 0.0, grid_provenance(config, indices, estimate=estimate))
    cell_index = np.concatenate([chunk.cell_index for chunk in chunks])
    latitude = np.concatenate([chunk.latitude_deg for chunk in chunks])
    longitude = np.concatenate([chunk.longitude_deg for chunk in chunks])
    ecef = np.concatenate([chunk.ecef_km for chunk in chunks], axis=0)
    normal = np.concatenate([chunk.outward_normal_ecef for chunk in chunks], axis=0)
    return SpatialGrid(
        config=config, cell_index=cell_index, latitude_deg=latitude, longitude_deg=longitude,
        ecef_km=ecef, outward_normal_ecef=normal,
        cell_area_km2=WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order),
        provenance=grid_provenance(config, indices, estimate=estimate),
    )


def grid_provenance(config: SpatialGridConfig, cell_indices: Sequence[int], *, estimate: SpatialResourceEstimate | None = None) -> dict[str, Any]:
    """Return content-bound provenance for a grid selection."""

    indices = np.asarray(cell_indices, dtype=np.int64)
    digest = hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
    return {
        "grid_id": HEALPIX_GRID_ID, "schema_version": 1, "order": config.order,
        "cell_count": int(indices.size), "cell_index_sha256": digest,
        "selection": "cells" if config.cell_indices is not None else "bounds" if config.bounds is not None else "full",
        "bounds": None if config.bounds is None else config.bounds.to_dict(),
        "cell_area_km2": WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order),
        "center_sampling": True, "area_claim": "equal_area_cell_count",
        "resource_estimate": (estimate or estimate_grid_resources(config, selected_cells=int(indices.size))).to_dict(),
    }


@dataclass(frozen=True)
class CandidateRecord:
    """One conservative spatial/time candidate for post-processing discovery."""

    candidate_id: str
    latitude_deg: float
    longitude_deg: float
    start_s: float
    end_s: float
    spatial_margin_deg: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        candidate_id = str(self.candidate_id).strip()
        if not candidate_id:
            raise SpatialInputError("candidate_id must be non-empty.")
        lat = _finite(self.latitude_deg, "latitude_deg")
        lon = _finite(self.longitude_deg, "longitude_deg")
        start, end = _finite(self.start_s, "start_s"), _finite(self.end_s, "end_s")
        margin = _finite(self.spatial_margin_deg, "spatial_margin_deg")
        if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
            raise SpatialInputError("Candidate coordinates are outside WGS84 bounds.")
        if end <= start:
            raise SpatialInputError("Candidate end_s must exceed start_s.")
        if margin < 0.0:
            raise SpatialInputError("spatial_margin_deg must be nonnegative.")
        if not isinstance(self.metadata, Mapping):
            raise SpatialInputError("Candidate metadata must be a mapping.")
        object.__setattr__(self, "candidate_id", candidate_id)
        object.__setattr__(self, "latitude_deg", lat)
        object.__setattr__(self, "longitude_deg", lon)
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        object.__setattr__(self, "spatial_margin_deg", margin)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class CandidateIndex:
    records: tuple[CandidateRecord, ...]
    provenance: Mapping[str, Any]

    def query(
        self,
        *,
        latitude_deg: float,
        longitude_deg: float,
        at_time_s: float | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        margin_deg: float = 0.0,
    ) -> tuple[CandidateRecord, ...]:
        lat = _finite(latitude_deg, "latitude_deg")
        lon = _finite(longitude_deg, "longitude_deg")
        margin = _finite(margin_deg, "margin_deg")
        if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0 or margin < 0.0:
            raise SpatialInputError("Candidate query coordinates or margin are invalid.")
        if at_time_s is not None and (start_s is not None or end_s is not None):
            raise SpatialInputError("at_time_s cannot be combined with a time range.")
        if start_s is not None and end_s is not None and _finite(start_s, "start_s") > _finite(end_s, "end_s"):
            raise SpatialInputError("start_s must not exceed end_s.")
        answer = []
        for item in self.records:
            lat_delta = abs(item.latitude_deg - lat)
            lon_delta = abs(((item.longitude_deg - lon + 180.0) % 360.0) - 180.0)
            effective_margin = margin + item.spatial_margin_deg
            if lat_delta > effective_margin or lon_delta > effective_margin:
                continue
            if at_time_s is not None:
                value = _finite(at_time_s, "at_time_s")
                if not item.start_s <= value < item.end_s:
                    continue
            elif start_s is not None or end_s is not None:
                query_start = -math.inf if start_s is None else _finite(start_s, "start_s")
                query_end = math.inf if end_s is None else _finite(end_s, "end_s")
                if item.end_s <= query_start or item.start_s >= query_end:
                    continue
            answer.append(item)
        return tuple(answer)


def build_candidate_index(records: Iterable[CandidateRecord | Mapping[str, Any]]) -> CandidateIndex:
    """Build a deterministic candidate index over caller-supplied points/tiles."""

    normalized = []
    for record in records:
        if isinstance(record, CandidateRecord):
            normalized.append(record)
        elif isinstance(record, Mapping):
            normalized.append(CandidateRecord(
                candidate_id=record.get("candidate_id", record.get("id")),
                latitude_deg=record.get("latitude_deg", record.get("lat_deg")),
                longitude_deg=record.get("longitude_deg", record.get("lon_deg")),
                start_s=record.get("start_s"), end_s=record.get("end_s"),
                spatial_margin_deg=record.get("spatial_margin_deg", 0.0),
                metadata=record.get("metadata", {}),
            ))
        else:
            raise SpatialInputError("Candidate records must be mappings or CandidateRecord values.")
    normalized.sort(key=lambda row: (row.start_s, row.end_s, row.candidate_id))
    ids = [row.candidate_id for row in normalized]
    if len(set(ids)) != len(ids):
        raise SpatialInputError("Candidate IDs must be unique.")
    digest = hashlib.sha256(json.dumps([
        {"id": row.candidate_id, "lat": row.latitude_deg, "lon": row.longitude_deg,
         "start": row.start_s, "end": row.end_s, "margin": row.spatial_margin_deg}
        for row in normalized
    ], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return CandidateIndex(tuple(normalized), {"schema_version": 1, "record_count": len(normalized), "records_sha256": digest, "search_kind": "caller_supplied_spatial_time_candidates"})


@dataclass(frozen=True)
class SceneSample:
    sigma0_db: float | None
    clutter_sigma0_db: float | None
    available: bool
    reason: str | None = None


class SurfaceScene:
    """Protocol-like base for optional georeferenced radar scene values."""

    provenance: Mapping[str, Any]

    def sample(self, latitude_deg: float, longitude_deg: float) -> SceneSample:
        raise NotImplementedError


@dataclass(frozen=True)
class UniformSurfaceScene(SurfaceScene):
    sigma0_db: float
    clutter_sigma0_db: float | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sigma = _finite(self.sigma0_db, "sigma0_db")
        clutter = None if self.clutter_sigma0_db is None else _finite(self.clutter_sigma0_db, "clutter_sigma0_db")
        object.__setattr__(self, "sigma0_db", sigma)
        object.__setattr__(self, "clutter_sigma0_db", clutter)
        if not isinstance(self.provenance, Mapping):
            raise SpatialInputError("Scene provenance must be a mapping.")
        provenance = dict(self.provenance)
        provenance.setdefault("radiometry_interpolation", "uniform_input_db10_no_interpolation")
        provenance.setdefault(
            "masked_sample_policy",
            "not_applicable",
        )
        object.__setattr__(self, "provenance", provenance)

    def sample(self, latitude_deg: float, longitude_deg: float) -> SceneSample:
        lat, lon = _finite(latitude_deg, "latitude_deg"), _finite(longitude_deg, "longitude_deg")
        if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
            return SceneSample(None, None, False, "point_outside_wgs84")
        return SceneSample(self.sigma0_db, self.clutter_sigma0_db, True)


@dataclass(frozen=True)
class GeoreferencedSurfaceScene(SurfaceScene):
    """Rectilinear geodetic scene sampled by bilinear interpolation.

    Arrays are indexed ``[latitude, longitude]``.  NaNs mark missing samples.
    The longitude axis is periodic only when it spans a complete 360 degrees.
    """

    latitudes_deg: Sequence[float]
    longitudes_deg: Sequence[float]
    sigma0_db: np.ndarray
    clutter_sigma0_db: np.ndarray | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        lat = np.asarray(self.latitudes_deg, dtype=float)
        lon = np.asarray(self.longitudes_deg, dtype=float)
        sigma = np.asarray(self.sigma0_db, dtype=float)
        if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
            raise SpatialInputError("Georeferenced scene axes require at least two one-dimensional samples.")
        if np.any(~np.isfinite(lat)) or np.any(~np.isfinite(lon)) or np.any(np.diff(lat) <= 0.0) or np.any(np.diff(lon) <= 0.0):
            raise SpatialInputError("Scene axes must be finite and strictly increasing.")
        if np.any(lat < -90.0) or np.any(lat > 90.0) or np.any(lon < -180.0) or np.any(lon > 180.0):
            raise SpatialInputError("Scene axes must lie within WGS84 degree bounds.")
        if sigma.shape != (lat.size, lon.size):
            raise SpatialInputError("sigma0_db shape must be (latitudes, longitudes).")
        clutter = None if self.clutter_sigma0_db is None else np.asarray(self.clutter_sigma0_db, dtype=float)
        if clutter is not None and clutter.shape != sigma.shape:
            raise SpatialInputError("clutter_sigma0_db must match sigma0_db shape.")
        object.__setattr__(self, "latitudes_deg", lat)
        object.__setattr__(self, "longitudes_deg", lon)
        object.__setattr__(self, "sigma0_db", sigma)
        object.__setattr__(self, "clutter_sigma0_db", clutter)
        if not isinstance(self.provenance, Mapping):
            raise SpatialInputError("Scene provenance must be a mapping.")
        provenance = dict(self.provenance)
        provenance.setdefault("radiometry_interpolation", "bilinear_linear_power_db10")
        provenance.setdefault(
            "masked_sample_policy",
            "zero_weight_invalid_corners_ignored; positive_weights_renormalized",
        )
        object.__setattr__(self, "provenance", provenance)

    @property
    def periodic_longitude(self) -> bool:
        return bool(self.longitudes_deg[-1] - self.longitudes_deg[0] >= 359.0)

    def _sample_array(self, array: np.ndarray, latitude_deg: float, longitude_deg: float) -> float | None:
        lat, lon = _finite(latitude_deg, "latitude_deg"), _finite(longitude_deg, "longitude_deg")
        if not -90.0 <= lat <= 90.0:
            return None
        if self.periodic_longitude:
            origin = float(self.longitudes_deg[0])
            lon = ((lon - origin) % 360.0) + origin
            if lon > self.longitudes_deg[-1]:
                lon -= 360.0
        elif lon < self.longitudes_deg[0] or lon > self.longitudes_deg[-1]:
            return None
        if lat < self.latitudes_deg[0] or lat > self.latitudes_deg[-1]:
            return None
        i = int(np.searchsorted(self.latitudes_deg, lat, side="right") - 1)
        j = int(np.searchsorted(self.longitudes_deg, lon, side="right") - 1)
        i = min(max(i, 0), self.latitudes_deg.size - 2)
        j = min(max(j, 0), self.longitudes_deg.size - 2)
        lat0, lat1 = self.latitudes_deg[i], self.latitudes_deg[i + 1]
        lon0, lon1 = self.longitudes_deg[j], self.longitudes_deg[j + 1]
        u = 0.0 if lat1 == lat0 else (lat - lat0) / (lat1 - lat0)
        v = 0.0 if lon1 == lon0 else (lon - lon0) / (lon1 - lon0)
        values = np.array([array[i, j], array[i + 1, j], array[i, j + 1], array[i + 1, j + 1]], dtype=float)
        weights = np.array(
            [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v],
            dtype=float,
        )
        # A masked corner with zero bilinear weight must not invalidate an
        # exact edge/corner sample.  Positive-weight masked corners are
        # omitted and the remaining weights are renormalized, making missing
        # radiometry explicit without inventing a dB fill value.
        valid = np.isfinite(values) & (weights > 0.0)
        if not np.any(valid):
            return None
        effective_weights = weights[valid]
        effective_weights /= float(np.sum(effective_weights))
        # Sigma-nought values are logarithmic.  Interpolate radiometry in
        # linear power and convert back to dB; this convention is recorded in
        # the scene provenance during construction.
        linear_power = np.power(10.0, values[valid] / 10.0)
        return float(10.0 * np.log10(np.sum(effective_weights * linear_power)))

    def sample(self, latitude_deg: float, longitude_deg: float) -> SceneSample:
        sigma = self._sample_array(self.sigma0_db, latitude_deg, longitude_deg)
        clutter = None if self.clutter_sigma0_db is None else self._sample_array(self.clutter_sigma0_db, latitude_deg, longitude_deg)
        if sigma is None:
            return SceneSample(None, clutter, False, "scene_missing_or_outside_domain")
        reason = "clutter_masked" if self.clutter_sigma0_db is not None and clutter is None else None
        return SceneSample(sigma, clutter, True, reason)


def sample_surface_scene(scene: SurfaceScene | Mapping[str, Any] | None, latitude_deg: float, longitude_deg: float) -> SceneSample:
    """Sample an optional scene, returning an explicit unavailable result for None."""

    if scene is None:
        return SceneSample(None, None, False, "scene_not_supplied")
    if isinstance(scene, SurfaceScene):
        return scene.sample(latitude_deg, longitude_deg)
    if not isinstance(scene, Mapping):
        raise SpatialInputError("scene must be a SurfaceScene, mapping, or None.")
    kind = str(scene.get("kind", "uniform")).strip().lower()
    if kind == "uniform":
        return UniformSurfaceScene(scene["sigma0_db"], scene.get("clutter_sigma0_db"), scene.get("provenance", {})).sample(latitude_deg, longitude_deg)
    if kind in {"georeferenced", "rectilinear"}:
        return GeoreferencedSurfaceScene(scene["latitudes_deg"], scene["longitudes_deg"], np.asarray(scene["sigma0_db"], dtype=float), None if scene.get("clutter_sigma0_db") is None else np.asarray(scene["clutter_sigma0_db"], dtype=float), scene.get("provenance", {})).sample(latitude_deg, longitude_deg)
    raise SpatialInputError(f"Unsupported scene kind {kind!r}.")


def iter_grid_points(grid: SpatialGrid | SpatialGridConfig | Mapping[str, Any]) -> Iterator[tuple[int, float, float]]:
    """Yield deterministic ``(cell_index, latitude_deg, longitude_deg)`` points.

    This small adapter keeps evaluator code independent of the materialized
    grid representation. A mapping is interpreted as a ``SpatialGridConfig``
    mapping and is streamed in bounded chunks.
    """

    if isinstance(grid, SpatialGrid):
        for index, latitude, longitude in zip(grid.cell_index, grid.latitude_deg, grid.longitude_deg):
            yield int(index), float(latitude), float(longitude)
        return
    config = grid if isinstance(grid, SpatialGridConfig) else SpatialGridConfig(**dict(grid))
    for chunk in iter_healpix_grid(config):
        for index, latitude, longitude in zip(chunk.cell_index, chunk.latitude_deg, chunk.longitude_deg):
            yield int(index), float(latitude), float(longitude)


def sample_scene(scene: SurfaceScene | Mapping[str, Any] | None, latitude_deg: float, longitude_deg: float) -> dict[str, Any]:
    """Return JSON-compatible scene evidence for the imaging evaluator."""

    result = sample_surface_scene(scene, latitude_deg, longitude_deg)
    return {
        "sigma0_db": result.sigma0_db,
        "clutter_sigma0_db": result.clutter_sigma0_db,
        "available": result.available,
        "reason": result.reason,
    }


__all__ = [
    "CandidateIndex", "CandidateRecord", "GeoreferencedSurfaceScene", "SceneSample",
    "SpatialBounds", "SpatialGrid", "SpatialGridChunk", "SpatialGridConfig", "SpatialInputError",
    "SpatialResourceError", "SpatialResourceEstimate", "SurfaceScene", "UniformSurfaceScene",
    "build_candidate_index", "estimate_grid_resources", "grid_provenance", "iter_grid_points", "iter_healpix_grid",
    "materialize_healpix_grid", "sample_surface_scene", "select_cell_indices",
    "sample_scene",
]
