"""Post-processing maps and literal-point queries for imaging evidence.

The imaging evaluator produces sparse, per-collection rows.  This module is
intentionally a post-processor: it consumes those rows and never propagates
an orbit or infers a collection from unrelated metric values.  A row is the
atomic quality result for one point and one acquisition, so a map cannot
accidentally combine the best range result from one pass with the best
azimuth result from another.

The functions here accept mappings as well as :class:`ImagingPointObservation`
instances.  This keeps the review-store adapter independent of the scientific
evaluator while giving callers a typed and validated interface.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sim.analysis.healpix import (
    WGS84_SURFACE_AREA_KM2,
    cached_healpix_wgs84_centers,
    geodetic_latitude_from_authalic_rad,
    healpix_nested_centers_authalic,
    healpix_npix,
    wgs84_points_to_healpix_nested,
)

IMAGING_MAP_SCHEMA_VERSION = "oel.imaging-map.v0.1"
IMAGING_POINT_QUERY_SCHEMA_VERSION = "oel.imaging-point-query.v0.1"
IMAGING_WINDOW_SCHEMA_VERSION = "oel.imaging-window-aggregation.v0.1"

TimeSelection = Literal["whole_run", "at", "range", "completed_by"]
MetricDirection = Literal["min", "max"]
AbsoluteTimeSelection = tuple[float | None, float | None, float | None]
_ABSOLUTE_BOUNDARY_TOLERANCE_S = 1.0e-3
_RESOLUTION_METRICS = frozenset(
    {
        "coarser_axis_m",
        "resolution_axis_1_m",
        "resolution_axis_2_m",
        "ground_range_m",
        "azimuth_m",
        "ground_azimuth_m",
        "slant_azimuth_m",
        "range_projection_m",
        "ground_range_resolution_m",
        "azimuth_resolution_m",
        "ground_azimuth_resolution_m",
        "slant_azimuth_resolution_m",
        "range_projection_resolution_m",
        "resolution_m",
    }
)
# Ground-direction SAR quality rows use the same SQL metric names for two
# different physical conventions.  Keep this set narrower than
# ``_RESOLUTION_METRICS``: explicit slant metrics are comparable regardless of
# the ground-response convention and must not be rejected by this guard.
_GROUND_RESOLUTION_METRICS = frozenset(
    {
        "coarser_axis_m",
        "resolution_axis_1_m",
        "resolution_axis_2_m",
        "ground_range_m",
        "ground_azimuth_m",
        "ground_range_resolution_m",
        "ground_azimuth_resolution_m",
        "azimuth_m",
        "azimuth_resolution_m",
        "range_projection_m",
        "range_projection_resolution_m",
        "resolution_m",
    }
)
_GROUND_RESOLUTION_CONVENTIONS = frozenset({"range_projection", "directional_half_power"})
_MAXIMIZE_METRICS = frozenset({"access", "snr", "snr_db", "cnr", "cnr_db", "scr", "scr_db"})

# These are deliberately more specific than the old ``rejected``/``unknown``
# plotting buckets.  A review map needs to distinguish a cell which was
# evaluated and could not support the geometry from a cell whose source or
# requested metric was unavailable, and from a cell for which no row was
# evaluated at all.
_IMAGING_STATUS_QUALIFYING = "qualifying"
_IMAGING_STATUS_NO_GEOMETRY = "no_qualifying_geometry"
_IMAGING_STATUS_BELOW_THRESHOLD = "valid_below_threshold"
_IMAGING_STATUS_UNAVAILABLE = "unavailable"
_IMAGING_STATUS_NO_EVIDENCE = "no_evidence"
_IMAGING_STATUSES = frozenset(
    {
        _IMAGING_STATUS_QUALIFYING,
        _IMAGING_STATUS_NO_GEOMETRY,
        _IMAGING_STATUS_BELOW_THRESHOLD,
        _IMAGING_STATUS_UNAVAILABLE,
        _IMAGING_STATUS_NO_EVIDENCE,
    }
)


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string.")
    return text


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _normalise_longitude(value: Any) -> float:
    longitude = _finite(value, "longitude_deg")
    return float((longitude + 180.0) % 360.0 - 180.0)


def _metric_mapping(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("metrics must be a mapping of names to finite values.")
    result: dict[str, float] = {}
    for key, raw in value.items():
        name = _required_text(key, "metric name")
        if raw is None:
            continue
        result[name] = _finite(raw, f"metrics[{name!r}]")
    return result


def _default_metric_direction(metric: str) -> MetricDirection:
    """Return the safe ranking direction for a named figure of merit."""

    return "max" if metric.strip().lower() in _MAXIMIZE_METRICS else "min"


def _is_resolution_metric(metric: str) -> bool:
    return metric.strip().lower() in _RESOLUTION_METRICS


def _normalise_resolution_criterion(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def _normalise_ground_resolution_convention(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return text or None


def _nested_ground_resolution_convention(value: Any, *, depth: int = 0) -> str | None:
    """Find convention provenance in a review row or nested quality ledger."""

    if depth > 4 or value is None:
        return None
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return None
        return _nested_ground_resolution_convention(decoded, depth=depth + 1)
    if not isinstance(value, Mapping):
        return None
    for key in (
        "ground_resolution_convention",
        "groundResolutionConvention",
        "convention",
    ):
        candidate = value.get(key)
        if candidate is not None and not isinstance(candidate, Mapping):
            normalized = _normalise_ground_resolution_convention(candidate)
            if normalized is not None:
                return normalized
    for key in (
        "ground_resolution",
        "ground_response",
        "ground_resolution_provenance",
        "quality",
        "quality_json",
        "provenance",
        "provenance_json",
        "metadata",
        "extra_json",
        "metrics",
        "metrics_json",
        "metric_json",
    ):
        if key in value:
            found = _nested_ground_resolution_convention(value[key], depth=depth + 1)
            if found is not None:
                return found
    return None


def _is_ground_resolution_metric(metric: str) -> bool:
    return metric.strip().lower() in _GROUND_RESOLUTION_METRICS


def _canonical_imaging_status(value: Any) -> str:
    """Normalize legacy review statuses to the map's evidence vocabulary."""

    key = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "valid": _IMAGING_STATUS_QUALIFYING,
        "covered": _IMAGING_STATUS_QUALIFYING,
        "available": _IMAGING_STATUS_QUALIFYING,
        "observed": _IMAGING_STATUS_QUALIFYING,
        "lit": _IMAGING_STATUS_QUALIFYING,
        "true": _IMAGING_STATUS_QUALIFYING,
        "1": _IMAGING_STATUS_QUALIFYING,
        # Existing callers used these two broad classes.  Retain their
        # meaning while exposing the more informative result to new callers.
        "rejected": _IMAGING_STATUS_BELOW_THRESHOLD,
        "disqualified": _IMAGING_STATUS_BELOW_THRESHOLD,
        "failed": _IMAGING_STATUS_BELOW_THRESHOLD,
        "not_qualifying": _IMAGING_STATUS_BELOW_THRESHOLD,
        "below_threshold": _IMAGING_STATUS_BELOW_THRESHOLD,
        "unknown": _IMAGING_STATUS_NO_EVIDENCE,
        "no_evidence": _IMAGING_STATUS_NO_EVIDENCE,
        "none": _IMAGING_STATUS_NO_EVIDENCE,
        "": _IMAGING_STATUS_NO_EVIDENCE,
        "no_observation": _IMAGING_STATUS_NO_GEOMETRY,
        "no_geometry": _IMAGING_STATUS_NO_GEOMETRY,
        "geometry_unavailable": _IMAGING_STATUS_NO_GEOMETRY,
        "metric_unavailable": _IMAGING_STATUS_UNAVAILABLE,
        "source_unavailable": _IMAGING_STATUS_UNAVAILABLE,
        "unavailable_metric": _IMAGING_STATUS_UNAVAILABLE,
        "unavailable_source": _IMAGING_STATUS_UNAVAILABLE,
    }
    return aliases.get(key, key if key in _IMAGING_STATUSES else _IMAGING_STATUS_NO_EVIDENCE)


@dataclass(frozen=True)
class ImagingPointObservation:
    """One point-specific result from one complete imaging collection."""

    observation_id: str
    acquisition_id: str
    longitude_deg: float
    latitude_deg: float
    start_s: float
    end_s: float
    metrics: Mapping[str, float]
    disposition: str = "qualifying"
    mode: str = ""
    source_asset_id: str = ""
    sensor_id: str = ""
    view_kind: str = "simulated_acquisitions"
    cell_index: int | None = None
    utc_start: str | None = None
    utc_end: str | None = None
    reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    point_product_id: str = ""
    resolution_criterion: str | None = None
    # SAR ground-resolution rows may share ``resolution_criterion`` while
    # using different physical axes (historical range projection versus a
    # directional half-power ground response).  Retain that provenance on
    # the typed map row so sparse-cell ranking cannot silently mix them.
    ground_resolution_convention: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _required_text(self.observation_id, "observation_id"))
        object.__setattr__(self, "acquisition_id", _required_text(self.acquisition_id, "acquisition_id"))
        longitude = _normalise_longitude(self.longitude_deg)
        latitude = _finite(self.latitude_deg, "latitude_deg")
        if not -90.0 <= latitude <= 90.0:
            raise ValueError("latitude_deg must be within [-90, 90].")
        object.__setattr__(self, "longitude_deg", longitude)
        object.__setattr__(self, "latitude_deg", latitude)
        start = _finite(self.start_s, "start_s")
        end = _finite(self.end_s, "end_s")
        if end <= start:
            raise ValueError("end_s must be greater than start_s.")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        object.__setattr__(self, "metrics", _metric_mapping(self.metrics))
        object.__setattr__(self, "disposition", str(self.disposition or "unavailable").strip().lower())
        object.__setattr__(self, "mode", str(self.mode or "").strip())
        object.__setattr__(self, "source_asset_id", str(self.source_asset_id or "").strip())
        object.__setattr__(self, "sensor_id", str(self.sensor_id or "").strip())
        object.__setattr__(self, "view_kind", str(self.view_kind or "simulated_acquisitions").strip())
        object.__setattr__(self, "point_product_id", str(self.point_product_id or "").strip())
        if self.resolution_criterion is not None:
            object.__setattr__(self, "resolution_criterion", str(self.resolution_criterion).strip() or None)
        convention = _normalise_ground_resolution_convention(self.ground_resolution_convention)
        if convention is None:
            convention = _nested_ground_resolution_convention(self.metadata)
        object.__setattr__(self, "ground_resolution_convention", convention)
        if self.cell_index is not None:
            if isinstance(self.cell_index, (bool, np.bool_)) or int(self.cell_index) != self.cell_index:
                raise ValueError("cell_index must be an integer when provided.")
            if int(self.cell_index) < 0:
                raise ValueError("cell_index must be non-negative.")
            object.__setattr__(self, "cell_index", int(self.cell_index))
        if self.metadata is None or not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping.")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def qualifying(self) -> bool:
        return self.disposition == "qualifying"

    @property
    def coarser_axis_m(self) -> float | None:
        values = [
            value
            for name, value in self.metrics.items()
            if name.lower() in {"coarser_axis_m", "ground_range_resolution_m", "ground_range_m", "azimuth_resolution_m", "azimuth_m", "ground_azimuth_m", "slant_azimuth_m", "range_projection_m", "ground_azimuth_resolution_m", "slant_azimuth_resolution_m", "range_projection_resolution_m", "resolution_axis_1_m", "resolution_axis_2_m", "resolution_m"}
        ]
        return max(values) if values else None

    def cell(self, order: int) -> int:
        if self.cell_index is not None:
            value = int(self.cell_index)
            if value >= healpix_npix(order):
                raise ValueError(f"cell_index must be less than {healpix_npix(order)} for order {order}.")
            return value
        return int(
            wgs84_points_to_healpix_nested(
                order,
                np.asarray([self.latitude_deg]),
                np.asarray([self.longitude_deg]),
            )[0]
        )


def _record_value(record: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in record:
            return record[name]
    return default


def coerce_observation(record: ImagingPointObservation | Mapping[str, Any], *, order: int = 6) -> ImagingPointObservation:
    """Normalize a review row or typed observation into one validated row."""

    return _coerce_observation_with_cell(record, order=order)[0]


def _coerce_observation_with_cell(
    record: ImagingPointObservation | Mapping[str, Any], *, order: int
) -> tuple[ImagingPointObservation, int]:
    """Retain the cell computed during validation without retagging a literal point."""

    if isinstance(record, ImagingPointObservation):
        return record, record.cell(order)
    if not isinstance(record, Mapping):
        raise TypeError("imaging observations must be mappings or ImagingPointObservation values.")
    metrics = record.get("metrics")
    if isinstance(metrics, Mapping):
        # Quality ledgers are often stored in the same JSON object as their
        # string provenance fields.  Keep only numeric entries in the typed
        # metric mapping; provenance is extracted independently below.
        metrics = {
            key: value
            for key, value in metrics.items()
            if value is None or (isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)))
        }
    if metrics is None:
        excluded = {
            "observation_id", "acquisition_id", "collection_id", "longitude_deg", "latitude_deg",
            "start_s", "end_s", "disposition", "mode", "source_asset_id", "sensor_id", "cell_index",
            "utc_start", "utc_end", "reason", "reason_code", "metadata", "analysis_id", "point_product_id",
            "resolution_criterion", "ground_resolution_convention", "quality", "provenance", "extra_json",
        }
        metrics = {key: value for key, value in record.items() if key not in excluded and isinstance(value, (int, float, np.number))}
    metadata = _record_value(record, "metadata", default={})
    observation = ImagingPointObservation(
        observation_id=_record_value(record, "observation_id", "id"),
        acquisition_id=_record_value(record, "acquisition_id", "collection_id", "id"),
        longitude_deg=_record_value(record, "longitude_deg", "longitude"),
        latitude_deg=_record_value(record, "latitude_deg", "latitude", "geodetic_latitude_deg"),
        start_s=_record_value(record, "start_s", "collection_start_s"),
        end_s=_record_value(record, "end_s", "collection_end_s"),
        metrics=metrics,
        disposition=_record_value(record, "disposition", default="qualifying"),
        mode=_record_value(record, "mode", "imaging_mode", default=""),
        source_asset_id=_record_value(record, "source_asset_id", "asset_id", default=""),
        sensor_id=_record_value(record, "sensor_id", default=""),
        view_kind=_record_value(record, "view_kind", default="simulated_acquisitions"),
        cell_index=_record_value(record, "cell_index", default=None),
        utc_start=_record_value(record, "utc_start", default=None),
        utc_end=_record_value(record, "utc_end", default=None),
        reason=_record_value(record, "reason", default=None),
        metadata=metadata,
        point_product_id=_record_value(record, "point_product_id", default=""),
        resolution_criterion=_record_value(record, "resolution_criterion", default=None),
        ground_resolution_convention=(
            _record_value(record, "ground_resolution_convention", default=None)
            or _nested_ground_resolution_convention(record)
        ),
    )
    return observation, observation.cell(order)


@dataclass(frozen=True)
class ImagingMapConfig:
    """Selection and aggregation settings for a derived imaging map."""

    analysis_id: str
    order: int = 6
    metric: str = "coarser_axis_m"
    metric_direction: MetricDirection | None = None
    window_start_s: float | None = None
    window_end_s: float | None = None
    at_time_s: float | None = None
    thresholds: Mapping[str, float] = field(default_factory=dict)
    threshold_directions: Mapping[str, MetricDirection] = field(default_factory=dict)
    view_kind: str = "simulated_acquisitions"
    allowed_modes: tuple[str, ...] = ()
    require_same_collection: bool = True
    include_empty_grid: bool = False
    cell_indices: tuple[int, ...] | None = None
    # These selectors are absolute Julian UTC dates.  They are resolved to
    # each product's elapsed-second clock only after its retained reference
    # epoch has been read.  Keeping the request in UTC is what allows a fleet
    # query to combine completed runs that started at different epochs.
    window_start_jd_utc: float | None = None
    window_end_jd_utc: float | None = None
    at_time_jd_utc: float | None = None
    # Internal numeric guard used after converting a Julian date to elapsed
    # seconds.  A binary Julian date has a few tens of microseconds of spacing
    # near contemporary epochs; public elapsed-second requests remain exact
    # because their default tolerance is zero.
    boundary_tolerance_s: float = 0.0
    # Resolution values from different measurement criteria are not silently
    # rankable.  Set this selector (for example ``fwhm`` or
    # ``first_order_diffraction_sampling``) before comparing them.
    resolution_criterion: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "analysis_id", _required_text(self.analysis_id, "analysis_id"))
        if isinstance(self.order, (bool, np.bool_)) or int(self.order) != self.order or not 0 <= int(self.order) <= 29:
            raise ValueError("order must be an integer in [0, 29].")
        object.__setattr__(self, "order", int(self.order))
        object.__setattr__(self, "metric", _required_text(self.metric, "metric"))
        direction = _default_metric_direction(self.metric) if self.metric_direction is None else str(self.metric_direction).lower()
        if direction not in {"min", "max"}:
            raise ValueError("metric_direction must be 'min' or 'max'.")
        object.__setattr__(self, "metric_direction", direction)
        if self.window_start_s is not None:
            object.__setattr__(self, "window_start_s", _finite(self.window_start_s, "window_start_s"))
        if self.window_end_s is not None:
            object.__setattr__(self, "window_end_s", _finite(self.window_end_s, "window_end_s"))
        if self.window_start_s is not None and self.window_end_s is not None and self.window_end_s < self.window_start_s:
            raise ValueError("window_end_s must be greater than or equal to window_start_s.")
        if self.at_time_s is not None:
            object.__setattr__(self, "at_time_s", _finite(self.at_time_s, "at_time_s"))
        if self.at_time_s is not None and (self.window_start_s is not None or self.window_end_s is not None):
            raise ValueError("at_time_s cannot be combined with a range window.")
        if self.window_start_jd_utc is not None:
            object.__setattr__(self, "window_start_jd_utc", _finite(self.window_start_jd_utc, "window_start_jd_utc"))
        if self.window_end_jd_utc is not None:
            object.__setattr__(self, "window_end_jd_utc", _finite(self.window_end_jd_utc, "window_end_jd_utc"))
        if (
            self.window_start_jd_utc is not None
            and self.window_end_jd_utc is not None
            and self.window_end_jd_utc < self.window_start_jd_utc
        ):
            raise ValueError("window_end_jd_utc must be greater than or equal to window_start_jd_utc.")
        if self.at_time_jd_utc is not None:
            object.__setattr__(self, "at_time_jd_utc", _finite(self.at_time_jd_utc, "at_time_jd_utc"))
        if self.at_time_jd_utc is not None and (
            self.window_start_jd_utc is not None or self.window_end_jd_utc is not None
        ):
            raise ValueError("at_time_jd_utc cannot be combined with an absolute UTC range window.")
        if (self.window_start_jd_utc is None) != (self.window_end_jd_utc is None):
            raise ValueError("absolute UTC range selection requires both window_start_jd_utc and window_end_jd_utc.")
        if self.at_time_jd_utc is not None and (
            self.window_start_s is not None or self.window_end_s is not None or self.at_time_s is not None
        ):
            raise ValueError("absolute UTC selection cannot be combined with elapsed-second selection.")
        if (self.window_start_jd_utc is not None or self.window_end_jd_utc is not None) and (
            self.window_start_s is not None or self.window_end_s is not None or self.at_time_s is not None
        ):
            raise ValueError("absolute UTC selection cannot be combined with elapsed-second selection.")
        tolerance = _finite(self.boundary_tolerance_s, "boundary_tolerance_s")
        if tolerance < 0.0:
            raise ValueError("boundary_tolerance_s must be non-negative.")
        object.__setattr__(self, "boundary_tolerance_s", tolerance)
        object.__setattr__(self, "resolution_criterion", _normalise_resolution_criterion(self.resolution_criterion))
        thresholds = _metric_mapping(self.thresholds)
        object.__setattr__(self, "thresholds", thresholds)
        directions = {str(key): str(value).lower() for key, value in dict(self.threshold_directions).items()}
        if any(value not in {"min", "max"} for value in directions.values()):
            raise ValueError("threshold directions must be 'min' or 'max'.")
        object.__setattr__(self, "threshold_directions", directions)
        view_kind = str(self.view_kind or "simulated_acquisitions").strip()
        if view_kind not in {"simulated_acquisitions", "collection_opportunities"}:
            raise ValueError("view_kind must be simulated_acquisitions or collection_opportunities.")
        object.__setattr__(self, "view_kind", view_kind)
        # Accept the convenient single-mode form without iterating its
        # characters (``"spotlight"`` used to become eight one-letter
        # modes), and treat an explicit null as the documented empty filter.
        if self.allowed_modes is None:
            raw_modes: Sequence[Any] = ()
        elif isinstance(self.allowed_modes, str):
            raw_modes = (self.allowed_modes,)
        else:
            try:
                raw_modes = tuple(self.allowed_modes)
            except TypeError as exc:
                raise ValueError("allowed_modes must be a string or iterable of mode names.") from exc
        object.__setattr__(self, "allowed_modes", tuple(sorted({str(value).strip() for value in raw_modes if str(value).strip()})))
        if self.cell_indices is not None:
            cells = np.asarray(self.cell_indices)
            if cells.ndim != 1 or cells.dtype.kind not in {"i", "u"}:
                raise ValueError("cell_indices must be one-dimensional integers.")
            cells = cells.astype(np.int64, copy=False)
            if cells.size and (np.any(cells < 0) or np.any(cells >= healpix_npix(self.order))):
                raise ValueError("cell_indices contains a cell outside the configured grid.")
            if cells.size > 1 and np.any(cells[1:] <= cells[:-1]):
                raise ValueError("cell_indices must be sorted and unique.")
            object.__setattr__(self, "cell_indices", tuple(int(value) for value in cells))


@dataclass(frozen=True)
class ImagingMapResult:
    config: ImagingMapConfig
    cell_indices: np.ndarray
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    covered: np.ndarray
    best_metric: np.ndarray
    winner_observation_id: tuple[str | None, ...]
    winner_acquisition_id: tuple[str | None, ...]
    metric_values: Mapping[str, np.ndarray]
    qualifying_observation_count: np.ndarray
    cell_area_km2: float
    summary: Mapping[str, Any]
    winner_end_s: np.ndarray | None = None
    # Query-time evidence status for each returned cell.  This is separate
    # from ``covered``: a cell can have stored geometric evidence while no
    # qualifying metric exists for the selected scope.
    cell_status: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        count = self.cell_indices.size
        arrays = (self.latitude_deg, self.longitude_deg, self.covered, self.best_metric, self.qualifying_observation_count)
        if any(np.asarray(array).shape != (count,) for array in arrays):
            raise ValueError("Imaging map arrays must have one value per cell.")
        if len(self.winner_observation_id) != count or len(self.winner_acquisition_id) != count:
            raise ValueError("Imaging map winners must have one value per cell.")
        if self.winner_end_s is None:
            object.__setattr__(self, "winner_end_s", np.full(count, np.nan, dtype=float))
        elif np.asarray(self.winner_end_s).shape != (count,):
            raise ValueError("Imaging map winner completion times must have one value per cell.")
        if self.cell_status is None:
            # Compatibility for callers constructing a result directly before
            # query-time statuses were added.  Evaluated maps always provide
            # the richer vocabulary from ``evaluate_imaging_map``.
            fallback = tuple(
                _IMAGING_STATUS_QUALIFYING
                if bool(self.covered[index]) and np.isfinite(self.best_metric[index])
                else _IMAGING_STATUS_NO_EVIDENCE
                for index in range(count)
            )
            object.__setattr__(self, "cell_status", fallback)
        else:
            statuses = tuple(_canonical_imaging_status(value) for value in self.cell_status)
            if len(statuses) != count:
                raise ValueError("Imaging map cell statuses must have one value per map cell.")
            object.__setattr__(self, "cell_status", statuses)

    @property
    def covered_area_km2(self) -> float:
        return float(np.count_nonzero(self.covered) * self.cell_area_km2)


@dataclass(frozen=True)
class ImagingProductMap:
    """A map selected from one verified derived imaging product."""

    result: ImagingMapResult
    ground_track_time_s: np.ndarray
    ground_track_latitude_deg: np.ndarray
    ground_track_longitude_deg: np.ndarray
    metadata: Mapping[str, Any]
    manifest: Mapping[str, Any]
    reference_epoch_jd_utc: float | None = None
    # The source request's UTC selector is retained separately because the
    # map result's config contains the per-product elapsed-second equivalent.
    absolute_time_selection: AbsoluteTimeSelection = (None, None, None)


@dataclass(frozen=True)
class ImagingFleetMapResult:
    """Union of matching cell maps from multiple immutable products."""

    order: int
    metric: str
    metric_direction: MetricDirection
    cell_indices: np.ndarray
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    covered: np.ndarray
    best_metric: np.ndarray
    winner_analysis_id: tuple[str | None, ...]
    winner_observation_id: tuple[str | None, ...]
    winner_acquisition_id: tuple[str | None, ...]
    member_analysis_ids: tuple[str, ...]
    reference_epoch_jd_utc: float
    covered_area_km2: float
    denominator_area_km2: float
    covered_fraction: float
    region_cell_indices: tuple[int, ...] | None
    summary: Mapping[str, Any]
    member_reference_epochs_jd_utc: tuple[float, ...] = ()
    winner_completion_jd_utc: np.ndarray | None = None

    def __post_init__(self) -> None:
        count = self.cell_indices.size
        if self.winner_completion_jd_utc is None:
            object.__setattr__(self, "winner_completion_jd_utc", np.full(count, np.nan, dtype=float))
        elif np.asarray(self.winner_completion_jd_utc).shape != (count,):
            raise ValueError("Fleet winner completion times must have one value per cell.")


def _observation_in_scope(
    observation: ImagingPointObservation,
    config: ImagingMapConfig,
    *,
    check_resolution_criterion: bool = True,
) -> bool:
    """Return whether a row belongs to the selected review scope.

    Scope membership intentionally does not inspect ``disposition`` or the
    configured thresholds.  Those fields are evidence about *why* a row did
    or did not qualify, and are needed by the map renderer instead of being
    filtered out before status classification.
    """

    if (
        observation.view_kind != config.view_kind
        or (config.allowed_modes and observation.mode not in config.allowed_modes)
    ):
        return False
    tolerance = config.boundary_tolerance_s
    if config.at_time_s is not None and not observation.start_s - tolerance <= config.at_time_s < observation.end_s + tolerance:
        return False
    if config.window_start_s is not None and observation.start_s < config.window_start_s - tolerance:
        return False
    if config.window_end_s is not None and observation.end_s > config.window_end_s + tolerance:
        return False
    if (
        check_resolution_criterion
        and _is_resolution_metric(config.metric)
        and config.resolution_criterion is not None
        and observation.resolution_criterion != config.resolution_criterion
    ):
        return False
    return True


def _observation_in_window(
    observation: ImagingPointObservation,
    config: ImagingMapConfig,
    *,
    check_resolution_criterion: bool = True,
) -> bool:
    if (
        not observation.qualifying
        or not _observation_in_scope(
            observation,
            config,
            check_resolution_criterion=check_resolution_criterion,
        )
    ):
        return False
    for name, threshold in config.thresholds.items():
        value = observation.metrics.get(name)
        if value is None:
            return False
        direction = config.threshold_directions.get(name, "min")
        if direction == "min" and value < threshold:
            return False
        if direction == "max" and value > threshold:
            return False
    return True


def _threshold_failure(observation: ImagingPointObservation, config: ImagingMapConfig) -> str | None:
    """Return the first configured threshold failure, if any.

    ``None`` is also returned for a missing threshold metric; that case is
    classified separately as unavailable rather than as a known failed
    threshold.
    """

    for name, threshold in config.thresholds.items():
        value = observation.metrics.get(name)
        if value is None:
            return "unavailable"
        direction = config.threshold_directions.get(name, "min")
        if (direction == "min" and value < threshold) or (direction == "max" and value > threshold):
            return "below_threshold"
    return None


_NO_GEOMETRY_DISPOSITIONS = frozenset(
    {
        "no_observation",
        "outside_fov",
        "fov_not_supported",
        "line_not_supported",
        "line_geometry_unavailable",
        "outside_detector_line",
        "target_not_visible",
        "look_side_unavailable",
        "geometry_unsupported",
        "geometry_failed",
        "geometry_unavailable",
        "no_continuous_support",
        "point_not_supported",
    }
)
_BELOW_THRESHOLD_DISPOSITIONS = frozenset(
    {
        "below_resolution_requirement",
        "resolution_threshold_failed",
        "quality_threshold_failed",
        "threshold_failed",
    }
)
_UNAVAILABLE_DISPOSITIONS = frozenset(
    {
        "incomplete_history",
        "insufficient_history",
        "history_gap",
        "instrument_replay_outside_support",
        "instrument_replay_gap_or_segment",
        "quality_threshold_unavailable",
        "resolution_threshold_unavailable",
        "threshold_unavailable",
        "metric_unavailable",
        "sensitivity_missing",
        "scene_missing",
        "source_gap",
        "source_unavailable",
        "incomplete_source",
        "out_of_domain",
    }
)


def _row_evidence_status(observation: ImagingPointObservation, config: ImagingMapConfig) -> str:
    """Classify one in-scope stored row without changing map ranking."""

    disposition = observation.disposition.strip().lower()
    reason = str(observation.reason or "").strip().lower()
    if disposition in _BELOW_THRESHOLD_DISPOSITIONS or (
        "threshold" in disposition and "failed" in disposition
    ):
        return _IMAGING_STATUS_BELOW_THRESHOLD
    if disposition in _NO_GEOMETRY_DISPOSITIONS or any(
        token in disposition for token in ("geometry", "outside_fov", "not_visible", "not_supported", "no_observation")
    ):
        return _IMAGING_STATUS_NO_GEOMETRY
    if disposition in _UNAVAILABLE_DISPOSITIONS or any(
        token in disposition for token in ("unavailable", "incomplete", "missing", "source_gap", "history_gap")
    ):
        return _IMAGING_STATUS_UNAVAILABLE
    if any(token in reason for token in ("source", "history", "metric", "sensitivity", "unavailable", "missing")):
        return _IMAGING_STATUS_UNAVAILABLE
    if any(token in reason for token in ("threshold", "resolution_requirement", "quality_requirement")):
        return _IMAGING_STATUS_BELOW_THRESHOLD

    if disposition == "qualifying":
        if _metric_value(observation, config.metric) is None:
            return _IMAGING_STATUS_UNAVAILABLE
        threshold_result = _threshold_failure(observation, config)
        if threshold_result == "below_threshold":
            return _IMAGING_STATUS_BELOW_THRESHOLD
        if threshold_result == "unavailable":
            return _IMAGING_STATUS_UNAVAILABLE
        return _IMAGING_STATUS_QUALIFYING

    # A stored, non-qualifying disposition is evaluated evidence even if a
    # future evaluator adds a new reason code.  Preserve the conservative
    # geometry interpretation instead of silently calling it no evidence.
    return _IMAGING_STATUS_NO_GEOMETRY


def _cell_evidence_status(
    rows: Sequence[ImagingPointObservation],
    config: ImagingMapConfig,
) -> str:
    """Reduce all in-scope rows for one cell to a deterministic status."""

    if not rows:
        return _IMAGING_STATUS_NO_EVIDENCE
    statuses = {_row_evidence_status(item, config) for item in rows}
    # A qualifying candidate always dominates the diagnostic statuses.  The
    # remaining precedence reflects increasing certainty about an evaluated
    # failure: threshold evidence, unavailable source/metric, then geometry.
    for status in (
        _IMAGING_STATUS_QUALIFYING,
        _IMAGING_STATUS_BELOW_THRESHOLD,
        _IMAGING_STATUS_UNAVAILABLE,
        _IMAGING_STATUS_NO_GEOMETRY,
    ):
        if status in statuses:
            return status
    return _IMAGING_STATUS_NO_EVIDENCE


def _observation_in_map_scope(observation: ImagingPointObservation, config: ImagingMapConfig) -> bool:
    """Return whether a row belongs to the map's view/time scope.

    This is intentionally less strict than :func:`_observation_in_window`: it
    keeps stored non-qualifying disposition rows in the status ledger so a
    geometry/aperture/threshold failure is not rendered as missing evidence.
    """

    return _observation_in_scope(observation, config)


def _resolution_criteria_for(
    observations: Iterable[ImagingPointObservation],
) -> tuple[str | None, ...]:
    return tuple(sorted({item.resolution_criterion for item in observations}, key=lambda value: value or ""))


def _validate_resolution_criteria(
    observations: Iterable[ImagingPointObservation],
    config: ImagingMapConfig,
) -> tuple[str | None, ...]:
    """Reject mixed resolution definitions before any metric ranking occurs."""

    candidates = tuple(observations)
    criteria = _resolution_criteria_for(candidates)
    if _is_resolution_metric(config.metric) and config.resolution_criterion is None and len(criteria) > 1:
        rendered = ", ".join(value or "unspecified" for value in criteria)
        raise ValueError(
            "Resolution map rows use incompatible resolution criteria "
            f"({rendered}); select resolution_criterion explicitly or request grouped criteria."
        )
    return criteria


def _ground_resolution_conventions_for(
    observations: Iterable[ImagingPointObservation],
) -> tuple[tuple[str, ...], bool]:
    """Return tagged conventions and whether any row is legacy untagged."""

    conventions: set[str] = set()
    untagged = False
    for observation in observations:
        convention = _normalise_ground_resolution_convention(observation.ground_resolution_convention)
        if convention is None:
            untagged = True
        else:
            conventions.add(convention)
    return tuple(sorted(conventions)), untagged


def _validate_ground_resolution_conventions(
    observations: Iterable[ImagingPointObservation],
    config: ImagingMapConfig,
) -> tuple[tuple[str, ...], bool]:
    """Reject incompatible physical ground-resolution axes before ranking.

    A pure legacy product (all rows untagged) remains valid, as does a pure
    tagged product (all rows using one convention).  A mixed tagged/untagged
    product is not rankable because the untagged rows could belong to either
    physical axis.  Explicit slant metrics and radiometry never enter this
    check.
    """

    if not _is_ground_resolution_metric(config.metric):
        return (), False
    candidates = tuple(observations)
    conventions, untagged = _ground_resolution_conventions_for(candidates)
    if len(conventions) > 1 or (conventions and untagged):
        rendered = ", ".join(conventions)
        if untagged:
            rendered = f"{rendered}, untagged" if rendered else "untagged"
        raise ValueError(
            "Ground-resolution map rows use incompatible ground-resolution "
            f"conventions ({rendered}); do not rank range_projection and "
            "directional_half_power rows together."
        )
    return conventions, untagged


def _metric_value(observation: ImagingPointObservation, metric: str) -> float | None:
    # Access is a logical figure of merit.  A qualifying observation is the
    # evidence that the cell is covered, so it does not need a synthetic
    # numeric column in every review row.  Keeping this in the common metric
    # resolver makes access obey the same time, threshold, and
    # same-collection gates as physical quality metrics.
    if str(metric).strip().lower() == "access":
        return 1.0 if observation.qualifying else None
    if metric == "coarser_axis_m":
        return observation.coarser_axis_m
    return observation.metrics.get(metric)


def _better(candidate: float, incumbent: float, direction: MetricDirection) -> bool:
    return candidate < incumbent if direction == "min" else candidate > incumbent


def _absolute_time_selection(config: ImagingMapConfig) -> AbsoluteTimeSelection:
    """Return the request's absolute UTC selector in a stable tuple form."""

    return (
        config.window_start_jd_utc,
        config.window_end_jd_utc,
        config.at_time_jd_utc,
    )


def _has_absolute_time_selection(config: ImagingMapConfig) -> bool:
    return any(value is not None for value in _absolute_time_selection(config))


def _has_relative_time_selection(config: ImagingMapConfig) -> bool:
    return any(value is not None for value in (config.window_start_s, config.window_end_s, config.at_time_s))


def _resolve_absolute_time_config(
    config: ImagingMapConfig,
    reference_epoch_jd_utc: float | None,
) -> ImagingMapConfig:
    """Translate an absolute UTC request to one product's elapsed seconds.

    Product rows retain elapsed simulation seconds.  A map request expressed
    in Julian UTC therefore has to be resolved against the product's own
    retained source epoch before row filtering.  The UTC selector is cleared
    from the effective config so it cannot be accidentally interpreted twice;
    callers that need to compare requests retain the original tuple on
    :class:`ImagingProductMap`.
    """

    if not _has_absolute_time_selection(config):
        return config
    if reference_epoch_jd_utc is None:
        raise ValueError(
            "absolute UTC map selection requires a reference_epoch_jd_utc in every imaging product."
        )
    epoch = _finite(reference_epoch_jd_utc, "reference_epoch_jd_utc")
    updates: dict[str, Any] = {
        "window_start_s": None,
        "window_end_s": None,
        "at_time_s": None,
        "window_start_jd_utc": None,
        "window_end_jd_utc": None,
        "at_time_jd_utc": None,
        "boundary_tolerance_s": max(config.boundary_tolerance_s, _ABSOLUTE_BOUNDARY_TOLERANCE_S),
    }
    if config.at_time_jd_utc is not None:
        updates["at_time_s"] = (config.at_time_jd_utc - epoch) * 86400.0
    else:
        updates["window_start_s"] = (config.window_start_jd_utc - epoch) * 86400.0
        updates["window_end_s"] = (config.window_end_jd_utc - epoch) * 86400.0
    return replace(config, **updates)


def evaluate_imaging_map(
    observations: Iterable[ImagingPointObservation | Mapping[str, Any]],
    config: ImagingMapConfig,
    *,
    reference_epoch_jd_utc: float | None = None,
) -> ImagingMapResult:
    """Aggregate qualifying point observations into a sparse or global map.

    Every metric threshold is applied to one observation row.  This is the
    same-collection gate and is deliberately applied before selecting a map
    winner.  Cells are equal-area WGS84 HEALPix cells, so area is derived from
    the canonical surface area rather than from the plotted point geometry.
    """

    requested_config = config
    config = _resolve_absolute_time_config(config, reference_epoch_jd_utc)
    normalized = tuple(coerce_observation(item, order=config.order) for item in observations)
    eligible_for_criterion = tuple(
        item
        for item in normalized
        if _observation_in_window(item, config, check_resolution_criterion=False)
        and _metric_value(item, config.metric) is not None
    )
    resolution_criteria = _validate_resolution_criteria(eligible_for_criterion, config)
    convention_candidates = (
        tuple(
            item
            for item in eligible_for_criterion
            if item.resolution_criterion == config.resolution_criterion
        )
        if config.resolution_criterion is not None
        else eligible_for_criterion
    )
    ground_resolution_conventions, ground_resolution_untagged = _validate_ground_resolution_conventions(
        convention_candidates,
        config,
    )
    by_cell: dict[int, list[ImagingPointObservation]] = defaultdict(list)
    scoped_by_cell: dict[int, list[ImagingPointObservation]] = defaultdict(list)
    for item in normalized:
        if _observation_in_scope(item, config):
            scoped_by_cell[item.cell(config.order)].append(item)
        if _observation_in_window(item, config):
            by_cell[item.cell(config.order)].append(item)
    if config.cell_indices is not None:
        cells = np.asarray(config.cell_indices, dtype=np.int64)
    elif config.include_empty_grid:
        cells = np.arange(healpix_npix(config.order), dtype=np.int64)
    else:
        # Keep evaluated-but-nonqualifying cells in a sparse map so a renderer
        # can explain the result instead of presenting them as absent data.
        cells = np.asarray(sorted(scoped_by_cell), dtype=np.int64)
    if cells.size:
        centers = cached_healpix_wgs84_centers(config.order, cells)
        latitudes = np.rad2deg(centers.geodetic_latitude_rad)
        longitudes = np.rad2deg(centers.longitude_rad)
    else:
        latitudes = np.empty(0, dtype=float)
        longitudes = np.empty(0, dtype=float)
    best = np.full(cells.size, np.nan, dtype=float)
    winner_end_s = np.full(cells.size, np.nan, dtype=float)
    covered = np.zeros(cells.size, dtype=bool)
    counts = np.zeros(cells.size, dtype=np.int64)
    winners: list[str | None] = []
    winner_acquisitions: list[str | None] = []
    cell_status: list[str] = []
    all_metric_names = {name for item in normalized for name in item.metrics}
    if str(config.metric).strip().lower() == "access":
        # Access is a native binary figure of merit even when legacy review
        # rows have no physical ``access`` column.
        all_metric_names.add("access")
    if any(item.coarser_axis_m is not None for item in normalized):
        all_metric_names.add("coarser_axis_m")
    metric_values = {name: np.full(cells.size, np.nan, dtype=float) for name in sorted(all_metric_names)}
    for index, cell in enumerate(cells):
        candidates = by_cell.get(int(cell), [])
        counts[index] = len(candidates)
        scoped_rows = scoped_by_cell.get(int(cell), [])
        selected: ImagingPointObservation | None = None
        selected_value: float | None = None
        for candidate in candidates:
            value = _metric_value(candidate, config.metric)
            if value is None:
                continue
            candidate_key = (candidate.end_s, candidate.observation_id)
            selected_key = None if selected is None else (selected.end_s, selected.observation_id)
            if (
                selected is None
                or _better(value, float(selected_value), config.metric_direction)
                or (
                    value == selected_value
                    and selected_key is not None
                    and candidate_key < selected_key
                )
            ):
                selected = candidate
                selected_value = value
        if selected is not None and selected_value is not None:
            # A selected winner is necessarily a qualifying row after the
            # same-collection and threshold gates above.
            cell_status.append(_IMAGING_STATUS_QUALIFYING)
            covered[index] = True
            best[index] = selected_value
            winner_end_s[index] = selected.end_s
            winners.append(selected.observation_id)
            winner_acquisitions.append(selected.acquisition_id)
            for name in metric_values:
                value = _metric_value(selected, name)
                if value is not None:
                    metric_values[name][index] = value
        else:
            cell_status.append(_cell_evidence_status(scoped_rows, config))
            winners.append(None)
            winner_acquisitions.append(None)
    summary = {
        "schema_version": IMAGING_MAP_SCHEMA_VERSION,
        "analysis_id": config.analysis_id,
        "order": config.order,
        "metric": config.metric,
        "metric_direction": config.metric_direction,
        "view_kind": config.view_kind,
        "same_collection_gate": bool(config.require_same_collection),
        "resolution_criterion": config.resolution_criterion,
        "resolution_criteria_seen": resolution_criteria,
        "ground_resolution_convention": (
            ground_resolution_conventions[0] if len(ground_resolution_conventions) == 1 else None
        ),
        "ground_resolution_conventions_seen": ground_resolution_conventions,
        "ground_resolution_convention_state": (
            "tagged"
            if ground_resolution_conventions and not ground_resolution_untagged
            else "untagged"
            if ground_resolution_untagged and not ground_resolution_conventions
            else "none"
        ),
        "time_basis": "absolute_utc" if _has_absolute_time_selection(requested_config) else (
            "elapsed_seconds" if _has_relative_time_selection(config) else "whole_run"
        ),
        "candidate_observation_count": len(normalized),
        "qualifying_cell_count": int(np.count_nonzero(covered)),
        "cell_status_counts": {
            status: int(cell_status.count(status))
            for status in (
                _IMAGING_STATUS_QUALIFYING,
                _IMAGING_STATUS_NO_GEOMETRY,
                _IMAGING_STATUS_BELOW_THRESHOLD,
                _IMAGING_STATUS_UNAVAILABLE,
                _IMAGING_STATUS_NO_EVIDENCE,
            )
            if status in cell_status
        },
        "covered_area_km2": float(np.count_nonzero(covered) * (WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order))),
    }
    if _has_absolute_time_selection(requested_config):
        summary.update(
            window_start_jd_utc=requested_config.window_start_jd_utc,
            window_end_jd_utc=requested_config.window_end_jd_utc,
            at_time_jd_utc=requested_config.at_time_jd_utc,
            reference_epoch_jd_utc=reference_epoch_jd_utc,
        )
    return ImagingMapResult(
        config=config,
        cell_indices=cells,
        latitude_deg=latitudes,
        longitude_deg=longitudes,
        covered=covered,
        best_metric=best,
        winner_observation_id=tuple(winners),
        winner_acquisition_id=tuple(winner_acquisitions),
        metric_values=metric_values,
        qualifying_observation_count=counts,
        cell_area_km2=WGS84_SURFACE_AREA_KM2 / healpix_npix(config.order),
        summary=summary,
        winner_end_s=winner_end_s,
        cell_status=tuple(cell_status),
    )


@dataclass(frozen=True)
class ImagingPointQuery:
    """A literal WGS84 point and explicit time interpretation."""

    longitude_deg: float
    latitude_deg: float
    selection: TimeSelection = "whole_run"
    at_time_s: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    tolerance_deg: float = 1.0e-8
    rank_metric: str = "coarser_axis_m"
    rank_direction: MetricDirection = "min"
    completed_by_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "longitude_deg", _normalise_longitude(self.longitude_deg))
        latitude = _finite(self.latitude_deg, "latitude_deg")
        if not -90.0 <= latitude <= 90.0:
            raise ValueError("latitude_deg must be within [-90, 90].")
        object.__setattr__(self, "latitude_deg", latitude)
        if self.selection not in {"whole_run", "at", "range", "completed_by"}:
            raise ValueError("selection must be whole_run, at, range, or completed_by.")
        for name in ("at_time_s", "start_s", "end_s", "completed_by_s"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, name))
        if self.selection == "at" and self.at_time_s is None:
            raise ValueError("at selection requires at_time_s.")
        if self.selection == "range" and (self.start_s is None or self.end_s is None or self.end_s < self.start_s):
            raise ValueError("range selection requires start_s <= end_s.")
        if self.selection == "completed_by" and self.completed_by_s is None:
            raise ValueError("completed_by selection requires completed_by_s.")
        tolerance = _finite(self.tolerance_deg, "tolerance_deg")
        if tolerance < 0.0:
            raise ValueError("tolerance_deg must be non-negative.")
        object.__setattr__(self, "tolerance_deg", tolerance)
        direction = str(self.rank_direction).lower()
        if direction not in {"min", "max"}:
            raise ValueError("rank_direction must be min or max.")
        object.__setattr__(self, "rank_direction", direction)


@dataclass(frozen=True)
class ImagingPointQueryResult:
    query: ImagingPointQuery
    status: str
    winner: ImagingPointObservation | None
    candidates: tuple[ImagingPointObservation, ...]
    qualifying_count: int
    evaluated_count: int
    completeness: str
    reason: str | None = None

    @property
    def winning_metric(self) -> float | None:
        if self.winner is None:
            return None
        return _metric_value(self.winner, self.query.rank_metric)


def _within_point(item: ImagingPointObservation, query: ImagingPointQuery) -> bool:
    # Geodetic degrees are only a candidate filter.  The post-processor should
    # refine a candidate at the literal point before creating this row.
    return abs(item.latitude_deg - query.latitude_deg) <= query.tolerance_deg and abs(
        ((item.longitude_deg - query.longitude_deg + 180.0) % 360.0) - 180.0
    ) <= query.tolerance_deg


def _within_query_time(item: ImagingPointObservation, query: ImagingPointQuery) -> bool:
    if query.selection == "at":
        return item.start_s <= float(query.at_time_s) < item.end_s
    if query.selection == "range":
        return item.start_s >= float(query.start_s) and item.end_s <= float(query.end_s)
    if query.selection == "completed_by":
        return item.end_s <= float(query.completed_by_s)
    return True


def query_literal_point(
    observations: Iterable[ImagingPointObservation | Mapping[str, Any]],
    query: ImagingPointQuery,
    *,
    order: int = 6,
    thresholds: Mapping[str, float] | None = None,
    threshold_directions: Mapping[str, MetricDirection] | None = None,
    allowed_modes: Sequence[str] = (),
    allow_cell_center: bool = False,
) -> ImagingPointQueryResult:
    """Return the best qualifying complete collection at a literal point.

    The half-open interval rule is used for ``at``.  Range queries require a
    complete point-specific exposure or aperture inside the range.  Rows from
    competing acquisitions are never merged.  Cell-center rows are excluded
    by default, because a cell-center result cannot establish that a literal
    coordinate was imaged.  ``allow_cell_center`` is an explicit preview mode.
    """

    normalized = tuple(coerce_observation(item, order=order) for item in observations)
    threshold_values = _metric_mapping(thresholds)
    directions = {str(key): str(value).lower() for key, value in dict(threshold_directions or {}).items()}
    candidates: list[ImagingPointObservation] = []
    for item in normalized:
        if (
            not item.qualifying
            or (item.cell_index is not None and not allow_cell_center)
            or not _within_point(item, query)
            or not _within_query_time(item, query)
        ):
            continue
        if allowed_modes and item.mode not in set(allowed_modes):
            continue
        if any(
            name not in item.metrics or (item.metrics[name] < threshold if directions.get(name, "min") == "min" else item.metrics[name] > threshold)
            for name, threshold in threshold_values.items()
        ):
            continue
        if _metric_value(item, query.rank_metric) is not None:
            candidates.append(item)
    candidates.sort(
        key=lambda item: (
            -float(_metric_value(item, query.rank_metric)) if query.rank_direction == "max" else float(_metric_value(item, query.rank_metric)),
            item.end_s,
            item.observation_id,
        )
    )
    winner = candidates[0] if candidates else None
    if winner is None:
        reason = "no_qualifying_observation" if normalized else "no_observation_evidence"
        status = "no_qualifying_observation" if normalized else "unavailable"
    else:
        reason = None
        status = "qualifying"
    return ImagingPointQueryResult(
        query=query,
        status=status,
        winner=winner,
        candidates=tuple(candidates),
        qualifying_count=len(candidates),
        evaluated_count=len(normalized),
        completeness="complete",
        reason=reason,
    )


@dataclass(frozen=True)
class ImagingWindow:
    window_id: str
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "window_id", _required_text(self.window_id, "window_id"))
        start = _finite(self.start_s, "window start_s")
        end = _finite(self.end_s, "window end_s")
        if end <= start:
            raise ValueError("window end_s must be greater than start_s.")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)


@dataclass(frozen=True)
class ImagingWindowResult:
    window: ImagingWindow
    covered_cell_indices: np.ndarray
    covered_count: int
    covered_area_km2: float
    covered_fraction: float
    winning_observation_ids: Mapping[int, str]
    winning_acquisition_ids: Mapping[int, str]
    same_collection_gate: bool


def aggregate_imaging_windows(
    observations: Iterable[ImagingPointObservation | Mapping[str, Any]],
    windows: Iterable[ImagingWindow],
    *,
    order: int = 6,
    thresholds: Mapping[str, float] | None = None,
    threshold_directions: Mapping[str, MetricDirection] | None = None,
    allowed_modes: Sequence[str] = (),
    cell_indices: Sequence[int] | None = None,
    require_same_collection: bool = True,
) -> tuple[ImagingWindowResult, ...]:
    """Compute equal-area cell coverage per reporting window.

    The threshold check is applied to each row before aggregation.  Therefore
    a cell counts once when one acquisition satisfies all requested figures of
    merit.  This prevents separate acquisitions from contributing one metric
    each to a falsely qualifying cell.
    """

    normalized = tuple(_coerce_observation_with_cell(item, order=order) for item in observations)
    valid_cells = None if cell_indices is None else {int(value) for value in cell_indices}
    denominator = len(valid_cells) if valid_cells is not None else len({cell for _, cell in normalized})
    if denominator <= 0:
        denominator = healpix_npix(order)
    threshold_values = _metric_mapping(thresholds)
    directions = {str(key): str(value).lower() for key, value in dict(threshold_directions or {}).items()}
    mode_set = set(allowed_modes)
    # Validated exposures have positive duration. Only starts in [start, end)
    # can be fully contained. Preserve the input order for exact ties and for
    # the insertion order of both winner dictionaries.
    by_start = sorted(
        (item.start_s, index)
        for index, (item, cell) in enumerate(normalized)
        if item.qualifying and (not mode_set or item.mode in mode_set)
        and (valid_cells is None or cell in valid_cells)
    )
    results: list[ImagingWindowResult] = []
    for window in windows:
        winners: dict[int, ImagingPointObservation] = {}
        first = bisect_left(by_start, (window.start_s,))
        stop = bisect_left(by_start, (window.end_s,), lo=first)
        for index in sorted(index for _, index in by_start[first:stop]):
            item, cell = normalized[index]
            if item.end_s > window.end_s:
                continue
            if any(
                name not in item.metrics or (item.metrics[name] < threshold if directions.get(name, "min") == "min" else item.metrics[name] > threshold)
                for name, threshold in threshold_values.items()
            ):
                continue
            current = winners.get(cell)
            if current is None or (item.end_s, item.observation_id) < (current.end_s, current.observation_id):
                winners[cell] = item
        cells = np.asarray(sorted(winners), dtype=np.int64)
        results.append(
            ImagingWindowResult(
                window=window,
                covered_cell_indices=cells,
                covered_count=int(cells.size),
                covered_area_km2=float(cells.size * WGS84_SURFACE_AREA_KM2 / healpix_npix(order)),
                covered_fraction=float(cells.size / denominator),
                winning_observation_ids={cell: item.observation_id for cell, item in winners.items()},
                winning_acquisition_ids={cell: item.acquisition_id for cell, item in winners.items()},
                same_collection_gate=bool(require_same_collection),
            )
        )
    return tuple(results)


def query_sqlite_observations(
    connection: sqlite3.Connection,
    *,
    analysis_id: str | None = None,
    table: str = "imaging_point_observations",
    order: int = 6,
    where_sql: str = "",
    parameters: Sequence[Any] = (),
) -> tuple[ImagingPointObservation, ...]:
    """Read imaging rows from a review connection using a read-only SELECT.

    The function accepts a caller-owned connection.  It rejects statements
    that could mutate the store and maps both normalized metrics columns and
    the JSON ``metrics_json`` compatibility column.
    """

    if not re_match_select_table(table):
        raise ValueError("table must be a simple imaging review table name.")
    clauses = ["1=1"]
    args = list(parameters)
    if analysis_id is not None:
        clauses.append(("cells.analysis_id" if table == "imaging_cell_observations" else "analysis_id") + " = ?")
        args.append(str(analysis_id))
    if where_sql:
        lowered = where_sql.lower()
        if any(token in lowered for token in (";", "insert", "update", "delete", "drop", "attach", "pragma", "replace")):
            raise ValueError("where_sql must contain only a read-only predicate.")
        clauses.append(f"({where_sql})")
    if table == "imaging_cell_observations":
        # Cell rows intentionally omit payload/mode columns.  Resolve mode
        # through the immutable collection row while retaining the cell row's
        # view and interval semantics.
        statement = (
            "SELECT cells.*, collections.mode AS collection_mode, "
            "collections.spacecraft_id AS collection_spacecraft_id, "
            "collections.payload_id AS collection_payload_id "
            "FROM imaging_cell_observations AS cells "
            "LEFT JOIN imaging_collections AS collections "
            "ON collections.analysis_id = cells.analysis_id "
            "AND collections.collection_id = cells.collection_id "
            f"WHERE {' AND '.join(clauses)}"
        )
    else:
        statement = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)}"
    cursor = connection.execute(statement, tuple(args))
    names = tuple(column[0] for column in cursor.description or ())
    rows = []
    for values in cursor.fetchall():
        row = dict(zip(names, values, strict=True))
        if table == "imaging_cell_observations":
            # Cell rows are a compact map representation, but the evaluator
            # also writes the originating point/acquisition identity and
            # quality provenance into extra_json.  Preserve that identity so
            # a map winner can be joined back to the literal point row.  The
            # deterministic synthetic ID remains only a legacy fallback for
            # products that predate the extra-json identity contract.
            extras: dict[str, Any] = {}
            if row.get("extra_json"):
                try:
                    decoded = json.loads(str(row["extra_json"]))
                except (TypeError, ValueError) as exc:
                    raise ValueError("imaging cell extra_json is not valid JSON.") from exc
                if not isinstance(decoded, Mapping):
                    raise ValueError("imaging cell extra_json must decode to an object.")
                extras = dict(decoded)
            cell = row.get("cell_index")
            collection = row.get("collection_id") or "cell"
            row["observation_id"] = extras.get("observation_id") or f"{row.get('analysis_id', analysis_id or 'analysis')}:{cell}:{collection}:{row.get('start_s')}"
            row["acquisition_id"] = extras.get("acquisition_id") or collection
            row["point_product_id"] = extras.get("point_product_id", row.get("point_product_id"))
            row["resolution_criterion"] = extras.get("resolution_criterion", row.get("resolution_criterion"))
            row["ground_resolution_convention"] = extras.get(
                "ground_resolution_convention",
                row.get("ground_resolution_convention"),
            )
            row["reason"] = extras.get("reason", extras.get("reason_code", row.get("reason")))
            row["reason_code"] = extras.get("reason_code", row.get("reason_code"))
            row["utc_start"] = extras.get("start_utc", row.get("utc_start"))
            row["utc_end"] = extras.get("end_utc", row.get("utc_end"))
            row["metadata"] = extras.get("metadata", extras.get("provenance", row.get("metadata", {})))
            row["source_asset_id"] = extras.get("spacecraft_id", row.get("source_asset_id"))
            row["sensor_id"] = extras.get("payload_id", row.get("sensor_id"))
            row["mode"] = extras.get("mode", row.get("mode"))
            if row.get("point_lat_deg") is None or row.get("point_lon_deg") is None:
                if cell is None:
                    raise ValueError("imaging cell rows require cell_index or point coordinates.")
                centers = cached_healpix_wgs84_centers(order, np.asarray([int(cell)], dtype=np.int64))
                row["point_lat_deg"] = float(np.rad2deg(centers.geodetic_latitude_rad[0]))
                row["point_lon_deg"] = float(np.rad2deg(centers.longitude_rad[0]))
        else:
            # Canonical point rows use explicit *_utc and *_json column names;
            # normalize them to the same typed provenance fields as cell rows.
            row["utc_start"] = row.get("start_utc")
            row["utc_end"] = row.get("end_utc")
            row["reason"] = row.get("reason_code")
            row["source_asset_id"] = row.get("spacecraft_id", "")
            row["sensor_id"] = row.get("payload_id", "")
            if row.get("provenance_json"):
                try:
                    provenance = json.loads(str(row["provenance_json"]))
                except (TypeError, ValueError) as exc:
                    raise ValueError("imaging point provenance_json is not valid JSON.") from exc
                if not isinstance(provenance, Mapping):
                    raise ValueError("imaging point provenance_json must decode to an object.")
                row["metadata"] = provenance
        metrics = row.get("metrics")
        if metrics is None and row.get("metrics_json"):
            metrics = json.loads(str(row["metrics_json"]))
        if metrics is None and row.get("metric_json"):
            metrics = json.loads(str(row["metric_json"]))
        if metrics is None:
            # The canonical derived review store keeps stable metric columns
            # so SQL consumers do not have to decode an opaque JSON payload.
            # Normalize those columns into the evaluator's metric mapping.
            metric_columns = {
                "resolution_axis_1_m": "resolution_axis_1_m",
                "resolution_axis_2_m": "resolution_axis_2_m",
                "coarser_axis_m": "coarser_axis_m",
                "ground_range_m": "ground_range_resolution_m",
                "azimuth_m": "azimuth_resolution_m",
                "ground_azimuth_m": "ground_azimuth_resolution_m",
                "slant_azimuth_m": "slant_azimuth_resolution_m",
                "range_projection_m": "range_projection_resolution_m",
                "gsd_axis_1_m": "gsd_axis_1_m",
                "gsd_axis_2_m": "gsd_axis_2_m",
                "snr_db": "snr_db",
                "cnr_db": "cnr_db",
                "scr_db": "scr_db",
                "nesz_db": "nesz_db",
            }
            metrics = {
                target: row[source]
                for source, target in metric_columns.items()
                if source in row and row[source] is not None
            }
        row["metrics"] = metrics or {}
        if not row.get("acquisition_id"):
            row["acquisition_id"] = row.get("collection_id")
        if not row.get("mode"):
            row["mode"] = row.get("collection_mode", "")
        if not row.get("source_asset_id"):
            row["source_asset_id"] = row.get("collection_spacecraft_id", "")
        if not row.get("sensor_id"):
            row["sensor_id"] = row.get("collection_payload_id", "")
        if "latitude_deg" not in row or row["latitude_deg"] is None:
            row["latitude_deg"] = row.get("point_lat_deg")
        if "longitude_deg" not in row or row["longitude_deg"] is None:
            row["longitude_deg"] = row.get("point_lon_deg")
        rows.append(coerce_observation(row, order=order))
    return tuple(rows)


def re_match_select_table(value: str) -> bool:
    """Keep table interpolation in :func:`query_sqlite_observations` bounded."""

    return bool(value) and value.replace("_", "").isalnum() and value[0].isalpha()


def _imaging_metric_label(metric: str) -> str:
    """Return a readable plot label with axis semantics and physical units."""

    key = str(metric or "metric").strip().lower()
    labels = {
        "cross_track_resolution_m": "Cross-track resolution (m)",
        "along_track_resolution_m": "Along-track resolution (m)",
        "ground_range_resolution_m": "Ground-range resolution (m)",
        "azimuth_resolution_m": "Azimuth resolution (m)",
        "resolution_axis_1_m": "Cross-track resolution (m)",
        "resolution_axis_2_m": "Along-track resolution (m)",
        "coarser_axis_m": "Coarser imaging resolution (m)",
        "resolution_m": "Imaging resolution (m)",
        "ground_range_m": "Ground-range resolution (m)",
        "azimuth_m": "Azimuth resolution (m)",
        "ground_azimuth_m": "Ground-azimuth resolution (m)",
        "slant_azimuth_m": "Slant-plane azimuth resolution (m)",
        "range_projection_m": "Range-projection resolution (m)",
        "ground_azimuth_resolution_m": "Ground-azimuth resolution (m)",
        "slant_azimuth_resolution_m": "Slant-plane azimuth resolution (m)",
        "range_projection_resolution_m": "Range-projection resolution (m)",
        "cross_track_gsd_m": "Cross-track GSD (m)",
        "along_track_gsd_m": "Along-track GSD (m)",
        "gsd_axis_1_m": "Cross-track GSD (m)",
        "gsd_axis_2_m": "Along-track GSD (m)",
        "snr_db": "SNR (dB)",
        "cnr_db": "CNR (dB)",
        "scr_db": "SCR (dB)",
        "nesz_db": "NESZ (dB)",
        "access": "Access (qualifying collection)",
    }
    if key in labels:
        return labels[key]
    if key.endswith("_db"):
        return f"{key[:-3].replace('_', ' ').upper()} (dB)"
    if key.endswith("_m"):
        return f"{key[:-2].replace('_', ' ').title()} (m)"
    return key.replace("_", " ").title()


def _imaging_corner_authalic_rad(z_values: Sequence[float]) -> np.ndarray:
    return np.asarray([float(np.arcsin(np.clip(z, -1.0, 1.0))) for z in z_values], dtype=float)


@lru_cache(maxsize=1024)
def _cached_corner_latitudes_deg(z_values: tuple[float, ...]) -> tuple[float, ...]:
    # All cells on a ring share these four latitudes. Keep the quartet
    # intact because the inverse's stopping criterion uses the whole vector.
    geodetic = geodetic_latitude_from_authalic_rad(_imaging_corner_authalic_rad(z_values))
    return tuple(np.rad2deg(geodetic))


def _imaging_healpix_cell_corners(order: int, cell_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the four geodetic WGS84 corners of one NESTED HEALPix cell.

    The dependency-free HEALPix implementation exposes canonical centers.  A
    center scatter plot is misleading at regional scale, so evaluate the same
    face-coordinate equations at the four half-pixel offsets instead.  This
    preserves the actual polar diamonds and equatorial quadrilaterals.
    """

    from sim.analysis.healpix import geodetic_latitude_from_authalic_rad as inverse
    from sim.analysis.healpix import healpix_npix, healpix_nside

    order_int = int(order)
    if isinstance(order, (bool, np.bool_)) or order_int != order:
        raise ValueError("order must be an integer.")
    nside = healpix_nside(order_int)
    cell = int(cell_index)
    if isinstance(cell_index, (bool, np.bool_)) or cell != cell_index:
        raise ValueError("cell_index must be an integer.")
    if cell < 0 or cell >= healpix_npix(order_int):
        raise ValueError("cell_index is outside the configured HEALPix grid.")

    jrll = np.array((2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4), dtype=float)
    jpll = np.array((1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7), dtype=float)
    face_size = nside * nside
    face = cell // face_size
    intra_face = cell % face_size
    ix = 0
    iy = 0
    for bit in range(order_int):
        ix |= ((intra_face >> (2 * bit)) & 1) << bit
        iy |= ((intra_face >> (2 * bit + 1)) & 1) << bit

    z_values: list[float] = []
    longitudes: list[float] = []
    for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        x = float(ix) + dx
        y = float(iy) + dy
        jr = jrll[face] * nside - x - y - 1.0
        if jr < nside:
            nr = jr
            z = 1.0 - nr * nr / (3.0 * nside * nside)
            tmp = jpll[face] * nr + x - y
            longitude = 0.0 if abs(nr) <= 1.0e-14 else np.pi * tmp / (4.0 * nr)
        elif jr > 3.0 * nside:
            nr = 4.0 * nside - jr
            z = nr * nr / (3.0 * nside * nside) - 1.0
            tmp = jpll[face] * nr + x - y
            longitude = 0.0 if abs(nr) <= 1.0e-14 else np.pi * tmp / (4.0 * nr)
        else:
            z = (2.0 * nside - jr) * 2.0 / (3.0 * nside)
            tmp = jpll[face] * nside + x - y
            longitude = np.pi * tmp / (4.0 * nside)
        z_values.append(z)
        longitudes.append(float((longitude + np.pi) % (2.0 * np.pi) - np.pi))
    # Reuse only the standard inverse. Keep alternate implementations live
    # and give every caller its own writable arrays.
    if inverse is geodetic_latitude_from_authalic_rad:
        latitudes = np.asarray(_cached_corner_latitudes_deg(tuple(z_values)), dtype=float)
    else:
        latitudes = np.rad2deg(inverse(_imaging_corner_authalic_rad(z_values)))
    return latitudes, np.rad2deg(np.asarray(longitudes, dtype=float))


def _imaging_unwrap_longitudes(longitudes: np.ndarray, *, center_deg: float = 0.0) -> np.ndarray:
    """Unwrap a short polygon or track around a requested map center."""

    values = np.asarray(longitudes, dtype=float).reshape(-1)
    if values.size == 0:
        return values.copy()
    normalised = (values + 180.0) % 360.0 - 180.0
    result = np.empty_like(normalised)
    result[0] = normalised[0]
    for index in range(1, result.size):
        delta = (normalised[index] - normalised[index - 1] + 180.0) % 360.0 - 180.0
        result[index] = result[index - 1] + delta
    result += 360.0 * np.round((float(center_deg) - float(np.mean(result))) / 360.0)
    return result


def _imaging_clip_polygon_vertical(
    polygon: np.ndarray,
    boundary: float,
    *,
    keep_less: bool,
) -> np.ndarray:
    """Clip a lon/lat polygon against one vertical longitude boundary."""

    points = np.asarray(polygon, dtype=float)
    if points.shape[0] == 0:
        return points.reshape(0, 2)
    output: list[np.ndarray] = []
    previous = points[-1]
    previous_inside = bool(previous[0] <= boundary if keep_less else previous[0] >= boundary)
    for current in points:
        current_inside = bool(current[0] <= boundary if keep_less else current[0] >= boundary)
        if current_inside != previous_inside:
            denominator = float(current[0] - previous[0])
            fraction = 0.0 if abs(denominator) <= 1.0e-15 else (boundary - float(previous[0])) / denominator
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current.copy())
        previous = current
        previous_inside = current_inside
    return np.asarray(output, dtype=float).reshape((-1, 2)) if output else np.empty((0, 2), dtype=float)


def _imaging_split_polygon_dateline(
    longitude_deg: np.ndarray,
    latitude_deg: np.ndarray,
    *,
    center_deg: float = 0.0,
) -> tuple[np.ndarray, ...]:
    """Split a polygon at the map seam so no face spans the whole world."""

    longitude = np.asarray(longitude_deg, dtype=float).reshape(-1)
    latitude = np.asarray(latitude_deg, dtype=float).reshape(-1)
    if longitude.size != latitude.size:
        raise ValueError("polygon longitude and latitude arrays must have matching shapes.")
    if longitude.size < 3 or not np.all(np.isfinite(longitude)) or not np.all(np.isfinite(latitude)):
        return ()
    unwrapped = _imaging_unwrap_longitudes(longitude, center_deg=center_deg)
    center = float(center_deg)
    base = center - 180.0
    polygon = np.column_stack((unwrapped, latitude))
    pieces: list[np.ndarray] = []
    first_band = int(np.floor((float(np.min(unwrapped)) - base) / 360.0))
    last_band = int(np.floor((float(np.max(unwrapped)) - base) / 360.0))
    for band in range(first_band, last_band + 1):
        lower = base + 360.0 * band
        upper = lower + 360.0
        clipped = _imaging_clip_polygon_vertical(polygon, upper, keep_less=True)
        clipped = _imaging_clip_polygon_vertical(clipped, lower, keep_less=False)
        if clipped.shape[0] < 3:
            continue
        clipped[:, 0] -= 360.0 * band
        area = 0.5 * abs(float(np.dot(clipped[:, 0], np.roll(clipped[:, 1], -1)) - np.dot(clipped[:, 1], np.roll(clipped[:, 0], -1))))
        if area > 1.0e-12:
            pieces.append(clipped)
    return tuple(pieces)


def _imaging_split_line_dateline(
    longitude_deg: np.ndarray,
    latitude_deg: np.ndarray,
    *,
    center_deg: float = 0.0,
) -> tuple[np.ndarray, ...]:
    """Split a polyline at the seam, retaining two-point valid spans."""

    longitude = np.asarray(longitude_deg, dtype=float).reshape(-1)
    latitude = np.asarray(latitude_deg, dtype=float).reshape(-1)
    if longitude.size != latitude.size:
        raise ValueError("track longitude and latitude arrays must have matching shapes.")
    if longitude.size < 2:
        return ()
    if not np.all(np.isfinite(longitude)) or not np.all(np.isfinite(latitude)):
        return ()
    unwrapped = _imaging_unwrap_longitudes(longitude, center_deg=center_deg)
    base = float(center_deg) - 180.0
    current_band = int(np.floor((float(unwrapped[0]) - base) / 360.0))
    current: list[np.ndarray] = [np.array((unwrapped[0] - 360.0 * current_band, latitude[0]), dtype=float)]
    output: list[np.ndarray] = []
    for index in range(1, unwrapped.size):
        x0 = float(unwrapped[index - 1])
        y0 = float(latitude[index - 1])
        x1 = float(unwrapped[index])
        y1 = float(latitude[index])
        next_band = int(np.floor((x1 - base) / 360.0))
        if next_band == current_band:
            current.append(np.array((x1 - 360.0 * current_band, y1), dtype=float))
            continue
        step = 1 if next_band > current_band else -1
        band = current_band
        px, py = x0, y0
        while band != next_band:
            boundary = base + 360.0 * (band + (1 if step > 0 else 0))
            denominator = x1 - px
            fraction = 0.0 if abs(denominator) <= 1.0e-15 else (boundary - px) / denominator
            fraction = min(1.0, max(0.0, fraction))
            ix = px + fraction * (x1 - px)
            iy = py + fraction * (y1 - py)
            current.append(np.array((ix - 360.0 * band, iy), dtype=float))
            if len(current) >= 2:
                output.append(np.asarray(current, dtype=float))
            band += step
            current = [np.array((ix - 360.0 * band, iy), dtype=float)]
            px, py = ix, iy
        current_band = next_band
        current.append(np.array((x1 - 360.0 * current_band, y1), dtype=float))
    if len(current) >= 2:
        output.append(np.asarray(current, dtype=float))
    return tuple(output)


def _imaging_region_bounds(
    result: ImagingMapResult,
    region: Mapping[str, Any] | Sequence[float] | None,
    *,
    regional: bool,
    padding_deg: float,
) -> tuple[float, float, float, float] | None:
    """Resolve explicit or data-fitted regional limits in display longitude."""

    if region is not None:
        if isinstance(region, Mapping):
            center_lon = region.get("center_longitude_deg", region.get("longitude_center_deg"))
            center_lat = region.get("center_latitude_deg", region.get("latitude_center_deg"))
            width = region.get("width_deg", region.get("longitude_width_deg"))
            height = region.get("height_deg", region.get("latitude_height_deg"))
            if center_lon is not None or center_lat is not None or width is not None or height is not None:
                if center_lon is None or center_lat is None or width is None or height is None:
                    raise ValueError("regional center form requires center longitude/latitude and width/height.")
                center_lon = _finite(center_lon, "region.center_longitude_deg")
                center_lat = _finite(center_lat, "region.center_latitude_deg")
                width = _finite(width, "region.width_deg")
                height = _finite(height, "region.height_deg")
                if not 0.0 < width <= 360.0 or not 0.0 < height <= 180.0:
                    raise ValueError("region width must be in (0, 360] and height in (0, 180].")
                west, east = center_lon - width / 2.0, center_lon + width / 2.0
                south, north = center_lat - height / 2.0, center_lat + height / 2.0
            else:
                aliases = {
                    "west": ("west", "min_longitude_deg", "min_lon_deg", "longitude_min_deg"),
                    "east": ("east", "max_longitude_deg", "max_lon_deg", "longitude_max_deg"),
                    "south": ("south", "min_latitude_deg", "min_lat_deg", "latitude_min_deg"),
                    "north": ("north", "max_latitude_deg", "max_lat_deg", "latitude_max_deg"),
                }
                values: dict[str, float] = {}
                for target, names in aliases.items():
                    present = [name for name in names if name in region]
                    if not present:
                        raise ValueError("region mapping requires west/east/south/north bounds.")
                    values[target] = _finite(region[present[0]], f"region.{present[0]}")
                west, east, south, north = values["west"], values["east"], values["south"], values["north"]
        else:
            values = tuple(region)
            if len(values) != 4:
                raise ValueError("region sequence must be (west, east, south, north).")
            west, east, south, north = (_finite(value, f"region[{index}]") for index, value in enumerate(values))
        if not -90.0 <= south <= 90.0 or not -90.0 <= north <= 90.0 or north <= south:
            raise ValueError("region latitude bounds must satisfy -90 <= south < north <= 90.")
        if abs(east - west) <= 1.0e-12:
            raise ValueError("region longitude span must be non-zero.")
        if east < west:
            # Interpret east <= west as a dateline-crossing interval.
            west = ((west + 180.0) % 360.0) - 180.0
            east = ((east + 180.0) % 360.0) - 180.0 + 360.0
        elif west < -180.0 or east > 180.0:
            west = ((west + 180.0) % 360.0) - 180.0
            east = ((east + 180.0) % 360.0) - 180.0
            if east <= west:
                east += 360.0
        if east - west > 360.0:
            raise ValueError("region longitude span must not exceed 360 degrees.")
        if east - west <= 0.0:
            raise ValueError("region longitude span must be non-zero.")
        return float(west), float(east), float(south), float(north)

    if not regional:
        return None
    finite_mask = result.covered & np.isfinite(result.latitude_deg) & np.isfinite(result.longitude_deg)
    if not np.any(finite_mask):
        return None
    latitudes = np.asarray(result.latitude_deg[finite_mask], dtype=float)
    longitudes = np.sort((np.asarray(result.longitude_deg[finite_mask], dtype=float) + 180.0) % 360.0 - 180.0)
    padding = max(0.0, float(padding_deg))
    if longitudes.size == 1:
        west = float(longitudes[0]) - max(padding, 5.0)
        east = float(longitudes[0]) + max(padding, 5.0)
        return west, east, max(-90.0, float(np.min(latitudes)) - max(padding, 2.0)), min(90.0, float(np.max(latitudes)) + max(padding, 2.0))
    gaps = np.diff(np.r_[longitudes, longitudes[0] + 360.0])
    largest_gap = int(np.argmax(gaps))
    west = float(longitudes[(largest_gap + 1) % longitudes.size])
    east = float(longitudes[largest_gap] + (360.0 if largest_gap == longitudes.size - 1 else 0.0))
    return west - padding, east + padding, max(-90.0, float(np.min(latitudes)) - padding), min(90.0, float(np.max(latitudes)) + padding)


def _imaging_track_arrays(
    ground_track: Mapping[str, Sequence[float]] | Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize track coordinates and its optional validity/disposition mask."""

    valid_values: Any = None
    disposition_values: Any = None
    if isinstance(ground_track, Mapping):
        track_time = np.asarray(ground_track.get("time_s", ()), dtype=float)
        track_latitude = np.asarray(ground_track.get("latitude_deg", ()), dtype=float)
        track_longitude = np.asarray(ground_track.get("longitude_deg", ()), dtype=float)
        for key in ("valid", "valid_mask", "track_valid", "available", "qualifying"):
            if key in ground_track:
                valid_values = ground_track[key]
                break
        for key in ("disposition", "status"):
            if key in ground_track:
                disposition_values = ground_track[key]
                break
    else:
        rows = tuple(ground_track)
        track_time = np.asarray([row.get("time_s") for row in rows], dtype=float)
        track_latitude = np.asarray([row.get("latitude_deg") for row in rows], dtype=float)
        track_longitude = np.asarray([row.get("longitude_deg") for row in rows], dtype=float)
        for key in ("valid", "valid_mask", "track_valid", "available", "qualifying"):
            values = [row.get(key) for row in rows]
            if any(value is not None for value in values):
                valid_values = values
                break
        for key in ("disposition", "status"):
            values = [row.get(key) for row in rows]
            if any(value is not None for value in values):
                disposition_values = values
                break
    if track_time.ndim != 1 or track_latitude.shape != track_time.shape or track_longitude.shape != track_time.shape:
        raise ValueError("ground_track time, latitude, and longitude arrays must have matching one-dimensional shapes.")
    valid = np.isfinite(track_time) & np.isfinite(track_latitude) & np.isfinite(track_longitude)
    if valid_values is not None:
        raw = np.asarray(valid_values)
        if raw.ndim == 0:
            raw = np.full(track_time.shape, raw.item())
        if raw.shape != track_time.shape:
            raise ValueError("ground_track validity values must match the coordinate arrays.")
        if raw.dtype.kind in {"U", "S", "O"}:
            accepted = {"valid", "qualifying", "available", "observed", "covered", "lit", "true", "1"}
            valid &= np.asarray([str(value).strip().lower() in accepted for value in raw], dtype=bool)
        else:
            valid &= raw.astype(bool, copy=False)
    elif disposition_values is not None:
        raw = np.asarray(disposition_values)
        if raw.ndim == 0:
            raw = np.full(track_time.shape, raw.item())
        if raw.shape != track_time.shape:
            raise ValueError("ground_track disposition values must match the coordinate arrays.")
        accepted = {"valid", "qualifying", "available", "observed", "covered", "lit"}
        valid &= np.asarray([str(value).strip().lower() in accepted for value in raw], dtype=bool)
    return track_time, track_latitude, track_longitude, valid


def _imaging_valid_track_segments(valid: np.ndarray, break_before=()) -> tuple[tuple[int, int], ...]:
    """Return half-open runs of valid track samples."""

    mask = np.asarray(valid, dtype=bool).reshape(-1)
    boundaries = set(break_before)
    segments: list[tuple[int, int]] = []
    index = 0
    while index < mask.size:
        if not mask[index]:
            index += 1
            continue
        start = index
        index += 1
        while index < mask.size and mask[index] and index not in boundaries:
            index += 1
        segments.append((start, index))
    return tuple(segments)


def _imaging_statuses(
    result: ImagingMapResult,
    status_by_cell: Mapping[int, str] | Sequence[str] | None,
) -> np.ndarray:
    """Resolve plotting status without changing the immutable map result."""

    statuses = np.empty(result.cell_indices.size, dtype="U32")
    if result.cell_status and len(result.cell_status) == result.cell_indices.size:
        statuses[:] = tuple(_canonical_imaging_status(value) for value in result.cell_status)
    else:
        # Compatibility fallback for hand-constructed results and older
        # products that predate the typed disposition ledger.
        for index, _cell in enumerate(result.cell_indices):
            if result.covered[index] and np.isfinite(result.best_metric[index]):
                statuses[index] = _IMAGING_STATUS_QUALIFYING
            elif result.qualifying_observation_count[index] > 0:
                statuses[index] = _IMAGING_STATUS_BELOW_THRESHOLD
            else:
                statuses[index] = _IMAGING_STATUS_NO_EVIDENCE
    if status_by_cell is None:
        return statuses
    if isinstance(status_by_cell, Mapping):
        raw_values = [status_by_cell.get(int(cell), statuses[index]) for index, cell in enumerate(result.cell_indices)]
    else:
        raw_values = tuple(status_by_cell)
        if len(raw_values) != statuses.size:
            raise ValueError("status_by_cell sequence must have one value per map cell.")
    for index, raw in enumerate(raw_values):
        statuses[index] = _canonical_imaging_status(raw)
    return statuses


def write_imaging_map_plot(
    result: ImagingMapResult,
    output_path: str | Path,
    *,
    ground_track: Mapping[str, Sequence[float]] | Sequence[Mapping[str, Any]] | None = None,
    title: str | None = None,
    draw_earth_map: bool = True,
    latitude_bounds: tuple[float, float] | None = None,
    longitude_bounds: tuple[float, float] | None = None,
    scenario_name: str = "",
    style_name: str = "oel_light",
    region: Mapping[str, Any] | Sequence[float] | None = None,
    region_bounds: Mapping[str, Any] | Sequence[float] | None = None,
    regional: bool = False,
    region_padding_deg: float = 2.0,
    show_rejected: bool = False,
    show_unknown: bool = False,
    status_by_cell: Mapping[int, str] | Sequence[str] | None = None,
    context_features: Mapping[str, Any] | None = None,
) -> Path:
    """Render a metric-colored HEALPix ground-track/map review artifact.

    ``region`` and ``region_bounds`` are aliases for a ``(west, east, south,
    north)`` degree tuple or an equivalent mapping.  A dateline-crossing
    range is expressed with ``east <= west`` (for example ``170, -170``).
    Set ``regional=True`` to fit a useful view around qualifying cells.  A
    review adapter may supply ``status_by_cell`` to override query-time
    evidence classes.  ``show_rejected`` draws no-geometry and below-threshold
    cells; ``show_unknown`` draws unavailable-source/metric and no-evidence
    cells.  These classes are shown only when requested.
    Access maps always render complete no-opportunity cells as an explicit
    zero layer; other rejected/unknown classes are shown only when requested.
    ``context_features`` may contain a trusted ``coastline`` sequence of
    ``(longitude_deg, latitude_deg)`` pairs (or ``coastlines`` as a sequence
    of such line parts) and ``cities`` mappings with ``name``,
    ``longitude_deg``, and ``latitude_deg`` for a local review map.
    """

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    from matplotlib.collections import PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    from sim.plotting.ground_track_plots import _setup_ground_track_axes
    from sim.plotting.quality import (
        STRICT_AGENT_PLOT_QUALITY,
        apply_plot_quality_policy,
    )
    from sim.plotting.style import (
        add_artifact_footer,
        apply_oel_style_to_figure,
        artifact_metadata,
        save_oel_figure,
    )
    from sim.runtime_environment import configure_headless_runtime

    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patheffects import Normal, Stroke

    figure, axes, is_cartopy = _setup_ground_track_axes(
        title=title or f"Imaging coverage — {result.config.analysis_id}",
        draw_earth_map=draw_earth_map,
    )
    if region is not None and region_bounds is not None:
        raise ValueError("region and region_bounds are aliases; provide only one.")
    resolved_region = _imaging_region_bounds(
        result,
        region if region is not None else region_bounds,
        regional=bool(regional),
        padding_deg=float(region_padding_deg),
    )
    if longitude_bounds is not None:
        if len(longitude_bounds) != 2 or not all(np.isfinite(value) for value in longitude_bounds):
            raise ValueError("longitude_bounds must contain two finite values.")
        if longitude_bounds[1] <= longitude_bounds[0]:
            raise ValueError("longitude_bounds must be increasing.")
        if resolved_region is not None:
            raise ValueError("longitude_bounds cannot be combined with region/regional bounds.")
        resolved_region = (float(longitude_bounds[0]), float(longitude_bounds[1]), -90.0, 90.0)
    if latitude_bounds is not None:
        if len(latitude_bounds) != 2 or not all(np.isfinite(value) for value in latitude_bounds):
            raise ValueError("latitude_bounds must contain two finite values.")
        if latitude_bounds[1] <= latitude_bounds[0]:
            raise ValueError("latitude_bounds must be increasing.")
        if resolved_region is None:
            resolved_region = (-180.0, 180.0, float(latitude_bounds[0]), float(latitude_bounds[1]))
        else:
            resolved_region = (resolved_region[0], resolved_region[1], float(latitude_bounds[0]), float(latitude_bounds[1]))
    region_center = 0.0 if resolved_region is None else 0.5 * (resolved_region[0] + resolved_region[1])

    statuses = _imaging_statuses(result, status_by_cell)
    qualifying_polygons: list[Polygon] = []
    qualifying_values: list[float] = []
    no_geometry_polygons: list[Polygon] = []
    below_threshold_polygons: list[Polygon] = []
    unavailable_polygons: list[Polygon] = []
    no_evidence_polygons: list[Polygon] = []
    for index, cell in enumerate(result.cell_indices):
        latitude, longitude = _imaging_healpix_cell_corners(result.config.order, int(cell))
        pieces = _imaging_split_polygon_dateline(longitude, latitude, center_deg=region_center)
        if statuses[index] == "qualifying" and np.isfinite(result.best_metric[index]):
            for piece in pieces:
                qualifying_polygons.append(Polygon(piece, closed=True))
                qualifying_values.append(float(result.best_metric[index]))
        elif statuses[index] == _IMAGING_STATUS_NO_GEOMETRY and (
            show_rejected or str(result.config.metric).strip().lower() == "access"
        ):
            no_geometry_polygons.extend(Polygon(piece, closed=True) for piece in pieces)
        elif statuses[index] == _IMAGING_STATUS_BELOW_THRESHOLD and show_rejected:
            below_threshold_polygons.extend(Polygon(piece, closed=True) for piece in pieces)
        elif statuses[index] == _IMAGING_STATUS_UNAVAILABLE and show_unknown:
            unavailable_polygons.extend(Polygon(piece, closed=True) for piece in pieces)
        elif statuses[index] == _IMAGING_STATUS_NO_EVIDENCE and show_unknown:
            no_evidence_polygons.extend(Polygon(piece, closed=True) for piece in pieces)

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    metric_colorbar: Any | None = None
    constant_metric_value: float | None = None
    if qualifying_polygons:
        values = np.asarray(qualifying_values, dtype=float)
        if str(result.config.metric).strip().lower() == "access":
            # Access is a binary figure of merit.  Do not turn an all-one
            # qualifying layer into a misleading 0.999999--1.000001 scale.
            vmin, vmax = 0.0, 1.0
        else:
            vmin = float(np.min(values))
            vmax = float(np.max(values))
            if vmax <= vmin:
                constant_metric_value = vmin
                pad = max(1.0e-12, abs(vmin) * 1.0e-6)
                vmin -= pad
                vmax += pad
        collection = PatchCollection(
            qualifying_polygons,
            cmap="viridis",
            norm=Normalize(vmin=vmin, vmax=vmax),
            linewidths=0.35,
            edgecolors="#ffffff",
            alpha=0.88,
            zorder=3,
        )
        collection.set_array(values)
        axes.add_collection(collection)
        colorbar = figure.colorbar(collection, ax=axes, pad=0.015, fraction=0.046)
        metric_colorbar = colorbar
        if str(result.config.metric).strip().lower() == "access":
            colorbar.set_ticks([0.0, 1.0])
        elif constant_metric_value is not None:
            colorbar.set_ticks([constant_metric_value])
            colorbar.set_ticklabels([f"{constant_metric_value:g}"])
        colorbar.set_label(_imaging_metric_label(result.config.metric))
    else:
        axes.text(0.5, 0.5, "No qualifying imaging observations", transform=axes.transAxes, ha="center", va="center")
    if no_geometry_polygons:
        access_metric = str(result.config.metric).strip().lower() == "access"
        axes.add_collection(
            PatchCollection(
                no_geometry_polygons,
                facecolor="#cbd5e1" if access_metric else "#bfdbfe",
                edgecolor="#64748b" if access_metric else "#2563eb",
                linewidths=0.35 if access_metric else 0.45,
                hatch=None if access_metric else "\\\\",
                alpha=0.55 if access_metric else 0.28,
                zorder=2.5,
            )
        )
        legend_handles.append(
            Patch(
                facecolor="#cbd5e1" if access_metric else "#bfdbfe",
                edgecolor="#64748b" if access_metric else "#2563eb",
                hatch=None if access_metric else "\\\\",
                alpha=0.55 if access_metric else 0.28,
            )
        )
        legend_labels.append(
            "No access in selected interval"
            if str(result.config.metric).strip().lower() == "access"
            else "No qualifying geometry"
        )
    if below_threshold_polygons:
        axes.add_collection(
            PatchCollection(
                below_threshold_polygons,
                facecolor="#f3c98b",
                edgecolor="#b7791f",
                linewidths=0.45,
                hatch="///",
                alpha=0.28,
                zorder=2.5,
            )
        )
        legend_handles.append(Patch(facecolor="#f3c98b", edgecolor="#b7791f", hatch="///", alpha=0.28))
        legend_labels.append("Valid / below threshold")
    if unavailable_polygons:
        axes.add_collection(
            PatchCollection(
                unavailable_polygons,
                facecolor="#c4b5fd",
                edgecolor="#7c3aed",
                linewidths=0.45,
                hatch="xx",
                alpha=0.22,
                zorder=2.4,
            )
        )
        legend_handles.append(Patch(facecolor="#c4b5fd", edgecolor="#7c3aed", hatch="xx", alpha=0.22))
        legend_labels.append("Unavailable metric or source")
    if no_evidence_polygons:
        axes.add_collection(
            PatchCollection(
                no_evidence_polygons,
                facecolor="#e5e7eb",
                edgecolor="#cbd5e1",
                linewidths=0.45,
                hatch=None,
                alpha=0.22,
                zorder=2.3,
            )
        )
        legend_handles.append(Patch(facecolor="#e5e7eb", edgecolor="#cbd5e1"))
        legend_labels.append("No evaluated evidence")
    if context_features is not None:
        if not isinstance(context_features, Mapping):
            raise ValueError("context_features must be a mapping when supplied.")
        transform = None
        if is_cartopy:
            from cartopy.crs import PlateCarree

            transform = PlateCarree()
        coastline = context_features.get("coastlines")
        if coastline is None:
            coastline = context_features.get("coastline", ())
        if coastline:
            # Preserve source line parts instead of drawing an invented
            # connector between geographically disjoint clipped segments.
            first = coastline[0]
            if isinstance(first, Sequence) and len(first) == 2 and not isinstance(first[0], Sequence):
                coastline_parts = (coastline,)
            else:
                coastline_parts = tuple(coastline)
            kwargs = {} if transform is None else {"transform": transform}
            for part in coastline_parts:
                coast = np.asarray(part, dtype=float)
                if coast.ndim != 2 or coast.shape[1] != 2 or coast.shape[0] < 2 or np.any(~np.isfinite(coast)):
                    raise ValueError("context_features coastline parts must contain finite (longitude, latitude) pairs.")
                axes.plot(
                    coast[:, 0], coast[:, 1], color="#8b5e3c", linewidth=1.25,
                    alpha=0.9, zorder=5, label="_nolegend_", **kwargs,
                )
            legend_handles.append(Line2D([0.0], [0.0], color="#8b5e3c", linewidth=1.25))
            legend_labels.append("Natural Earth coastline")
        cities = context_features.get("cities", ())
        if cities:
            city_lons = []
            city_lats = []
            city_names = []
            for city in cities:
                if not isinstance(city, Mapping):
                    raise ValueError("context_features.cities entries must be mappings.")
                city_lons.append(float(city["longitude_deg"]))
                city_lats.append(float(city["latitude_deg"]))
                city_names.append(str(city.get("name", "")))
            kwargs = {} if transform is None else {"transform": transform}
            axes.scatter(
                city_lons, city_lats, s=18, color="#111827", edgecolors="#ffffff",
                linewidths=0.6, zorder=6, **kwargs,
            )
            for lon, lat, name in zip(city_lons, city_lats, city_names, strict=True):
                if name:
                    text_kwargs = {} if transform is None else {"transform": transform}
                    axes.text(
                        lon + 0.025, lat + 0.025, name, fontsize=7.5, color="#111827",
                        zorder=7, bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 1.0},
                        **text_kwargs,
                    )
            legend_handles.append(
                Line2D([0.0], [0.0], marker="o", color="none", markerfacecolor="#111827",
                       markeredgecolor="#ffffff", markersize=5)
            )
            legend_labels.append("Reference city")
    if ground_track is not None:
        track_time, track_latitude, track_longitude, track_valid = _imaging_track_arrays(ground_track)
        breaks = ground_track.get("break_before_s", ()) if isinstance(ground_track, Mapping) else ()
        boundaries = np.flatnonzero(np.isin(track_time, breaks))
        segments = _imaging_valid_track_segments(track_valid, boundaries)
        for _segment_index, (start, end) in enumerate(segments):
            pieces = _imaging_split_line_dateline(
                track_longitude[start:end], track_latitude[start:end], center_deg=region_center
            )
            for _piece_index, piece in enumerate(pieces):
                axes.plot(
                    piece[:, 0],
                    piece[:, 1],
                    color="#111827",
                    linewidth=1.25,
                    alpha=0.95,
                    label="_nolegend_",
                    zorder=4,
                    # A path effect gives the track a light halo on dark
                    # basemaps without adding a second legend/line artist.
                    path_effects=[Stroke(linewidth=3.5, foreground="#f9fafb", alpha=0.92), Normal()],
                )
        if track_time.size and any(end - start >= 2 for start, end in segments):
            legend_handles.insert(0, Line2D([0.0], [0.0], color="#111827", linewidth=1.25))
            legend_labels.insert(0, "Subsatellite track")
    if resolved_region is not None:
        axes.set_xlim(resolved_region[0], resolved_region[1])
        axes.set_ylim(resolved_region[2], resolved_region[3])
    axes.set_xlabel("Longitude (deg)")
    axes.set_ylabel("Geodetic latitude (deg)")
    if legend_handles:
        axes.legend(
            legend_handles,
            legend_labels,
            loc="lower left",
            bbox_to_anchor=(0.01, 0.01),
            borderaxespad=0.0,
            fontsize=8,
            framealpha=0.88,
        )
    metadata = artifact_metadata(scenario_name=scenario_name, artifact_id="imaging_coverage_map")
    apply_oel_style_to_figure(figure, style_name=style_name)
    # The OEL style applies axis defaults after artists are created; restore
    # categorical/binary and constant-value metric ticks after that pass so a
    # fixed access value cannot reappear as a padded continuous scale.
    if metric_colorbar is not None:
        if str(result.config.metric).strip().lower() == "access":
            metric_colorbar.set_ticks([0.0, 1.0])
            metric_colorbar.set_ticklabels(["0", "1"])
        elif constant_metric_value is not None:
            metric_colorbar.set_ticks([constant_metric_value])
            metric_colorbar.set_ticklabels([f"{constant_metric_value:g}"])
    figure.tight_layout(rect=(0.0, 0.075, 1.0, 1.0))
    add_artifact_footer(figure, metadata=metadata, artifact_id="imaging_coverage_map")
    quality = apply_plot_quality_policy(figure, policy=STRICT_AGENT_PLOT_QUALITY)
    # Quality assessment formats every numeric axis, including the colorbar;
    # restore the metric-specific labels once more after that pass.
    if metric_colorbar is not None:
        if str(result.config.metric).strip().lower() == "access":
            metric_colorbar.set_ticks([0.0, 1.0])
            metric_colorbar.set_ticklabels(["0", "1"])
        elif constant_metric_value is not None:
            metric_colorbar.set_ticks([constant_metric_value])
            metric_colorbar.set_ticklabels([f"{constant_metric_value:g}"])
    save_oel_figure(figure, destination, dpi=180, metadata=metadata, artifact_id="imaging_coverage_map", style_name=style_name, bbox_inches="tight")
    plt.close(figure)
    destination.with_suffix(".quality.json").write_text(json.dumps(quality.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def _read_product_metadata(connection: sqlite3.Connection) -> dict[str, Any]:
    rows = connection.execute("SELECT key, value_json FROM imaging_product_metadata ORDER BY key").fetchall()
    metadata: dict[str, Any] = {}
    for key, value_json in rows:
        try:
            metadata[str(key)] = json.loads(str(value_json))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Imaging product metadata value for {key!r} is not valid JSON.") from exc
    return metadata


def _store_ground_track(
    store: Any,
    metadata: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the protected typed ground-track relation with legacy fallback."""

    rows: tuple[Any, ...] = ()
    if hasattr(store, "has_table") and store.has_table("imaging_ground_track"):
        rows = tuple(
            store.connection.execute(
                "SELECT time_s, point_lat_deg, point_lon_deg "
                "FROM imaging_ground_track ORDER BY sample_index"
            ).fetchall()
        )
    if rows:
        return (
            np.asarray([row["time_s"] for row in rows], dtype=float),
            np.asarray([row["point_lat_deg"] for row in rows], dtype=float),
            np.asarray([row["point_lon_deg"] for row in rows], dtype=float),
        )
    ground_track = metadata.get("ground_track", ())
    if isinstance(ground_track, Mapping):
        return (
            np.asarray(ground_track.get("time_s", ()), dtype=float),
            np.asarray(ground_track.get("latitude_deg", ()), dtype=float),
            np.asarray(ground_track.get("longitude_deg", ()), dtype=float),
        )
    if isinstance(ground_track, Sequence) and not isinstance(ground_track, (str, bytes)):
        track_rows = tuple(ground_track)
        return (
            np.asarray([row.get("time_s") for row in track_rows], dtype=float),
            np.asarray([row.get("latitude_deg") for row in track_rows], dtype=float),
            np.asarray([row.get("longitude_deg") for row in track_rows], dtype=float),
        )
    return np.empty(0, dtype=float), np.empty(0, dtype=float), np.empty(0, dtype=float)


def _store_evaluated_cell_evidence(
    store: Any,
    metadata: Mapping[str, Any],
    *,
    order: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Derive evaluated cells and complete no-access cells from the product.

    A sparse imaging product can contain an evaluated point with no cell
    observation row.  The opportunity receipt is the evidence that separates
    a complete ``no_opportunity`` result from an unavailable, partial, or
    otherwise missing result.  Keep those states distinct for access maps.
    """

    rows = ()
    if hasattr(store, "has_table") and store.has_table("imaging_evaluated_points"):
        rows = store.connection.execute(
            "SELECT point_lat_deg, point_lon_deg, point_height_km, extra_json FROM imaging_evaluated_points "
            "ORDER BY point_product_id"
        )
    evaluated_cells: set[int] = set()
    complete_no_access: set[int] = set()
    has_rows = False
    iterator = iter(rows)
    while batch := list(islice(iterator, 2048)):
        has_rows = True
        points = []
        for row in batch:
            try:
                evidence = json.loads(str(row["extra_json"] or "{}"))
            except (TypeError, ValueError):
                evidence = {}
            points.append((row["point_lat_deg"], row["point_lon_deg"], row["point_height_km"], evidence))
        for cell, (_, _, _, evidence) in zip(_evaluated_grid_cell_indices(points, order), points):
            if cell is None:
                continue
            evaluated_cells.add(cell)
            opportunity = evidence.get("opportunity_search", {}) if isinstance(evidence, Mapping) else {}
            if (
                isinstance(opportunity, Mapping)
                and opportunity.get("status") == "no_opportunity"
                and not opportunity.get("partial", False)
                and not opportunity.get("candidates")
            ):
                complete_no_access.add(cell)
    if not has_rows:
        evaluated = metadata.get("evaluated_points", ())
        if not isinstance(evaluated, Sequence) or isinstance(evaluated, (str, bytes)):
            return (), ()
        points = ((row.get("latitude_deg"), row.get("longitude_deg"),
                   row.get("point_height_km", row.get("altitude_km", 0.0)), row) for row in evaluated)
        while batch := list(islice(points, 2048)):
            evaluated_cells.update(cell for cell in _evaluated_grid_cell_indices(batch, order) if cell is not None)
    return tuple(sorted(evaluated_cells)), tuple(sorted(complete_no_access))


@lru_cache(maxsize=1024)
def _scalar_ring_latitude_deg(authalic_rad: float) -> float:
    # Original membership used a singleton latitude solve. The inverse's
    # stopping condition depends on its vector, so solve each ring separately.
    latitude = geodetic_latitude_from_authalic_rad(np.asarray([authalic_rad]))
    return float(np.rad2deg(latitude[0]))


def _evaluated_grid_cell_indices(
    points: Sequence[tuple[Any, Any, Any, Any]], order: int,
) -> list[int | None]:
    """Validate declared and legacy cell centers while preserving input order."""
    count = len(points)
    latitude = np.zeros(count)
    longitude = np.zeros(count)
    indices = np.full(count, -1, dtype=np.int64)
    legacy = []
    npix = healpix_npix(order)
    for i, (lat, lon, height, evidence) in enumerate(points):
        try:
            if abs(float(height)) > 1.0e-12:
                continue
            latitude[i], longitude[i] = float(lat), float(lon)
            if not (np.isfinite(latitude[i]) and np.isfinite(longitude[i])):
                continue
            if isinstance(evidence, Mapping) and "cell_index" in evidence:
                value = evidence["cell_index"]
                if value is None or isinstance(value, (bool, np.bool_)):
                    continue
                index = int(value)
                if index == value and 0 <= index < npix:
                    indices[i] = index
            elif abs(latitude[i]) <= 90.0:
                legacy.append(i)
        except (TypeError, ValueError, OverflowError):
            continue

    if legacy:
        indices[legacy] = wgs84_points_to_healpix_nested(order, latitude[legacy], longitude[legacy])
    result: list[int | None] = [None] * count
    valid = np.flatnonzero(indices >= 0)
    if valid.size:
        unique, inverse = np.unique(indices[valid], return_inverse=True)
        beta, lon = healpix_nested_centers_authalic(order, unique)
        rings, ring_index = np.unique(beta, return_inverse=True)
        ring_latitudes = np.array([_scalar_ring_latitude_deg(float(ring)) for ring in rings])
        delta_lat = latitude[valid] - ring_latitudes[ring_index][inverse]
        delta_lon = (longitude[valid] - np.rad2deg(lon)[inverse] + 180.0) % 360.0 - 180.0
        for i in valid[(np.abs(delta_lat) <= 1.0e-8) & (np.abs(delta_lon) <= 1.0e-8)]:
            result[i] = int(indices[i])
    return result


def _evaluated_grid_cell_index(latitude, longitude, height, evidence, *, order: int) -> int | None:
    return _evaluated_grid_cell_indices([(latitude, longitude, height, evidence)], order)[0]


def _opportunity_epoch_in_selection(
    metadata: Mapping[str, Any],
    config: ImagingMapConfig,
    *,
    reference_epoch_jd_utc: float | None,
) -> bool:
    """Whether a stored epoch-specific opportunity is inside this map query."""
    value = metadata.get("opportunity_epoch_s")
    if value is None:
        return True
    try:
        epoch = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    if not np.isfinite(epoch):
        return False
    effective = _resolve_absolute_time_config(config, reference_epoch_jd_utc)
    tolerance = max(float(effective.boundary_tolerance_s), _ABSOLUTE_BOUNDARY_TOLERANCE_S)
    if not _has_relative_time_selection(effective):
        return True
    if effective.at_time_s is not None:
        return abs(float(effective.at_time_s) - epoch) <= tolerance
    if effective.window_start_s is not None and effective.window_end_s is not None:
        return effective.window_start_s - tolerance <= epoch <= effective.window_end_s + tolerance
    # A completed-by query proves a temporal prefix, while this product only
    # evaluated the target epoch.  Do not turn it into access-zero evidence.
    return False


def _store_evaluated_cell_indices(
    store: Any,
    metadata: Mapping[str, Any],
    *,
    order: int,
) -> tuple[int, ...]:
    """Compatibility wrapper returning the evaluated-cell denominator."""

    return _store_evaluated_cell_evidence(store, metadata, order=order)[0]


def read_imaging_product_map(
    product_path: str | Path,
    config: ImagingMapConfig,
    *,
    table: str = "imaging_cell_observations",
    where_sql: str = "",
    parameters: Sequence[Any] = (),
) -> ImagingProductMap:
    """Read a verified imaging product and build its review-native map.

    The source SQLite database is opened through ``ImagingReviewStore`` in
    read-only mode.  ``table`` may be the canonical sparse cell table or the
    literal point table when a point-density map is desired.  Candidate rows
    are read once, then all temporal selection, metric thresholds, and same
    acquisition gating are performed by :func:`evaluate_imaging_map`.
    """

    from sim.imaging.store import ImagingReviewStore

    if table == "imaging_point_observations":
        raise ValueError(
            "Literal point rows cannot be promoted to HEALPix cell coverage. "
            "Use query_literal_point for point inspection or provide imaging_cell_observations."
        )
    if table != "imaging_cell_observations":
        raise ValueError("Imaging map products support imaging_cell_observations only.")

    # A map product is already bounded by its declared spatial selection.  The
    # ordinary review-store row budget is intentionally small for ad hoc point
    # queries, while a full global HEALPix map may legitimately contain tens
    # of thousands of sparse cell rows.  Keep the map read bounded at the
    # product's global cell-count ceiling instead of rejecting a valid order-6
    # map after the first 1,000 rows.
    map_row_budget = max(1_000, min(2_000_000, healpix_npix(config.order)))
    with ImagingReviewStore(product_path, max_rows=map_row_budget) as store:
        metadata = _read_product_metadata(store.connection)
        declared_grid = metadata.get("grid")
        if isinstance(declared_grid, Mapping) and declared_grid.get("order") is not None:
            try:
                product_order = int(declared_grid["order"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Imaging product grid metadata has an invalid order.") from exc
            if product_order != config.order:
                raise ValueError(
                    f"Imaging map order {config.order} does not match the product grid order {product_order}."
                )
        rows = query_sqlite_observations(
            store.connection,
            analysis_id=config.analysis_id,
            table=table,
            order=config.order,
            where_sql=where_sql,
            parameters=parameters,
        )
        manifest = dict(store.manifest)
        track_time, track_latitude, track_longitude = _store_ground_track(store, metadata)
        evaluated_cells = ()
        complete_no_access_cells = ()
        if (
            str(config.metric).strip().lower() == "access"
            and config.view_kind == "collection_opportunities"
        ) or (config.cell_indices is None and not config.include_empty_grid):
            evaluated_cells, complete_no_access_cells = _store_evaluated_cell_evidence(
                store,
                metadata,
                order=config.order,
            )
    if track_time.ndim != 1 or track_latitude.shape != track_time.shape or track_longitude.shape != track_time.shape:
        raise ValueError("metadata ground_track must contain matching one-dimensional arrays.")
    reference_epoch = _reference_epoch_jd_utc(metadata)
    absolute_selection = _absolute_time_selection(config)
    effective_config = config
    if config.cell_indices is None and not config.include_empty_grid and evaluated_cells:
        # Retain every materialized cell row even when a legacy or synthetic
        # product's evaluated-point coordinates do not reproduce its stored
        # cell index exactly.  Evaluated points add empty denominator cells;
        # they must never hide an actual qualifying cell row.
        observed_cells = {item.cell(config.order) for item in rows}
        effective_config = replace(config, cell_indices=tuple(sorted(set(evaluated_cells) | observed_cells)))
    result = evaluate_imaging_map(rows, effective_config, reference_epoch_jd_utc=reference_epoch)
    # ``imaging_evaluated_points`` is the authoritative denominator for a
    # native collection-opportunity product.  A complete no-opportunity point
    # has no cell observation row, so the generic sparse evaluator quite
    # correctly calls it ``no_evidence``.  For the binary access figure of
    # merit, however, that receipt is positive evidence of zero access.  Keep
    # unknown, partial, censored, and unavailable points as NaN/no-evidence;
    # only complete receipts are promoted to an explicit zero.
    epoch_in_selection = _opportunity_epoch_in_selection(
        metadata, config, reference_epoch_jd_utc=reference_epoch,
    )
    if (
        str(config.metric).strip().lower() == "access"
        and config.view_kind == "collection_opportunities"
        and epoch_in_selection
        and complete_no_access_cells
    ):
        no_access = set(int(value) for value in complete_no_access_cells)
        best_metric = np.asarray(result.best_metric, dtype=float).copy()
        metric_values = {
            str(name): np.asarray(values, dtype=float).copy()
            for name, values in result.metric_values.items()
        }
        access_values = metric_values.setdefault(
            "access",
            np.full(result.cell_indices.size, np.nan, dtype=float),
        )
        statuses = list(result.cell_status or ())
        for index, cell in enumerate(result.cell_indices):
            if int(cell) not in no_access or statuses[index] not in {
                _IMAGING_STATUS_NO_EVIDENCE,
                _IMAGING_STATUS_NO_GEOMETRY,
            }:
                continue
            best_metric[index] = 0.0
            access_values[index] = 0.0
            statuses[index] = _IMAGING_STATUS_NO_GEOMETRY
        if any(int(cell) in no_access for cell in result.cell_indices):
            summary = dict(result.summary)
            summary["cell_status_counts"] = {
                status: int(statuses.count(status))
                for status in (
                    _IMAGING_STATUS_QUALIFYING,
                    _IMAGING_STATUS_NO_GEOMETRY,
                    _IMAGING_STATUS_BELOW_THRESHOLD,
                    _IMAGING_STATUS_UNAVAILABLE,
                    _IMAGING_STATUS_NO_EVIDENCE,
                )
                if status in statuses
            }
            result = replace(
                result,
                best_metric=best_metric,
                metric_values=metric_values,
                cell_status=tuple(statuses),
                summary=summary,
            )
    return ImagingProductMap(
        result=result,
        ground_track_time_s=track_time,
        ground_track_latitude_deg=track_latitude,
        ground_track_longitude_deg=track_longitude,
        metadata=metadata,
        manifest=manifest,
        reference_epoch_jd_utc=reference_epoch,
        absolute_time_selection=absolute_selection,
    )


def _reference_epoch_jd_utc(metadata: Mapping[str, Any]) -> float | None:
    """Resolve an absolute UTC reference epoch from retained product metadata."""

    candidates: list[Any] = []
    for key in ("reference_epoch_jd_utc", "epoch_jd_utc", "jd_utc_start", "initial_jd_utc"):
        if key in metadata:
            candidates.append(metadata[key])
    for container_name in ("frame_metadata", "frame", "time", "provenance"):
        container = metadata.get(container_name)
        if isinstance(container, Mapping):
            for key in ("reference_epoch_jd_utc", "epoch_jd_utc", "jd_utc_start", "initial_jd_utc"):
                if key in container:
                    candidates.append(container[key])
    if not candidates:
        return None
    values = [_finite(value, "reference_epoch_jd_utc") for value in candidates]
    if any(abs(value - values[0]) > 1.0e-12 for value in values[1:]):
        raise ValueError("Imaging product metadata contains conflicting absolute UTC reference epochs.")
    return values[0]


def _product_absolute_time_selection(product: ImagingProductMap) -> AbsoluteTimeSelection:
    """Get the original UTC selector, including compatibility objects."""

    selection = tuple(product.absolute_time_selection)
    if len(selection) != 3:
        raise ValueError("Imaging product absolute_time_selection must contain three values.")
    if any(value is not None for value in selection):
        return tuple(None if value is None else _finite(value, "absolute UTC selector") for value in selection)  # type: ignore[return-value]
    # A caller may construct an ImagingProductMap directly from a result
    # created by an older mapping module.  Preserve its explicit config if it
    # still carries UTC fields rather than silently treating it as whole-run.
    return _absolute_time_selection(product.result.config)


def _time_selection_equal(left: AbsoluteTimeSelection, right: AbsoluteTimeSelection) -> bool:
    for first, second in zip(left, right, strict=True):
        if first is None or second is None:
            if first != second:
                return False
        elif abs(first - second) > 1.0e-12:
            return False
    return True


def _fleet_metric_leaders(
    members: tuple[ImagingProductMap, ...], direction: MetricDirection
) -> np.ndarray | None:
    """Return the unique leading member per cell, leaving ties to scalar ranking."""
    if any(type(m) is not ImagingProductMap or type(m.result) is not ImagingMapResult for m in members):
        return None
    first = members[0].result
    size = first.cell_indices.size
    for coordinate in (first.latitude_deg, first.longitude_deg):
        # The scalar constructor strips dtype metadata, whereas slicing or
        # copying a coordinate vector retains it even for a float64 dtype.
        if (
            type(coordinate) is not np.ndarray or coordinate.dtype != np.float64
            or coordinate.dtype.metadata is not None or coordinate.shape != (size,)
        ):
            return None
    # Custom array-like inputs and IDs can have observable conversions. Keep
    # their original cell-first access and comparison order.
    for member in members:
        result = member.result
        if (
            type(member.reference_epoch_jd_utc) is not float
            or type(result.config) is not ImagingMapConfig
            or type(result.covered) is not np.ndarray or result.covered.dtype != np.bool_
            or type(result.best_metric) is not np.ndarray or result.best_metric.dtype != np.float64
            or type(result.winner_end_s) is not np.ndarray or result.winner_end_s.dtype != np.float64
            or any(a.shape != (size,) for a in (result.covered, result.best_metric, result.winner_end_s))
            or type(result.winner_acquisition_id) is not tuple
            or type(result.winner_observation_id) is not tuple
        ):
            return None
        for value in result.winner_observation_id:
            if value is not None and type(value) is not str:
                return None
    rejected = np.inf if direction == "min" else -np.inf
    best = np.full(size, rejected)
    leaders = np.full(size, -1, dtype=np.intp)
    for index, member in enumerate(members):
        result = member.result
        values = result.best_metric
        valid = result.covered & np.isfinite(values) & np.isfinite(result.winner_end_s)
        values = np.where(valid, values, rejected)
        # -1 denotes no valid evidence. A tie (-2) can be superseded by a
        # later strict improvement. Leave all tie-break arithmetic scalar.
        leaders[valid & (values == best)] = -2
        improve = values < best if direction == "min" else values > best
        np.copyto(best, values, where=improve)
        leaders[improve] = index
    return leaders


def aggregate_imaging_products(
    products: Iterable[ImagingProductMap],
    *,
    metric: str | None = None,
    metric_direction: MetricDirection | None = None,
    region_cell_indices: Sequence[int] | None = None,
    denominator_cell_indices: Sequence[int] | None = None,
) -> ImagingFleetMapResult:
    """Union matching product maps without recomputing collection geometry.

    Member products must use the same HEALPix order, canonical cell vector,
    metric, direction, and temporal selection.  A whole-run request may union
    products with different epochs.  An elapsed-second window is only
    meaningful when all members share the same epoch; use the explicit
    ``*_jd_utc`` fields on :class:`ImagingMapConfig` to align a window across
    completed runs with different epochs.  Coverage is the union of cells
    whose individual member row passed all quality gates.  The row that wins
    the requested metric remains the source of every displayed metric and
    acquisition identity.
    """

    members = tuple(products)
    if not members:
        raise ValueError("At least one imaging product is required for fleet aggregation.")
    first = members[0]
    if first.reference_epoch_jd_utc is None:
        raise ValueError("Fleet aggregation requires an absolute UTC reference epoch in every product.")
    order = first.result.config.order
    selected_metric = metric or first.result.config.metric
    selected_direction = str(metric_direction or first.result.config.metric_direction).lower()
    if selected_direction not in {"min", "max"}:
        raise ValueError("metric_direction must be min or max.")
    member_ids: list[str] = []
    epochs: list[float] = []
    first_absolute_selection = _product_absolute_time_selection(first)
    has_absolute_selection = any(value is not None for value in first_absolute_selection)
    resolution_criteria: set[str | None] = set()
    ground_resolution_conventions: set[str] = set()
    ground_resolution_untagged = False
    for member in members:
        analysis_id = str(member.result.config.analysis_id)
        member_ids.append(analysis_id)
        if member.result.config.order != order:
            raise ValueError("Fleet products must use the same HEALPix order.")
        if not np.array_equal(member.result.cell_indices, first.result.cell_indices):
            raise ValueError("Fleet products must use identical canonical cell indices.")
        if not np.array_equal(member.result.latitude_deg, first.result.latitude_deg) or not np.array_equal(member.result.longitude_deg, first.result.longitude_deg):
            raise ValueError("Fleet products must use identical canonical cell coordinates.")
        if member.reference_epoch_jd_utc is None:
            raise ValueError(f"Product {analysis_id!r} lacks an absolute UTC reference epoch.")
        epochs.append(float(member.reference_epoch_jd_utc))
        member_absolute_selection = _product_absolute_time_selection(member)
        member_has_absolute = any(value is not None for value in member_absolute_selection)
        if member_has_absolute != has_absolute_selection:
            raise ValueError("Fleet products must use matching elapsed-second or absolute UTC time selections.")
        if has_absolute_selection and not _time_selection_equal(member_absolute_selection, first_absolute_selection):
            raise ValueError("Fleet products must use matching absolute UTC time selections.")
        if not has_absolute_selection and _has_relative_time_selection(member.result.config):
            if abs(float(member.reference_epoch_jd_utc) - float(first.reference_epoch_jd_utc)) > 1.0e-12:
                raise ValueError(
                    "relative elapsed-time selection requires matching absolute UTC epochs; "
                    "use window_start_jd_utc/window_end_jd_utc or at_time_jd_utc to align products."
                )
        if member.result.config.metric != selected_metric or member.result.config.metric_direction != selected_direction:
            raise ValueError("Fleet products must use matching metric and ranking direction.")
        if member.result.config.view_kind != first.result.config.view_kind:
            raise ValueError("Fleet products must use matching view_kind selections.")
        if member.result.config.resolution_criterion != first.result.config.resolution_criterion:
            raise ValueError("Fleet products must use matching resolution_criterion selections.")
        if _is_resolution_metric(selected_metric):
            raw_criteria = member.result.summary.get("resolution_criteria_seen", ())
            if isinstance(raw_criteria, (list, tuple, set)):
                resolution_criteria.update(
                    _normalise_resolution_criterion(value) for value in raw_criteria
                )
        if _is_ground_resolution_metric(selected_metric):
            raw_conventions = member.result.summary.get("ground_resolution_conventions_seen")
            if isinstance(raw_conventions, (list, tuple, set)):
                ground_resolution_conventions.update(
                    convention
                    for convention in (
                        _normalise_ground_resolution_convention(value) for value in raw_conventions
                    )
                    if convention is not None
                )
                if member.result.summary.get("ground_resolution_convention_state") == "untagged":
                    ground_resolution_untagged = True
            else:
                # Products written before the convention ledger existed are
                # legacy untagged members.  They remain valid when the fleet
                # is pure legacy, but cannot be ranked with a tagged member.
                convention = _normalise_ground_resolution_convention(
                    member.result.summary.get("ground_resolution_convention")
                )
                if convention is None:
                    ground_resolution_untagged = True
                else:
                    ground_resolution_conventions.add(convention)
        if not has_absolute_selection and (
            member.result.config.window_start_s != first.result.config.window_start_s
            or member.result.config.window_end_s != first.result.config.window_end_s
            or member.result.config.at_time_s != first.result.config.at_time_s
        ):
            raise ValueError("Fleet products must use matching time selections.")
    if _is_resolution_metric(selected_metric) and first.result.config.resolution_criterion is None and len(resolution_criteria) > 1:
        rendered = ", ".join(value or "unspecified" for value in sorted(resolution_criteria, key=lambda value: value or ""))
        raise ValueError(
            "Fleet products use incompatible resolution criteria "
            f"({rendered}); select resolution_criterion explicitly or request grouped criteria."
        )
    if _is_ground_resolution_metric(selected_metric) and (
        len(ground_resolution_conventions) > 1
        or (ground_resolution_conventions and ground_resolution_untagged)
    ):
        rendered = ", ".join(sorted(ground_resolution_conventions))
        if ground_resolution_untagged:
            rendered = f"{rendered}, untagged" if rendered else "untagged"
        raise ValueError(
            "Fleet products use incompatible ground-resolution conventions "
            f"({rendered}); do not rank range_projection and "
            "directional_half_power products together."
        )
    if not has_absolute_selection and _has_relative_time_selection(first.result.config):
        time_basis = "elapsed_seconds"
    elif has_absolute_selection:
        time_basis = "absolute_utc"
    else:
        time_basis = "whole_run"
    cells = first.result.cell_indices.copy()
    if region_cell_indices is not None:
        region = np.asarray(region_cell_indices)
        if region.ndim != 1 or region.dtype.kind not in {"i", "u"}:
            raise ValueError("region_cell_indices must be one-dimensional integers.")
        region = region.astype(np.int64, copy=False)
        if region.size > 1 and np.any(region[1:] <= region[:-1]):
            raise ValueError("region_cell_indices must be sorted and unique.")
        if np.any(~np.isin(region, cells)):
            raise ValueError("region_cell_indices must be a subset of the matching product grid.")
        cells = region
    grid = first.result.cell_indices
    leaders = None
    if (
        len(members) >= 4 and type(grid) is np.ndarray and grid.ndim == 1
        and grid.dtype == np.int64 and cells.size * 2 >= grid.size
        and type(selected_metric) is str and selected_metric.strip().lower() != "access"
        and np.all(grid[1:] > grid[:-1])
    ):
        leaders = _fleet_metric_leaders(members, selected_direction)
    if leaders is None:
        indices = {int(cell): index for index, cell in enumerate(grid)}
    else:
        source_rows = None if region_cell_indices is None else np.searchsorted(grid, cells)
        leading_members = (leaders if source_rows is None else leaders[source_rows]).tolist()
    best_metric = np.full(cells.size, np.nan, dtype=float)
    covered = np.zeros(cells.size, dtype=bool)
    winners_analysis: list[str | None] = []
    winners_observation: list[str | None] = []
    winners_acquisition: list[str | None] = []
    winner_completion_jd_utc = np.full(cells.size, np.nan, dtype=float)
    for output_index, cell in enumerate(cells):
        if leaders is None:
            source_index = indices[int(cell)]
        else:
            source_index = output_index if source_rows is None else int(source_rows[output_index])
            leader = leading_members[output_index]
            if leader == -1:
                winners_analysis.append(None)
                winners_observation.append(None)
                winners_acquisition.append(None)
                continue
            if leader >= 0:
                member = members[leader]
                covered[output_index] = True
                best_metric[output_index] = member.result.best_metric[source_index]
                winner_completion_jd_utc[output_index] = (
                    float(member.reference_epoch_jd_utc) + float(member.result.winner_end_s[source_index]) / 86400.0
                )
                winners_analysis.append(member.result.config.analysis_id)
                winners_observation.append(member.result.winner_observation_id[source_index])
                winners_acquisition.append(member.result.winner_acquisition_id[source_index])
                continue
        selected_member: ImagingProductMap | None = None
        selected_value: float | None = None
        selected_tie_key: tuple[float, str, str] | None = None
        for member in members:
            if not bool(member.result.covered[source_index]):
                continue
            value = float(member.result.best_metric[source_index])
            if not np.isfinite(value):
                continue
            winner_id = member.result.winner_observation_id[source_index] or ""
            winner_end_s = float(member.result.winner_end_s[source_index])
            if not np.isfinite(winner_end_s) or member.reference_epoch_jd_utc is None:
                continue
            tie_key = (
                float(member.reference_epoch_jd_utc) + winner_end_s / 86400.0,
                winner_id,
                member.result.config.analysis_id,
            )
            if (
                selected_member is None
                or _better(value, float(selected_value), selected_direction)
                or (value == selected_value and selected_tie_key is not None and tie_key < selected_tie_key)
            ):
                selected_member = member
                selected_value = value
                selected_tie_key = tie_key
        if selected_member is None:
            winners_analysis.append(None)
            winners_observation.append(None)
            winners_acquisition.append(None)
            continue
        covered[output_index] = True
        best_metric[output_index] = float(selected_value)
        winner_completion_jd_utc[output_index] = float(selected_tie_key[0])
        winners_analysis.append(selected_member.result.config.analysis_id)
        winners_observation.append(selected_member.result.winner_observation_id[source_index])
        winners_acquisition.append(selected_member.result.winner_acquisition_id[source_index])
    if denominator_cell_indices is None:
        denominator = cells
    else:
        denominator = np.asarray(denominator_cell_indices)
        if denominator.ndim != 1 or denominator.dtype.kind not in {"i", "u"}:
            raise ValueError("denominator_cell_indices must be one-dimensional integers.")
        denominator = denominator.astype(np.int64, copy=False)
        if denominator.size == 0 or np.any(denominator < 0) or np.any(denominator >= healpix_npix(order)):
            raise ValueError("denominator_cell_indices contains an invalid cell.")
        if denominator.size > 1 and np.any(denominator[1:] <= denominator[:-1]):
            raise ValueError("denominator_cell_indices must be sorted and unique.")
    area = WGS84_SURFACE_AREA_KM2 / healpix_npix(order)
    denominator_area = float(denominator.size * area)
    covered_area = float(np.count_nonzero(covered) * area)
    if leaders is None:
        latitudes = np.asarray([first.result.latitude_deg[indices[int(cell)]] for cell in cells], dtype=float)
        longitudes = np.asarray([first.result.longitude_deg[indices[int(cell)]] for cell in cells], dtype=float)
    elif source_rows is None:
        latitudes = first.result.latitude_deg.copy()
        longitudes = first.result.longitude_deg.copy()
    else:
        latitudes = first.result.latitude_deg[source_rows]
        longitudes = first.result.longitude_deg[source_rows]
    summary = {
        "schema_version": IMAGING_WINDOW_SCHEMA_VERSION,
        "member_count": len(members),
        "member_analysis_ids": tuple(member_ids),
        "same_grid": True,
        "absolute_utc_epoch_jd": first.reference_epoch_jd_utc,
        "member_reference_epochs_jd_utc": tuple(epochs),
        "time_basis": time_basis,
        "absolute_time_selection": first_absolute_selection if has_absolute_selection else None,
        "resolution_criterion": first.result.config.resolution_criterion,
        "resolution_criteria_seen": tuple(sorted(resolution_criteria, key=lambda value: value or "")),
        "ground_resolution_convention": (
            next(iter(ground_resolution_conventions))
            if len(ground_resolution_conventions) == 1 and not ground_resolution_untagged
            else None
        ),
        "ground_resolution_conventions_seen": tuple(sorted(ground_resolution_conventions)),
        "ground_resolution_convention_state": (
            "tagged"
            if ground_resolution_conventions and not ground_resolution_untagged
            else "untagged"
            if ground_resolution_untagged and not ground_resolution_conventions
            else "none"
        ),
        "covered_cell_count": int(np.count_nonzero(covered)),
        "denominator_cell_count": int(denominator.size),
        "covered_area_km2": covered_area,
        "denominator_area_km2": denominator_area,
        "covered_fraction": covered_area / denominator_area if denominator_area else 0.0,
    }
    return ImagingFleetMapResult(
        order=order,
        metric=selected_metric,
        metric_direction=selected_direction,
        cell_indices=cells,
        latitude_deg=latitudes,
        longitude_deg=longitudes,
        covered=covered,
        best_metric=best_metric,
        winner_analysis_id=tuple(winners_analysis),
        winner_observation_id=tuple(winners_observation),
        winner_acquisition_id=tuple(winners_acquisition),
        member_analysis_ids=tuple(member_ids),
        reference_epoch_jd_utc=float(first.reference_epoch_jd_utc),
        covered_area_km2=covered_area,
        denominator_area_km2=denominator_area,
        covered_fraction=covered_area / denominator_area if denominator_area else 0.0,
        region_cell_indices=None if region_cell_indices is None else tuple(int(value) for value in cells),
        summary=summary,
        member_reference_epochs_jd_utc=tuple(epochs),
        winner_completion_jd_utc=winner_completion_jd_utc,
    )


def read_imaging_fleet_map(
    product_paths: Iterable[str | Path],
    config: ImagingMapConfig,
    *,
    table: str = "imaging_cell_observations",
    region_cell_indices: Sequence[int] | None = None,
    denominator_cell_indices: Sequence[int] | None = None,
) -> ImagingFleetMapResult:
    """Read and union multiple verified products with a shared map request."""

    paths = tuple(product_paths)
    if not paths:
        raise ValueError("At least one imaging product path is required.")
    products: list[ImagingProductMap] = []
    for path in paths:
        from sim.imaging.store import read_imaging_manifest

        manifest = read_imaging_manifest(path)
        analysis_id = str(manifest.get("analysis_id") or "")
        if not analysis_id:
            raise ValueError("Imaging manifest lacks analysis_id.")
        products.append(read_imaging_product_map(path, replace(config, analysis_id=analysis_id), table=table))
    return aggregate_imaging_products(
        products,
        metric=config.metric,
        metric_direction=config.metric_direction,
        region_cell_indices=region_cell_indices,
        denominator_cell_indices=denominator_cell_indices,
    )


def write_imaging_product_map_plot(
    product_path: str | Path,
    config: ImagingMapConfig,
    output_path: str | Path,
    *,
    table: str = "imaging_cell_observations",
    where_sql: str = "",
    parameters: Sequence[Any] = (),
    title: str | None = None,
    draw_earth_map: bool = True,
    latitude_bounds: tuple[float, float] | None = None,
    longitude_bounds: tuple[float, float] | None = None,
    scenario_name: str = "",
    style_name: str = "oel_light",
    region: Mapping[str, Any] | Sequence[float] | None = None,
    region_bounds: Mapping[str, Any] | Sequence[float] | None = None,
    regional: bool = False,
    region_padding_deg: float = 2.0,
    show_rejected: bool = False,
    show_unknown: bool = False,
    status_by_cell: Mapping[int, str] | Sequence[str] | None = None,
    context_features: Mapping[str, Any] | None = None,
) -> Path:
    """Read a verified product and render its metric layer plus ground track."""

    product = read_imaging_product_map(
        product_path,
        config,
        table=table,
        where_sql=where_sql,
        parameters=parameters,
    )
    ground_track = {
        "time_s": product.ground_track_time_s,
        "break_before_s": product.metadata.get("ground_track_break_before_s", ()),
        "latitude_deg": product.ground_track_latitude_deg,
        "longitude_deg": product.ground_track_longitude_deg,
    }
    # Preserve optional validity/disposition fields from the immutable product
    # metadata.  The compact ImagingProductMap arrays intentionally retain
    # only coordinates, while the renderer must still be able to break the
    # line across rejected or unknown trajectory spans.
    raw_track = product.metadata.get("ground_track")
    if isinstance(raw_track, Mapping):
        for key in ("valid", "valid_mask", "track_valid", "available", "qualifying", "disposition", "status"):
            if key in raw_track:
                ground_track[key] = raw_track[key]
    return write_imaging_map_plot(
        product.result,
        output_path,
        ground_track=ground_track,
        title=title,
        draw_earth_map=draw_earth_map,
        latitude_bounds=latitude_bounds,
        longitude_bounds=longitude_bounds,
        region=region,
        region_bounds=region_bounds,
        regional=regional,
        region_padding_deg=region_padding_deg,
        show_rejected=show_rejected,
        show_unknown=show_unknown,
        status_by_cell=status_by_cell,
        context_features=context_features,
        scenario_name=scenario_name,
        style_name=style_name,
    )


def imaging_map_semantic_hash(result: ImagingMapResult) -> str:
    """Return a stable content hash for a metric-colored map product."""

    digest = hashlib.sha256()
    digest.update(IMAGING_MAP_SCHEMA_VERSION.encode("ascii"))
    digest.update(json.dumps(dict(result.summary), sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for array in (result.cell_indices, result.latitude_deg, result.longitude_deg, result.covered, result.best_metric):
        contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.tobytes(order="C"))
    for value in result.winner_observation_id:
        digest.update(str(value or "").encode("utf-8"))
        digest.update(b"\0")
    for value in result.cell_status:
        digest.update(_canonical_imaging_status(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "AbsoluteTimeSelection",
    "IMAGING_MAP_SCHEMA_VERSION",
    "IMAGING_POINT_QUERY_SCHEMA_VERSION",
    "IMAGING_WINDOW_SCHEMA_VERSION",
    "ImagingMapConfig",
    "ImagingMapResult",
    "ImagingFleetMapResult",
    "ImagingProductMap",
    "ImagingPointObservation",
    "ImagingPointQuery",
    "ImagingPointQueryResult",
    "ImagingWindow",
    "ImagingWindowResult",
    "aggregate_imaging_windows",
    "aggregate_imaging_products",
    "coerce_observation",
    "evaluate_imaging_map",
    "imaging_map_semantic_hash",
    "query_literal_point",
    "query_sqlite_observations",
    "read_imaging_product_map",
    "read_imaging_fleet_map",
    "write_imaging_product_map_plot",
    "write_imaging_map_plot",
]
