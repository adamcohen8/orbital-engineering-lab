"""Retrospective fleet and rolling-window coverage from completed products.

This module deliberately operates on immutable imaging review products.  It
does not propagate trajectories, invent a missing spacecraft, or combine
metrics from different collections.  A fleet member is a completed product
whose recorded collection rows identify its spacecraft, source epoch, and
available run bounds.  A tested fleet is an explicit subset of those members;
the implementation never fills in untested fleet sizes or extrapolates a
qualifying result between subsets.

Coverage is evaluated on equal-area HEALPix cells.  A cell passes a window
only when one recorded observation from one member is wholly contained in the
window and satisfies every requested threshold.  This is the same-collection
gate used by :mod:`sim.imaging.mapping`.  Products with different absolute
epochs, incomplete run bounds, or repeated spacecraft identities are kept
out of a result rather than being treated as a zero-coverage look.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sim.analysis.healpix import WGS84_SURFACE_AREA_KM2, healpix_npix

from .mapping import (
    ImagingMapConfig,
    ImagingProductMap,
    aggregate_imaging_products,
    read_imaging_product_map,
)
from .store import ImagingReviewStore, read_imaging_manifest

FLEET_WINDOWS_CONTRACT = "oel.imaging.fleet-windows.v1"
_EPOCH_TOLERANCE_DAYS = 1.0e-12
_EPS = 1.0e-12
_VARIANT_KINDS = {"geometry", "aperture", "quality", "custom"}


class FleetWindowsError(ValueError):
    """Raised when completed products cannot support a fleet analysis."""


def _normalise_name_sequence(value: Any, name: str) -> tuple[str, ...]:
    """Normalize a name filter while treating one string as one name.

    JSON callers commonly provide ``"spotlight"`` for a single mode.  A
    string is iterable, so blindly converting it with ``tuple(value)`` would
    turn that mode into eight one-character filters.
    """

    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,)
    else:
        try:
            values = tuple(value)
        except TypeError as exc:
            raise FleetWindowsError(f"{name} must be a string or iterable of names.") from exc
    return tuple(sorted({_text(item, name) for item in values}))


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise FleetWindowsError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FleetWindowsError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise FleetWindowsError(f"{name} must be finite.")
    return result


def _text(value: Any, name: str) -> str:
    result = str(value or "").strip()
    if not result:
        raise FleetWindowsError(f"{name} must be a non-empty string.")
    return result


def _normalise_thresholds(value: Mapping[str, Any] | None) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise FleetWindowsError("thresholds must be a mapping.")
    result: dict[str, float] = {}
    for key, raw in value.items():
        name = _text(key, "threshold name")
        result[name] = _finite(raw, f"thresholds[{name!r}]")
    return dict(sorted(result.items()))


def _normalise_directions(value: Mapping[str, Any] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise FleetWindowsError("threshold_directions must be a mapping.")
    result = {str(key): str(raw).strip().lower() for key, raw in value.items()}
    if any(direction not in {"min", "max"} for direction in result.values()):
        raise FleetWindowsError("threshold directions must be 'min' or 'max'.")
    return dict(sorted(result.items()))


def _normalise_cells(
    values: Sequence[int] | np.ndarray | None,
    *,
    order: int,
    name: str,
    allow_empty: bool = False,
) -> tuple[int, ...] | None:
    if values is None:
        return None
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.dtype.kind not in {"i", "u"}:
        raise FleetWindowsError(f"{name} must be one-dimensional integers.")
    cells = raw.astype(np.int64, copy=False)
    if not allow_empty and cells.size == 0:
        raise FleetWindowsError(f"{name} must contain at least one cell.")
    if cells.size and (np.any(cells < 0) or np.any(cells >= healpix_npix(order))):
        raise FleetWindowsError(f"{name} contains a cell outside HEALPix order {order}.")
    if cells.size > 1 and np.any(cells[1:] <= cells[:-1]):
        raise FleetWindowsError(f"{name} must be sorted and unique.")
    return tuple(int(value) for value in cells)


@dataclass(frozen=True)
class FleetWindow:
    """One elapsed-time rolling-window interval."""

    window_id: str
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "window_id", _text(self.window_id, "window_id"))
        start = _finite(self.start_s, "window.start_s")
        end = _finite(self.end_s, "window.end_s")
        if end <= start:
            raise FleetWindowsError("window.end_s must be greater than window.start_s.")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FleetWindow:
        if not isinstance(value, Mapping):
            raise FleetWindowsError("fleet windows must be mappings or FleetWindow values.")
        return cls(
            window_id=value.get("window_id", value.get("id")),
            start_s=value.get("start_s"),
            end_s=value.get("end_s"),
        )


def rolling_windows(
    start_s: float,
    end_s: float,
    window_duration_s: float,
    step_s: float,
    *,
    prefix: str = "window",
) -> tuple[FleetWindow, ...]:
    """Create explicit, fully contained rolling windows.

    The final partial interval is omitted.  This function only creates the
    tested intervals; it does not imply that an unlisted fleet size or window
    has been evaluated.
    """

    start = _finite(start_s, "start_s")
    end = _finite(end_s, "end_s")
    duration = _finite(window_duration_s, "window_duration_s")
    step = _finite(step_s, "step_s")
    if end <= start or duration <= 0.0 or step <= 0.0:
        raise FleetWindowsError("rolling window bounds, duration, and step must be positive and ordered.")
    if duration > end - start + _EPS:
        return ()
    label = _text(prefix, "prefix")
    windows: list[FleetWindow] = []
    cursor = start
    index = 0
    while cursor + duration <= end + _EPS:
        windows.append(FleetWindow(f"{label}_{index:04d}", cursor, min(cursor + duration, end)))
        index += 1
        cursor = start + index * step
    return tuple(windows)


@dataclass(frozen=True)
class FleetProduct:
    """One named completed imaging product used as a fleet member."""

    member_id: str
    product_path: str | Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_id", _text(self.member_id, "member_id"))
        if self.product_path is None:
            raise FleetWindowsError("product_path must be provided.")
        try:
            path = Path(self.product_path).expanduser()
        except (TypeError, ValueError) as exc:
            raise FleetWindowsError("product_path must be a filesystem path.") from exc
        object.__setattr__(self, "product_path", path)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FleetProduct:
        if not isinstance(value, Mapping):
            raise FleetWindowsError("fleet products must be mappings or FleetProduct values.")
        return cls(
            member_id=value.get("member_id", value.get("id")),
            product_path=value.get("product_path", value.get("path")),
        )


@dataclass(frozen=True)
class FleetSubset:
    """An explicitly tested fleet subset; no combinations are inferred."""

    subset_id: str
    member_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "subset_id", _text(self.subset_id, "subset_id"))
        members = tuple(_text(value, "member_id") for value in self.member_ids)
        if not members:
            raise FleetWindowsError("A fleet subset must contain at least one member.")
        if len(set(members)) != len(members):
            raise FleetWindowsError(f"Fleet subset {self.subset_id!r} contains duplicate members.")
        object.__setattr__(self, "member_ids", members)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FleetSubset:
        if not isinstance(value, Mapping):
            raise FleetWindowsError("fleet subsets must be mappings or FleetSubset values.")
        members = value.get("member_ids", value.get("members"))
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            raise FleetWindowsError("FleetSubset.member_ids must be a sequence.")
        return cls(value.get("subset_id", value.get("id")), tuple(members))


@dataclass(frozen=True)
class FleetVariant:
    """A named metric/threshold interpretation supported by recorded rows.

    ``variant_kind`` is descriptive provenance.  It does not manufacture a
    geometry-only or aperture-only result from a quality-gated product.  Use
    ``required_metrics`` to require evidence such as an aperture duration or
    measured sensitivity; the analysis reports unsupported evidence instead
    of treating missing fields as passing values.
    """

    variant_id: str
    variant_kind: str = "quality"
    metric: str = "coarser_axis_m"
    metric_direction: str = "min"
    thresholds: Mapping[str, float] = field(default_factory=dict)
    threshold_directions: Mapping[str, str] = field(default_factory=dict)
    required_metrics: tuple[str, ...] = ()
    view_kind: str = "simulated_acquisitions"
    allowed_modes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "variant_id", _text(self.variant_id, "variant_id"))
        kind = str(self.variant_kind or "").strip().lower()
        if kind not in _VARIANT_KINDS:
            raise FleetWindowsError(f"variant_kind must be one of {sorted(_VARIANT_KINDS)}.")
        object.__setattr__(self, "variant_kind", kind)
        object.__setattr__(self, "metric", _text(self.metric, "variant.metric"))
        direction = str(self.metric_direction).strip().lower()
        if direction not in {"min", "max"}:
            raise FleetWindowsError("variant.metric_direction must be 'min' or 'max'.")
        object.__setattr__(self, "metric_direction", direction)
        thresholds = _normalise_thresholds(self.thresholds)
        directions = _normalise_directions(self.threshold_directions)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "threshold_directions", directions)
        required = set(_normalise_name_sequence(self.required_metrics, "required metric"))
        required.update(thresholds)
        required.add(self.metric)
        object.__setattr__(self, "required_metrics", tuple(sorted(required)))
        view = str(self.view_kind or "").strip()
        if view not in {"simulated_acquisitions", "collection_opportunities"}:
            raise FleetWindowsError("variant.view_kind is invalid.")
        object.__setattr__(self, "view_kind", view)
        modes = _normalise_name_sequence(self.allowed_modes, "allowed mode")
        object.__setattr__(self, "allowed_modes", modes)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FleetVariant:
        if not isinstance(value, Mapping):
            raise FleetWindowsError("fleet variants must be mappings or FleetVariant values.")
        return cls(
            variant_id=value.get("variant_id", value.get("id")),
            variant_kind=value.get("variant_kind", value.get("kind", "quality")),
            metric=value.get("metric", "coarser_axis_m"),
            metric_direction=value.get("metric_direction", value.get("direction", "min")),
            thresholds=value.get("thresholds", {}),
            threshold_directions=value.get("threshold_directions", {}),
            required_metrics=value.get("required_metrics", ()),
            view_kind=value.get("view_kind", "simulated_acquisitions"),
            allowed_modes=value.get("allowed_modes", ()),
        )


@dataclass(frozen=True)
class FleetWindowCoverage:
    """Coverage result for one explicit subset, variant, and window."""

    subset_id: str
    variant_id: str
    window_id: str
    start_s: float
    end_s: float
    status: str
    reason_code: str | None
    member_ids: tuple[str, ...]
    available_member_ids: tuple[str, ...]
    missing_member_ids: tuple[str, ...]
    covered_cell_indices: tuple[int, ...]
    covered_cell_count: int
    denominator_cell_count: int
    covered_area_km2: float | None
    denominator_area_km2: float | None
    covered_fraction: float | None
    winner_analysis_ids: tuple[str | None, ...] = ()
    winner_observation_ids: tuple[str | None, ...] = ()
    winner_acquisition_ids: tuple[str | None, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "subset_id": self.subset_id,
            "variant_id": self.variant_id,
            "window_id": self.window_id,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "status": self.status,
            "reason_code": self.reason_code,
            "member_ids": list(self.member_ids),
            "available_member_ids": list(self.available_member_ids),
            "missing_member_ids": list(self.missing_member_ids),
            "covered_cell_indices": list(self.covered_cell_indices),
            "covered_cell_count": self.covered_cell_count,
            "denominator_cell_count": self.denominator_cell_count,
            "covered_area_km2": self.covered_area_km2,
            "denominator_area_km2": self.denominator_area_km2,
            "covered_fraction": self.covered_fraction,
            "winner_analysis_ids": list(self.winner_analysis_ids),
            "winner_observation_ids": list(self.winner_observation_ids),
            "winner_acquisition_ids": list(self.winner_acquisition_ids),
        }


@dataclass(frozen=True)
class FleetSubsetResult:
    """Rolling-window summary for one explicitly tested fleet subset."""

    subset_id: str
    variant_id: str
    member_ids: tuple[str, ...]
    fleet_size: int
    windows: tuple[FleetWindowCoverage, ...]
    requested_window_count: int
    available_window_count: int
    available_window_fraction: float
    qualifying_window_count: int
    qualifying_window_fraction: float
    area_fraction_over_available_windows: float | None
    area_window_fraction: float | None
    target_area_fraction: float
    target_window_fraction: float
    qualifies: bool
    status: str
    reason_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subset_id": self.subset_id,
            "variant_id": self.variant_id,
            "member_ids": list(self.member_ids),
            "fleet_size": self.fleet_size,
            "windows": [window.to_dict() for window in self.windows],
            "requested_window_count": self.requested_window_count,
            "available_window_count": self.available_window_count,
            "available_window_fraction": self.available_window_fraction,
            "qualifying_window_count": self.qualifying_window_count,
            "qualifying_window_fraction": self.qualifying_window_fraction,
            "area_fraction_over_available_windows": self.area_fraction_over_available_windows,
            "area_window_fraction": self.area_window_fraction,
            "target_area_fraction": self.target_area_fraction,
            "target_window_fraction": self.target_window_fraction,
            "qualifies": self.qualifies,
            "status": self.status,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class FleetWindowsReport:
    """Content-addressable summary of one fleet variant analysis."""

    variant: FleetVariant
    order: int
    windows: tuple[FleetWindow, ...]
    members: tuple[FleetProduct, ...]
    tested_subsets: tuple[FleetSubset, ...]
    subset_results: tuple[FleetSubsetResult, ...]
    region_cell_indices: tuple[int, ...]
    denominator_cell_indices: tuple[int, ...]
    denominator_area_km2: float
    reference_epoch_jd_utc: float
    target_area_fraction: float
    target_window_fraction: float
    status: str
    smallest_tested_qualifying_fleet: FleetSubsetResult | None
    evidence: Mapping[str, Any]

    @property
    def tested_fleet_sizes(self) -> tuple[int, ...]:
        return tuple(result.fleet_size for result in self.subset_results)

    @property
    def semantic_id(self) -> str:
        payload = self._payload_dict()
        import hashlib

        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def _payload_dict(self) -> dict[str, Any]:
        smallest = None if self.smallest_tested_qualifying_fleet is None else self.smallest_tested_qualifying_fleet.to_dict()
        return {
            "contract": FLEET_WINDOWS_CONTRACT,
            "variant": {
                "variant_id": self.variant.variant_id,
                "variant_kind": self.variant.variant_kind,
                "metric": self.variant.metric,
                "metric_direction": self.variant.metric_direction,
                "thresholds": dict(self.variant.thresholds),
                "threshold_directions": dict(self.variant.threshold_directions),
                "required_metrics": list(self.variant.required_metrics),
                "view_kind": self.variant.view_kind,
                "allowed_modes": list(self.variant.allowed_modes),
            },
            "order": self.order,
            "windows": [window.__dict__ for window in self.windows],
            "members": [{"member_id": item.member_id, "product_path": str(item.product_path)} for item in self.members],
            "tested_subsets": [{"subset_id": item.subset_id, "member_ids": list(item.member_ids)} for item in self.tested_subsets],
            "subset_results": [item.to_dict() for item in self.subset_results],
            "region_cell_indices": list(self.region_cell_indices),
            "denominator_cell_indices": list(self.denominator_cell_indices),
            "denominator_area_km2": self.denominator_area_km2,
            "reference_epoch_jd_utc": self.reference_epoch_jd_utc,
            "target_area_fraction": self.target_area_fraction,
            "target_window_fraction": self.target_window_fraction,
            "status": self.status,
            "smallest_tested_qualifying_fleet": smallest,
            "evidence": dict(self.evidence),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["semantic_id"] = self.semantic_id
        return payload


@dataclass(frozen=True)
class _ProductEvidence:
    member: FleetProduct
    map_product: ImagingProductMap
    source_run_id: str
    analysis_start_s: float | None
    analysis_end_s: float | None
    analysis_status: str
    completeness_disposition: str
    spacecraft_ids: tuple[str, ...]
    view_kinds: tuple[str, ...]
    metric_names: frozenset[str]

    @property
    def analysis_id(self) -> str:
        return str(self.map_product.result.config.analysis_id)

    @property
    def reference_epoch_jd_utc(self) -> float | None:
        return self.map_product.reference_epoch_jd_utc

    def available_for_window(self, window: FleetWindow) -> bool:
        if self.analysis_status.lower() not in {"complete", "completed", "available"}:
            return False
        if self.completeness_disposition.lower() not in {"complete", "completed", "available"}:
            return False
        if self.analysis_start_s is None or self.analysis_end_s is None:
            return False
        return self.analysis_start_s <= window.start_s + _EPS and window.end_s <= self.analysis_end_s + _EPS


def _coerce_windows(values: Iterable[FleetWindow | Mapping[str, Any]]) -> tuple[FleetWindow, ...]:
    try:
        windows = tuple(value if isinstance(value, FleetWindow) else FleetWindow.from_mapping(value) for value in values)
    except TypeError as exc:
        raise FleetWindowsError("windows must be an iterable of FleetWindow values or mappings.") from exc
    if not windows:
        raise FleetWindowsError("At least one rolling window is required.")
    if len({item.window_id for item in windows}) != len(windows):
        raise FleetWindowsError("window_id values must be unique.")
    return windows


def _coerce_products(values: Mapping[str, str | Path] | Iterable[FleetProduct | Mapping[str, Any]]) -> tuple[FleetProduct, ...]:
    if isinstance(values, Mapping):
        products = tuple(FleetProduct(key, value) for key, value in values.items())
    else:
        try:
            products = tuple(value if isinstance(value, FleetProduct) else FleetProduct.from_mapping(value) for value in values)
        except TypeError as exc:
            raise FleetWindowsError("products must be a mapping or iterable of FleetProduct values.") from exc
    if not products:
        raise FleetWindowsError("At least one completed imaging product is required.")
    if len({item.member_id for item in products}) != len(products):
        raise FleetWindowsError("Fleet product member_id values must be unique.")
    return products


def _coerce_subsets(values: Iterable[FleetSubset | Mapping[str, Any]], member_ids: set[str]) -> tuple[FleetSubset, ...]:
    try:
        subsets = tuple(value if isinstance(value, FleetSubset) else FleetSubset.from_mapping(value) for value in values)
    except TypeError as exc:
        raise FleetWindowsError("tested_subsets must be an iterable of FleetSubset values or mappings.") from exc
    if not subsets:
        raise FleetWindowsError("At least one explicitly tested fleet subset is required.")
    if len({item.subset_id for item in subsets}) != len(subsets):
        raise FleetWindowsError("Fleet subset IDs must be unique.")
    for subset in subsets:
        unknown = set(subset.member_ids) - member_ids
        if unknown:
            raise FleetWindowsError(f"Fleet subset {subset.subset_id!r} references unknown members: {sorted(unknown)}")
    return subsets


def _coerce_variant(value: FleetVariant | Mapping[str, Any] | None) -> FleetVariant:
    if value is None:
        return FleetVariant("default_quality")
    return value if isinstance(value, FleetVariant) else FleetVariant.from_mapping(value)


def _analysis_evidence(path: Path, product_map: ImagingProductMap, member: FleetProduct) -> _ProductEvidence:
    try:
        with ImagingReviewStore(path) as store:
            analyses = store.query(
                "SELECT source_run_id, time_start_s, time_end_s, status, completeness_disposition "
                "FROM imaging_analyses LIMIT 2",
                max_rows=2,
            )
            if len(analyses) != 1:
                raise FleetWindowsError(f"Product {member.member_id!r} must contain exactly one analysis row.")
            collections = store.query(
                "SELECT DISTINCT spacecraft_id, view_kind FROM imaging_collections "
                "ORDER BY spacecraft_id, view_kind",
                max_rows=100_000,
            )
    except FleetWindowsError:
        raise
    except Exception as exc:
        raise FleetWindowsError(f"Could not inspect completed product {member.member_id!r}: {exc}") from exc
    analysis = analyses[0]
    spacecraft_ids = tuple(sorted({str(row["spacecraft_id"]) for row in collections if row.get("spacecraft_id")}))
    if not spacecraft_ids:
        raise FleetWindowsError(
            f"Product {member.member_id!r} lacks a recorded spacecraft identity; "
            "it cannot establish a distinct fleet member."
        )
    view_kinds = tuple(sorted({str(row["view_kind"]) for row in collections if row.get("view_kind")}))
    metric_names = frozenset(str(name) for name in product_map.result.metric_values)
    return _ProductEvidence(
        member=member,
        map_product=product_map,
        source_run_id=str(analysis["source_run_id"]),
        analysis_start_s=None if analysis.get("time_start_s") is None else float(analysis["time_start_s"]),
        analysis_end_s=None if analysis.get("time_end_s") is None else float(analysis["time_end_s"]),
        analysis_status=str(analysis.get("status") or ""),
        completeness_disposition=str(analysis.get("completeness_disposition") or ""),
        spacecraft_ids=spacecraft_ids,
        view_kinds=view_kinds,
        metric_names=metric_names,
    )


def _map_config(variant: FleetVariant, *, analysis_id: str, order: int, cells: tuple[int, ...], window: FleetWindow | None = None) -> ImagingMapConfig:
    return ImagingMapConfig(
        analysis_id=analysis_id,
        order=order,
        metric=variant.metric,
        metric_direction=variant.metric_direction,
        window_start_s=None if window is None else window.start_s,
        window_end_s=None if window is None else window.end_s,
        thresholds=variant.thresholds,
        threshold_directions=variant.threshold_directions,
        view_kind=variant.view_kind,
        allowed_modes=variant.allowed_modes,
        require_same_collection=True,
        cell_indices=cells,
        include_empty_grid=True,
    )


def _window_result(
    *,
    subset: FleetSubset,
    variant: FleetVariant,
    window: FleetWindow,
    members: tuple[_ProductEvidence, ...],
    region_cells: tuple[int, ...],
    denominator_cells: tuple[int, ...],
) -> FleetWindowCoverage:
    available = tuple(item.member.member_id for item in members if item.available_for_window(window))
    missing = tuple(item.member.member_id for item in members if item.member.member_id not in available)
    denominator_count = len(denominator_cells)
    area = WGS84_SURFACE_AREA_KM2 / healpix_npix(members[0].map_product.result.config.order)
    denominator_area = denominator_count * area
    if missing:
        return FleetWindowCoverage(
            subset_id=subset.subset_id,
            variant_id=variant.variant_id,
            window_id=window.window_id,
            start_s=window.start_s,
            end_s=window.end_s,
            status="unavailable",
            reason_code="member_window_outside_completed_run",
            member_ids=subset.member_ids,
            available_member_ids=available,
            missing_member_ids=missing,
            covered_cell_indices=(),
            covered_cell_count=0,
            denominator_cell_count=denominator_count,
            covered_area_km2=None,
            denominator_area_km2=denominator_area,
            covered_fraction=None,
        )
    maps: list[ImagingProductMap] = []
    for evidence in members:
        config = _map_config(variant, analysis_id=evidence.analysis_id, order=evidence.map_product.result.config.order, cells=region_cells, window=window)
        maps.append(read_imaging_product_map(evidence.member.product_path, config))
    fleet = aggregate_imaging_products(
        maps,
        metric=variant.metric,
        metric_direction=variant.metric_direction,
        region_cell_indices=region_cells,
        denominator_cell_indices=denominator_cells,
    )
    covered_cells = tuple(int(cell) for cell, covered in zip(fleet.cell_indices, fleet.covered) if bool(covered))
    covered_count = len(covered_cells)
    covered_area = covered_count * area
    fraction = covered_area / denominator_area if denominator_area else None
    return FleetWindowCoverage(
        subset_id=subset.subset_id,
        variant_id=variant.variant_id,
        window_id=window.window_id,
        start_s=window.start_s,
        end_s=window.end_s,
        status="available",
        reason_code=None,
        member_ids=subset.member_ids,
        available_member_ids=available,
        missing_member_ids=(),
        covered_cell_indices=covered_cells,
        covered_cell_count=covered_count,
        denominator_cell_count=denominator_count,
        covered_area_km2=covered_area,
        denominator_area_km2=denominator_area,
        covered_fraction=fraction,
        winner_analysis_ids=fleet.winner_analysis_id,
        winner_observation_ids=fleet.winner_observation_id,
        winner_acquisition_ids=fleet.winner_acquisition_id,
    )


def _subset_result(
    subset: FleetSubset,
    variant: FleetVariant,
    windows: tuple[FleetWindow, ...],
    results: tuple[FleetWindowCoverage, ...],
    *,
    target_area_fraction: float,
    target_window_fraction: float,
    duplicate_spacecraft: bool,
    unsupported_members: tuple[str, ...],
    opportunity_evidence: bool,
) -> FleetSubsetResult:
    requested = len(windows)
    available = tuple(item for item in results if item.status == "available")
    qualifying = tuple(item for item in available if item.covered_fraction is not None and item.covered_fraction + _EPS >= target_area_fraction)
    available_count = len(available)
    qualifying_count = len(qualifying)
    available_fraction = available_count / requested
    qualifying_fraction = qualifying_count / requested
    area_mean = None if not available else float(np.mean([float(item.covered_fraction) for item in available]))
    area_window_fraction = None
    if available_count == requested and requested:
        area_window_fraction = float(sum(item.covered_cell_count for item in available) / (requested * available[0].denominator_cell_count))
    reason = None
    status = "available"
    if opportunity_evidence:
        status = "not_simultaneous_evidence"
        reason = "collection_opportunities_do_not_establish_simultaneous_acquisitions"
    elif unsupported_members:
        status = "unsupported_evidence"
        reason = "required_metric_not_recorded"
    elif duplicate_spacecraft:
        status = "unavailable"
        reason = "repeated_spacecraft_member"
    elif available_count != requested:
        status = "unavailable"
        reason = "full_window_availability_not_recorded"
    elif qualifying_count == 0:
        status = "available_no_qualifying_windows"
    qualifies = bool(
        status == "available"
        and available_count == requested
        and qualifying_fraction + _EPS >= target_window_fraction
        and qualifying_count > 0
    )
    if qualifies:
        status = "qualifying"
    return FleetSubsetResult(
        subset_id=subset.subset_id,
        variant_id=variant.variant_id,
        member_ids=subset.member_ids,
        fleet_size=len(subset.member_ids),
        windows=results,
        requested_window_count=requested,
        available_window_count=available_count,
        available_window_fraction=available_fraction,
        qualifying_window_count=qualifying_count,
        qualifying_window_fraction=qualifying_fraction,
        area_fraction_over_available_windows=area_mean,
        area_window_fraction=area_window_fraction,
        target_area_fraction=target_area_fraction,
        target_window_fraction=target_window_fraction,
        qualifies=qualifies,
        status=status,
        reason_code=reason,
    )


def analyze_fleet_windows(
    products: Mapping[str, str | Path] | Iterable[FleetProduct | Mapping[str, Any]],
    tested_subsets: Iterable[FleetSubset | Mapping[str, Any]],
    windows: Iterable[FleetWindow | Mapping[str, Any]],
    *,
    variant: FleetVariant | Mapping[str, Any] | None = None,
    order: int = 6,
    region_cell_indices: Sequence[int] | None = None,
    denominator_cell_indices: Sequence[int] | None = None,
    target_area_fraction: float = 0.0,
    target_window_fraction: float = 1.0,
    allow_opportunity_products: bool = False,
) -> FleetWindowsReport:
    """Evaluate explicit fleet subsets over explicit rolling windows.

    A subset qualifies only when every member's completed run contains every
    requested window and the requested area fraction is met in the requested
    fraction of those windows.  The returned smallest fleet is selected only
    from ``tested_subsets``.  Products using ``collection_opportunities`` are
    rejected by default because unioning hypothetical spotlight opportunities
    would not establish simultaneous acquisitions.
    """

    if isinstance(order, (bool, np.bool_)) or int(order) != order or not 0 <= int(order) <= 29:
        raise FleetWindowsError("order must be an integer in [0, 29].")
    order = int(order)
    target_area = _finite(target_area_fraction, "target_area_fraction")
    target_windows = _finite(target_window_fraction, "target_window_fraction")
    if not 0.0 <= target_area <= 1.0 or not 0.0 <= target_windows <= 1.0:
        raise FleetWindowsError("target area/window fractions must lie in [0, 1].")
    variant_record = _coerce_variant(variant)
    opportunity_evidence = variant_record.view_kind == "collection_opportunities"
    if opportunity_evidence and not allow_opportunity_products:
        raise FleetWindowsError("Fleet rolling windows require recorded simulated_acquisitions; opportunity products are not simultaneous looks.")
    members = _coerce_products(products)
    subsets = _coerce_subsets(tested_subsets, {item.member_id for item in members})
    window_records = _coerce_windows(windows)

    # First read each product using the requested output region.  If no region
    # was supplied, the union of recorded cells becomes the explicit tested
    # denominator; no geographic area is inferred from a plotted footprint.
    requested_region = _normalise_cells(region_cell_indices, order=order, name="region_cell_indices")
    requested_denominator = _normalise_cells(denominator_cell_indices, order=order, name="denominator_cell_indices")
    initial_cells = requested_region or requested_denominator
    maps: list[ImagingProductMap] = []
    for member in members:
        manifest = read_imaging_manifest(member.product_path)
        analysis_id = str(manifest.get("analysis_id") or "")
        if not analysis_id:
            raise FleetWindowsError(f"Product {member.member_id!r} lacks analysis_id.")
        config = ImagingMapConfig(
            analysis_id=analysis_id,
            order=order,
            metric=variant_record.metric,
            metric_direction=variant_record.metric_direction,
            thresholds=variant_record.thresholds,
            threshold_directions=variant_record.threshold_directions,
            view_kind=variant_record.view_kind,
            allowed_modes=variant_record.allowed_modes,
            cell_indices=initial_cells,
            include_empty_grid=initial_cells is not None,
        )
        maps.append(read_imaging_product_map(member.product_path, config))

    # A sparse product can legitimately have different observed cells.  The
    # union is only used when the caller did not provide an explicit region or
    # denominator, and is retained in the report so the area denominator is
    # auditable.
    if initial_cells is None:
        union = sorted({int(cell) for product in maps for cell in product.result.cell_indices})
        if not union:
            raise FleetWindowsError("Products contain no recorded map cells; provide an explicit region denominator.")
        region_cells = tuple(union)
        denominator_cells = tuple(union)
        denominator_source = "recorded_product_cell_union"
    else:
        region_cells = requested_region or requested_denominator
        denominator_cells = requested_denominator or requested_region
        assert region_cells is not None and denominator_cells is not None
        denominator_source = "explicit_cell_indices"
    if not region_cells or not denominator_cells:
        raise FleetWindowsError("Fleet area denominator must contain at least one cell.")
    if not set(region_cells).issubset(denominator_cells):
        raise FleetWindowsError(
            "region_cell_indices must be a subset of denominator_cell_indices; "
            "otherwise the reported area fraction could exceed one."
        )

    evidence_rows = tuple(_analysis_evidence(member.product_path, product, member) for member, product in zip(members, maps, strict=True))
    recorded_opportunity_members = tuple(
        row.member.member_id
        for row in evidence_rows
        if "collection_opportunities" in row.view_kinds
    )
    if recorded_opportunity_members and not allow_opportunity_products:
        raise FleetWindowsError(
            "Fleet rolling windows require recorded simulated_acquisitions; "
            f"opportunity products are not simultaneous looks ({list(recorded_opportunity_members)!r})."
        )
    opportunity_evidence = opportunity_evidence or bool(recorded_opportunity_members)
    epochs = [row.reference_epoch_jd_utc for row in evidence_rows]
    if any(epoch is None for epoch in epochs):
        raise FleetWindowsError("Fleet products require an absolute UTC reference epoch.")
    reference_epoch = float(epochs[0])
    if any(abs(float(epoch) - reference_epoch) > _EPOCH_TOLERANCE_DAYS for epoch in epochs[1:]):
        raise FleetWindowsError("Fleet products have different absolute UTC reference epochs; elapsed windows cannot be aligned.")

    by_id = {row.member.member_id: row for row in evidence_rows}
    unsupported_global = {
        row.member.member_id: tuple(sorted(set(variant_record.required_metrics) - set(row.metric_names)))
        for row in evidence_rows
        if set(variant_record.required_metrics) - set(row.metric_names)
    }
    subset_results: list[FleetSubsetResult] = []
    for subset in subsets:
        selected = tuple(by_id[member_id] for member_id in subset.member_ids)
        spacecraft: list[str] = []
        for row in selected:
            spacecraft.extend(row.spacecraft_ids)
        duplicate_spacecraft = len(spacecraft) != len(set(spacecraft))
        unsupported_members = tuple(member_id for member_id in subset.member_ids if member_id in unsupported_global)
        coverage_rows = tuple(
            _window_result(
                subset=subset,
                variant=variant_record,
                window=window,
                members=selected,
                region_cells=region_cells,
                denominator_cells=denominator_cells,
            )
            for window in window_records
        )
        if duplicate_spacecraft or unsupported_members:
            # Preserve the per-window availability records, but do not turn
            # them into a qualifying fleet result when evidence is unsafe.
            pass
        subset_results.append(
            _subset_result(
                subset,
                variant_record,
                window_records,
                coverage_rows,
                target_area_fraction=target_area,
                target_window_fraction=target_windows,
                duplicate_spacecraft=duplicate_spacecraft,
                unsupported_members=unsupported_members,
                opportunity_evidence=opportunity_evidence,
            )
        )
    qualifying = [item for item in subset_results if item.qualifies and not opportunity_evidence]
    smallest = min(qualifying, key=lambda item: (item.fleet_size, item.subset_id)) if qualifying else None
    if opportunity_evidence:
        status = "not_simultaneous_evidence"
    else:
        status = "qualifying" if smallest is not None else ("unsupported_evidence" if unsupported_global else "no_tested_fleet_qualifies")
    evidence = {
        "denominator_source": denominator_source,
        "same_collection_gate": True,
        "tested_subsets_only": True,
        "simultaneous_spotlight_claim": False,
        "opportunity_products_allowed": bool(opportunity_evidence and allow_opportunity_products),
        "full_window_required": True,
        "member_epochs_bound": True,
        "unsupported_members": {key: list(value) for key, value in unsupported_global.items()},
        "member_source_runs": {row.member.member_id: row.source_run_id for row in evidence_rows},
        "member_spacecraft_ids": {row.member.member_id: list(row.spacecraft_ids) for row in evidence_rows},
    }
    return FleetWindowsReport(
        variant=variant_record,
        order=order,
        windows=window_records,
        members=members,
        tested_subsets=subsets,
        subset_results=tuple(subset_results),
        region_cell_indices=region_cells,
        denominator_cell_indices=denominator_cells,
        denominator_area_km2=len(denominator_cells) * WGS84_SURFACE_AREA_KM2 / healpix_npix(order),
        reference_epoch_jd_utc=reference_epoch,
        target_area_fraction=target_area,
        target_window_fraction=target_windows,
        status=status,
        smallest_tested_qualifying_fleet=smallest,
        evidence=evidence,
    )


def analyze_fleet_variants(
    products: Mapping[str, str | Path] | Iterable[FleetProduct | Mapping[str, Any]],
    tested_subsets: Iterable[FleetSubset | Mapping[str, Any]],
    windows: Iterable[FleetWindow | Mapping[str, Any]],
    variants: Iterable[FleetVariant | Mapping[str, Any]],
    **kwargs: Any,
) -> tuple[FleetWindowsReport, ...]:
    """Evaluate explicitly named geometry/aperture/quality evidence variants."""

    records = tuple(value if isinstance(value, FleetVariant) else FleetVariant.from_mapping(value) for value in variants)
    if not records:
        raise FleetWindowsError("At least one fleet variant is required.")
    if len({item.variant_id for item in records}) != len(records):
        raise FleetWindowsError("Fleet variant IDs must be unique.")
    # Callers commonly pass generators from a query or review-store adapter.
    # Each variant must see the same immutable tested subset and window set;
    # do not consume those iterators during the first variant.
    if not isinstance(products, Mapping):
        products = tuple(products)
    tested_subsets = tuple(tested_subsets)
    windows = tuple(windows)
    return tuple(
        analyze_fleet_windows(products, tested_subsets, windows, variant=variant, **kwargs)
        for variant in records
    )


__all__ = [
    "FLEET_WINDOWS_CONTRACT",
    "FleetProduct",
    "FleetSubset",
    "FleetVariant",
    "FleetWindow",
    "FleetWindowCoverage",
    "FleetSubsetResult",
    "FleetWindowsReport",
    "FleetWindowsError",
    "analyze_fleet_windows",
    "analyze_fleet_variants",
    "rolling_windows",
]
