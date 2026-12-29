"""Opt-in precision SLR fitting for supported Earth laser targets.

This module is the product-facing owner for the precision ranging fit used by
the v1.6 studies.  It composes the existing CRD adapter, ONP force setup,
light-time and optical-media owners, station-motion corrections, and the
fit-only session-noise estimator.  The legacy OGP/EKF SLR route and the
pooled forecast packet remain unchanged.

The fit is deliberately conditional on the supplied physical corrections and
force resources.  It does not infer a missing force model from holdout data,
silently rescale the covariance, or promote a range fit to a six-state
accuracy claim.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.estimation.forecast_verification import score_correlated_innovations
from sim.pro_slr_od import pooled_forecast as pooled
from sim.pro_slr_od.core import parse_ilrs_crd_v2_normal_points
from sim.pro_slr_od.measurement_noise import bind_session_noise_epochs
from sim.pro_slr_od.measurement_policy import require_complete_measurement_models
from sim.pro_slr_od.noise_estimation import estimate_session_noise
from sim.pro_slr_od.reflector import apply_center_of_mass, attach_reflector_wavelengths
from sim.pro_slr_od.station_displacement import apply_solid_earth_station_tides
from sim.pro_slr_od.station_loading import HarmonicStationLoading, apply_harmonic_station_loading
from sim.pro_slr_od.station_pole_tide import apply_station_pole_tides
from sim.pro_tracking_od.station_coordinates import apply_itrf2020_station_positions, validate_crd_station_identities
from sim.utils.io import read_regular_file_nofollow

SCHEMA = "oel.pro_slr_od_precision_fit.v1"
_TARGETS = {"LAGEOS-1", "LAGEOS-2", "LARES-1"}


def _sha(path: str | Path) -> str:
    return hashlib.sha256(read_regular_file_nofollow(Path(path), min_bytes=1, max_bytes=128 * 1024 * 1024)).hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class PrecisionSlrFitOptions:
    """Declared physical and stochastic options for one precision SLR fit."""

    degree: int = 20
    order: int = 20
    step_s: float = 15.0
    station_tide_system: str = "tide_free"
    apply_station_tides: bool = True
    apply_pole_tide: bool = False
    pole_model: str = "iers2018_secular"
    include_session_drift: bool = True
    process_scale: float = 1.0
    excess_sampling_scale: float = 1.0
    station_scale: float = 1.0
    session_scale: float = 1.0
    coordinate_scale: float = 1.0
    max_iterations: int = 8

    def __post_init__(self) -> None:
        if type(self.degree) is not int or not 2 <= self.degree <= 20:
            raise ValueError("precision SLR degree must be an integer in [2, 20]")
        if type(self.order) is not int or not 0 <= self.order <= self.degree:
            raise ValueError("precision SLR order must be an integer in [0, degree]")
        if type(self.step_s) not in (int, float) or not np.isfinite(self.step_s) or not 0.1 <= self.step_s <= 60:
            raise ValueError("precision SLR step_s must be finite and in [0.1, 60]")
        if self.station_tide_system not in {"tide_free", "mean_tide"}:
            raise ValueError("station_tide_system must be tide_free or mean_tide")
        if type(self.apply_station_tides) is not bool or type(self.apply_pole_tide) is not bool:
            raise ValueError("station tide switches must be boolean")
        if self.pole_model not in {"iers2018_secular", "iers2010_mean"}:
            raise ValueError("unsupported station pole model")
        for name in (
            "process_scale",
            "excess_sampling_scale",
            "station_scale",
            "session_scale",
            "coordinate_scale",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.max_iterations) is not int or not 1 <= self.max_iterations <= 32:
            raise ValueError("max_iterations must be an integer in [1, 32]")

    def identity(self) -> dict[str, Any]:
        return {"schema": SCHEMA, **asdict(self)}


def _correction_dispositions(rows: Sequence[Mapping[str, Any]], *, source_sha256: str) -> list[dict[str, Any]]:
    """Return explicit correction dispositions for TrackingMeasurementModel."""
    result = []
    required = ("troposphere", "center_of_mass", "target_signature", "station_eccentricity", "instrument")
    for row in rows:
        existing = copy.deepcopy(row.get("corrections", {}))
        flags = row["correction_flags"]
        disposition = {name: {"status": "unmodeled"} for name in required}
        if flags.get("tropospheric_refraction_applied"):
            disposition["troposphere"] = {"status": "applied", "source_sha256": source_sha256}
        else:
            disposition["troposphere"] = {"status": "model", "source_sha256": source_sha256}
        if flags.get("center_of_mass_applied"):
            disposition["center_of_mass"] = {"status": "applied", "source_sha256": source_sha256}
        for name in required:
            value = existing.get(name)
            if isinstance(value, Mapping):
                disposition[name].update(dict(value))
        result.append(disposition)
    return result


def _bind_noise_epochs(problem: Any, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Bind CRD H4 epochs to rows when the session-drift law is selected.

    The pooled observation adapter intentionally keeps the legacy forecast
    route free of session-noise metadata.  Precision fitting needs the
    source-owned H4 midpoint so a fitted drift term cannot use an inferred or
    forecast-dependent epoch.  Reparse the already retained CRD text here and
    verify its source identity before binding.
    """
    with tempfile.TemporaryDirectory(prefix="oel-precision-slr-crd-") as temp:
        path = Path(temp) / "arc.crd"
        path.write_bytes(problem.crd_text.encode("utf-8"))
        packet = parse_ilrs_crd_v2_normal_points(path)
    if packet["source_sha256"] != problem.crd_sha256:
        raise ValueError("SLR source changed while binding precision session epochs")
    return bind_session_noise_epochs(rows, [packet])


def prepare_precision_geodesy_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    packet: Mapping[str, Any],
    station_catalog: Mapping[str, Mapping[str, Any]],
    station_coordinates_path: str | Path,
    eop_path: str | Path,
    de440_path: str | Path | None = None,
    target_ilrs_id: str | None = None,
    center_of_mass_table: Any | None = None,
    station_loading: HarmonicStationLoading | None = None,
    station_tide_system: str = "tide_free",
    apply_station_tides: bool = True,
    apply_pole_tide: bool = False,
    pole_model: str = "iers2018_secular",
    apply_srp_tie: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare precision rows from source-bound ITRF and reflector assets.

    This is the shared geodetic setup for native precision SLR fits. The
    caller supplies the parsed CRD packet and governed station catalog so the
    function can verify station/pad/system identity before applying the
    ITRF2020 epoch position, monument-to-instrument tie, reflector wavelength
    and center-of-mass model. Station tides, loading and pole displacement are
    observation-epoch corrections; none is inferred from residuals.
    """
    values = copy.deepcopy(list(rows))
    if not values:
        raise ValueError("precision SLR geodesy requires observations")
    if not isinstance(packet, Mapping) or not isinstance(packet.get("sessions"), list):
        raise ValueError("precision SLR geodesy requires one parsed CRD packet")
    if not isinstance(station_catalog, Mapping) or not station_catalog:
        raise ValueError("precision SLR geodesy requires a non-empty station catalog")
    coordinates = Path(station_coordinates_path).expanduser().resolve()
    eop = Path(eop_path).expanduser().resolve()
    if coordinates.is_symlink() or not coordinates.is_file():
        raise ValueError("station coordinates must be a regular file")
    if eop.is_symlink() or not eop.is_file():
        raise ValueError("precision SLR requires a regular Earth orientation file")
    if de440_path is not None and (Path(de440_path).is_symlink() or not Path(de440_path).is_file()):
        raise ValueError("precision SLR DE440 path must be a regular file")
    source_sha = str(packet.get("source_sha256", ""))
    if len(source_sha) != 64:
        raise ValueError("precision SLR packet is missing its source digest")

    selected_sessions: dict[int, Mapping[str, Any]] = {}
    targets: set[str] = set()
    for row in values:
        if str(row.get("source_sha256")) != source_sha:
            raise ValueError("precision SLR row source differs from the CRD packet")
        try:
            _, session_index, point_index = str(row["measurement_id"]).split(":")
            session_number, point_number = int(session_index), int(point_index)
            session = packet["sessions"][session_number]
            point = session["normal_points"][point_number]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("precision SLR row does not identify a CRD normal point") from exc
        if (
            str(session["station"]["code"]).upper() != str(row["station_id"]).upper()
            or float(point["time_jd_utc"]) != float(row["time_jd_utc"])
            or str(session["target"]["ilrs_id"]) != str(row["target_metadata"]["ilrs_id"])
        ):
            raise ValueError("precision SLR row and CRD packet identities differ")
        selected_sessions[session_number] = session
        targets.add(str(row["target_metadata"]["ilrs_id"]))
    if len(targets) != 1 or (target_ilrs_id is not None and targets != {str(target_ilrs_id)}):
        raise ValueError("precision SLR rows must contain one declared target")
    try:
        validate_crd_station_identities({"sessions": list(selected_sessions.values())}, station_catalog)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("precision SLR station identity is not covered by the governed catalog") from exc

    values = apply_itrf2020_station_positions(
        values,
        station_catalog,
        read_regular_file_nofollow(coordinates, min_bytes=1, max_bytes=128 * 1024 * 1024),
        apply_srp_tie=apply_srp_tie,
    )
    if center_of_mass_table is not None:
        values = attach_reflector_wavelengths(values, [packet])
        values = apply_center_of_mass(values, table=center_of_mass_table)
    environment = {
        "ephemeris_mode": "de440" if de440_path else "analytic_enhanced",
        "jd_utc_start": float(values[0]["time_jd_utc"]),
    }
    if de440_path is not None:
        environment["de440_coeff_path"] = str(Path(de440_path).resolve())
    if apply_station_tides:
        values = apply_solid_earth_station_tides(
            values,
            environment=environment,
            eop_path=str(eop),
            tide_system=station_tide_system,
        )
    if station_loading is not None:
        from sim.dynamics.orbit.frames import _interp_eop

        tai_offsets = {
            float(
                _interp_eop(
                    float(row["time_jd_utc"]) - 2400000.5 + float(row.get("epoch_offset_s", 0.0)) / 86400.0,
                    str(eop),
                )[3]
            )
            for row in values
        }
        if len(tai_offsets) != 1:
            raise ValueError("precision SLR station loading requires one TAI-UTC offset for the arc")
        values = apply_harmonic_station_loading(values, model=station_loading, tai_utc_s=tai_offsets.pop())
    if apply_pole_tide:
        values = apply_station_pole_tides(values, eop_path=str(eop), pole_model=pole_model)
    bound_noise_epochs = ["slr_noise_session_reference" in row for row in values]
    if any(bound_noise_epochs) and not all(bound_noise_epochs):
        raise ValueError("precision SLR rows mix bound and unbound CRD session epochs")
    if not any(bound_noise_epochs):
        values = bind_session_noise_epochs(values, [packet])
    require_complete_measurement_models(values)
    return values, {
        "crd_sha256": source_sha,
        "station_catalog_sha256": _digest(station_catalog),
        "station_coordinates_sha256": _sha(coordinates),
        "earth_orientation_sha256": _sha(eop),
        "de440_sha256": None if de440_path is None else _sha(de440_path),
        "center_of_mass": None if center_of_mass_table is None else dict(center_of_mass_table.identity),
        "station_loading": None if station_loading is None else dict(station_loading.identity),
        "station_tides": {"applied": apply_station_tides, "tide_system": station_tide_system},
        "pole_tide": {"applied": apply_pole_tide, "model": pole_model if apply_pole_tide else None},
        "itrf": {"model": "ITRF2020-u2024_linear.v1", "srp_tie": apply_srp_tie},
        "row_count": len(values),
    }


def prepare_precision_rows(
    problem: Any,
    *,
    eop_path: str | Path,
    de440_path: str | Path | None = None,
    options: PrecisionSlrFitOptions | None = None,
    station_loading: HarmonicStationLoading | None = None,
    center_of_mass_offsets_km: Mapping[str, float] | None = None,
    source_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize one CRD arc and apply declared station/reflector policies.

    ``center_of_mass_offsets_km`` is a source-bound one-way-equivalent path
    correction keyed by station code.  A caller may use a target table to
    produce these values, but this function never invents a missing table.
    The optional source_sha256 identifies that table. Inline offsets without
    a source are bound to their canonical mapping independently of the CRD.
    """
    config = options or PrecisionSlrFitOptions()
    eop = Path(eop_path).expanduser().resolve()
    if not eop.is_file() or eop.is_symlink():
        raise ValueError("precision SLR requires a regular Earth orientation file")
    if de440_path is not None and (not Path(de440_path).is_file() or Path(de440_path).is_symlink()):
        raise ValueError("precision SLR DE440 path must be a regular file")
    if problem.object_id not in _TARGETS:
        raise ValueError("precision SLR supports LAGEOS-1, LAGEOS-2 and LARES-1")
    rows, omitted = pooled._observations(problem)
    environment = {
        "ephemeris_mode": "de440" if de440_path else "analytic_enhanced",
        "jd_utc_start": float(rows[0]["time_jd_utc"]),
    }
    if de440_path:
        environment["de440_coeff_path"] = str(Path(de440_path).resolve())
    if config.apply_station_tides:
        rows = apply_solid_earth_station_tides(
            rows,
            environment=environment,
            eop_path=str(eop),
            tide_system=config.station_tide_system,
        )
    if config.apply_pole_tide:
        rows = apply_station_pole_tides(rows, eop_path=str(eop), pole_model=config.pole_model)
    if station_loading is not None:
        from sim.dynamics.orbit.frames import _interp_eop

        _, _, _, tai_utc = _interp_eop(float(rows[0]["time_jd_utc"]) - 2400000.5, str(eop))
        rows = apply_harmonic_station_loading(rows, model=station_loading, tai_utc_s=tai_utc)
    # Lightweight callers may provide a row-only problem stub for policy
    # inspection.  A full ProSlrOdProblem always retains ``crd_text`` and
    # therefore receives the source-bound H4 epoch here.
    if config.include_session_drift and hasattr(problem, "crd_text"):
        rows = _bind_noise_epochs(problem, rows)
    offsets = {} if center_of_mass_offsets_km is None else dict(center_of_mass_offsets_km)
    offset_sha = source_sha256 or (_digest(offsets) if offsets else None)
    for row, correction in zip(rows, _correction_dispositions(rows, source_sha256=problem.crd_sha256), strict=True):
        station = str(row["station_id"])
        if station in offsets:
            value = offsets[station]
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError("center-of-mass offsets must be finite numbers")
            correction["center_of_mass"] = {
                "status": "model",
                "one_way_equivalent_km": float(value),
                "source_sha256": offset_sha,
                "model_version": "source_bound_center_of_mass.v1",
            }
        # Tides and loading displace the station. Preserve the separate
        # monument-to-instrument tie and its provenance, if supplied.
        row["corrections"] = correction
        row["precision_fit_policy"] = {
            "station_tide_system": config.station_tide_system,
            "station_tides": config.apply_station_tides,
            "pole_tide": config.apply_pole_tide,
            "pole_model": config.pole_model if config.apply_pole_tide else None,
            "center_of_mass": station in offsets,
        }
    require_complete_measurement_models(rows)
    return rows, {
        "crd_sha256": problem.crd_sha256,
        "earth_orientation_sha256": _sha(eop),
        "de440_sha256": None if de440_path is None else _sha(de440_path),
        "omitted_sessions": omitted,
        "row_count": len(rows),
        "policy": config.identity(),
    }


def _component_covariance(
    problem: Any,
    rows: Sequence[Mapping[str, Any]],
    components: np.ndarray,
    noise: Any,
    options: PrecisionSlrFitOptions,
) -> np.ndarray:
    if components.shape[0] != 5:
        raise ValueError("precision SLR equation owner returned five covariance components")
    values = (
        options.process_scale,
        options.excess_sampling_scale,
        options.station_scale,
        options.session_scale,
        options.coordinate_scale,
    )
    covariance = np.einsum("i,ijk->jk", values, components)
    covariance += noise.covariance_km2(rows)
    covariance = (covariance + covariance.T) * 0.5
    np.linalg.cholesky(covariance)
    return covariance


def fit_precision_slr_gls(
    problem: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    resources_dir: str | Path,
    options: PrecisionSlrFitOptions | None = None,
    initial_state_eci_km_km_s: Sequence[float] | None = None,
    target_properties: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Fit an SLR arc with nonlinear ONP relinearization and session REML.

    Reserved validation and holdout rows are retained for geometry and
    covariance construction, while their observed ranges are masked before
    the seed fit and every noise estimate.  The returned covariance includes
    fit/forecast cross terms and the fitted session-noise law.
    """
    config = options or PrecisionSlrFitOptions()
    values = list(rows)
    fit_problem = replace(problem, propagation_step_s=config.step_s)
    fit, validation, holdout = pooled._partition(values, fit_problem)
    if len(fit) < 8 or not holdout:
        raise ValueError("precision SLR fit requires at least eight fit rows and a holdout")
    root = Path(resources_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "gravity.txt").is_file() or not (root / "earth_orientation.txt").is_file():
        raise ValueError("resources_dir must contain gravity.txt and earth_orientation.txt")
    properties = pooled._force_properties(problem, target_properties)
    blind = pooled._mask_reserved(fit, [*validation, *holdout])
    if initial_state_eci_km_km_s is None:
        seed = pooled._seed(fit_problem, blind, root)
        initial = pooled._align_seed(seed, blind, root)
    else:
        initial = np.asarray(initial_state_eci_km_km_s, dtype=float)
        if initial.shape != (6,) or not np.all(np.isfinite(initial)):
            raise ValueError("initial_state_eci_km_km_s must contain six finite values")
    noise = None
    iterations = []
    current = initial.copy()
    for iteration in range(config.max_iterations):
        nominal, design, components = pooled._equations(
            fit_problem,
            blind,
            current,
            root,
            config.degree,
            pooled._sampling(blind, len(fit))[1],
            properties,
            order=config.order,
        )
        residual = pooled._ranges(fit) - nominal[: len(fit)]
        if noise is None:
            noise, noise_receipt = estimate_session_noise(
                fit,
                residual,
                design[: len(fit)],
                include_session_drift=config.include_session_drift,
            )
        covariance = _component_covariance(problem, blind, components, noise, config)
        delta, correction, forecast_covariance = pooled._condition(design, covariance, residual)
        iterations.append({"iteration": iteration, "delta": delta.tolist(), "noise": noise.policy()})
        current = current + delta
        if np.linalg.norm(delta[:3]) < 1.0e-4 and np.linalg.norm(delta[3:]) < 1.0e-7:
            predicted = nominal[len(fit) :] + correction
            holdout_covariance = forecast_covariance[-len(holdout) :, -len(holdout) :]
            errors = pooled._ranges(holdout) - predicted[-len(holdout) :]
            score = score_correlated_innovations(
                errors,
                holdout_covariance,
                sample_ids=[str(row["measurement_id"]) for row in holdout],
                arc_id=problem.object_id,
            )
            return {
                "schema": SCHEMA,
                "object_id": problem.object_id,
                "problem_sha256": _digest(problem.to_dict()),
                "model": {
                    **pooled.POOLED_MODEL,
                    **properties,
                    "degree": config.degree,
                    "order": config.order,
                    "step_s": config.step_s,
                },
                "options": config.identity(),
                "fit_count": len(fit),
                "validation_count": len(validation),
                "holdout_count": len(holdout),
                "measurement_ids": [str(row["measurement_id"]) for row in values],
                "fit_measurement_ids": [str(row["measurement_id"]) for row in fit],
                "validation_measurement_ids": [str(row["measurement_id"]) for row in validation],
                "holdout_measurement_ids": [str(row["measurement_id"]) for row in holdout],
                "initial_state_eci_km_km_s": initial.tolist(),
                "fitted_state_eci_km_km_s": current.tolist(),
                "session_noise": noise.policy(),
                "session_noise_receipt": noise_receipt,
                "iterations": iterations,
                "range_km": predicted.tolist(),
                "covariance_km2": forecast_covariance.tolist(),
                "score": score,
                "rms_m": float(np.sqrt(np.mean(errors**2)) * 1.0e3),
                "predicted_rms_m": float(np.sqrt(np.mean(np.diag(holdout_covariance))) * 1.0e3),
                "claim_boundary": {
                    "range_fit": True,
                    "six_state_accuracy": False,
                    "operational_default": False,
                    "covariance": "conditional_fit_and_measurement_model",
                },
            }
        # The next linearization is allowed to update the mean.  Noise remains
        # fit-only and is never estimated from validation or holdout rows.
    raise ValueError(f"precision SLR nonlinear GLS did not converge: {iterations}")


def write_precision_fit(result: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write one immutable JSON fit packet and return its path."""
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError("precision SLR output directory must be new")
    destination.mkdir(parents=True)
    payload = dict(result)
    payload["result_sha256"] = _digest(result)
    path = destination / "precision_fit.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_precision_fit(path: str | Path) -> dict[str, Any]:
    """Read and verify a precision fit packet without executing it."""
    source = Path(path).expanduser().resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    digest = value.pop("result_sha256", None)
    if not isinstance(digest, str) or digest != _digest(value):
        raise ValueError("precision SLR fit receipt digest mismatch")
    if value.get("schema") != SCHEMA:
        raise ValueError("precision SLR fit schema mismatch")
    return value


__all__ = [
    "SCHEMA",
    "PrecisionSlrFitOptions",
    "prepare_precision_geodesy_rows",
    "prepare_precision_rows",
    "fit_precision_slr_gls",
    "write_precision_fit",
    "read_precision_fit",
]
