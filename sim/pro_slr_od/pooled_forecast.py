"""Exact opt-in pooled SLR conditional-GLS forecast.

This is the production owner for the v1.6 frozen SLR covariance replay.  It
keeps the legacy sequential ``run_pro_slr_od`` contract untouched.  A caller
provides a normalized :class:`~sim.pro_slr_od.core.ProSlrOdProblem`, a frozen
six-component :class:`~sim.pro_slr_od.covariance_calibration.SlrPooledCovariance`,
and the pinned gravity/EOP resources.  The endpoint then:

* parses and media-binds the CRD normal points;
* masks all reserved and holdout ranges before the OGP seed fit;
* aligns that seed to the HPOP-like station frame;
* builds the same numerical force and measurement model used by the v1.6
  qualification;
* forms full process, excess-sampling, station, session, and station-coordinate
  matrices, including their cross-time terms; and
* performs one joint conditional GLS forecast and score.

No ``validation`` package is imported at runtime.  The endpoint is opt-in and
does not alter the default legacy solver or its artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_solve

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    spherical_harmonics_plugin,
    srp_plugin,
    third_body_moon_plugin,
    third_body_sun_plugin,
)
from sim.dynamics.orbit.spherical_harmonics import load_hpop_ggm03_terms
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.forecast_verification import joint_innovation_covariance, score_correlated_innovations
from sim.estimation.sequential_od import SequentialODConfig
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend, orbit_binary_identity, stage_receipt
from sim.pro_slr_od import core as owner
from sim.pro_slr_od.covariance_calibration import COMPONENT_NAMES, SlrPooledCovariance
from sim.pro_slr_od.media import attach_slr_media_inputs
from sim.pro_slr_od.timing import bind_precise_slr_epochs, require_single_utc_offset
from sim.slr_tracking import C_LIGHT_KM_S, _normal_point_midnight, slr_station_rotation
from sim.utils.io import SafeReadError, read_regular_file_nofollow

if TYPE_CHECKING:
    from sim.estimation.tracking_measurements import TrackingMeasurementModel

POOLED_FORECAST_SCHEMA = "oel.pro_slr_od_pooled_forecast.v1"
POOLED_SCORE_SCHEMA = "oel.pro_slr_od_pooled_score.v1"
POOLED_MANIFEST_SCHEMA = "oel.pro_slr_od_pooled_manifest.v1"
MAX_CRD_BYTES = 64 * 1024 * 1024

# This is the frozen v1.6 Earth SLR force model.  The degree/order is exposed
# as an explicit call argument for replay and bounded sensitivity work, while
# the default is the production qualification value.
POOLED_MODEL = {
    "method": "joint_conditional_gls_slr_forecast",
    "integrator": "rk4",
    "step_s": 15.0,
    "gravity": "GGM03C",
    "degree": 8,
    "order": 8,
    "reference_radius_km": 6378.1363,
    "mu_km3_s2": EARTH_MU_KM3_S2,
    "frame_model": "hpop_like",
    "eop_extrapolation": "error",
    "ephemeris_mode": "analytic_enhanced",
    "sun": True,
    "moon": True,
    "srp": True,
    "mass_kg": 406.965,
    "area_m2": 0.2827433388230814,
    "cr": 1.13,
    "srp_shadow_model": "conical",
}


class PooledSlrOdError(ValueError):
    """Raised when an exact pooled SLR forecast cannot be materialized."""


# ILRS and catalog IDs must agree independently with the CRD and TLE.
_TARGET_IDS = {"LAGEOS-1": ("7603901", "08820"), "LAGEOS-2": ("9207002", "22195"), "LARES-1": ("1200601", "38077")}
_PROPERTIES = ("mass_kg", "area_m2", "cr")


def _force_properties(problem, properties):
    if problem.object_id not in _TARGET_IDS:
        raise PooledSlrOdError("unsupported pooled SLR target")
    _, catalog = _TARGET_IDS[problem.object_id]
    if any(line[2:7] != catalog for line in (problem.tle_line1, problem.tle_line2)):
        raise PooledSlrOdError("TLE catalog identity differs from the pooled target")
    if properties is None and problem.object_id == "LAGEOS-1":
        return {k: POOLED_MODEL[k] for k in _PROPERTIES}
    if not isinstance(properties, Mapping) or set(properties) != set(_PROPERTIES):
        raise PooledSlrOdError("supply target_properties with mass_kg, area_m2 and cr")
    if any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in properties.values()):
        raise PooledSlrOdError("target properties must be finite and positive")
    return {key: float(properties[key]) for key in _PROPERTIES}


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(read_regular_file_nofollow(path, min_bytes=1, max_bytes=128 * 1024 * 1024))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        content = read_regular_file_nofollow(path, min_bytes=1, max_bytes=128 * 1024 * 1024)
        value = json.loads(
            content.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token))
        )
    except (SafeReadError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PooledSlrOdError(f"Could not safely read pooled SLR artifact {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise PooledSlrOdError(f"Pooled SLR artifact {path.name} must contain an object.")
    return value


def _verify_manifest(root: Path, manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Verify the complete retained packet before opening any model inputs."""
    required = {
        "schema_version",
        "status",
        "problem_sha256",
        "calibration_digest",
        "forecast_sha256",
        "score_sha256",
        "files",
    }
    if (
        set(manifest) != required
        or manifest.get("schema_version") != POOLED_MANIFEST_SCHEMA
        or manifest.get("status") != "complete"
    ):
        raise PooledSlrOdError("pooled SLR manifest schema is invalid")
    listed = manifest.get("files")
    if not isinstance(listed, list) or not listed:
        raise PooledSlrOdError("pooled SLR manifest files must be a non-empty list")
    verified: dict[str, dict[str, Any]] = {}
    for item in listed:
        if not isinstance(item, Mapping) or set(item) != {"path", "bytes", "sha256"}:
            raise PooledSlrOdError("pooled SLR manifest file receipt is invalid")
        name = item["path"]
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or name != Path(name).as_posix()
        ):
            raise PooledSlrOdError("pooled SLR manifest contains an unsafe path")
        if name in verified:
            raise PooledSlrOdError("pooled SLR manifest contains a duplicate path")
        size = item["bytes"]
        digest = item["sha256"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise PooledSlrOdError(f"pooled SLR manifest size is invalid for {name}")
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise PooledSlrOdError(f"pooled SLR manifest digest is invalid for {name}")
        path = root / name
        if path.is_symlink():
            raise PooledSlrOdError(f"pooled SLR artifact is a symlink: {name}")
        try:
            content = read_regular_file_nofollow(path, max_bytes=128 * 1024 * 1024)
        except SafeReadError as exc:
            raise PooledSlrOdError(f"could not read pooled SLR artifact {name}: {exc}") from exc
        if len(content) != size or _sha256_bytes(content) != digest:
            raise PooledSlrOdError(f"pooled SLR artifact receipt mismatch for {name}")
        verified[name] = dict(item)
    all_paths = list(root.rglob("*"))
    if any(path.is_symlink() for path in all_paths):
        raise PooledSlrOdError("pooled SLR evidence contains an unexpected symlink")
    actual = {
        path.relative_to(root).as_posix()
        for path in all_paths
        if path.is_file() and path.name != "pooled_manifest.json"
    }
    if set(verified) != actual:
        raise PooledSlrOdError("pooled SLR artifact inventory is incomplete or unexpected")
    for name in (
        "pooled_normalized_problem.json",
        "pooled_calibration.json",
        "pooled_forecast.json",
        "pooled_score.json",
        "gravity.txt",
        "earth_orientation.txt",
    ):
        if name not in verified:
            raise PooledSlrOdError(f"pooled SLR packet is missing {name}")
    if verified["pooled_forecast.json"]["sha256"] != manifest["forecast_sha256"]:
        raise PooledSlrOdError("pooled SLR forecast digest does not match manifest")
    if verified["pooled_score.json"]["sha256"] != manifest["score_sha256"]:
        raise PooledSlrOdError("pooled SLR score digest does not match manifest")
    return verified


def _enforce_training_boundary(rows: Sequence[Mapping[str, Any]], calibration: SlrPooledCovariance) -> dict[str, Any]:
    cutoff = max(date.fromisoformat(day) for day in calibration.training_days)
    observed = []
    for row in rows:
        # Subtract UTC midnight before adding the fine tag. Adding it
        # directly to an absolute JD can round a training point into tomorrow.
        jd = float(row["time_jd_utc"])
        midnight = math.floor(jd - 0.5) + 0.5
        seconds = (jd - midnight) * 86400.0 + float(row.get("epoch_offset_s", 0.0))
        observed.append(julian_date_to_datetime(midnight + math.floor(seconds / 86400.0)).date())
    earliest = min(observed)
    if earliest <= cutoff:
        raise PooledSlrOdError(
            f"pooled SLR observations begin on {earliest.isoformat()}, not after frozen training cutoff {cutoff.isoformat()}"
        )
    return {
        "passed": True,
        "training_cutoff_date": cutoff.isoformat(),
        "earliest_observation_date": earliest.isoformat(),
        "latest_observation_date": max(observed).isoformat(),
    }


def candidate_engine(root: Path, model: Mapping[str, Any], epoch_jd: float, *, numeric_backend: str = "rust") -> tuple:
    """Construct the pinned OEL numerical force environment.

    This is deliberately a small production owner of the force-model setup;
    it imports no private validation code.  The caller replaces the parsed
    gravity terms with the exact bounded-degree asset used in the equations.
    """
    eop = str(root / "earth_orientation.txt")
    environment = {
        "jd_utc_start": float(epoch_jd),
        "ephemeris_mode": model["ephemeris_mode"],
        "spherical_harmonics_terms": [
            asdict(term)
            for term in load_hpop_ggm03_terms(
                root / "gravity.txt", max_degree=int(model["degree"]), max_order=int(model["order"])
            )
        ],
        "spherical_harmonics_reference_radius_km": float(model["reference_radius_km"]),
        "spherical_harmonics_frame_model": model["frame_model"],
        "spherical_harmonics_eop_path": eop,
        "eop_extrapolation": model["eop_extrapolation"],
        "srp_shadow_model": model["srp_shadow_model"],
    }
    prop = OrbitPropagator(
        integrator=model["integrator"],
        numeric_backend=normalize_numeric_backend(numeric_backend),
        plugins=[spherical_harmonics_plugin, third_body_moon_plugin, third_body_sun_plugin, srp_plugin],
    )
    context = OrbitContext(
        mu_km3_s2=float(model["mu_km3_s2"]),
        mass_kg=float(model["mass_kg"]),
        area_m2=float(model["area_m2"]),
        cr=float(model["cr"]),
    )
    return prop, context, SequentialODConfig(integration_substep_s=float(model["step_s"])), environment


def _seed(problem: Any, rows: Sequence[Mapping[str, Any]], output: Path) -> np.ndarray:
    template = owner.parse_tle_lines(
        problem.tle_line1, problem.tle_line2, require_checksum=problem.tle_require_checksum
    )
    batch = owner.fit_ogp_mean_elements_to_slr_normal_points(
        rows,
        template_elements=template,
        object_id=problem.object_id,
        output_dir=output / "batch",
        fit_duration_s=problem.fit_duration_s,
        holdout_duration_s=problem.validation_duration_s + problem.holdout_duration_s,
        estimate_station_biases=problem.estimate_station_biases,
        station_bias_prior_sigma_km=problem.station_bias_prior_sigma_km,
        max_nfev=problem.batch_max_nfev,
        robust_loss=problem.robust_loss,
        robust_f_scale=problem.robust_f_scale,
        sigma_clip_threshold=problem.sigma_clip_threshold,
    )
    return np.asarray(batch["estimated_state_at_first_observation_eci_km_km_s"], dtype=float)


def _station_gradient(model: TrackingMeasurementModel, row: Mapping[str, Any], state: np.ndarray) -> list[float]:
    # Differentiate both light-time legs and elevation-dependent optical
    # correction in catalog coordinates.  These site errors are shared across
    # every pass from the same station and therefore create cross-time terms.
    site = np.array(row["station_metadata"]["ecef_km"])

    def predict_at(offset: np.ndarray) -> float:
        shifted = dict(row, station_metadata=dict(row["station_metadata"], ecef_km=site + offset))
        return float(model(shifted, state, with_jacobian=False)["predicted"][0])

    return [float((predict_at(offset) - predict_at(-offset)) / 0.002) for offset in 0.001 * np.eye(3)]


def _equations(
    problem: Any,
    rows: Sequence[Mapping[str, Any]],
    initial: np.ndarray,
    resources: Path,
    degree: int,
    excess_noise: np.ndarray,
    properties: Mapping[str, float],
    *,
    split_after: int | None = None,
    order: int | None = None,
    numeric_backend: str = "rust",
    observed: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the range model and optionally append the post-fit part of process covariance.

    The extra matrix is a subset of component zero. Never sum the two.
    The first independent increment starts at the last fitted epoch.
    """
    if split_after is not None and (type(split_after) is not int or not 0 < split_after < len(rows)):
        raise ValueError("split_after must leave both fit and forecast epochs")
    model = dict(POOLED_MODEL, **properties, degree=int(degree),
                 order=int(degree if order is None else order), step_s=problem.propagation_step_s)
    prop, context, _, environment = candidate_engine(
        resources, model, rows[0]["time_jd_utc"], numeric_backend=numeric_backend
    )
    environment["_parsed_spherical_harmonics_terms"] = load_hpop_ggm03_terms(
        resources / "gravity.txt", max_degree=int(degree), max_order=int(model["order"])
    )
    orbit = AugmentedONPDynamics(
        propagator=prop,
        context=context,
        environment=environment,
        parameters=(),
        step_s=problem.propagation_step_s,
        acceleration_spectral_density=problem.process_noise.spectral_density,
    )
    # The tracking package itself imports the SLR media owner.
    from sim.estimation.tracking_measurements import TrackingMeasurementModel

    measurement = TrackingMeasurementModel(
        orbit,
        slr_min_elevation_deg=3.0,
        frame_model="hpop_like",
        eop_path=str(resources / "earth_orientation.txt"),
    )
    state = np.asarray(initial, dtype=float).copy()
    time_s = 0.0
    transitions: list[np.ndarray] = []
    process_covariances: list[np.ndarray] = []
    hs: list[np.ndarray] = []
    designs: list[np.ndarray] = []
    nominal: list[float] = []
    site_partials: list[list[float]] = []
    phi = np.eye(6)
    for row in rows:
        state, transition, process = orbit.predict(state, time_s, float(row["time_s"]) - time_s)
        if observed is not None and orbit.last_numeric_path:
            observed.add(orbit.last_numeric_path)
        time_s = float(row["time_s"])
        transitions.append(np.asarray(transition, dtype=float))
        process_covariances.append(np.asarray(process, dtype=float))
        evaluated = measurement(row, state)
        jacobian = np.asarray(evaluated["jacobian"], dtype=float)
        hs.append(jacobian)
        nominal.append(float(evaluated["predicted"][0]))
        site_partials.append(_station_gradient(measurement, row, state))
        phi = transition @ phi
        designs.append((jacobian @ phi)[0])
    count = len(rows)
    process = joint_innovation_covariance(
        np.zeros((6, 6)), transitions, process_covariances, hs, np.zeros((count, count))
    )
    stations = np.asarray([row["station_id"] for row in rows])
    sessions = np.asarray([str(row["measurement_id"]).rsplit(":", 1)[0] for row in rows])
    gradients = np.asarray(site_partials, dtype=float)
    components = np.stack(
        [
            process,
            excess_noise,
            1e-6 * (stations[:, None] == stations[None, :]),
            1e-6 * (sessions[:, None] == sessions[None, :]),
            1e-6 * (stations[:, None] == stations[None, :]) * (gradients @ gradients.T),
        ]
    )
    if split_after is not None:
        future = np.zeros_like(process)
        tail = slice(split_after, None)
        future[tail, tail] = joint_innovation_covariance(
            np.zeros((6, 6)), transitions[tail], process_covariances[tail], hs[tail], future[tail, tail]
        )
        components = np.concatenate((components, future[None]))
    return np.asarray(nominal), np.asarray(designs), components


def _condition(
    design: np.ndarray, covariance: np.ndarray, residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional GLS mean correction and full forecast covariance."""
    count = len(residual)
    lower = np.linalg.cholesky(covariance[:count, :count])
    whitened_design = np.linalg.solve(lower, design[:count])
    q, r = np.linalg.qr(whitened_design, mode="reduced")
    delta = np.linalg.solve(r, q.T @ np.linalg.solve(lower, residual))
    gain = cho_solve((lower, True), covariance[:count, count:]).T
    conditional_design = design[count:] - gain @ design[:count]
    correction = conditional_design @ delta + gain @ residual
    state_uncertainty = np.linalg.solve(r.T, conditional_design.T).T
    forecast_covariance = (
        covariance[count:, count:] - gain @ covariance[:count, count:] + state_uncertainty @ state_uncertainty.T
    )
    return delta, correction, (forecast_covariance + forecast_covariance.T) / 2.0


def _ranges(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([0.5 * C_LIGHT_KM_S * float(row["observed_time_of_flight_s"]) for row in rows], dtype=float)


def _sampling(rows: Sequence[Mapping[str, Any]], fit_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact fixed and sampling matrices used by the qualification."""
    from sim.pro_slr_od.measurement_noise import SlrSessionNoise

    fixed = SlrSessionNoise(0.001, 0.0).covariance_km2(rows)
    sampling = np.diag(fixed) - 1e-12
    seen = {row["station_id"] for row in rows[:fit_count]}
    factor = np.asarray(
        [1.0 if row["station_id"] in seen else int(row["raw_range_count"]) for row in rows], dtype=float
    )
    return fixed, np.diag(sampling * factor * 1e6)


def scale_forecast_process(total, future, multiplier):
    """Scale only the independent post-cutoff covariance, preserving full cross-time terms."""
    from sim.estimation.covariance import validate_covariance

    if type(multiplier) not in (int, float) or not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("forecast process multiplier must be finite and nonnegative")
    matrix = np.asarray(total, dtype=float)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("expected nonempty forecast covariance")
    n = len(matrix)
    total = validate_covariance(matrix, n, name="forecast covariance")
    future = validate_covariance(np.asarray(future, dtype=float), n, name="future process")
    fixed = validate_covariance(total - future, n, name="retained forecast covariance")
    result = fixed + multiplier * future
    return validate_covariance(result, n, name="scaled forecast covariance")


def _forecast(
    problem: Any,
    rows: Sequence[Mapping[str, Any]],
    fit_count: int,
    initial: np.ndarray,
    resources: Path,
    degree: int,
    scales: Sequence[float],
    properties: Mapping[str, float],
    *,
    forecast_process_multiplier: float = 1.0,
    numeric_backend: str = "rust",
    observed: set[str] | None = None,
) -> dict[str, Any]:
    fit = _ranges(rows[:fit_count])
    pooled = np.asarray(scales, dtype=float)
    if pooled.shape != (6,) or np.any(~np.isfinite(pooled)) or np.any(pooled <= 0.0):
        raise PooledSlrOdError("pooled SLR covariance requires six positive finite scales")
    fixed, extra = _sampling(rows, fit_count)
    fixed = fixed * pooled[0]
    iterations: list[dict[str, Any]] = []
    current = np.asarray(initial, dtype=float).copy()
    for _ in range(8):
        correction_fields = {}
        if forecast_process_multiplier == 1.0:
            nominal, design, components = _equations(
                problem, rows, current, resources, degree, extra, properties,
                numeric_backend=numeric_backend, observed=observed,
            )
        else:
            nominal, design, split = _equations(
                problem, rows, current, resources, degree, extra, properties, split_after=fit_count,
                numeric_backend=numeric_backend, observed=observed,
            )
            components = split[:-1]
            future = pooled[1] * split[-1, fit_count:, fit_count:]
        np.savez(
            resources / "linearization.npz",
            design=design,
            nominal=nominal,
            components=components,
            fixed=fixed,
            fit=fit,
            initial=current,
        )
        residual = fit - nominal[:fit_count]
        theta = pooled[1:]
        covariance = fixed + np.einsum("i,ijk->jk", theta, components)
        delta, correction, forecast_covariance = _condition(design, covariance, residual)
        iterations.append(
            {
                "initial": current.tolist(),
                "delta": delta.tolist(),
                "variance_factors": theta.tolist(),
            }
        )
        if np.linalg.norm(delta[:3]) < 1e-4 and np.linalg.norm(delta[3:]) < 1e-7:
            if forecast_process_multiplier != 1.0:
                forecast_covariance = scale_forecast_process(forecast_covariance, future, forecast_process_multiplier)
                correction_fields = dict(
                    forecast_process_multiplier=float(forecast_process_multiplier),
                    nominal_future_process_km2=future.tolist(),
                    forecast_spectral_density=(
                        np.asarray(problem.process_noise.spectral_density) * pooled[1] * forecast_process_multiplier
                    ).tolist(),
                )
            np.linalg.cholesky(forecast_covariance)
            return {
                **correction_fields,
                "schema_version": POOLED_FORECAST_SCHEMA,
                "iterations": iterations,
                "range_km": (nominal[fit_count:] + correction).tolist(),
                "covariance_km2": forecast_covariance.tolist(),
                "white_floor_m": float(0.001 * np.sqrt(pooled[0])),
                "pooled_scales": pooled.tolist(),
                "pooled_component_names": list(COMPONENT_NAMES),
                "excess_sampling_variance_multiplier": float(theta[1] * 1e6),
                "unseen_stations": sorted(
                    {row["station_id"] for row in rows[fit_count:]} - {row["station_id"] for row in rows[:fit_count]}
                ),
                "session_sigma_m": float(np.sqrt(theta[3])),
                "coordinate_sigma_m": float(np.sqrt(theta[4])),
                "station_sigma_m": float(np.sqrt(theta[2])),
                "spectral_density": (np.asarray(problem.process_noise.spectral_density) * theta[0]).tolist(),
                "joint_covariance": True,
                "covariance_application": "joint_conditional_gls_v1",
            }
        current = current + delta
    raise PooledSlrOdError(f"joint pooled SLR linearization did not converge: {iterations}")


def _score(prediction: Mapping[str, Any], holdout: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(holdout)
    errors = _ranges(holdout) - np.asarray(prediction["range_km"], dtype=float)[-count:]
    covariance = np.asarray(prediction["covariance_km2"], dtype=float)[-count:, -count:]
    score = score_correlated_innovations(
        errors,
        covariance,
        sample_ids=[row["measurement_id"] for row in holdout],
        arc_id="lageos1",
    )
    score.update(
        schema_version=POOLED_SCORE_SCHEMA,
        rms_m=float(np.sqrt(np.mean(errors**2)) * 1e3),
        predicted_rms_m=float(np.sqrt(np.mean(np.diag(covariance))) * 1e3),
        inside_one=int(np.sum(np.abs(errors) <= np.sqrt(np.diag(covariance)))),
        count=count,
    )
    return score


def _observations(problem: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with tempfile.TemporaryDirectory(prefix="oel-pooled-slr-crd-", dir=Path(tempfile.gettempdir()).resolve()) as temp:
        path = Path(temp) / "arc.crd"
        path.write_bytes(problem.crd_text.encode("utf-8"))
        packet = owner.parse_ilrs_crd_v2_normal_points(path)
    if packet["source_sha256"] != problem.crd_sha256:
        raise PooledSlrOdError("SLR source changed while preparing pooled forecast")
    adapted = owner.adapt_ilrs_crd_normal_points(
        packet,
        station_catalog=problem.station_catalog,
        sigma_floor_ps=problem.sigma_floor_ps,
    )
    if any(session["target"]["ilrs_id"] != _TARGET_IDS[problem.object_id][0] for session in packet["sessions"]):
        raise PooledSlrOdError("CRD target differs from pooled SLR target")
    if any(item["reason"] != "missing_station_metadata" for item in adapted["omitted_sessions"]):
        raise PooledSlrOdError("unexpected SLR normal-point omission")
    try:
        require_single_utc_offset(packet, rows=adapted["measurement_rows"])
    except ValueError as exc:
        raise PooledSlrOdError(str(exc)) from exc
    rows = attach_slr_media_inputs(adapted["measurement_rows"], packet)
    # The adapter orders scalar JD ties by station. Restore the exact source
    # order before selecting a propagation origin, including across midnight.
    if any(rows[i - 1]["time_jd_utc"] == rows[i]["time_jd_utc"] for i in range(1, len(rows))):
        def source_epoch(row):
            _, si, pi = row["measurement_id"].split(":")
            session = packet["sessions"][int(si)]
            seconds = float(session["normal_points"][int(pi)]["seconds_of_day"])
            return _normal_point_midnight(seconds, session), seconds

        rows.sort(key=source_epoch)
    rows, _ = bind_precise_slr_epochs(rows, [packet])
    for row in rows:
        row["kind"] = "slr"
        corrections = {
            name: {"status": "unmodeled"}
            for name in ("center_of_mass", "target_signature", "station_eccentricity", "instrument")
        }
        for key, flag in (
            ("troposphere", "tropospheric_refraction_applied"),
            ("center_of_mass", "center_of_mass_applied"),
        ):
            if row["correction_flags"].get(flag):
                corrections[key] = {"status": "applied", "source_sha256": packet["source_sha256"]}
            elif key == "troposphere":
                corrections[key] = {"status": "model", "source_sha256": packet["source_sha256"]}
        row["corrections"] = corrections
    return rows, adapted["omitted_sessions"]


def _mask_reserved(fit: Sequence[Mapping[str, Any]], reserved: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep future rows for timing/model geometry while hiding their ranges."""
    return [dict(row) for row in fit] + [
        dict(row, observed_time_of_flight_s=0.1, observed_two_way_range_km=0.05 * C_LIGHT_KM_S) for row in reserved
    ]


def _align_seed(initial: np.ndarray, rows: Sequence[Mapping[str, Any]], output: Path) -> np.ndarray:
    epoch = rows[0]["time_jd_utc"]
    simple = slr_station_rotation(0.0, epoch, frame_model="simple", eop_path=None)
    full = slr_station_rotation(
        0.0,
        epoch,
        frame_model="hpop_like",
        eop_path=str(output / "earth_orientation.txt"),
    )
    return (np.asarray(initial, dtype=float).reshape(2, 3) @ simple.T @ full).ravel()


def _partition(
    rows: Sequence[Mapping[str, Any]], problem: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fit, validation, holdout = owner._partition(rows, problem)
    if [row["measurement_id"] for row in fit + validation + holdout] != [row["measurement_id"] for row in rows]:
        raise PooledSlrOdError("pooled SLR partitions are not chronological")
    return fit, validation, holdout


def _materialize(
    problem: Any,
    calibration: SlrPooledCovariance,
    root: Path,
    *,
    degree: int,
    gravity_sha256: str,
    eop_sha256: str,
    target_properties: Mapping[str, float] | None,
    numeric_backend=DEFAULT_RUST,
    legacy=False,
) -> dict[str, Any]:
    selection = normalize_numeric_backend(numeric_backend)
    observed = set()
    properties = _force_properties(problem, target_properties)
    rows, omitted = _observations(problem)
    training_boundary = _enforce_training_boundary(rows, calibration)
    fit, validation, holdout = _partition(rows, problem)
    blind = _mask_reserved(fit, [*validation, *holdout])
    initial = _seed(problem, blind, root)
    aligned = _align_seed(initial, blind, root)
    if legacy:
        # Before the two-part station epoch, propagation used precise elapsed
        # times but the station rotation saw just the rounded Julian date.
        for row in blind:
            row.pop("epoch_offset_s", None)
    prediction = _forecast(
        problem,
        blind,
        len(fit),
        aligned,
        root,
        degree,
        calibration.scales,
        properties,
        forecast_process_multiplier=calibration.forecast_process_multiplier,
        numeric_backend=selection, observed=observed,
    )
    prediction.update(
        model={
            **POOLED_MODEL,
            **properties,
            "degree": int(degree),
            "order": int(degree),
            "step_s": problem.propagation_step_s,
        },
        omitted_sessions=omitted,
        crd_sha256=problem.crd_sha256,
        problem_sha256=_digest(problem.to_dict()),
        calibration_digest=calibration.digest,
        gravity_sha256=gravity_sha256,
        earth_orientation_sha256=eop_sha256,
        fit_count=len(fit),
        validation_count=len(validation),
        holdout_count=len(holdout),
        times_s=[float(row["time_s"]) for row in rows],
        station_ids=[str(row["station_id"]) for row in rows],
        measurement_ids=[str(row["measurement_id"]) for row in rows],
        fit_measurement_ids=[str(row["measurement_id"]) for row in fit],
        validation_measurement_ids=[str(row["measurement_id"]) for row in validation],
        holdout_measurement_ids=[str(row["measurement_id"]) for row in holdout],
        masked_future_ranges=True,
        aligned_seed=True,
        training_boundary=training_boundary,
        training_days=list(calibration.training_days),
        force_model=f"GGM03C_degree_{int(degree)}_hpop_like_analytic_enhanced_sun_moon_srp",
        equation_model={
            "force": {
                **{
                    key: value
                    for key, value in POOLED_MODEL.items()
                    if key not in {"method", "degree", "order", "step_s"}
                },
                **properties,
                "degree": int(degree),
                "order": int(degree),
                "step_s": float(problem.propagation_step_s),
                "numeric_backend": selection,
                **({} if legacy else {"numeric_stage": stage_receipt(
                    "pooled_slr.orbit", None if numeric_backend is DEFAULT_RUST else numeric_backend,
                    selection, observed, binding=sorted(observed) or None,
                    binary=orbit_binary_identity() if selection == "rust" else None,
                )}),
                "gravity_asset": "gravity.txt",
                "earth_orientation_asset": "earth_orientation.txt",
            },
            "measurement": {
                "owner": "sim.estimation.tracking_measurements.TrackingMeasurementModel",
                "slr_min_elevation_deg": 3.0,
                "frame_model": "hpop_like",
                "media_owner": "sim.pro_slr_od.media.attach_slr_media_inputs",
                **({} if legacy else {"station_epoch": "jd_plus_seconds.v1"}),
                "precise_epoch_owner": "sim.pro_slr_od.timing.bind_precise_slr_epochs",
            },
            "covariance": {
                "application": "joint_conditional_gls_v1",
                "component_names": list(COMPONENT_NAMES),
                "cross_time_terms": True,
                "future_masked_before_seed": True,
            },
        },
        claim_posture={
            "joint_covariance_replay": True,
            "calibrated_covariance": "frozen_measurement_forecast_only",
            "geodetic_orbit": False,
            "operational_use": False,
        },
    )
    _write_json(root / "pooled_normalized_problem.json", problem.to_dict())
    _write_json(root / "pooled_calibration.json", calibration.to_mapping())
    _write_json(root / "pooled_forecast.json", prediction)
    score = _score(prediction, holdout)
    score["forecast_sha256"] = _sha256_file(root / "pooled_forecast.json")
    score["problem_sha256"] = prediction["problem_sha256"]
    score["calibration_digest"] = calibration.digest
    score["holdout_measurement_ids"] = [str(row["measurement_id"]) for row in holdout]
    _write_json(root / "pooled_score.json", score)
    return {
        "status": "complete",
        "forecast": prediction,
        "score": score,
        "counts": {"total": len(rows), "fit": len(fit), "validation": len(validation), "holdout": len(holdout)},
        "problem_sha256": prediction["problem_sha256"],
        "calibration_digest": calibration.digest,
    }


def run_pooled_slr_forecast(
    value: Any,
    calibration: SlrPooledCovariance | Mapping[str, Any],
    output_dir: str | Path,
    *,
    gravity_path: str | Path,
    earth_orientation_path: str | Path,
    degree: int = 8,
    target_properties: Mapping[str, float] | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> dict[str, Any]:
    """Run the exact pooled forecast into a new evidence directory.

    ``gravity_path`` and ``earth_orientation_path`` are copied into the
    evidence root before any model evaluation.  They are therefore the exact
    bytes used by both the initial frame alignment and the force model.
    """
    problem = value if isinstance(value, owner.ProSlrOdProblem) else owner.ProSlrOdProblem.from_mapping(value)
    frozen = (
        calibration if isinstance(calibration, SlrPooledCovariance) else SlrPooledCovariance.from_mapping(calibration)
    )
    if type(degree) is not int or degree not in (8, 20):
        raise PooledSlrOdError("pooled SLR degree must be 8 or 20")
    destination = Path(output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise PooledSlrOdError("pooled SLR output_dir must be a new non-symlink path")
    gravity = Path(gravity_path).expanduser().absolute()
    eop = Path(earth_orientation_path).expanduser().absolute()
    try:
        gravity_bytes = read_regular_file_nofollow(gravity, min_bytes=1, max_bytes=8 * 1024 * 1024)
        eop_bytes = read_regular_file_nofollow(eop, min_bytes=1, max_bytes=64 * 1024 * 1024)
    except SafeReadError as exc:
        raise PooledSlrOdError(f"Could not safely read pooled SLR resource: {exc}") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent))
    try:
        (temporary / "gravity.txt").write_bytes(gravity_bytes)
        (temporary / "earth_orientation.txt").write_bytes(eop_bytes)
        result = _materialize(
            problem,
            frozen,
            temporary,
            degree=int(degree),
            numeric_backend=numeric_backend,
            target_properties=target_properties,
            gravity_sha256=_sha256_bytes(gravity_bytes),
            eop_sha256=_sha256_bytes(eop_bytes),
        )
        files = []
        for path in sorted(item for item in temporary.rglob("*") if item.is_file()):
            if path.name == "pooled_manifest.json":
                continue
            data = path.read_bytes()
            files.append(
                {"path": path.relative_to(temporary).as_posix(), "bytes": len(data), "sha256": _sha256_bytes(data)}
            )
        manifest = {
            "schema_version": POOLED_MANIFEST_SCHEMA,
            "status": "complete",
            "problem_sha256": result["problem_sha256"],
            "calibration_digest": result["calibration_digest"],
            "forecast_sha256": _sha256_file(temporary / "pooled_forecast.json"),
            "score_sha256": _sha256_file(temporary / "pooled_score.json"),
            "files": files,
        }
        _write_json(temporary / "pooled_manifest.json", manifest)
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        **result,
        "output_dir": str(destination),
        "manifest": str(destination / "pooled_manifest.json"),
    }


def _replay_backend(forecast):
    mismatch = "pooled SLR numerical implementation differs from forecast"
    equation = forecast.get("equation_model")
    if not isinstance(equation, Mapping):
        raise PooledSlrOdError(mismatch)
    force, measurement = equation.get("force"), equation.get("measurement")
    if not isinstance(force, Mapping) or not isinstance(measurement, Mapping):
        raise PooledSlrOdError(mismatch)
    selected = force.get("numeric_backend")
    if "numeric_stage" not in force and "station_epoch" not in measurement and selected == "python":
        return selected, True
    stage = force.get("numeric_stage")
    if (
        not isinstance(stage, Mapping)
        or selected not in ("rust", "python")
        or measurement.get("station_epoch") != "jd_plus_seconds.v1"
        or stage.get("stage") != "pooled_slr.orbit"
        or stage.get("normalized") != selected
        or "requested" not in stage
        or stage.get("omitted") is not (stage["requested"] is None)
        or (selected == "rust" and stage.get("binary") != orbit_binary_identity())
    ):
        raise PooledSlrOdError(mismatch)
    requested = stage["requested"]
    if requested is not None and not isinstance(requested, str):
        raise PooledSlrOdError(mismatch)
    if ("rust" if requested is None else requested.strip().lower()) != selected:
        raise PooledSlrOdError(mismatch)
    return (DEFAULT_RUST if stage["omitted"] else requested), False


def replay_pooled_slr_forecast(output_dir: str | Path) -> dict[str, Any]:
    """Re-run a retained packet and require exact JSON forecast/score replay."""
    root = Path(output_dir).expanduser().absolute()
    manifest = _read_json(root / "pooled_manifest.json")
    _verify_manifest(root, manifest)
    normalized = _read_json(root / "pooled_normalized_problem.json")
    problem = owner.ProSlrOdProblem.from_mapping(normalized)
    if _digest(problem.to_dict()) != manifest["problem_sha256"]:
        raise PooledSlrOdError("pooled SLR normalized problem digest differs from manifest")
    if _sha256_bytes(problem.crd_text.encode("utf-8")) != problem.crd_sha256:
        raise PooledSlrOdError("pooled SLR packet does not self-contain the declared CRD bytes")
    calibration = SlrPooledCovariance.from_mapping(_read_json(root / "pooled_calibration.json"))
    if calibration.digest != manifest["calibration_digest"]:
        raise PooledSlrOdError("pooled SLR calibration digest differs from manifest")
    forecast = _read_json(root / "pooled_forecast.json")
    if (
        forecast.get("problem_sha256") != manifest["problem_sha256"]
        or forecast.get("calibration_digest") != manifest["calibration_digest"]
    ):
        raise PooledSlrOdError("pooled SLR forecast provenance differs from manifest")
    if (
        forecast.get("joint_covariance") is not True
        or forecast.get("covariance_application") != "joint_conditional_gls_v1"
    ):
        raise PooledSlrOdError("pooled SLR forecast is not an exact joint-covariance replay")
    numeric_backend, legacy = _replay_backend(forecast)
    model = forecast.get("model")
    if (
        not isinstance(model, Mapping)
        or model.get("gravity") != POOLED_MODEL["gravity"]
        or model.get("frame_model") != POOLED_MODEL["frame_model"]
        or model.get("ephemeris_mode") != POOLED_MODEL["ephemeris_mode"]
    ):
        raise PooledSlrOdError("pooled SLR forecast force metadata is not the frozen equation model")
    if type(model.get("degree")) is not int or model["degree"] not in (8, 20) or not set(_PROPERTIES).issubset(model):
        raise PooledSlrOdError("invalid pooled SLR force metadata")
    with tempfile.TemporaryDirectory(
        prefix="oel-pooled-slr-replay-", dir=Path(tempfile.gettempdir()).resolve()
    ) as temp:
        replay_root = Path(temp)
        for name in ("gravity.txt", "earth_orientation.txt"):
            data = read_regular_file_nofollow(root / name, min_bytes=1, max_bytes=64 * 1024 * 1024)
            (replay_root / name).write_bytes(data)
        result = _materialize(
            problem,
            calibration,
            replay_root,
            degree=int(model["degree"]),
            numeric_backend=numeric_backend, legacy=legacy,
            target_properties={key: model[key] for key in _PROPERTIES},
            gravity_sha256=_sha256_file(replay_root / "gravity.txt"),
            eop_sha256=_sha256_file(replay_root / "earth_orientation.txt"),
        )
        score = _read_json(root / "pooled_score.json")
        if result["forecast"] != forecast or result["score"] != score:
            raise PooledSlrOdError("exact pooled SLR forecast or score replay differs")
    return {
        "status": "verified",
        "problem_sha256": manifest["problem_sha256"],
        "calibration_digest": manifest["calibration_digest"],
        "forecast_sha256": manifest["forecast_sha256"],
        "score_sha256": manifest["score_sha256"],
    }


__all__ = [
    "POOLED_FORECAST_SCHEMA",
    "POOLED_MANIFEST_SCHEMA",
    "POOLED_MODEL",
    "POOLED_SCORE_SCHEMA",
    "PooledSlrOdError",
    "candidate_engine",
    "replay_pooled_slr_forecast",
    "run_pooled_slr_forecast",
]
