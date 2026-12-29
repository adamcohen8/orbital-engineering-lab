"""Held-out optical orbit-recovery exercise and ambiguity accounting.

This module is deliberately a thin study owner around the checked-in
angles-only IOD implementation.  It owns the experiment partition, an
independent sky-direction generator for the public fixture, and the reporting
needed to distinguish a good fit from a globally enclosing prediction set.

The exercise never uses withheld observations in fitting or candidate ranking.
The local uncertainty region is a linearized information approximation.  It is
reported as such and is not a validated enclosure of the nonlinear admissible
set.
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.two_body import propagate_two_body_rk4
from sim.estimation.initial_orbit import run_angles_only_iod
from sim.estimation.partitioning import validate_selected_observations
from sim.optical_tracking import adapt_optical_ra_dec_observations, validate_optical_angle_packet

_ZERO_ACCELERATION = np.zeros(3, dtype=float)
_MAX_PROPAGATION_STEP_S = 30.0
_CHI2_95_2D = 5.991464547107982
_DEFAULT_EPOCH_JD_UTC = 2460000.5


def _propagate(state: Sequence[float], dt_s: float, *, mu_km3_s2: float = EARTH_MU_KM3_S2) -> np.ndarray:
    """Propagate a state with bounded RK4 steps, including negative offsets."""

    value = np.asarray(state, dtype=float).reshape(6).copy()
    if not np.all(np.isfinite(value)) or not np.isfinite(dt_s):
        raise ValueError("state and propagation interval must be finite")
    if not dt_s:
        return value
    count = max(1, int(math.ceil(abs(float(dt_s)) / _MAX_PROPAGATION_STEP_S)))
    step = float(dt_s) / count
    for _ in range(count):
        value = propagate_two_body_rk4(value, step, float(mu_km3_s2), _ZERO_ACCELERATION)
    return value


def _angles_from_vector(vector: Sequence[float]) -> tuple[float, float]:
    """Independent scalar RA/Dec conversion used only by the public generator."""

    value = np.asarray(vector, dtype=float).reshape(3)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("line of sight must be finite and nonzero")
    unit = value / norm
    return (
        float(np.rad2deg(np.arctan2(unit[1], unit[0])) % 360.0),
        float(np.rad2deg(np.arcsin(np.clip(unit[2], -1.0, 1.0)))),
    )


def _great_circle_separation_deg(first: Sequence[float], second: Sequence[float]) -> float:
    """Return angular separation for two RA/Dec pairs in degrees."""

    ra1, dec1 = np.deg2rad(np.asarray(first, dtype=float).reshape(2))
    ra2, dec2 = np.deg2rad(np.asarray(second, dtype=float).reshape(2))
    dot = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return float(np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0))))


def _coordinate_difference_deg(predicted: Sequence[float], observed: Sequence[float]) -> np.ndarray:
    """Return wrapped RA and ordinary Dec coordinate residuals."""

    p = np.asarray(predicted, dtype=float).reshape(2)
    o = np.asarray(observed, dtype=float).reshape(2)
    ra = (p[0] - o[0] + 180.0) % 360.0 - 180.0
    return np.array([ra, p[1] - o[1]], dtype=float)


def _candidate_prediction(candidate: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[float, float]:
    state = _propagate(
        candidate["state_eci_km_s"],
        float(row["time_s"]) - float(candidate["epoch_time_s"]),
    )
    return _angles_from_vector(state[:3] - np.asarray(row["observer_eci_km"], dtype=float))


def _information_covariance(
    candidate: Mapping[str, Any], fit_rows: Sequence[Mapping[str, Any]]
) -> np.ndarray | None:
    """Return local covariance only when all six directions are resolved."""
    from sim.estimation.arc_observability import analyze_arc_observability

    state = np.asarray(candidate["state_eci_km_s"], dtype=float)
    scales = np.array([1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3], dtype=float)
    whitened = []
    for row in fit_rows:
        local = np.zeros((2, 6), dtype=float)
        for column, scale in enumerate(scales):
            plus = state.copy()
            minus = state.copy()
            plus[column] += scale
            minus[column] -= scale
            p = np.asarray(
                _candidate_prediction(
                    {**candidate, "state_eci_km_s": plus.tolist()},
                    row,
                ),
                dtype=float,
            )
            m = np.asarray(
                _candidate_prediction(
                    {**candidate, "state_eci_km_s": minus.tolist()},
                    row,
                ),
                dtype=float,
            )
            local[:, column] = _coordinate_difference_deg(p, m) / (2.0 * scale)
        covariance = np.asarray(row["angular_covariance_deg2"], dtype=float)
        whitened.append(np.linalg.solve(np.linalg.cholesky(covariance), local))
    # Forming normal equations squares the condition number. A truncated
    # inverse then assigns zero variance to the discarded directions.
    report = analyze_arc_observability(
        np.vstack(whitened),
        ("x", "y", "z", "vx", "vy", "vz"),
        parameter_scales=scales,
    )
    return report.posterior_covariance


def _uncertainty_region(
    candidate: Mapping[str, Any], row: Mapping[str, Any], state_covariance: np.ndarray
) -> dict[str, Any]:
    state = np.asarray(candidate["state_eci_km_s"], dtype=float)
    scales = np.array([1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3], dtype=float)
    base = np.asarray(_candidate_prediction(candidate, row), dtype=float)
    jacobian = np.zeros((2, 6), dtype=float)
    for column, scale in enumerate(scales):
        plus = state.copy()
        minus = state.copy()
        plus[column] += scale
        minus[column] -= scale
        p = np.asarray(_candidate_prediction({**candidate, "state_eci_km_s": plus.tolist()}, row), dtype=float)
        m = np.asarray(_candidate_prediction({**candidate, "state_eci_km_s": minus.tolist()}, row), dtype=float)
        jacobian[:, column] = _coordinate_difference_deg(p, m) / (2.0 * scale)
    measurement_covariance = np.asarray(row["angular_covariance_deg2"], dtype=float)
    sky_covariance = jacobian @ state_covariance @ jacobian.T + measurement_covariance
    sky_covariance = 0.5 * (sky_covariance + sky_covariance.T)
    eigenvalues = np.linalg.eigvalsh(sky_covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    major = float(np.sqrt(_CHI2_95_2D * eigenvalues[-1]))
    minor = float(np.sqrt(_CHI2_95_2D * eigenvalues[0]))
    return {
        "measurement_id": str(row["measurement_id"]),
        "time_s": float(row["time_s"]),
        "center_ra_deg": float(base[0]),
        "center_dec_deg": float(base[1]),
        "covariance_deg2": sky_covariance.tolist(),
        "semi_major_95_deg": major,
        "semi_minor_95_deg": minor,
        "source": "linearized_fit_information_plus_declared_measurement_covariance",
        "enclosure_status": "not_validated",
    }


def _candidate_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Retain only fit-eligible, finite candidates, without using holdout scores."""

    candidates = []
    for item in result.get("hypotheses", []):
        fit = item.get("fit_metrics", {})
        if not item.get("eligible") or fit.get("status") != "evaluated":
            continue
        if not np.isfinite(float(fit.get("normalized_rms", np.nan))):
            continue
        candidates.append(copy.deepcopy(dict(item)))
    # Rank the retained candidates using fit residuals and stable IDs.
    candidates.sort(
        key=lambda item: (
            float(item["fit_metrics"].get("normalized_rms", np.inf)),
            str(item["hypothesis_id"]),
        )
    )
    return candidates


def _partition_metrics(candidate: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score a candidate against a partition without changing the fit."""

    if not rows:
        return {"status": "not_evaluated", "count": 0}
    errors_arcsec: list[float] = []
    normalized: list[float] = []
    for row in rows:
        predicted = _candidate_prediction(candidate, row)
        observed = (float(row["ra_deg"]), float(row["dec_deg"]))
        residual = _coordinate_difference_deg(predicted, observed)
        tangent = residual.copy()
        tangent[0] *= np.cos(np.deg2rad(float(row["dec_deg"])))
        errors_arcsec.append(float(np.linalg.norm(tangent) * 3600.0))
        covariance = np.asarray(row["angular_covariance_deg2"], dtype=float)
        normalized.extend(np.linalg.solve(np.linalg.cholesky(covariance), residual).tolist())
    errors = np.asarray(errors_arcsec, dtype=float)
    whitened = np.asarray(normalized, dtype=float)
    return {
        "status": "evaluated",
        "count": len(rows),
        "angular_rms_arcsec": float(np.sqrt(np.mean(errors * errors))),
        "angular_max_arcsec": float(np.max(errors)),
        "normalized_rms": float(np.sqrt(np.mean(whitened * whitened))),
    }


def assess_optical_recovery(
    packet: Mapping[str, Any],
    *,
    output_dir: str | Path,
    fit_observation_count: int,
    ambiguity_score_delta: float = 0.25,
    max_hypotheses_to_refine: int = 8,
    max_refinement_nfev: int = 48,
    numeric_backend: str = "rust",
    historical_case: bool = False,
    case_label: str = "fresh_public_case",
) -> dict[str, Any]:
    """Run one frozen-fit/held-out optical recovery exercise.

    Candidate eligibility and ordering come only from fit rows and physical
    checks in ``run_angles_only_iod``.  Holdout rows are scored after the fit
    and are never passed back to the solver.
    """

    if isinstance(fit_observation_count, bool) or not isinstance(fit_observation_count, (int, np.integer)):
        raise ValueError("fit_observation_count must be an integer.")
    if "kind" in packet:
        normalized = validate_optical_angle_packet(packet)
    else:
        normalized = adapt_optical_ra_dec_observations(
            packet["observations"],
            object_id=str(packet.get("object_id") or "target"),
            initial_jd_utc=float(packet["initial_jd_utc"]),
        )
    rows = list(normalized["observations"])
    if not 3 <= int(fit_observation_count) < len(rows):
        raise ValueError("fit_observation_count must leave at least one held-out row")
    fit_rows = rows[: int(fit_observation_count)]
    holdout_rows = rows[int(fit_observation_count) :]
    validate_selected_observations(fit_rows, fitting=True)
    validate_selected_observations(holdout_rows, fitting=False)
    root = Path(output_dir).expanduser().resolve()
    # Withhold the actual directions and their epochs from every selection step.
    selection_packet = validate_optical_angle_packet({**normalized, "observations": fit_rows})
    with tempfile.TemporaryDirectory(prefix="oel-optical-selection-") as selection_dir:
        iod = run_angles_only_iod(
            selection_packet,
            fit_only=True,
            output_dir=Path(selection_dir),
            fit_observation_count=int(fit_observation_count),
            ambiguity_score_delta=float(ambiguity_score_delta),
            max_hypotheses_to_refine=max_hypotheses_to_refine,
            max_refinement_nfev=max_refinement_nfev,
            numeric_backend=numeric_backend,
        )
    candidates = _candidate_rows(iod)
    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        covariance = _information_covariance(candidate, fit_rows)
        predictions = [
            {
                "measurement_id": str(row["measurement_id"]),
                "time_s": float(row["time_s"]),
                "ra_deg": _candidate_prediction(candidate, row)[0],
                "dec_deg": _candidate_prediction(candidate, row)[1],
            }
            for row in holdout_rows
        ]
        regions = (
            [_uncertainty_region(candidate, row, covariance) for row in holdout_rows]
            if covariance is not None
            else []
        )
        scored.append(
            {
                "hypothesis_id": str(candidate["hypothesis_id"]),
                "fit_metrics": copy.deepcopy(candidate["fit_metrics"]),
                "holdout_metrics": _partition_metrics(candidate, holdout_rows),
                "state_eci_km_s": list(candidate["state_eci_km_s"]),
                "epoch_time_s": float(candidate["epoch_time_s"]),
                "fit_score": float(candidate["fit_metrics"].get("normalized_rms", math.nan)),
                "holdout_predictions": predictions,
                "uncertainty_regions": regions,
                "state_covariance": covariance.tolist() if covariance is not None else None,
                "covariance_rank": 6 if covariance is not None else None,
                "covariance_status": "available" if covariance is not None else "rank_deficient_fit",
            }
        )
    separations: list[dict[str, Any]] = []
    for index, first in enumerate(scored):
        for second in scored[index + 1 :]:
            values = []
            for row in holdout_rows:
                values.append(
                    {
                        "measurement_id": str(row["measurement_id"]),
                        "time_s": float(row["time_s"]),
                        "separation_deg": _great_circle_separation_deg(
                            _candidate_prediction(first, row), _candidate_prediction(second, row)
                        ),
                    }
                )
            separations.append(
                {
                    "first_hypothesis_id": first["hypothesis_id"],
                    "second_hypothesis_id": second["hypothesis_id"],
                    "by_holdout": values,
                    "maximum_separation_deg": max((item["separation_deg"] for item in values), default=0.0),
                }
            )
    lower_bound = max((item["maximum_separation_deg"] / 2.0 for item in separations), default=0.0)
    best = scored[0] if scored else None
    result = {
        "schema_version": 1,
        "kind": "oel.optical_recovery_exercise.v1",
        "case_label": str(case_label),
        "historical_case": bool(historical_case),
        "observation_source": "public synthetic fixture generated independently of the fitter",
        "candidate_selection": {
            "fit_only": True,
            "selection_holdout_weight": 0.0,
            "selection_refinement_limit": int(max_hypotheses_to_refine),
            "actual_holdout_scored_after_fit": True,
        },
        "observation_partition": {
            "fit_count": len(fit_rows),
            "holdout_count": len(holdout_rows),
            "fit_boundary": "first fit_observation_count rows",
            "holdout_used_in_fit": False,
        },
        "iod_solver_status": iod["status"],
        "candidate_count": len(scored),
        "admissible_prediction_count": len(scored),
        "candidates": scored,
        "pairwise_sky_separation": separations,
        "best_fit_sky_error_arcsec": None
        if best is None
        else float(best["fit_metrics"].get("angular_rms_arcsec", math.nan)),
        "best_fit_candidate_id": None if best is None else best["hypothesis_id"],
        "field_radius_lower_bound_deg": float(lower_bound),
        "field_requirement": {
            "status": "lower_bound_only" if len(scored) >= 2 else "no_pair_to_bound",
            "interpretation": "half the largest separation of the retained admissible pair",
            "sufficient_enclosure": False,
            "required_evidence": "validated enclosure over the complete admissible nonlinear set",
        },
        "historical_boundary": (
            "historical regression label only; no historical observation file is included"
            if historical_case
            else "fresh synthetic evaluation; not a historical mission result"
        ),
        "claim_boundary": (
            "Angles-only reduced geometric directions with a two-body public fixture. "
            "Fit, holdout, and local linear uncertainty are reviewable; operational accuracy, "
            "object custody, and nonlinear enclosure are not established."
        ),
    }
    if not scored:
        result["iod_status"] = "insufficiently_constrained"
    elif len(scored) > 1 and float(scored[1]["fit_score"] - scored[0]["fit_score"]) <= float(ambiguity_score_delta):
        result["iod_status"] = "ambiguous"
    else:
        result["iod_status"] = "unique_solution"
    root.mkdir(parents=True, exist_ok=True)
    (root / "exercise_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def synthetic_public_packet(*, geometry: str = "encounter_like", noise_arcsec: float = 5.0) -> dict[str, Any]:
    """Create a redistributable fixture with one fresh and one alternate geometry."""

    if geometry == "encounter_like":
        state = np.array([6678.137, 0.0, 0.0, 0.0, 7.727, 0.20], dtype=float)
        times = (0.0, 200.0, 400.0, 600.0, 800.0, 1000.0)
        observers = [np.array([6378.137, 0.0, 0.0])] * len(times)
    elif geometry == "alternate_network":
        state = np.array([9000.0, -120.0, 800.0, 0.25, 6.55, 1.10], dtype=float)
        times = (0.0, 120.0, 240.0, 360.0, 480.0, 600.0, 720.0, 840.0)
        observer_catalog = (
            np.array([6378.137, 0.0, 0.0]),
            np.array([-2500.0, 5400.0, 1200.0]),
            np.array([1200.0, -6100.0, -700.0]),
        )
        observers = [observer_catalog[index % len(observer_catalog)] for index in range(len(times))]
    else:
        raise ValueError("geometry must be encounter_like or alternate_network")
    rows = []
    for index, (time_s, observer) in enumerate(zip(times, observers, strict=True)):
        truth = _propagate(state, time_s)
        ra_deg, dec_deg = _angles_from_vector(truth[:3] - observer)
        rows.append(
            {
                "measurement_id": f"fresh-optical:{geometry}:{index:02d}",
                "time_s": float(time_s),
                "observer_id": f"PUBLIC-OBS-{index % 3 + 1}",
                "observer_eci_km": observer.tolist(),
                "ra_deg": ra_deg,
                "dec_deg": dec_deg,
                "sigma_arcsec": float(noise_arcsec),
            }
        )
    return adapt_optical_ra_dec_observations(
        rows,
        object_id="PUBLIC-OPTICAL-TARGET",
        initial_jd_utc=_DEFAULT_EPOCH_JD_UTC,
    )


def run_public_exercise(output_dir: str | Path) -> dict[str, Any]:
    """Run the two public cases and retain the historical boundary explicitly."""

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    encounter = assess_optical_recovery(
        synthetic_public_packet(geometry="encounter_like"),
        output_dir=root / "encounter_like",
        fit_observation_count=3,
        ambiguity_score_delta=1.0e9,
        case_label="fresh_encounter_like_synthetic",
    )
    alternate = assess_optical_recovery(
        synthetic_public_packet(geometry="alternate_network"),
        output_dir=root / "alternate_network",
        fit_observation_count=4,
        case_label="fresh_alternate_network_synthetic",
    )
    result = {
        "schema_version": 1,
        "kind": "oel.optical_recovery_exercise_set.v1",
        "cases": [encounter, alternate],
        "historical_cases": [
            {
                "name": "Juice",
                "status": "historical_regression_only",
                "observation_source": "not included in the public fixture",
            },
            {
                "name": "TESS",
                "status": "historical_regression_only",
                "observation_source": "not included in the public fixture",
            },
            {
                "name": "Orion",
                "status": "historical_regression_only",
                "observation_source": "not included in the public fixture",
            },
        ],
        "claim_boundary": "Fresh synthetic evidence is separate from historical case labels and real-data validation.",
    }
    (root / "exercise_set.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


__all__ = [
    "assess_optical_recovery",
    "run_public_exercise",
    "synthetic_public_packet",
]
