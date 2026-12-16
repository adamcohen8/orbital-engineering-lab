"""Run a small, deterministic deep-space radiometric OD exercise.

The exercise estimates one initial-state component with OEL's Earth numerical
propagator.  The other components are held at their declared prior values so
that this compact example remains observable with two fixed synthetic DSN
stations.  Each observation contains a two-way coherent Doppler count over a
linear transmitter-frequency ramp and a receive-tagged geometric range.  The
last half of the minutes is withheld before the fit and is used for a simple
innovation-covariance check.

This is a model-closure and API example.  It uses synthetic measurements,
fixed station positions, and a one-parameter local fit.  It does not qualify
a DSN calibration, a real force model, or operational covariance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from sim.estimation.deep_space_tracking import (
    CorrectionLedger,
    endpoint_from_callable,
    integrate_deep_space_doppler,
    predict_deep_space_range,
)
from sim.estimation.od_dynamics import EarthONP

MU_EARTH_KM3_S2 = 398600.435436
EARTH_RADIUS_KM = 6378.1363
TURNAROUND_S = 1.0e-3
TURNAROUND_RATIO = 880.0 / 749.0
X_BAND_HZ = 8.4e9
RANGE_SIGMA_KM = 0.005
DOPPLER_SIGMA_HZ = 0.02


@dataclass(frozen=True)
class Measurement:
    """One synthetic minute with a range and a coherent Doppler count."""

    minute: int
    station: str
    receive_start_s: float
    range_km: float
    doppler_hz: float


def _station(name: str, position_km: np.ndarray, duration_s: float):
    """Make a fixed synthetic station in the common Earth/J2000/TDB frame."""

    position = np.asarray(position_km, dtype=float)
    if position.shape != (3,):
        raise ValueError("station position must be a three-vector")
    return endpoint_from_callable(
        name,
        lambda _t, p=position: np.r_[p, np.zeros(3)],
        coverage_s=(0.0, duration_s + 10.0),
        origin="Earth",
        frame="Earth/J2000/TDB",
        time_scale="TDB",
        source="synthetic fixed station",
    )


def _endpoints(model: EarthONP, state: np.ndarray, station_name: str, duration_s: float):
    positions = {
        "A": np.array([EARTH_RADIUS_KM, 0.0, 0.0]),
        "B": np.array([0.0, EARTH_RADIUS_KM, 0.0]),
    }
    if station_name not in positions:
        raise ValueError("station must be A or B")
    station_position = positions[station_name]
    probe = endpoint_from_callable(
        "probe",
        lambda t, m=model, x=state: m.propagate(x, 0.0, t),
        coverage_s=(0.0, duration_s + 10.0),
        origin="Earth",
        frame="Earth/J2000/TDB",
        time_scale="TDB",
        source="EarthONP two-body propagator",
    )
    return [
        _station(f"{station_name}-tx", station_position, duration_s),
        probe,
        _station(f"{station_name}-rx", station_position, duration_s),
    ]


def _predict(model: EarthONP, state: np.ndarray, station: str, start_s: float, duration_s: float):
    """Return range and a ramp-integrated two-way Doppler count."""

    endpoints = _endpoints(model, state, station, duration_s)
    corrections = CorrectionLedger.none()
    range_row = predict_deep_space_range(
        endpoints,
        start_s + 60.0,
        turnaround_s=TURNAROUND_S,
        corrections=corrections,
        leg_delay_correction=None,
    )
    count = integrate_deep_space_doppler(
        endpoints,
        start_s,
        start_s + 60.0,
        frequency_segments=((0.0, duration_s, X_BAND_HZ, 0.25),),
        nominal_frequency_hz=TURNAROUND_RATIO * X_BAND_HZ,
        turnaround_s=TURNAROUND_S,
        ratio=TURNAROUND_RATIO,
        corrections=corrections,
        leg_delay_correction=None,
        frequency_epoch="transmit",
    )
    return float(range_row.value), float(count.value_hz)


def _truth_state() -> np.ndarray:
    radius = 220_000.0
    return np.array([radius, 0.0, 0.0, 0.0, np.sqrt(MU_EARTH_KM3_S2 / radius), 0.0])


def _observations(model: EarthONP, state: np.ndarray, total_minutes: int) -> list[Measurement]:
    measurements = []
    for minute in range(total_minutes):
        start_s = 120.0 + 60.0 * minute
        station = "A" if minute % 2 == 0 else "B"
        range_km, doppler_hz = _predict(model, state, station, start_s, 60.0 * total_minutes + 120.0)
        # Deterministic sinusoidal measurement errors.  They are part of the
        # synthetic receipt, so no random seed or hidden data source is needed.
        range_km += RANGE_SIGMA_KM * np.sin(2.3 * minute)
        doppler_hz += DOPPLER_SIGMA_HZ * np.sin(3.1 * minute)
        measurements.append(Measurement(minute, station, start_s, range_km, doppler_hz))
    return measurements


def _metrics(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "rms": float(np.sqrt(np.mean(values * values))),
        "median_absolute": float(np.median(np.abs(values))),
        "p95_absolute": float(np.percentile(np.abs(values), 95)),
    }


def run_example(*, total_minutes: int = 24, fit_minutes: int | None = None) -> dict[str, Any]:
    """Fit and score the synthetic case, returning a JSON-ready receipt."""

    if type(total_minutes) is not int or total_minutes < 4:
        raise ValueError("total_minutes must be an integer of at least four")
    fit_minutes = total_minutes // 2 if fit_minutes is None else fit_minutes
    if type(fit_minutes) is not int or not 2 <= fit_minutes < total_minutes:
        raise ValueError("fit_minutes must be an integer between two and total_minutes - 1")
    duration_s = 60.0 * total_minutes + 180.0
    model = EarthONP("2026-01-01T00:00:00Z", duration_s, step_s=10.0)
    truth = _truth_state()
    observations = _observations(model, truth, total_minutes)
    prior = truth.copy()
    prior[0] += 2.0
    sigma = np.array([RANGE_SIGMA_KM, DOPPLER_SIGMA_HZ])

    def residual(parameter: np.ndarray, subset: list[Measurement]) -> np.ndarray:
        state = truth.copy()
        state[0] = float(parameter[0])
        output = []
        for row in subset:
            predicted = _predict(model, state, row.station, row.receive_start_s, duration_s)
            output.extend((np.asarray(predicted) - (row.range_km, row.doppler_hz)) / sigma)
        return np.asarray(output, dtype=float)

    fit_rows = observations[:fit_minutes]
    held_rows = observations[fit_minutes:]
    fit = least_squares(
        lambda parameter: residual(parameter, fit_rows),
        np.array([prior[0]]),
        x_scale=np.array([1.0]),
        diff_step=1.0e-5,
        max_nfev=30,
        xtol=1.0e-11,
        ftol=1.0e-11,
        gtol=1.0e-11,
    )
    posterior = truth.copy()
    posterior[0] = float(fit.x[0])
    fit_residual = residual(fit.x, fit_rows)
    hold_residual = residual(fit.x, held_rows)

    # The residual Jacobian is already whitened by the declared measurement
    # sigmas.  Its inverse normal matrix is therefore the one-parameter state
    # covariance under the stated independent-noise model.
    normal = np.asarray(fit.jac.T @ fit.jac, dtype=float)
    covariance = np.linalg.inv(normal)
    # Map km² to each whitened measurement using its own partial. The
    # measured values cancel from this centered prediction difference.
    step_km = 0.01
    partial = (residual(fit.x + step_km, held_rows) - residual(fit.x - step_km, held_rows)) / (2 * step_km)
    prediction_sigma = np.sqrt(1.0 + partial**2 * covariance[0, 0])
    standardized = hold_residual / prediction_sigma
    return {
        "schema": "oel.deep_space_doppler_example.v1",
        "synthetic": True,
        "model": model.metadata(),
        "observable": {
            "kind": "two_way_coherent_doppler_and_receive_tagged_range",
            "frequency_hz": X_BAND_HZ,
            "frequency_epoch": "transmit",
            "ramp_start_s": 0.0,
            "ramp_rate_hz_s": 0.25,
            "turnaround_ratio": TURNAROUND_RATIO,
            "turnaround_s": TURNAROUND_S,
            "range_sigma_km": RANGE_SIGMA_KM,
            "doppler_sigma_hz": DOPPLER_SIGMA_HZ,
        },
        "fit": {
            "minutes": fit_minutes,
            "observations": 2 * fit_minutes,
            "success": bool(fit.success),
            "nfev": int(fit.nfev),
            "initial_x_km": float(prior[0]),
            "truth_x_km": float(truth[0]),
            "estimate_x_km": float(posterior[0]),
            "covariance_x_km2": float(covariance[0, 0]),
            "normalized_residual": _metrics(fit_residual),
        },
        "holdout": {
            "minutes": total_minutes - fit_minutes,
            "observations": 2 * len(held_rows),
            "normalized_residual": _metrics(hold_residual),
            "prediction_sigma_whitened": prediction_sigma.tolist(),
            "standardized_innovation": _metrics(standardized),
            "coverage_1sigma": float(np.mean(np.abs(standardized) <= 1.0)),
            "coverage_95_percent": float(np.mean(np.abs(standardized) <= 1.959964)),
            "mean_standardized_square": float(np.mean(standardized * standardized)),
        },
        "corrections": CorrectionLedger.none().to_dict(),
        "assumptions": [
            "synthetic fixed Earth stations in an Earth/J2000/TDB frame",
            "two-body EarthONP propagation with a one-parameter initial-state fit",
            "sinusoidal errors with an independent Gaussian weighting model",
            "all correction families explicitly excluded in the receipt",
        ],
        "limitations": [
            "This does not qualify real DSN media, clocks, station delays, or spacecraft dynamics.",
            "The covariance is a one-parameter synthetic diagnostic, not flight covariance qualification.",
            "The held-out minutes remain from the same synthetic trajectory and are not an independent mission arc.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-minutes", type=int, default=24)
    parser.add_argument("--fit-minutes", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_example(total_minutes=args.total_minutes, fit_minutes=args.fit_minutes)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({"output": str(args.output), "schema": result["schema"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
