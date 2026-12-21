"""Small, reproducible native-observable comparison fixtures.

The fixture deliberately keeps each observable as a separate row.  The
``baseline`` packet is produced by the maintained U1 owner with the nominal
clock and timing conventions.  ``alternate`` uses one declared, reproducible
clock or timing perturbation.  The returned values are forecasts and the
``observed`` field is the corresponding normalized synthetic source value.
The fixture does not fit an orbit or score a hypothesis.
"""

from __future__ import annotations

import copy
import math
import runpy
from pathlib import Path
from typing import Any

import numpy as np

from sim.dynamics.orbit.two_body import propagate_two_body_rk4
from sim.estimation.measurement_signals import (
    predict_gnss_code,
    predict_laser_signal,
    predict_radio_signal,
)

ROOT = Path(__file__).resolve().parent
JD_UTC = 2_459_580.5
MU_EARTH = 398600.4418
RADIUS_KM = 7000.0
_N = math.sqrt(MU_EARTH / RADIUS_KM**3)


_INITIAL_STATE = np.array([RADIUS_KM, 0.0, 0.0, 0.0, RADIUS_KM * _N, 0.0])


def _state_at_offset(time_s: float) -> np.ndarray:
    """Propagate the synthetic state with OEL's maintained two-body owner."""

    t = float(time_s)
    state = _INITIAL_STATE.copy()
    sign = 1.0 if t >= 0.0 else -1.0
    remaining = abs(t)
    step = 5.0
    while remaining >= step:
        state = propagate_two_body_rk4(state, sign * step, MU_EARTH, np.zeros(3))
        remaining -= step
    if remaining:
        state = propagate_two_body_rk4(state, sign * remaining, MU_EARTH, np.zeros(3))
    return state


def _state_position(time_s: float) -> np.ndarray:
    return _state_at_offset(time_s)[:3]


def _row(
    *,
    profile: str,
    measurement_id: str,
    component: str,
    epoch_s: float,
    frame: str,
    time_system: str,
    units: str,
    observed: float,
    sigma: float,
    baseline: dict[str, Any],
    alternate: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "profile": profile,
        "measurement_id": measurement_id,
        "component": component,
        "epoch_s": float(epoch_s),
        "frame": frame,
        "time_system": time_system,
        "units": units,
        "observed": float(observed),
        "sigma": float(sigma),
        "baseline": baseline,
        "alternate": alternate,
        **extra,
    }


def _radio_rows() -> list[dict[str, Any]]:
    # Importing the public example keeps the station geometry and radio link
    # contract identical to the existing owner regression fixture.
    radio = runpy.run_path(str(ROOT / "radio_pass.py"))
    JD, observation, station = radio["JD"], radio["observation"], radio["station"]

    receiver = station("A", [1.0, 0.16, 0.0])
    one_way = observation(120.0, receiver)
    baseline = predict_radio_signal(one_way, _state_position, epoch_jd_utc=JD, bind_schedule=True)
    alternate = predict_radio_signal(
        one_way,
        _state_position,
        epoch_jd_utc=JD,
        clock_adjustments={"A": 2.0e-6},
        bind_schedule=True,
    )
    range_value = baseline["values"][0]["value"]
    rows = [
        _row(
            profile="radio",
            measurement_id="radio-one-way-range",
            component="range",
            epoch_s=one_way["time_s"],
            frame="EME2000",
            time_system="UTC",
            units="km",
            observed=range_value,
            sigma=0.003,
            baseline=baseline,
            alternate=alternate,
            link="one_way",
            bias={"kind": "receiver_clock", "station_id": "A", "offset_s": 2.0e-6},
            request=copy.deepcopy(one_way),
        )
    ]

    transmitter = station("A", [1.0, 0.16, 0.0])
    doppler_receiver = station("B", [1.0, 0.22, 0.1])
    doppler = observation(120.0, doppler_receiver, transmitter, count=True)
    baseline = predict_radio_signal(doppler, _state_position, epoch_jd_utc=JD, bind_schedule=True)
    alternate = predict_radio_signal(
        doppler,
        _state_position,
        epoch_jd_utc=JD,
        clock_drifts={"B": 2.0e-6},
        bind_schedule=True,
    )
    rows.append(
        _row(
            profile="radio",
            measurement_id="radio-coherent-integrated-doppler",
            component="doppler",
            epoch_s=doppler["time_s"],
            frame="EME2000",
            time_system="UTC",
            units="Hz",
            observed=baseline["values"][0]["value"],
            sigma=0.05,
            baseline=baseline,
            alternate=alternate,
            link="coherent_two_way",
            bias={"kind": "receiver_clock_drift", "station_id": "B", "rate_s_per_s": 2.0e-6},
            request=copy.deepcopy(doppler),
        )
    )
    return rows


def _gnss_rows() -> list[dict[str, Any]]:
    fixture = runpy.run_path(str(ROOT / "spaceborne_gnss.py"))["fixture"]

    epochs, product, _, truth = fixture(("G",))
    epoch = epochs[0]
    receiver_ecef_m = (truth[0, :3] * 1000.0).tolist()
    baseline = predict_gnss_code(epoch, product, receiver_ecef_m, 120.0, bind_schedule=True)
    alternate = predict_gnss_code(epoch, product, receiver_ecef_m, 135.0, bind_schedule=True)
    alt_by_sv = {value["sv"]: value for value in alternate["values"]}
    rows = []
    for signal in epoch["signals"]:
        sv = signal["sv"]
        rows.append(
            _row(
                profile="gnss_code",
                measurement_id=f"gnss-{sv}-ionosphere-free-code",
                component=f"{sv}_code_m",
                epoch_s=epoch["tag"],
                frame="ITRF",
                time_system="GPS",
                units="m",
                observed=float(signal["code_m"]),
                sigma=float(math.sqrt(signal["code_var"])),
                baseline=baseline,
                alternate=alternate,
                transmitter=sv,
                raw_observation=copy.deepcopy(signal["native"]),
                receiver_clock_m=120.0,
                alternate_receiver_clock_m=135.0,
                alternate_value=alt_by_sv[sv]["value"],
                product_receipt=product.receipt,
            )
        )
    return rows


def _laser_rows() -> list[dict[str, Any]]:
    station = runpy.run_path(str(ROOT / "radio_pass.py"))["station"]("SLR", [1.0, 0.36, 0.0])
    request = {
        "profile": "laser",
        "epoch_jd_utc": JD_UTC,
        "epoch_offset_s": 420.0,
        "time_s": 420.0,
        "epoch_event": 2,
        "station_ecef_km": station["position_km"],
        "observed_time_of_flight_s": 0.0,
        "observed_two_way_range_km": 0.0,
        "clock_offset_s": 0.0,
    }
    baseline = predict_laser_signal(request, state_at_offset_s=_state_at_offset, bind_schedule=True)
    biased_request = {**request, "clock_offset_s": 1.0e-6}
    alternate = predict_laser_signal(biased_request, state_at_offset_s=_state_at_offset, bind_schedule=True)
    values = {value["observable"]: value for value in baseline["values"]}
    rows = []
    for component, units in (("two_way_time_of_flight", "s"), ("two_way_range", "km")):
        rows.append(
            _row(
                profile="laser",
                measurement_id=f"slr-{component}",
                component=component,
                epoch_s=request["time_s"],
                frame="EME2000",
                time_system="UTC",
                units=units,
                observed=values[component]["value"],
                sigma=5.0e-12 if units == "s" else 1.5e-6,
                baseline=baseline,
                alternate=alternate,
                link="passive_two_way",
                bias={"kind": "station_timing", "clock_offset_s": 1.0e-6},
                request=copy.deepcopy(request),
                source_id="slr-pass-420",
            )
        )
    return rows


def generate() -> list[dict[str, Any]]:
    """Return native radio, GNSS-code and SLR comparison rows."""

    return [*_radio_rows(), *_gnss_rows(), *_laser_rows()]


if __name__ == "__main__":
    import json
    import sys

    payload = generate()
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = json.dumps(payload, allow_nan=False, indent=2)
    if destination:
        destination.write_text(text + "\n")
    else:
        print(text)
