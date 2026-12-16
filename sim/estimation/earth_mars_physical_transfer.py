"""Physically connected Earth--Mars transfer and insertion control.

This study extends the short origin-switch control in
``earth_mars_transfer`` with a native Earth escape leg, a Sun-centred
transfer targeted to a moving Mars ephemeris, and a finite Mars insertion
burn.  It is an engineering qualification fixture.  The ephemeris and
tracking observations are deliberately declared inputs, and no flight
accuracy claim follows from the run.

The transfer boundary is solved with OEL's Lambert owner and then refined
against the native planetary ONP force plan.  The final insertion is applied
by the native Mars propulsion schedule.  Every boundary state is retained so
an analyst can compare the planned, executed and received trajectories.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.orbit.lambert import solve_lambert_universal_variable
from sim.estimation.earth_mars_transfer import _finite_state
from sim.estimation.od_dynamics import EarthONP, PlanetaryONP
from sim.installation.resources import resource_path

SCHEMA = "oel.earth_mars_physical_transfer.v1"
TABLE_RELATIVE = ("examples", "workflows", "planetary_encounters", "earth_mars_2036_37.json")
MARS_ROTATION_RELATIVE = ("examples", "workflows", "planetary_encounters", "mars_rotation.json")
SUN_ROTATION_RELATIVE = ("examples", "workflows", "planetary_encounters", "sun_rotation.json")
SUN_MU_KM3_S2 = 132712440018.0
MARS_MU_KM3_S2 = 42828.37362069909
EARTH_MU_KM3_S2 = 398600.435507


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _table(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    times = np.asarray(raw.get("tdb_seconds_past_j2000"), dtype=float)
    states = raw.get("states_by_target_center")
    if times.ndim != 1 or len(times) < 32 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Earth/Mars ephemeris needs a strictly increasing finite time grid")
    if not isinstance(states, dict) or any(str(k) not in states for k in ("399", "499")):
        raise ValueError("Earth/Mars ephemeris must contain centers 399 and 499")
    result = {
        "times": times,
        "earth": np.asarray(states["399"], dtype=float),
        "mars": np.asarray(states["499"], dtype=float),
    }
    for name in ("earth", "mars"):
        if result[name].shape != (len(times), 6) or not np.all(np.isfinite(result[name])):
            raise ValueError(f"Invalid {name} ephemeris state table")
    spacing = np.diff(times)
    if not np.allclose(spacing, spacing[0], rtol=0.0, atol=1.0e-6):
        raise ValueError("Earth/Mars control requires a uniform ephemeris cadence")
    result["cadence_s"] = float(spacing[0])
    result["start_jd_utc"] = 2451545.0 + float(times[0]) / 86400.0
    result["sha256"] = _sha256(path)
    return result


@dataclass(frozen=True)
class PhysicalTransferSpec:
    """Frozen mission timing and insertion choices for the physical control."""

    departure_day: int = 5
    arrival_day: int = 180
    departure_radius_km: float = 1_000_000.0
    arrival_offset_km: tuple[float, float, float] = (0.0, -10_000.0, 0.0)
    insertion_radius_km: float = 10_000.0
    insertion_duration_s: float = 600.0
    science_duration_s: float = 5.0 * 86400.0
    parking_radius_km: float = 7_000.0
    mass_kg: float = 100.0

    def __post_init__(self) -> None:
        if not (0 < self.departure_day < self.arrival_day):
            raise ValueError("Physical transfer days must be increasing")
        if self.departure_radius_km <= 0 or self.insertion_radius_km <= 0:
            raise ValueError("Transfer radii must be positive")
        if self.insertion_duration_s <= 0 or self.science_duration_s <= 0 or self.mass_kg <= 0:
            raise ValueError("Transfer durations and mass must be positive")
        _finite_state(np.r_[self.arrival_offset_km, np.zeros(3)])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _powered_scenario(
    *,
    body: str,
    object_id: str,
    initial_state: np.ndarray,
    initial_jd_utc: float,
    duration_s: float,
    table_path: Path,
    mars_rotation_path: Path,
    sun_rotation_path: Path,
    burn: dict[str, Any] | None = None,
    mass_kg: float = 100.0,
) -> Any:
    """Build a normal validated PlanetaryONP scenario for one transfer leg."""

    template = resource_path("examples", "workflows", "planetary_encounters", "powered_cruise.yaml")
    raw = yaml_safe_load(template)
    raw["objects"]["carrier"]["initial_state"] = {
        "position_inertial_km": np.asarray(initial_state[:3], dtype=float).tolist(),
        "velocity_inertial_km_s": np.asarray(initial_state[3:], dtype=float).tolist(),
    }
    raw["objects"]["carrier"]["specs"]["mass_kg"] = float(mass_kg)
    raw["objects"] = {object_id: raw["objects"].pop("carrier")}
    raw["simulator"].update(
        central_body=body,
        initial_jd_utc=float(initial_jd_utc),
        duration_s=float(duration_s),
        dt_s=3600.0,
    )
    planetary = raw["simulator"]["planetary"]
    planetary["assumed_tai_minus_utc_s"] = 37
    planetary["gravity_frame"] = {
        "model": "resource",
        "data_path": str(sun_rotation_path if body == "sun" else mars_rotation_path),
    }
    planetary["atmosphere_frame"] = {
        "model": "resource",
        "data_path": str(sun_rotation_path if body == "sun" else mars_rotation_path),
    }
    if body == "sun":
        planetary["ephemeris"] = {"model": "table", "data_path": str(table_path)}
        planetary["third_bodies"] = [
            {"name": "Earth", "target_center_id": 399, "mu_km3_s2": EARTH_MU_KM3_S2},
            {"name": "Mars", "target_center_id": 499, "mu_km3_s2": MARS_MU_KM3_S2},
        ]
    else:
        planetary.pop("ephemeris", None)
        planetary.pop("third_bodies", None)
    if burn is None:
        planetary.pop("propulsion", None)
    else:
        planetary["propulsion"] = {object_id: {"dry_mass_kg": float(mass_kg - 5.0), "burns": [burn]}}
    raw["simulator"]["dynamics"].setdefault("attitude", {})["enabled"] = False
    raw["simulator"]["dynamics"]["orbit"]["numeric_backend"] = "rust"
    return scenario_config_from_dict(raw)


def yaml_safe_load(path: Path) -> dict[str, Any]:
    """Load a trusted built-in template without allowing arbitrary imports."""

    import yaml

    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Planetary scenario template must be a mapping")
    return deepcopy(value)


def _shoot(
    model: PlanetaryONP, initial_position: np.ndarray, target_position: np.ndarray, guess: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Refine a Lambert velocity against the native full-force planetary model."""

    def residual(velocity: np.ndarray) -> np.ndarray:
        state = model.propagate(np.r_[initial_position, velocity], 0.0, model.duration_s)
        return (state[:3] - target_position) / 1.0e5

    fit = least_squares(residual, np.asarray(guess, dtype=float), max_nfev=30, xtol=1.0e-10, ftol=1.0e-10, gtol=1.0e-10)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Native transfer shooting failed: {fit.message}")
    final = model.propagate(np.r_[initial_position, fit.x], 0.0, model.duration_s)
    error = float(np.linalg.norm(final[:3] - target_position))
    if error > 1.0:
        raise ValueError(f"Native transfer shooting residual {error:.6g} km exceeds 1 km")
    return fit.x, final, {"iterations": int(fit.nfev), "position_error_km": error, "cost": float(fit.cost)}


def run_physical_transfer(
    spec: PhysicalTransferSpec | None = None,
    *,
    table_path: str | Path | None = None,
    object_id: str = "probe",
) -> dict[str, Any]:
    """Run the connected Earth escape, Mars transfer and finite insertion.

    The Earth escape uses the native two-body EarthONP owner to reach a
    one-million-kilometre departure boundary.  A Lambert seed and a native
    full-force shooting correction then target the moving Mars state.  The
    Mars leg starts from the translated arrival state and applies a finite
    native propulsion burn to a bound orbit.
    """

    spec = PhysicalTransferSpec() if spec is None else spec
    table = Path(table_path) if table_path is not None else resource_path(*TABLE_RELATIVE)
    table = table.expanduser().resolve()
    data = _table(table)
    if spec.arrival_day >= len(data["times"]) or spec.departure_day >= len(data["times"]):
        raise ValueError("Physical transfer days exceed ephemeris coverage")
    mars_rotation = resource_path(*MARS_ROTATION_RELATIVE)
    sun_rotation = resource_path(*SUN_ROTATION_RELATIVE)
    t_depart = float(spec.departure_day * 86400.0)
    t_arrive = float(spec.arrival_day * 86400.0)
    transfer_s = t_arrive - t_depart
    start_jd = float(data["start_jd_utc"])

    # Generate a real Earth-centred escape leg. The UTC label is kept inside
    # OEL's leap-second coverage because this local leg is elapsed-time only.
    parking = np.r_[spec.parking_radius_km, 0.0, 0.0, 0.0, np.sqrt(EARTH_MU_KM3_S2 / spec.parking_radius_km), 0.0]
    escape_target = np.array([0.0, spec.departure_radius_km, 0.0])
    escape_seed = solve_lambert_universal_variable(
        parking[:3], escape_target, t_depart, mu_km3_s2=EARTH_MU_KM3_S2, backend="rust"
    )
    earth = EarthONP("2026-01-01T00:00:00Z", t_depart, step_s=30.0)
    departure_local = earth.propagate(np.r_[parking[:3], escape_seed.v1_km_s], 0.0, t_depart)
    departure_center = data["earth"][spec.departure_day]
    departure_sun_position = departure_center[:3] + departure_local[:3]

    target_mars = data["mars"][spec.arrival_day].copy()
    target_mars[:3] += np.asarray(spec.arrival_offset_km)
    lambert = solve_lambert_universal_variable(
        departure_sun_position,
        target_mars[:3],
        transfer_s,
        mu_km3_s2=SUN_MU_KM3_S2,
        short_way=False,
        backend="rust",
    )
    sun_cfg = _powered_scenario(
        body="sun",
        object_id=object_id,
        initial_state=np.r_[departure_sun_position, lambert.v1_km_s],
        initial_jd_utc=start_jd + spec.departure_day,
        duration_s=transfer_s,
        table_path=table,
        mars_rotation_path=mars_rotation,
        sun_rotation_path=sun_rotation,
        mass_kg=spec.mass_kg,
    )
    sun = PlanetaryONP(sun_cfg, object_id)
    departure_velocity, sun_arrival, shooting = _shoot(sun, departure_sun_position, target_mars[:3], lambert.v1_km_s)
    arrival_relative = np.r_[
        sun_arrival[:3] - data["mars"][spec.arrival_day, :3], sun_arrival[3:] - data["mars"][spec.arrival_day, 3:]
    ]

    # The native Mars model begins exactly at the translated arrival epoch.
    # The burn is selected from the arrival state to a circular 10,000 km
    # target and is intentionally retained as a declared high-delta-v control.
    desired_speed = float(np.sqrt(MARS_MU_KM3_S2 / spec.insertion_radius_km))
    radial = arrival_relative[:3] / np.linalg.norm(arrival_relative[:3])
    tangential = np.cross(np.array([0.0, 0.0, 1.0]), radial)
    if np.linalg.norm(tangential) < 1.0e-8:
        tangential = np.cross(np.array([0.0, 1.0, 0.0]), radial)
    tangential /= np.linalg.norm(tangential)
    desired_velocity = desired_speed * tangential
    insertion_dv = desired_velocity - arrival_relative[3:]
    burn = {
        "start_s": 0.0,
        "end_s": float(spec.insertion_duration_s),
        "acceleration_j2000_m_s2": (insertion_dv * 1000.0 / spec.insertion_duration_s).tolist(),
    }
    mars_cfg = _powered_scenario(
        body="mars",
        object_id=object_id,
        initial_state=arrival_relative,
        initial_jd_utc=start_jd + spec.arrival_day,
        duration_s=spec.science_duration_s,
        table_path=table,
        mars_rotation_path=mars_rotation,
        sun_rotation_path=sun_rotation,
        burn=burn,
        mass_kg=spec.mass_kg,
    )
    mars = PlanetaryONP(mars_cfg, object_id)
    post_burn = mars.propagate(arrival_relative, 0.0, spec.insertion_duration_s)
    science_end = mars.propagate(arrival_relative, 0.0, spec.science_duration_s)
    radius = float(np.linalg.norm(post_burn[:3]))
    speed = float(np.linalg.norm(post_burn[3:]))
    specific_energy = 0.5 * speed * speed - MARS_MU_KM3_S2 / radius
    table_digest = data["sha256"]
    return {
        "schema": SCHEMA,
        "spec": spec.to_dict(),
        "sources": {
            "ephemeris": table_digest,
            "mars_rotation": _sha256(mars_rotation),
            "sun_rotation": _sha256(sun_rotation),
            "force_models": {
                "earth_escape": earth.provenance,
                "sun_transfer": sun.provenance,
                "mars_insertion": mars.provenance,
            },
        },
        "events": [
            {
                "type": "earth_escape_boundary",
                "time_s": t_depart,
                "radius_km": float(np.linalg.norm(departure_local[:3])),
                "state_earth_relative": departure_local.tolist(),
            },
            {
                "type": "sun_transfer_target",
                "time_s": t_arrive,
                "target_center_id": 499,
                "target_offset_km": list(spec.arrival_offset_km),
                "shooting": shooting,
            },
            {
                "type": "finite_mars_insertion",
                "time_s": t_arrive,
                "duration_s": spec.insertion_duration_s,
                "delta_v_km_s": insertion_dv.tolist(),
                "burn": burn,
            },
        ],
        "states": {
            "departure_center_sun": departure_center.tolist(),
            "departure_sun": np.r_[departure_sun_position, departure_velocity].tolist(),
            "mars_arrival_center_sun": data["mars"][spec.arrival_day].tolist(),
            "mars_arrival_relative": arrival_relative.tolist(),
            "mars_post_insertion": post_burn.tolist(),
            "mars_science_end": science_end.tolist(),
        },
        "validation": {
            "status": "synthetic_physical_transfer",
            "earth_escape_native": True,
            "sun_transfer_native": True,
            "mars_insertion_native": True,
            "arrival_position_error_km": shooting["position_error_km"],
            "post_insertion_radius_km": radius,
            "post_insertion_speed_km_s": speed,
            "post_insertion_specific_energy_km2_s2": specific_energy,
            "bound_mars_orbit": bool(specific_energy < 0.0),
            "mars_science_duration_s": spec.science_duration_s,
            "limits": [
                "The source ephemeris is a checked-in planetary table, not a flight ephemeris qualification.",
                "The Earth escape uses a local elapsed-time EarthONP leg and joins the dated table at the departure boundary.",
                "The transfer target is a moving Mars state with a declared 10,000 km offset; the large insertion delta-v is a synthetic control.",
                "No radio, optical, GNSS or independent flight orbit comparison is included.",
            ],
        },
    }


__all__ = ["SCHEMA", "PhysicalTransferSpec", "run_physical_transfer"]
