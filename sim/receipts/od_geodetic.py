"""Source-bound, geodetically corrected laser ranges with native ONP."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import yaml

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.estimation.precision_forces import precision_earth_orbit
from sim.pro_slr_od.precision_native import fit_native_slr

METHODS = ("slr_geodetic",)
_ASSETS = {"observations", "gravity", "eop", "de440", "ocean"}
_FIELDS = {"fit_count", "holdout_count", "initial", "degree", "order", "step_s", "orbit_context"}


def _inputs(method, settings, sources):
    frozen = "linearization" in sources
    required = _FIELDS | ({"weights", "scales"} if frozen else set())
    geodesy = {"crd", "catalog", "coordinates", "reflector"}
    raw = bool(geodesy.intersection(sources))
    if raw:
        required |= {"reflector_url"}
    if (
        method not in METHODS
        or (raw and not geodesy <= sources.keys())
        or not _ASSETS <= sources.keys()
        or not required <= settings.keys() <= required | ({"include_session_drift"} if not frozen else set())
    ):
        raise ValueError("Incomplete or competing geodetic laser settings or data sources")
    if set(settings["orbit_context"]) != {"mass_kg", "area_m2", "cr", "mu_km3_s2"}:
        raise ValueError("Specify mass, area, reflectivity and Earth gravitational parameter")
    rows = json.loads(sources["observations"].read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or len(rows) > 1000:
        raise ValueError("Expected a nonempty corrected arc of up to 1000 normal points")
    epoch = rows[0]["time_jd_utc"]
    if rows[0]["time_s"] != 0.0 or any(
        abs((row["time_jd_utc"] - epoch) * 86400 - row["time_s"]) > 1.0e-4 for row in rows
    ):
        raise ValueError("Inconsistent laser arc epoch")
    orbit = precision_earth_orbit(
        epoch,
        gravity_path=sources["gravity"],
        eop_path=sources["eop"],
        de440_path=sources["de440"],
        ocean_path=sources["ocean"],
        degree=settings["degree"],
        order=settings["order"],
        step_s=settings["step_s"],
        context=OrbitContext(**settings["orbit_context"]),
        gravity_frame="hpop_like",
    )
    provenance = {"input": "previously_corrected"}
    if raw:
        from sim.pro_slr_od.core import parse_ilrs_crd_v2_normal_points
        from sim.pro_slr_od.media import attach_slr_media_inputs
        from sim.pro_slr_od.precision_fit import prepare_precision_geodesy_rows
        from sim.pro_slr_od.reflector import CenterOfMassTable
        from sim.pro_slr_od.timing import bind_precise_slr_epochs, require_single_utc_offset

        # Adapter JDs can round across a station or reflector transition.
        # Recover source epochs before selecting tables and bind measured
        # weather for the native optical correction.
        packet = parse_ilrs_crd_v2_normal_points(sources["crd"])
        precise, _ = bind_precise_slr_epochs(rows, [packet])
        require_single_utc_offset(packet, rows=precise)
        for original, row in zip(rows, precise, strict=True):
            _, si, pi = row["measurement_id"].split(":")
            session = packet["sessions"][int(si)]
            point = session["normal_points"][int(pi)]
            if (
                row["correction_flags"] != session["correction_flags"]
                or row["epoch_event"] != point["epoch_event"]
                or row["observed_time_of_flight_s"] != point["time_of_flight_s"]
                or row["raw_range_count"] != point["raw_range_count"]
                or row.get("bin_rms_ps") != point.get("bin_rms_ps")
                or ("epoch_offset_s" in original and original["epoch_offset_s"] != row["epoch_offset_s"])
            ):
                raise ValueError("Geodetic laser observation differs from its CRD record")
        rows = attach_slr_media_inputs(precise, packet)
        for original, bound in zip(precise, rows, strict=True):
            if "slr_media" in original and original["slr_media"] != bound["slr_media"]:
                raise ValueError("Geodetic laser weather differs from its CRD record")

        target = rows[0]["target_metadata"]["ilrs_id"]
        table = CenterOfMassTable(
            sources["reflector"],
            satellite_ilrs_id=target,
            expected_sha256=hashlib.sha256(sources["reflector"].read_bytes()).hexdigest(),
            source_url=settings["reflector_url"],
        )
        rows, provenance = prepare_precision_geodesy_rows(
            rows,
            packet=packet,
            station_catalog=yaml.safe_load(sources["catalog"].read_text(encoding="utf-8"))["stations"],
            station_coordinates_path=sources["coordinates"],
            eop_path=sources["eop"],
            de440_path=sources["de440"],
            target_ilrs_id=target,
            center_of_mass_table=table,
        )
    return rows, orbit, provenance


def validate(method, settings, sources):
    _inputs(method, settings, sources)


def run(method, settings, sources, output_dir):
    rows, orbit, provenance = _inputs(method, settings, sources)
    kwargs = {
        k: v
        for k, v in settings.items()
        if k in {"fit_count", "holdout_count", "initial", "scales", "weights", "include_session_drift"}
    }
    if "linearization" in sources:
        with np.load(sources["linearization"], allow_pickle=False) as anchor:
            solution = fit_native_slr(rows, orbit, linearization=anchor, **kwargs)
    else:
        solution = fit_native_slr(rows, orbit, **kwargs)
    solution["geodetic_inputs"] = provenance
    m, n = settings["fit_count"], settings["holdout_count"]
    observations = [
        dict(
            measurement_id=r["measurement_id"],
            station_id=r["station_id"],
            time_s=r["time_s"],
            measurement_type="two_way_laser_range",
            partition="fit" if i < m else "validation" if i < len(rows) - n else "holdout",
            assimilated=i < m,
        )
        for i, r in enumerate(rows)
    ]
    forecasts = [
        dict(
            **r,
            horizon_s=r["time_s"] - rows[m - 1]["time_s"],
            predicted_measurement=y * 1000.0,
            predicted_units="m",
            residual=e,
        )
        for r, y, e in zip(observations[-n:], solution["predicted_km"], solution["errors_m"], strict=True)
    ]
    answer = dict(
        method=method,
        solver_report=solution,
        observations=observations,
        forecasts=forecasts,
        fit=dict(count=m),
        holdout=dict(count=n, assimilated=False),
        solutions=[dict(state=solution["initial_state_eci_km_km_s"], frame="ECI", time_s=0.0)],
        covariance=[
            dict(matrix=solution["covariance_m2"], units="m^2", basis="conditional range", partition="holdout")
        ],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "slr_geodetic.json").open("x", encoding="utf-8") as stream:
        json.dump(answer, stream, allow_nan=False, sort_keys=True)
    return answer
