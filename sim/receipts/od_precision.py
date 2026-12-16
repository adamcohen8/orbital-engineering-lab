"""Receipt adapter for explicit, source-bound precision terrestrial GNSS models."""

from __future__ import annotations

import json

from sim.data_io.time import at, parse_time
from sim.dynamics.orbit.eop import load_iers_eop
from sim.dynamics.orbit.frame_time import FrameTransformContext
from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context
from sim.estimation.gnss_products import gps_seconds
from sim.estimation.precision_forces import precision_earth_orbit, sample_native
from sim.estimation.precision_gnss import (
    GNSSProcessNoiseProfile,
    PrecisionGNSSConfig,
    forecast_precision_gnss,
    recover_precision_gnss,
)
from sim.frame_time import TimeScale, epoch_julian_date

_REQUIRED = {"gravity", "eop", "rotation_eop", "de440", "degree", "step_s"}
_OPTIONAL = {
    "order",
    "ocean",
    "weather",
    "quadrature",
    "solar_area_m2",
    "process_profile",
    "forecast_leads_s",
    "forecast_covariance",
    "receiver_calibration",
}
_CONFLICT = {
    "orbit_model",
    "orbit_integrator",
    "numeric_backend",
    "orbit_step_s",
    "environment",
    "rotation_matrices",
    "rotation_model",
    "rotation",
    "propagator",
}


def settings_for_arc(settings, sources, rows, context):
    """Resolve logical source names and use one absolute origin for all receiver epochs."""
    opt = settings["precision_earth"]
    if not isinstance(opt, dict) or not _REQUIRED <= opt.keys() <= _REQUIRED | _OPTIONAL:
        raise ValueError("Invalid precision_earth fields. Require gravity, eop, rotation_eop, de440, degree and step_s")
    if _CONFLICT.intersection(settings) or ("process_profile" in opt and "orbit_process_noise" in settings):
        raise ValueError("Competing precision_earth dynamics, noise or rotation settings")
    if not {"mass_kg", "mu_km3_s2", "area_m2", "cr"} <= settings.get("orbit_context", {}).keys():
        raise ValueError("Declare precision orbit_context mass_kg, mu_km3_s2, area_m2 and cr")
    if "weather" in opt and ("cd" not in settings["orbit_context"] or opt["weather"] is None):
        raise ValueError("Drag requires explicit cd and weather")
    if not rows or any(
        "epoch" not in r or abs(gps_seconds(r["epoch"]) - r["tag"]) > 1e-6 or "eci_to_fixed" in r for r in rows
    ):
        raise ValueError("Precision GNSS requires matching GPS epoch and tag without pre-rotated observations")

    def asset(key):
        ref = opt[key]
        if not isinstance(ref, str) or ref not in sources or not sources[ref].is_file():
            raise ValueError(f"Expected declared precision source for {key}")
        return sources[ref]

    leads = opt.get("forecast_leads_s", [])
    if (
        not isinstance(leads, list)
        or len(leads) > 20000
        or any(type(v) not in (int, float) or not 0 < v <= 30 * 86400 for v in leads)
        or any(a >= b for a, b in zip(leads, leads[1:]))
    ):
        raise ValueError("Invalid precision forecast_leads_s. Use increasing positive seconds up to 30 days")
    if type(opt.get("forecast_covariance", False)) is not bool or (opt.get("forecast_covariance") and not leads):
        raise ValueError("forecast_covariance requires forecast_leads_s")
    if "receiver_calibration" in opt:
        calibration = opt["receiver_calibration"]
        if (
            not leads
            or not isinstance(calibration, dict)
            or set(calibration) != {"model", "history", "source", "issue_id", "finite_training"}
        ):
            raise ValueError(
                "Receiver calibration requires forecast leads, model, history, source, issue_id and finite_training"
            )
        if type(calibration["finite_training"]) is not bool or any(
            not isinstance(calibration[k], str) or not calibration[k].strip()
            for k in ("source", "issue_id", "model", "history")
        ):
            raise ValueError("Invalid precision receiver calibration fields")
        if any(calibration[k] not in sources for k in ("model", "history")):
            raise ValueError("Receiver calibration requires declared model and history sources")
    profile = GNSSProcessNoiseProfile.from_json(asset("process_profile")) if "process_profile" in opt else None
    count = settings.get("fit_count", len(rows) - settings.get("holdout_count", 1))
    acquisition = settings.get("acquisition_count", 6)
    if (
        type(count) is not int
        or type(acquisition) is not int
        or not 3 <= acquisition <= count - 3
        or count >= len(rows)
    ):
        raise ValueError("Precision GNSS requires separate acquisition, fit and withheld epochs")
    if (
        settings.get("product_mode", "broadcast") == "broadcast"
        and float(settings.get("cutoff_gps_s", rows[count - 1]["tag"])) > rows[count - 1]["tag"]
    ):
        raise ValueError("A broadcast product cannot include navigation after issuance")
    start = parse_time(rows[0]["epoch"], "GPS")
    eop = load_iers_eop(asset("rotation_eop"))

    def rotation(t):
        ep = at(start, t)
        ctx = FrameTransformContext(ep, eop.sample(ep)).orbit_frame_context(require_eop=True)
        return eci_to_ecef_rotation_context(0.0, ctx)

    orbit = precision_earth_orbit(
        epoch_julian_date(start, TimeScale.UTC),
        gravity_path=asset("gravity"),
        eop_path=asset("eop"),
        de440_path=asset("de440"),
        context=context,
        degree=opt["degree"],
        step_s=opt["step_s"],
        order=opt.get("order"),
        solar_area_m2=opt.get("solar_area_m2"),
        ocean_path=asset("ocean") if "ocean" in opt else None,
        quadrature=opt.get("quadrature", 8),
        weather=opt.get("weather"),
        spectral_density=tuple(settings.get("orbit_process_noise", (0.0,) * 3)),
    )
    if not opt.get("forecast_covariance") and any(round(v / orbit.step_s) * orbit.step_s != v for v in leads):
        raise ValueError("Native sampling requires forecast_leads_s on the integration grid")
    return orbit, rotation, profile


def run_precision(rows, product, orbit, rotation, profile, settings, fit_options, sources):
    options = dict(fit_options)
    args = {key: options.pop(key) for key in ("fit_count", "prior_eci")}
    config = PrecisionGNSSConfig(profile=profile, **options)
    result = recover_precision_gnss(rows, product, orbit, rotation, config=config, **args)
    opt = settings["precision_earth"]
    if not opt.get("forecast_leads_s"):
        return result
    end = result["records"][-1]
    t = end["time_s"]
    times = [float(t + dt) for dt in opt["forecast_leads_s"]]
    if opt.get("forecast_covariance"):
        forecast = forecast_precision_gnss(result, orbit, times, profile=profile)
    else:
        forecast = dict(
            times_s=times,
            states=sample_native(orbit, end["filtered_state"][:6], times, origin_s=t).tolist(),
            forecast_origin_s=t,
            state_source="filtered",
            measurement_assimilated=False,
        )
    if "receiver_calibration" in opt:
        from .od_receiver_calibration import apply_receiver_calibration_forecast

        args = dict(opt["receiver_calibration"])
        model = json.loads(sources[args.pop("model")].read_text(encoding="utf-8"))
        history = json.loads(sources[args.pop("history")].read_text(encoding="utf-8"))
        if not isinstance(history, list):
            raise ValueError("Expected a chronological list of receiver history records")
        # Normalized receiver tags are absolute GPS seconds. Decimal UTC
        # Julian dates would change both the time scale and its precision.
        origin = float(rows[0]["tag"]) + t
        if any(not isinstance(row, dict) or type(row.get("issue_time_s")) not in (float, int) for row in history):
            raise ValueError("Use numeric GPS issue_time_s in precision receiver history")
        attached = apply_receiver_calibration_forecast(
            {"forecast_origin_s": origin, "times_s": [origin + lead for lead in opt["forecast_leads_s"]]},
            model,
            history,
            **args,
        )
        forecast["receiver_calibration"] = attached["receiver_calibration"]
    result["precision_gnss"]["forecast"] = forecast
    return result


def forecast_rows(forecast, object_id):
    """Keep each prediction queryable, separate from observed holdout innovations."""
    rows = []
    for i, t in enumerate(forecast["times_s"]):
        row = dict(
            forecast_id=f"{object_id}:onp:{i}",
            time_s=t,
            horizon_s=t - forecast["forecast_origin_s"],
            object_id=object_id,
            partition="forecast",
            frame="ECI",
            state=forecast["states"][i][:6],
            units=["km"] * 3 + ["km/s"] * 3,
            measurement_assimilated=False,
        )
        if "covariances" in forecast:
            row["covariance"] = [line[:6] for line in forecast["covariances"][i][:6]]
        rows.append(row)
    return rows
