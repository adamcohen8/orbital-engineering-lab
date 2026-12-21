"""Cutoff-safe measurement preparation shared by ordinary OD and ORBINT."""

from __future__ import annotations

from collections import defaultdict
from math import cos, radians

import numpy as np
from scipy.linalg import block_diag, solve_triangular

from sim.data_io.time import parse_time
from sim.optical_tracking import ra_dec_to_los

from .augmented_dynamics import canonical_digest
from .measurement_signals import predict_signal
from .weighting import _safe_symmetric, validate_covariance_block

UNITS = {"optical": ["deg", "deg"], "position": ["km"] * 3, "radio": ["Hz"], "laser": ["s"], "gnss_code": ["m"]}


def number(x):
    if type(x) not in (int, float) or not np.isfinite(x):
        raise ValueError("Expected finite numeric data")
    return float(x)


def vector(x, n):
    if len(x) != n:
        raise ValueError("Wrong component count")
    return np.array([number(v) for v in x])


def angular_difference(observed, predicted):
    delta = np.asarray(observed) - np.asarray(predicted)
    delta[0] = (delta[0] + 180.0) % 360.0 - 180.0
    return delta


def fit_pointing(standards, *, before_s):
    """Estimate a common RA/Dec correction using earlier independent standards only."""
    if not standards or len({s["id"] for s in standards}) != len(standards):
        raise ValueError("Require distinct calibration standards")
    covariances, residuals = [], []
    for s in standards:
        if s["role"] != "standard" or not number(s["time_s"]) <= number(s["available_s"]) < number(before_s):
            raise ValueError("Standards must precede the observing pass")
        covariance = validate_covariance_block(s["covariance"], dimension=2)
        covariances.append(covariance)
        residuals.append(
            angular_difference(vector(s["observed"], 2), vector(s["reference"], 2))
        )

    # Assemble the independent standards as a square-root least-squares
    # problem.  Per-block scaling keeps 1e308 covariances invertible without
    # forming subnormal information matrices; the final common scaling keeps
    # the QR factorization well-conditioned when standards have very
    # different uncertainties.
    design_blocks, rhs_blocks = [], []
    for covariance, residual in zip(covariances, residuals, strict=True):
        marginal_scales = np.sqrt(np.diag(covariance))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            normalized = covariance / np.outer(marginal_scales, marginal_scales)
        factor = np.linalg.cholesky(_safe_symmetric(normalized))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            scaled_identity = np.eye(2) / marginal_scales[:, np.newaxis]
            scaled_residual = residual / marginal_scales
        design_blocks.append(solve_triangular(factor, scaled_identity, lower=True))
        rhs_blocks.append(solve_triangular(factor, scaled_residual, lower=True))
    design = np.vstack(design_blocks)
    rhs = np.concatenate(rhs_blocks)
    system_scale = max(float(np.max(np.abs(design))), float(np.max(np.abs(rhs))))
    if not np.isfinite(system_scale) or system_scale <= 0.0:
        raise ValueError("Pointing calibration system is nonfinite")
    design /= system_scale
    rhs /= system_scale
    orthogonal, triangular = np.linalg.qr(design, mode="reduced")
    bias = solve_triangular(triangular, orthogonal.T @ rhs, lower=False)
    inverse_triangular = (
        solve_triangular(triangular, np.eye(2), lower=False) / system_scale
    )
    cov = inverse_triangular @ inverse_triangular.T
    cov = _safe_symmetric(cov)
    return dict(
        bias_deg=bias.tolist(),
        covariance=cov.tolist(),
        standards_sha256=canonical_digest(standards),
        parents=[s["id"] for s in standards],
    )


def site_position(calibration, epoch_utc, time_s):
    """Use an epoch-specific EOP sample and a measured terrestrial station velocity."""
    from sim.dynamics.orbit.frames import frame_context_from_mapping, transform_position
    from sim.frame_time import epoch_julian_date

    c = calibration
    if "station_ecef_km" not in c:
        return vector(c["observer_eci_km"], 3).tolist()
    eop = c["eop"]
    fields = {"dut1_s", "xp_arcsec", "yp_arcsec", "dat_s"}
    if (
        set(eop) != fields
        or canonical_digest(eop) != c["eop_sha256"]
        or abs(number(c["eop_time_s"]) - time_s) > 1e-6
        or "observer_eci_km" in c
    ):
        raise ValueError("Missing or mismatched station Earth orientation sample")
    context = frame_context_from_mapping(
        dict(model="iau76_80_eop", **{k: number(v) for k, v in eop.items()}),
        jd_utc_start=epoch_julian_date(parse_time(epoch_utc), "UTC"),
    )
    position = vector(c["station_ecef_km"], 3)
    position += vector(c["station_velocity_km_s"], 3) * (time_s - number(c["site_epoch_s"]))
    return transform_position(position, "ecef", "eci", t_s=time_s, context=context).tolist()


def calibrated_direction(raw, calibration, *, epoch_utc, cutoff_s):
    """Reduce a previously reviewed optical row. Never infer a site or error model."""
    c = calibration
    if raw.get("correlation_object_norad_id") is None or not raw.get("parents"):
        raise ValueError("Missing reviewed identity or measurement lineage")
    if (
        raw["status"] != "accepted"
        or raw["frame"] != c["input_frame"]
        or c["output_frame"] != "ECI"
        or c["direction"] != "reduced_geometric"
        or raw["epoch_refers_to"] != "exposure-mid"
        or raw["timing_sync_state"] != "locked"
        or raw["station_id"] != c["station_id"]
        or raw["config_version"] != c["config_version"]
        or c["site_verified"] is not True
        or c["association"] not in ("independent", "catalog_assisted")
        or c["refraction_applications"] != 1
        or not c["eop_sha256"]
        or not c["correction_version"]
    ):
        raise ValueError("Unverified site, timing, frame, atmosphere or association")
    time = parse_time(raw["t_utc"]).tai_seconds - parse_time(epoch_utc).tai_seconds
    time += number(c["clock_offset_s"]) + number(c["clock_drift"]) * (time - number(c["reference_s"]))
    available = max(number(raw["available_s"]), number(c["available_s"]))
    if not (
        number(c["valid_from_s"]) <= time <= number(c["valid_to_s"])
        and time <= available <= number(cutoff_s)
        and number(c["standards_end_s"]) < time
    ):
        raise ValueError("Invalid calibration coverage or cutoff")
    ra, dec = vector([raw["ra_deg"], raw["dec_deg"]], 2) + vector(c["frame_media_delta_deg"], 2)
    bias = vector(c["pointing"]["bias_deg"], 2)
    ra, dec = (ra - bias[0]) % 360.0, dec - bias[1]
    if abs(dec) >= 90 or abs(cos(radians(dec))) < 1e-7:
        raise ValueError("Polar singularity requires a tangent-plane solution")
    sigma = vector([raw["sigma_ra_arcsec"], raw["sigma_dec_arcsec"]], 2) / 3600.0
    if c["ra_sigma"] == "ra_cos_dec":
        sigma[0] /= cos(radians(dec))
    elif c["ra_sigma"] != "ra":
        raise ValueError("Unknown RA uncertainty convention")
    jitter = number(raw["timing_sigma_ms"]) / 1000.0
    shared = number(c["shared_clock_sigma_s"])
    if min(sigma) <= 0 or not 0 <= shared <= jitter:
        raise ValueError("Invalid uncertainty or shared timing fraction")
    rate = vector(c["angular_rate_deg_s"], 2)
    cov = np.diag(sigma**2) + (jitter**2 - shared**2) * np.outer(rate, rate)
    pointing = np.linalg.cholesky(validate_covariance_block(c["pointing"]["covariance"], dimension=2))
    night = str(raw["station_id"]) + "/" + raw["session"]
    modes = {night + "/clock": (shared * rate).tolist()}
    for i in range(2):
        modes[f"{night}/pointing/{i}"] = pointing[:, i].tolist()
    for i, effect in enumerate(c["site_error_modes_deg"]):
        modes[f"{night}/site/{i}"] = vector(effect, 2).tolist()
    return dict(
        id=raw["measurement_client_uuid"],
        object=str(raw["correlation_object_norad_id"]),
        sensor="optical",
        units=UNITS["optical"],
        station=str(raw["station_id"]),
        night=night,
        pass_id=c["pass_id"],
        time_s=time,
        available_s=available,
        association=c["association"],
        revision=c["revision"],
        parents=raw["parents"],
        ancestry_complete=c.get("ancestry_complete") is True,
        observer_eci_km=site_position(c, epoch_utc, time),
        values=[float(ra), float(dec)],
        covariance=cov.tolist(),
        shared=modes,
        los_eci=ra_dec_to_los(ra, dec).tolist(),
        source=raw,
        calibration_sha256=canonical_digest(c),
        calibration_parents=c["pointing"]["parents"],
    )


def freeze_rows(records, *, cutoff_s):
    """Select one visible revision, retaining every rejected or alternative identity."""
    versions = defaultdict(list)
    for r in records:
        if number(r["available_s"]) <= number(cutoff_s):
            versions[r["id"]].append(r)
    admitted, rejected = [], []
    for group in versions.values():
        latest = max(number(r["revision"]) for r in group)
        candidates = [r for r in group if r["revision"] == latest]
        if len(candidates) != 1 or candidates[0]["association"] not in ("independent", "catalog_assisted"):
            rejected.extend(dict(row=r, reason="association_review") for r in group)
            continue
        winner = candidates[0]
        if not 0 <= number(winner["time_s"]) <= winner["available_s"]:
            raise ValueError("Invalid time of availability")
        rejected.extend(dict(row=r, reason="superseded") for r in group if r is not winner)
        admitted.append(winner)
    return sorted(admitted, key=lambda r: (r["time_s"], r["station"], r["id"])), rejected


def joint_noise(rows, *, shared_scale=1.0):
    """Load each common error once, even across objects and simultaneous sites."""
    sizes = [len(UNITS[r["sensor"]]) for r in rows]
    if not sizes or sum(sizes) > 2048 or number(shared_scale) < 0:
        raise ValueError("Require 1..2048 components and a nonnegative shared scale")
    blocks, modes = [], {}
    start = 0
    for row, n in zip(rows, sizes, strict=True):
        if row["units"] != UNITS[row["sensor"]]:
            raise ValueError("Unexpected observable units")
        blocks.append(validate_covariance_block(row["covariance"], dimension=n))
        for key, values in row["shared"].items():
            if not key or len(modes) > 512:
                raise ValueError("Invalid shared error identity or mode count")
            modes.setdefault(key, np.zeros(sum(sizes)))[start : start + n] = vector(values, n)
        start += n
    result = block_diag(*blocks)
    if modes:
        loadings = np.column_stack(list(modes.values())) * shared_scale
        result += loadings @ loadings.T
    return result


def reference_audit(records):
    """Parents must contain transitive source IDs including each original observation."""
    roles = defaultdict(set)
    unknown = []
    for r in records:
        if r["role"] not in ("measurement", "standard", "prior", "reference"):
            raise ValueError("Unknown evidence role")
        if not r["parents"] or r.get("ancestry_complete") is not True:
            unknown.append(r["id"])
        roles[r["role"]].update(r["parents"])
    return dict(
        unknown=unknown,
        shared_reference=sorted(roles["reference"] & (roles["measurement"] | roles["standard"] | roles["prior"])),
        shared_prior=sorted(roles["prior"] & (roles["measurement"] | roles["standard"])),
    )


def sensor_prediction(profile, request, calibration, **providers):
    """Route validated reduced observations to native OEL timing and correction owners."""
    required = {
        "radio": ("oscillator", "drift", "path", "carrier", "reduction"),
        "laser": ("reflector", "range_corrections", "station"),
        "gnss_code": ("orbits", "biases", "receiver_clock", "signal_pair"),
    }
    if profile not in required or not all(calibration.get(k) for k in required[profile]):
        raise ValueError("Unverified sensor profile or missing calibration products")
    if profile == "radio":
        if (
            calibration["reduction"] != "integrated_doppler"
            or calibration.get("stable_transmitter") is not True
            or request["observable"] != "doppler"
            or request["units"] != ["Hz"]
            or request["epoch_event"] != "receive"
            or number(request["integration_interval_s"]) <= 0
            or number(request["reference_frequency_hz"]) != number(calibration["carrier"])
            or request["participants"] != calibration["path"]
            or request["signal"]["sign"] != "received_minus_reference"
        ):
            raise ValueError("Unresolved radio bias, path or count convention")
    if profile == "gnss_code" and calibration.get("cycle_slip_screened") is not True:
        raise ValueError("Unreviewed receiver discontinuity")
    if profile == "laser" and (
        "aggregate_one_way_range_correction_km" not in request or calibration.get("reflector_verified") is not True
    ):
        raise ValueError("Unreviewed reflector or range correction")
    packet = predict_signal(dict(request, profile=profile), **providers)
    return dict(packet, calibration_sha256=canonical_digest(calibration))
