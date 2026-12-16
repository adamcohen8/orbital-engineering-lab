"""Normalize retained ILRS sources for the continuous precision-SLR workflow."""

from __future__ import annotations

import copy
from pathlib import Path

from sim.frame_time import parse_epoch, tai_minus_utc
from sim.observation_contracts import tracking_record_digest
from sim.pro_slr_od.media import attach_slr_media_inputs
from sim.slr_tracking import adapt_ilrs_crd_normal_points, parse_ilrs_crd_v2_normal_points
from sim.utils.io import sha256_regular_file_nofollow


def prepare_slr_rows(
    crd_path, station_catalog, *, epoch_jd_utc=None, correction_policy=None, sigma_floor_ps=6671.281904
):
    """Keep original correction flags; missing effects stay explicitly unmodeled.

    ``correction_policy`` supplies source-bound target/instrument/eccentricity
    corrections. It cannot overwrite a CRD-applied troposphere disposition.
    """
    path = Path(crd_path).absolute()
    packet = parse_ilrs_crd_v2_normal_points(path)
    # Elapsed time in this adapter uses scalar UTC Julian dates. A leap
    # second would otherwise alias midnight or shorten an inter-session gap.
    offsets = {
        tai_minus_utc(parse_epoch(session[key], "UTC"))
        for session in packet["sessions"]
        for key in ("start_utc", "end_utc")
    }
    if len(offsets) > 1:
        raise ValueError("Split CRD estimation arcs at UTC leap seconds")
    adapted = adapt_ilrs_crd_normal_points(packet, station_catalog=station_catalog, sigma_floor_ps=sigma_floor_ps)
    if adapted.get("omitted_sessions"):
        raise ValueError("SLR source has unsupported observations; review exclusions explicitly")
    rows = attach_slr_media_inputs(adapted["measurement_rows"], packet)
    if not rows:
        raise ValueError("SLR source contains no supported normal points")
    epoch = float(epoch_jd_utc if epoch_jd_utc is not None else rows[0]["time_jd_utc"])
    for row in rows:
        _, session_index, point_index = row["measurement_id"].split(":")
        session = packet["sessions"][int(session_index)]
        point = session["normal_points"][int(point_index)]
        if not 0 <= point["seconds_of_day"] < 86400:
            raise ValueError("CRD seconds of day outside scalar UTC range, including leap seconds")
        row["source_record"] = copy.deepcopy(point)
        row["source_metadata"] = {k: copy.deepcopy(session[k]) for k in ("start_utc", "end_utc", "station", "target")}
        row["time_system"] = "UTC"
        row["participants"] = [row["station_id"], row["target_metadata"]["name"], row["station_id"]]
        row["signal"] = {
            "configuration_id": point["system_configuration_id"],
            "detector_channel": point["detector_channel"],
            "configuration_records": copy.deepcopy(session["configuration_records"]),
        }
        row["kind"] = "slr"
        row["time_s"] = (row["time_jd_utc"] - epoch) * 86400.0
        row["measurement_id"] = packet["source_sha256"] + ":" + row["measurement_id"]
        row["corrections"] = {
            name: {"status": "unmodeled"}
            for name in ("center_of_mass", "target_signature", "station_eccentricity", "instrument")
        }
        policy = copy.deepcopy((correction_policy or {}).get(row["station_id"], {}))
        if set(policy) - set(row["corrections"]):
            raise ValueError("SLR policy may only supply target/instrument/eccentricity corrections")
        row["corrections"].update(policy)
        if row["correction_flags"].get("center_of_mass_applied"):
            if policy.get("center_of_mass", {}).get("status") == "model":
                raise ValueError("cannot model a CRD-applied target center-of-mass correction twice")
            row["corrections"]["center_of_mass"] = {"status": "applied", "source_sha256": packet["source_sha256"]}
        row["corrections"]["troposphere"] = {
            "status": "applied" if row["correction_flags"].get("tropospheric_refraction_applied") else "model",
            "source_sha256": packet["source_sha256"],
        }
        original_station = station_catalog[row["station_id"]]
        for key in ("velocity_ecef_km_year", "reference_epoch_jd_utc"):
            if key in original_station:
                row["station_metadata"][key] = copy.deepcopy(original_station[key])
        row["record_sha256"] = tracking_record_digest(row)
    digest, size = sha256_regular_file_nofollow(path, max_bytes=64 * 1024 * 1024)
    if digest != packet["source_sha256"]:
        raise ValueError("SLR input changed during normalization")
    return {
        "epoch_jd_utc": epoch,
        "rows": rows,
        "source": {"path": str(path), "sha256": digest, "bytes": size, "role": "ILRS_CRD_observations"},
        "unmodeled_effects_require_review": True,
    }


def bind_slr_session_noise(problem, noise):
    """Represent CRD session covariance as white noise plus shared offset states."""
    import numpy as np
    from scipy.linalg import block_diag

    from sim.pro_slr_od.measurement_noise import SlrSessionNoise
    from sim.slr_tracking import C_LIGHT_KM_S

    if noise.session_drift_sigma_m_per_600s or problem.get("epoch_covariances") or "slr_acquisition" in problem:
        raise ValueError("Mixed CRD session noise requires offset-only sessions without joint overrides or acquisition")
    if noise.session_sigma_m and not problem.get("batch_policy", {}).get("use_initial_prior"):
        raise ValueError("Declare initial prior use to preserve CRD session covariance in batch")
    result = copy.deepcopy(problem)
    sessions = set()
    white = SlrSessionNoise(noise.white_floor_m, 0.0)
    for r in result["measurements"]:
        if r["kind"] != "slr":
            continue
        if r.get("record_sha256") != tracking_record_digest(r) or "pass_id" in r:
            raise ValueError("Expected unmodified CRD normal points")
        digest, local = r["measurement_id"].split(":", 1)
        if digest != r["source_sha256"] or not local.startswith("crd:"):
            raise ValueError("Expected source-bound CRD session")
        sigma = float(np.sqrt(white.covariance_km2([dict(r, measurement_id=local)])[0, 0]))
        r.update(
            pass_id=r["measurement_id"].rsplit(":", 1)[0],
            session_noise=noise.policy(),
            original_record_sha256=r["record_sha256"],
            original_sigma_range_km=r["sigma_range_km"],
            sigma_range_km=sigma,
            sigma_time_of_flight_s=2 * sigma / C_LIGHT_KM_S,
        )
        r["record_sha256"] = tracking_record_digest(r)
        if r["time_s"] <= result["fit_through_s"]:
            sessions.add((r["station_id"], r["pass_id"]))
    if not sessions:
        raise ValueError("Expected CRD fit sessions")
    if noise.session_sigma_m:
        if any((r["station_id"], r["pass_id"]) not in sessions for r in result["measurements"] if r["kind"] == "slr"):
            raise ValueError("New forecast sessions require an independent noise model")
        for station, session in sorted(sessions):
            result.setdefault("parameters", []).append(
                dict(
                    name=f"slr/{station}/{session}",
                    kind="range_bias",
                    station_id=station,
                    pass_id=session,
                    unit="km",
                    step=1e-5,
                )
            )
            result["initial_state"].append(0.0)
        result["initial_covariance"] = block_diag(
            result["initial_covariance"], np.eye(len(sessions)) * (noise.session_sigma_m / 1000) ** 2
        ).tolist()
    return result
