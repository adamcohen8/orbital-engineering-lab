"""Observable identities and unit transforms shared by tracking prediction and review."""

from __future__ import annotations

import copy
import re

import numpy as np

from sim.observation_contracts import tracking_record_digest
from sim.slr_tracking import C_LIGHT_KM_S, SLR_TWO_WAY_CONTRACT

GROUND = {"azimuth_deg": "deg", "elevation_deg": "deg", "range_km": "km", "range_rate_km_s": "km/s"}
PV = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")
EVENT = {0: "receive", 1: "bounce", 2: "transmit"}


def verify_observation(row, inertial_frame=None):
    """Reject ambiguous units and identities before a prediction or update."""
    if row.get("instantaneous_od_ready") is False:
        raise ValueError("Native segment requires a dedicated measurement model before estimation")
    if row.get("source_format") == "radio_tdm_2_0_kvn" and not row.get("source_record"):
        raise ValueError("Radio TDM requires the original record")
    if "source_record" in row and row.get("source_format") in {"ccsds_tdm_2_0_kvn", "ilrs_crd_v2", "radio_tdm_2_0_kvn"}:
        if not row.get("record_sha256") or not row.get("source_sha256"):
            raise ValueError("Normalized source observation requires record and file digests")
    if "record_sha256" in row and row["record_sha256"] != tracking_record_digest(row):
        raise ValueError("Observation record digest mismatch")
    if "source_sha256" in row and not re.fullmatch("[a-f0-9]{64}", str(row["source_sha256"])):
        raise ValueError("Invalid observation source digest")
    if not isinstance(row.get("measurement_id"), str) or not row["measurement_id"]:
        raise ValueError("An observation requires a measurement_id")
    if not np.isfinite(row["time_s"]) or ("time_jd_utc" in row and not np.isfinite(row["time_jd_utc"])):
        raise ValueError("Nonfinite observation epoch")
    if row.get("time_system", "UTC") != "UTC":
        raise ValueError("Tracking requires UTC tags and elapsed SI seconds")
    axes = row.get("inertial_frame", inertial_frame)
    if axes is not None and (axes not in ("EME2000", "GCRF") or (inertial_frame and axes != inertial_frame)):
        raise ValueError("Incompatible tracking inertial frame")
    if "clock_offset_s" in row or "frame_epoch_jd_utc" in row:
        raise ValueError("Clock offsets must use declared model slots")
    kind = row["kind"]
    if kind in ("pv", "optical") and "units" in row and list(row["units"]) != components(row)[1]:
        raise ValueError("Observable units disagree with the declared component order")
    if kind == "optical":
        observer = np.asarray(row.get("observer_eci_km"), dtype=float)
        if observer.shape != (3,) or not np.isfinite(observer).all():
            raise ValueError("optical observer_eci_km must contain three finite values")
        angles = np.asarray([row.get("ra_deg"), row.get("dec_deg")], dtype=float)
        if angles.shape != (2,) or not np.isfinite(angles).all() or not -90.0 <= angles[1] <= 90.0:
            raise ValueError("Optical RA/Dec values must be finite and declination must be within [-90, 90].")
    if kind == "radio":
        from sim.estimation.radiometric import validate_radio

        validate_radio(row)
    elif row.get("integration_interval_s") is not None:
        raise ValueError("Count intervals require an integrated measurement model")
    if kind in ("ground", "slr"):
        station = row["station"] if kind == "ground" else row["station_metadata"]
        if not row.get("station_id") or station.get("id", row["station_id"]) != row["station_id"]:
            raise ValueError("Inconsistent station identity")
    if kind != "slr" and (row.get("corrections") or row.get("correction_flags")):
        raise ValueError("Unresolved corrections on reduced or Cartesian data")
    if kind == "ground":
        names = row["components"]
        if not names or len(set(names)) != len(names) or set(names) - GROUND.keys():
            raise ValueError("Expected unique reduced geometric components")
        declared = row.get("units", [GROUND[k] for k in names])
        if list(declared) != [GROUND[k] for k in names]:
            raise ValueError("Ground component units disagree")
        if "vector" in row and not np.array_equal(row["vector"], [row["values"][k] for k in names]):
            raise ValueError("Conflicting ground observations")
    if kind == "slr":
        if row.get("units", ["s"]) != ["s"]:
            raise ValueError("SLR flight time is in seconds")
        if row.get("measurement_contract", SLR_TWO_WAY_CONTRACT) != SLR_TWO_WAY_CONTRACT:
            raise ValueError("Unsupported SLR measurement contract")
        if isinstance(row["epoch_event"], bool) or row["epoch_event"] not in EVENT:
            raise ValueError("Invalid SLR epoch event")
        if not np.isfinite(row["observed_time_of_flight_s"]) or row["observed_time_of_flight_s"] <= 0:
            raise ValueError("SLR time of flight must be positive")
        for seconds, km in (
            ("observed_time_of_flight_s", "observed_two_way_range_km"),
            ("sigma_time_of_flight_s", "sigma_range_km"),
        ):
            if (
                seconds in row
                and km in row
                and not np.isclose(row[seconds] * C_LIGHT_KM_S / 2, row[km], rtol=1e-12, atol=0)
            ):
                raise ValueError("SLR time and range units disagree")


def components(row):
    """Return numerical order, fit units and conversion from fit to source units."""
    if row["kind"] == "gnss":
        names = (
            [m["sv"] + "_code_m" for m in row["receiver_epoch"]["signals"]]
            if row["mode"] == "code"
            else ["ecef_x_m", "ecef_y_m", "ecef_z_m"]
        )
        return names, ["m"] * len(names), np.ones(len(names))
    if row["kind"] == "radio":
        return [row["observable"]], row["units"], np.ones(1)
    if row["kind"] == "ground":
        names = list(row["components"])
        return names, [GROUND[k] for k in names], np.ones(len(names))
    if row["kind"] == "optical":
        return ["ra_deg", "dec_deg"], ["deg", "deg"], np.ones(2)
    if row["kind"] == "slr":
        return ["one_way_equivalent_range_km"], ["km"], np.array([2 / C_LIGHT_KM_S])
    n = len(row["vector"])
    return list(PV[:n]), (["km"] * 3 + ["km/s"] * 3)[:n], np.ones(n)


def correction(name, status, source, value, units, operation, version):
    return dict(
        name=name,
        status=status,
        source=source,
        value=copy.deepcopy(value),
        sign=np.sign(value).astype(int).tolist() if value is not None else None,
        units=units,
        operation=operation,
        model_version=version,
    )


def record(row, audit, observed, angular, *, frame, target):
    names, units, scale = components(row)
    kind = row["kind"]
    source = row.get("source_sha256")
    station = row.get("station_id")
    participants = row.get("participants")
    if participants is None and target:
        if kind == "slr":
            participants = [station, target, station]
        elif kind == "ground":
            participants = [target, station]
        else:
            participants = [target]
    native = [row["observed_time_of_flight_s"]] if kind == "slr" else observed.tolist()
    return dict(
        measurement_id=row["measurement_id"],
        kind=kind,
        record_sha256=tracking_record_digest(row),
        source_sha256=source,
        source_format=row.get("source_format", "inline"),
        source_record_ids=row.get("source_indices", [row["measurement_id"]]),
        source_segment_index=row.get("source_segment_index"),
        source_record=copy.deepcopy(row.get("source_record")),
        source_metadata=copy.deepcopy(row.get("source_metadata")),
        station_id=station,
        evaluated_station_ecef_km=audit.get("station_ecef_km"),
        calibration_records=copy.deepcopy(row.get("calibration_records")),
        slr_media=copy.deepcopy(row.get("slr_media")),
        range_supplements=copy.deepcopy(row.get("range_supplements")),
        sensor_id=row.get("sensor_id", station),
        station=copy.deepcopy(row.get("station_metadata", row.get("station"))),
        antenna=copy.deepcopy(row.get("antenna")),
        participants=copy.deepcopy(participants),
        source_keywords=copy.deepcopy(row.get("source_keywords")),
        signal=copy.deepcopy(row.get("signal")),
        reference_frequency_hz=row.get("reference_frequency_hz"),
        integration_interval_s=row.get("integration_interval_s"),
        normal_point_window_s=row.get("normal_point_window_s"),
        quality={
            k: copy.deepcopy(row[k])
            for k in (
                "quality_flags",
                "data_quality_alert",
                "return_rate_percent",
                "signal_to_noise_ratio",
                "raw_range_count",
            )
            if k in row
        },
        epoch=dict(
            time_s=row["time_s"],
            utc=row.get("epoch_utc"),
            jd_utc=row.get("time_jd_utc"),
            tai_seconds=row.get("time_tai_seconds"),
            scale="UTC" if "time_jd_utc" in row else "elapsed_s",
            event=EVENT[row["epoch_event"]] if kind == "slr" else ("receive" if kind == "radio" else "instantaneous"),
        ),
        frame=row.get("inertial_frame", frame),
        components=names,
        units=units,
        native_components=["observed_time_of_flight_s"] if kind == "slr" else names,
        native_units=["s"] if kind == "slr" else units,
        native_observed=native,
        native_per_fit_unit=scale.tolist(),
        wrapped_components=[names[i] for i in sorted(angular)],
        convention=row["signal"]["sign"]
        if kind == "radio" and row["observable"] == "doppler"
        else "positive receding"
        if "range_rate_km_s" in names
        else None,
        dependencies=audit["dependencies"],
        corrections=audit["ledger"],
        source_dispositions=copy.deepcopy(row.get("corrections", {})),
        source_flags=copy.deepcopy(row.get("correction_flags", {})),
        events=audit["events"],
    )


def evidence(value, records, dynamics, *, derivatives=True):
    """Convert a complete simultaneous block, including off-diagonal covariance."""
    scale = np.concatenate([r["native_per_fit_unit"] for r in records])
    order = [[r["measurement_id"], name] for r in records for name in r["components"]]
    original = np.concatenate([r["native_observed"] for r in records])
    result = {key: matrix.tolist() for key, matrix in value.items() if key != "jacobian"}
    result.update(
        schema="oel.tracking_measurement.v1",
        valid=True,
        rejection_reason=None,
        records=records,
        order=order,
        parameter_order=list(dynamics.state_names),
        parameter_units=list(dynamics.state_units),
        residual_convention="observed_minus_computed",
        jacobian=value["jacobian"].tolist() if derivatives else None,
        native_order=[[r["measurement_id"], name] for r in records for name in r["native_components"]],
        native_observed=original.tolist(),
        native_predicted=(scale * value["predicted"]).tolist(),
        native_innovation=(scale * value["innovation"]).tolist(),
        native_covariance=(value["covariance"] * np.outer(scale, scale)).tolist(),
        native_jacobian=(scale[:, None] * value["jacobian"]).tolist() if derivatives else None,
    )
    return result


def slr_visibility(evidence):
    """Summarize both legs, including legacy cases run without a mask."""
    events = [
        row["events"]
        for groups in evidence.values()
        for group in groups
        for row in group["records"]
        if row["kind"] == "slr"
    ]
    if not events:
        return None
    return {
        "normal_points": len(events),
        "below_horizon": sum(not event["above_horizon"] for event in events),
        "minimum_predicted_elevation_deg": min(
            min(event["transmit_elevation_deg"], event["receive_elevation_deg"]) for event in events
        ),
        "mask_deg": events[0]["minimum_elevation_deg"],
    }
