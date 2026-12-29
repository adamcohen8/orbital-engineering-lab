"""Explicit adapter for a receive-tagged CCSDS TDM 2.0 KVN radio subset."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path

from sim.data_io.common import digest, read_bytes
from sim.data_io.time import format_time, parse_time
from sim.data_io.tracking import parse_tracking
from sim.estimation.radiometric import CONTRACT, validate_radio
from sim.frame_time import TimeScale, epoch_julian_date, tai_minus_utc
from sim.observation_contracts import tracking_record_digest


def radio_tdm_rows(
    path, *, segment_index, epoch_utc, target, link, sigma, path_scale=None, signal=None, reference_frequency_hz=None
):
    """Return sealed rows and one source receipt. Count sigma is in converted Hz."""
    file = Path(path).absolute()
    raw = read_bytes(file)
    doc = parse_tracking(raw.decode("utf-8-sig"), integer_count_segment=segment_index)
    if type(segment_index) is not int or not 0 <= segment_index < len(doc.segments):
        raise ValueError("Select exactly one TDM radio segment")
    seg = doc.segments[segment_index]
    meta, records = seg["metadata"], seg["observations"]
    receipt = dict(path=str(file), sha256=digest(raw), bytes=len(raw), role="radio_tdm")
    base = parse_time(epoch_utc, "UTC")

    def timestamp(epoch):
        # Normalize CCSDS ordinal dates before doing exact microsecond
        # subtraction in one UTC leap interval.
        return datetime.fromisoformat(format_time(epoch, "UTC"))

    origin = timestamp(base)

    rx, tx = link["receiver"], link["uplink"]
    participants = ([tx["id"]] if tx else []) + [target, rx["id"]]
    names = list(dict.fromkeys(participants))
    required = dict(
        TIME_SYSTEM="UTC",
        MODE="SEQUENTIAL",
        TIMETAG_REF="RECEIVE",
        CORRECTIONS_APPLIED="NO",
        DATA_QUALITY="RAW",
        PATH=",".join(str(names.index(p) + 1) for p in participants),
    )
    required.update({f"PARTICIPANT_{i}": v for i, v in enumerate(names, 1)})
    kinds = {r["keyword"] for r in records}
    allowed = {"TRACK_ID"}
    if kinds == {"RANGE"}:
        if path_scale is None or signal is not None or reference_frequency_hz is not None:
            raise ValueError("TDM range needs explicit path scale only")
        required["RANGE_MODE"] = "COHERENT" if tx else "CONSTANT"
        if meta.get("RANGE_UNITS") not in ("km", "s"):
            raise ValueError("Require km or s TDM range")
        allowed.add("RANGE_UNITS")
    elif kinds == {"DOPPLER_COUNT"}:
        if path_scale is not None or signal is None or reference_frequency_hz is None:
            raise ValueError("TDM counts require signal and frequency without range scaling")
        required["DOPPLER_COUNT_ROLLOVER"] = "NO"
        allowed.update({"DOPPLER_COUNT_BIAS", "DOPPLER_COUNT_SCALE"})
        if not allowed - {"TRACK_ID"} <= meta.keys() or len(records) < 2:
            raise ValueError("Expected cumulative counts with explicit bias and scale")
    else:
        raise ValueError("Use a homogeneous RANGE or DOPPLER_COUNT segment")
    if any(meta.get(k) != v for k, v in required.items()) or set(meta) - set(required) - allowed:
        raise ValueError("Unsupported or inconsistent TDM radio metadata")
    rows = []
    for i, record in enumerate(records):
        ep = parse_time(record["epoch"], "UTC")
        if tai_minus_utc(base) != tai_minus_utc(ep):
            raise ValueError("Split TDM radio passes at UTC leap boundaries")
        instant = timestamp(ep)
        t = (instant - origin).total_seconds()
        if t < 0 and not (i == 0 and kinds == {"DOPPLER_COUNT"}):
            raise ValueError("Radio data precede problem origin")
        row = dict(
            kind="radio",
            measurement_contract=CONTRACT,
            measurement_id=f"radio-{receipt['sha256']}-{segment_index}-{i}",
            epoch_event="receive",
            time_s=t,
            epoch_utc=record["epoch"],
            time_system="UTC",
            time_jd_utc=epoch_julian_date(ep, TimeScale.UTC),
            time_tai_seconds=ep.tai_seconds,
            participants=participants,
            station_id=rx["id"],
            link=link,
            sigma=sigma,
            source_format="radio_tdm_2_0_kvn",
            source_sha256=receipt["sha256"],
            source_segment_index=segment_index,
            source_metadata=meta,
            source_keywords=[record["keyword"]],
        )
        if kinds == {"RANGE"}:
            row.update(
                observable="range",
                observed=record["value"],
                units=[meta["RANGE_UNITS"]],
                path_scale=path_scale,
                source_indices=[i],
                source_record=record,
            )
        else:
            count = record["value"]
            if not count.is_integer() or not 0 <= count < 2**53:
                raise ValueError("Expected exact cumulative integer count")
            if i == 0:
                continue
            previous = records[i - 1]
            dt = (instant - timestamp(parse_time(previous["epoch"], "UTC"))).total_seconds()
            scale, bias = float(meta["DOPPLER_COUNT_SCALE"]), float(meta["DOPPLER_COUNT_BIAS"])
            if not 0 < abs(scale) < float("inf") or count < previous["value"] or dt <= 0:
                raise ValueError("Invalid count scale, rollover or interval")
            hz = ((count - previous["value"]) / dt - bias) / scale
            row.update(
                observable="doppler",
                observed=hz,
                units=["Hz"],
                integration_interval_s=dt,
                reference_frequency_hz=reference_frequency_hz,
                signal=signal,
                source_indices=[i - 1, i],
                source_record=[previous, record],
            )
        validate_radio(row, target)
        row["record_sha256"] = tracking_record_digest(row)
        rows.append(copy.deepcopy(row))
    return rows, receipt
