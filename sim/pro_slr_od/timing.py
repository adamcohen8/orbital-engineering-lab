"""Opt-in CRD elapsed seconds and sub-Julian-date station epoch offsets."""
from __future__ import annotations

import copy
import math

import numpy as np

from sim.dynamics.orbit.epoch import datetime_to_julian_date, julian_date_to_datetime
from sim.frame_time import parse_epoch, tai_minus_utc
from sim.slr_tracking import _normal_point_midnight


def slr_table_epoch_jd(row):
    """Select whole-second SSC intervals and daily reflector tables.

    Recover the observation's UTC second before recombining the two parts.
    A scalar JD can round across a transition by tens of microseconds.
    Rows without a precise offset retain their original scalar comparison.
    Never use this table key for continuous station motion or propagation.
    """
    jd = float(row["time_jd_utc"])
    if "epoch_offset_s" not in row:
        return jd
    midnight = math.floor(jd - 0.5) + 0.5
    second = math.floor((jd - midnight) * 86400.0 + float(row["epoch_offset_s"]))
    return midnight + second / 86400.0


def require_single_utc_offset(packet, *, rows=None, epoch_jd_utc=None):
    """Reject arcs where fixed 86400-second days lose a UTC leap second.

    Continuous preparation covers the entire source including H4 and its
    optional origin. Batch and pooled fits can omit sessions, so only their
    retained observations determine the elapsed-time span.
    """
    sessions = packet["sessions"]
    offsets = set()
    days = set()
    if epoch_jd_utc is not None:
        days.add(julian_date_to_datetime(epoch_jd_utc).date())

    def include(session, point):
        # H4 can exclude a nearby point, and scalar rounding can move a
        # late point to midnight. Check both sides of that conversion.
        days.add(_normal_point_midnight(point["seconds_of_day"], session).date())
        days.add(julian_date_to_datetime(point["time_jd_utc"]).date())

    if rows is None:
        for session in sessions:
            for key in ("start_utc", "end_utc"):
                offsets.add(tai_minus_utc(parse_epoch(session[key], "UTC")))
            for point in session["normal_points"]:
                include(session, point)
    else:
        for row in rows:
            _, session_index, point_index = row["measurement_id"].split(":")
            session = sessions[int(session_index)]
            include(session, session["normal_points"][int(point_index)])

    offsets.update(tai_minus_utc(parse_epoch(f"{day}T00:00:00Z", "UTC")) for day in days)
    if len(offsets) > 1:
        raise ValueError("Split CRD estimation arcs at UTC leap seconds")


def bind_precise_slr_epochs(rows, packets, *, reference_epoch=None):
    """Return copied rows and a reusable two-part UTC reference epoch.

    Match the original source hash, session/point identity, station and scalar
    JD before using its unrounded seconds-of-day. Keep scalar JDs for resource
    coverage/metadata, but do not subtract them to schedule propagation.
    ``epoch_offset_s`` is the small correction to each scalar station epoch;
    it requires the relative-light-time prediction contract. This does not
    make the force environment's scalar absolute epoch leap-second aware.
    """
    if not rows:
        raise ValueError("Precise SLR timing requires observations")
    points = {}
    for packet in packets:
        for si, session in enumerate(packet["sessions"]):
            for pi, point in enumerate(session["normal_points"]):
                seconds = float(point["seconds_of_day"])
                if not np.isfinite(seconds) or not 0 <= seconds < 86400:
                    raise ValueError("Precise SLR timing requires ordinary UTC seconds-of-day; leap seconds are unsupported")
                midnight = _normal_point_midnight(seconds, session)
                value = (datetime_to_julian_date(midnight), seconds,
                         str(session["station"]["code"]).upper(), float(point["time_jd_utc"]))
                key = (str(packet["source_sha256"]), f"crd:{si:04d}:{pi:04d}")
                if key in points:
                    raise ValueError("Duplicate precise SLR source/point identity")
                points[key] = value
    result = copy.deepcopy(rows)
    bound = []
    for row in result:
        key = (str(row["source_sha256"]), str(row["measurement_id"]))
        if key not in points:
            raise ValueError("Precise SLR timing source/point is missing")
        day, seconds, station, jd = points[key]
        if station != row["station_id"] or jd != float(row["time_jd_utc"]):
            raise ValueError("Precise SLR timing observation identity differs from the source")
        bound.append((day, seconds))
    reference = dict(reference_epoch) if reference_epoch is not None else dict(
        utc_midnight_jd=bound[0][0], seconds_of_day=bound[0][1])
    if set(reference) != {"utc_midnight_jd", "seconds_of_day"}:
        raise ValueError("Precise SLR reference requires a UTC midnight JD and seconds-of-day")
    midnight, seconds0 = float(reference["utc_midnight_jd"]), float(reference["seconds_of_day"])
    if (not np.isfinite(midnight) or midnight % 1 != .5
            or not np.isfinite(seconds0) or not 0 <= seconds0 < 86400):
        raise ValueError("Invalid precise SLR reference epoch")
    for row, (day, seconds) in zip(result, bound, strict=True):
        row["time_s"] = (day-midnight) * 86400. + (seconds-seconds0)
        offset = seconds - (float(row["time_jd_utc"])-day) * 86400.
        if not np.isfinite(offset) or abs(offset) > .001:
            raise ValueError("Precise SLR station epoch differs by more than Julian-date rounding")
        row["epoch_offset_s"] = offset
    return result, reference
