"""Typed retained Cartesian histories. No inverse measurement model or implicit frame changes."""

from __future__ import annotations

import math

import numpy as np

from sim.review.od import _digest, _label, _number
from sim.review.visual_evidence import MAX_ROWS, Table, field
from sim.review.visual_presentation import caption
from sim.review.visual_transforms import shape

SCHEMA = "oel.visualization.spatial.v1"
XYZ = ["x_km", "y_km", "z_km"]
ECI = ["pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km"]
RIC = ["r_radial_km", "i_intrack_km", "c_crosstrack_km"]
VELOCITY = ["vx_km_s", "vy_km_s", "vz_km_s"]
OFFSET = ["dx_km", "dy_km", "dz_km"]
COV = ["cov_" + a + b for a in "xyz" for b in "xyz"]
ANGLES = ("raan_deg", "argp_deg", "true_anomaly_deg", "phase_deg")


def triple(value):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("Expected three Cartesian components")
    _number(*value)
    return np.array(value, dtype=float)


def spatial_packet(*, frame, role, provenance, rows):
    """Bind recorded km coordinates in the producer's right-handed basis."""
    data = dict(schema=SCHEMA, frame=frame, role=role, provenance=provenance, rows=rows)
    packet = dict(data=data, sha256=_digest(data))
    read_spatial(packet)
    return packet


def read_spatial(packet):
    from sim.estimation.covariance import validate_covariance

    shape(packet, "data sha256")
    data = packet["data"]
    shape(data, "schema frame role provenance rows")
    if data["schema"] != SCHEMA or _digest(data) != packet["sha256"]:
        raise ValueError("Changed spatial evidence")
    frame = data["frame"]
    shape(frame, "axes origin epoch time_scale orientation")
    for text in frame.values():
        caption(text)
    if frame["axes"] not in (
        "eci",
        "J2000",
        "EME2000",
        "inertial",
        "body_fixed",
        "ecef",
        "earth_moon_rotating",
        "rotating",
        "chief RIC",
    ):
        raise ValueError("Use recorded inertial, body-fixed, Earth–Moon rotating or chief RIC axes")
    if data["role"] not in ("simulation", "reconstruction", "geometry", "estimate"):
        raise ValueError("Use a separately labeled Cartesian reconstruction for raw range or bearing data")
    _label(data["provenance"])
    rows = data["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("Supply 1 to 10000 spatial records")
    fields = dict(
        time_s=field("number", "s", "epoch", "Elapsed from frame epoch"),
        object_id=field("string", None, "identity", "Object"),
        segment=field("string", None, "identity", "Uninterrupted arc"),
    )
    parsed, previous = [], {}
    for row in rows:
        shape(row, "time_s object_id segment position_km", "velocity_km_s displacement_km covariance_km2")
        _number(row["time_s"])
        caption(row["object_id"])
        _label(row["segment"])
        ident = row["object_id"]
        if row["time_s"] <= previous.get(ident, -math.inf):
            raise ValueError("Require increasing epochs per object")
        previous[ident] = row["time_s"]
        item = {k: row[k] for k in ("time_s", "object_id", "segment")}
        for key, keys, unit in (
            ("position_km", XYZ, "km"),
            ("velocity_km_s", VELOCITY, "km/s"),
            ("displacement_km", OFFSET, "km"),
        ):
            if key in row:
                if row[key] is not None:
                    triple(row[key])
                for k, v in zip(keys, row[key] if row[key] is not None else [None] * 3, strict=True):
                    fields[k] = field("number", unit, "component", key)
                    item[k] = v
        if "covariance_km2" in row:
            matrix = row["covariance_km2"]
            if not isinstance(matrix, list) or len(matrix) != 3:
                raise ValueError("Require a 3 by 3 position covariance in km²")
            for axis in matrix:
                triple(axis)
            validate_covariance(matrix, 3)
            for k, v in zip(COV, np.ravel(matrix).tolist(), strict=True):
                fields[k] = field("number", "km²", "covariance", "Position covariance in the recorded basis")
                item[k] = v
        parsed.append(item)
    meta = {k: data[k] for k in ("schema", "frame", "role", "provenance")}
    return dict(meta, sha256=packet["sha256"], availability="retained samples only"), {"spatial": Table(fields, parsed)}


def od_states(data):
    rows = []
    for sample in data["samples"]:
        estimate = sample["estimate"]
        rows.append(
            dict(
                object_id=data["object_id"],
                time_s=estimate["frame"]["elapsed_s"],
                segment="estimate",
                position_km=estimate["state"][:3],
                velocity_km_s=estimate["state"][3:],
                covariance_km2=[r[:3] for r in estimate["covariance"][:3]],
            )
        )
    # OD has already checked the full state and covariance. Do not expose residuals as positions.
    frame = data["samples"][0]["estimate"]["frame"]
    basis = {k: frame[k] for k in ("axes", "origin", "epoch", "time_scale")}
    payload = dict(
        schema=SCHEMA,
        frame=dict(basis, orientation="recorded OD axes"),
        role="estimate",
        provenance=data["source_sha256"],
        rows=rows,
    )
    return read_spatial(dict(data=payload, sha256=_digest(payload)))[1]["spatial"]


def elements_table(states, frame):
    """Use the Earth element owner. Suppress canonical substitutes for undefined angles."""
    from sim.dynamics.orbit.elements import rv_to_coe_eci

    if frame["axes"] not in ("eci", "J2000", "EME2000") or frame["origin"] not in ("Earth", "NAIF:399"):
        raise ValueError("Earth elements require Earth-centred inertial evidence")
    fields = {k: states.fields[k] for k in ("object_id", "segment", "time_s")}
    for k in ("a_km", "ecc", "inc_deg", *ANGLES):
        unit = "km" if k == "a_km" else "1" if k == "ecc" else "deg"
        fields[k] = field(
            "number",
            unit,
            "angle" if k in ANGLES else "element",
            "True anomaly, argument of latitude, or true longitude according to phase_basis" if k == "phase_deg" else k,
        )
    fields["phase_basis"] = field("string", None, "category", "Singularity-aware phase convention")
    rows = []
    for r in states.rows:
        entry = {k: r[k] for k in ("time_s", "object_id", "segment")}
        if all(r.get(k) is not None for k in XYZ + VELOCITY):
            coe = rv_to_coe_eci([r[k] for k in XYZ], [r[k] for k in VELOCITY])
            circular = coe.ecc <= 1e-10
            equatorial = abs(math.sin(math.radians(coe.inc_deg))) <= 1e-12
            entry.update(
                a_km=coe.a_km,
                ecc=coe.ecc,
                inc_deg=coe.inc_deg,
                raan_deg=None if equatorial else coe.raan_deg,
                argp_deg=None if circular or equatorial else coe.argp_deg,
                true_anomaly_deg=None if circular else coe.true_anomaly_deg,
                phase_deg=coe.true_anomaly_deg,
                phase_basis="true anomaly"
                if not circular
                else "true longitude"
                if equatorial
                else "argument of latitude",
            )
        rows.append(entry)
    return Table(fields, rows)
