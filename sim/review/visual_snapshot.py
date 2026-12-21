"""A bounded interchange for already authorized, completed revision snapshots.

The producer supplies permitted records. Cutoff projection takes place before
hashing or exposing any rows. This module never opens an investigation.
"""

from __future__ import annotations

from sim.review.od import _digest, _keys, _label, _number
from sim.review.visual_evidence import MAX_ROWS, Table, field

SCHEMA = "oel.visualization.snapshot.v1"
CLOCKS = (
    "simulation_time",
    "observation_cutoff",
    "investigation_time",
    "hypothesis_revision",
    "forecast_horizon",
    "computational_budget",
)
_PRODUCTS = {
    "orbit_candidates": ("simulation_time", "x_km", "y_km", "z_km"),
    "forecast_comparison": ("horizon_s", "scored_error_km"),
}
_COMMON = "candidate_id family available_s"
_OPTIONAL = "concept variant parent sensor independence_group segment".split()


def make_snapshot(
    *,
    product,
    revision,
    frame,
    constants,
    cutoff_s,
    rows,
    issued_s=0,
    mode="as_issued",
    parent=None,
    receipt_s=None,
    attempts=None,
):
    """Seal a visible forecast projection. All times share one elapsed-second origin."""
    if product not in _PRODUCTS or mode not in ("as_issued", "retrospective"):
        raise ValueError("Unsupported revision product or clock mode")
    _label(revision)
    if parent is not None:
        _label(parent)
        if parent == revision:
            raise ValueError("A revision cannot parent itself")
    _number(cutoff_s, issued_s)
    if issued_s > cutoff_s:
        raise ValueError("Forecast unavailable before its issuance")
    if receipt_s is not None:
        _number(receipt_s)
        if not issued_s <= receipt_s <= cutoff_s:
            raise ValueError("Revision receipt unavailable at this cutoff")
    if attempts is not None and (type(attempts) is not int or attempts < 0):
        raise ValueError("Supply total attempted trials, including failures")
    _keys(frame, "axes origin epoch time_scale")
    _label(*frame.values())
    if not isinstance(constants, dict) or not constants:
        raise ValueError("Supply the defining system constants with units in their names")
    _label(*constants)
    _number(*constants.values())
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("Supply a bounded nonempty revision")
    visible = []
    keys = set()
    families = {}
    for original in rows:
        if not isinstance(original, dict) or "available_s" not in original:
            raise ValueError("Missing availability")
        _number(original["available_s"])
        if original["available_s"] > cutoff_s:
            continue
        if original["available_s"] < issued_s:
            raise ValueError("Forecast row predates issuance")
        row = original.copy()
        extra = [k for k in _OPTIONAL if k in row]
        expected = _COMMON.split() + extra + list(_PRODUCTS[product])
        if product == "forecast_comparison":
            expected.append("scored_at_s")
        if set(row) != set(expected):
            raise ValueError("Unexpected or restricted field. Supply only authorized forecast records")
        _label(row["candidate_id"], row["family"], *(row[k] for k in extra))
        candidate = row["candidate_id"]
        if families.setdefault(candidate, row["family"]) != row["family"]:
            raise ValueError("Candidate family changed inside a revision")
        time = row[_PRODUCTS[product][0]]
        _number(time)
        key = (candidate, time)
        if key in keys:
            raise ValueError("Duplicate candidate and epoch")
        keys.add(key)
        if product == "forecast_comparison":
            if time < 0:
                raise ValueError("A forecast horizon must be nonnegative")
            scored = row["scored_at_s"]
            if scored is not None:
                _number(scored)
                if scored < max(row["available_s"], issued_s + time):
                    raise ValueError("Score predates availability or realization")
            if scored is None or scored > cutoff_s:
                row.update(scored_error_km=None, scored_at_s=None, status="pending")
            else:
                _number(row["scored_error_km"])
                if row["scored_error_km"] < 0:
                    raise ValueError("Position errors cannot be negative")
                row["status"] = "scored"
        else:
            _number(*(row[k] for k in _PRODUCTS[product]))
            row["status"] = "issued"
        visible.append(row)
    if not visible:
        raise ValueError("No rows are available at this cutoff")
    data = dict(
        schema=SCHEMA,
        product=product,
        revision=revision,
        parent=parent,
        issued_s=issued_s,
        receipt_s=receipt_s,
        attempts=attempts,
        frame=frame.copy(),
        constants=constants.copy(),
        cutoff_s=cutoff_s,
        mode=mode,
        status="completed",
        rows=visible,
    )
    return dict(data=data, sha256=_digest(data))


def read_snapshot(packet):
    data = packet["data"]
    _keys(packet, "data sha256")
    _keys(data, "schema product revision parent issued_s receipt_s attempts frame constants cutoff_s mode status rows")
    if data["schema"] != SCHEMA or data["status"] != "completed" or packet["sha256"] != _digest(data):
        raise ValueError("Require a verified completed revision")
    rows = data["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("Invalid revision rows")
    args = {k: v for k, v in data.items() if k not in ("status", "schema", "rows")}
    checked = make_snapshot(**args, rows=[{k: v for k, v in row.items() if k != "status"} for row in rows])
    if checked["sha256"] != packet["sha256"]:
        raise ValueError("Incomplete projection or restricted future data. Request a new authorized snapshot")
    fields = {
        k: field("string", None, "identity", k)
        for k in ["candidate_id", "family", *_OPTIONAL]
        if any(k in r for r in rows)
    }
    fields.update(
        status=field("string", None, "status", "Issued, scored or pending"),
        available_s=field("number", "s", "availability", "First available time"),
    )
    product = data["product"]
    if product == "forecast_comparison":
        fields.update(
            horizon_s=field("number", "s", "forecast_horizon", "Lead from fixed issuance"),
            scored_at_s=field("number", "s", "availability", "Score availability"),
            scored_error_km=field("number", "km", "comparison", "Recorded error, null until scored"),
        )
    else:
        fields["simulation_time"] = field("number", "s", "simulation_time", "Sample epoch in the forecast")
        for key in ("x_km", "y_km", "z_km"):
            fields[key] = field("number", "km", "forecast", key)
    metadata = dict(
        args,
        schema=SCHEMA,
        sha256=packet["sha256"],
        status="completed",
        role="as_issued_forecast" if data["mode"] == "as_issued" else "retrospective",
    )
    return metadata, {product: Table(fields, rows)}
