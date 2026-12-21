"""Bindings shared by the native comparison issuer and the observation archive."""

import math

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.uncertainty_propagation import UncertaintyLedger, UncertaintySource, build_uncertainty_packet

from .competition import _fields, _number
from .delivery import _seal

PROFILES = {"ground", "optical", "pv", "radio", "laser", "gnss_code", "camera"}
OBSERVATIONS = "oel.orbint.native_observations.v1"
ISSUE = "oel.orbint.native_issue.v1"
RESULT = "oel.orbint.native_comparison.v1"


def text(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Expected a nonempty identifier")
    return value


def digest(value):
    if len(text(value)) != 64 or set(value) - set("abcdef0123456789"):
        raise ValueError("Pin a SHA-256 digest")
    return value


def unique(ids):
    names = [text(name) for name in ids]
    if not names or len(set(names)) != len(names):
        raise ValueError("Require unique nonempty IDs")
    return names


def schedule(rows):
    """One scalar per accepted component. Preserve the rejected source records."""
    if not isinstance(rows, list):
        raise ValueError("Expected a row list")
    sources, measurements, channels = {}, {}, set()
    for row in rows:
        _fields(row, "row_id measurement_id source_id profile component epoch_s frame time_system units mask reason")
        for name in ("measurement_id", "source_id", "profile", "component", "frame", "time_system", "units"):
            text(row[name])
        _number(row["epoch_s"])
        if type(row["mask"]) is not bool or (row["mask"] and row["reason"] is not None):
            raise ValueError("Declare inclusion or an explicit edit reason")
        if not row["mask"]:
            text(row["reason"])
        mid, source = row["measurement_id"], row["source_id"]
        identity = tuple(row[k] for k in ("source_id", "profile", "frame", "time_system", "epoch_s"))
        if sources.setdefault(source, mid) != mid or measurements.setdefault(mid, identity) != identity:
            raise ValueError("Duplicate or inconsistent source record")
        # Time of flight and its range equivalents are one datum.
        key = (mid, "laser" if row["profile"] == "laser" else row["component"])
        if key in channels:
            raise ValueError("Duplicate native source component")
        channels.add(key)
    unique(r["row_id"] for r in rows)
    return [r for r in rows if r["mask"]]


def calibration_domain(rows, regime):
    active = schedule(rows)
    return dict(
        regime=text(regime),
        dimension=len(active),
        components=[{k: r[k] for k in ("profile", "component", "units", "frame", "time_system")} for r in active],
    )


def observation_packet(arc_id, rows, values):
    """Collect delivered scalars independently of forecasts, including partial delivery."""
    ids = {r["row_id"] for r in schedule(rows)}
    if not isinstance(values, dict) or not set(values) <= ids:
        raise ValueError("Unexpected, edited or unknown observation")
    return _seal(
        dict(
            schema=OBSERVATIONS,
            arc_id=text(arc_id),
            schedule_sha256=canonical_digest(rows),
            values={k: _number(v) for k, v in values.items()},
        )
    )


def draw_design(draws, method):
    if not isinstance(draws, list) or not draws or method not in ("finite", "iid"):
        raise ValueError("Declare a finite distribution or iid draws")
    ids, weights, sampled = [], [], None
    for draw in draws:
        _fields(draw, "id weight parameters")
        ids.append(draw["id"])
        weights.append(_number(draw["weight"]))
        parameters = draw["parameters"]
        if not isinstance(parameters, dict) or (len(draws) > 1 and not parameters):
            raise ValueError("Declare shared parameter draws")
        for source, value in parameters.items():
            text(source)
            if isinstance(value, list) and value:
                for v in value:
                    _number(v)
            else:
                _number(value)
        shape = {k: len(v) if isinstance(v, list) else None for k, v in parameters.items()}
        if sampled is not None and sampled != shape:
            raise ValueError("All draws must sample the same sources")
        sampled = shape
    if min(weights) <= 0 or not math.isclose(math.fsum(weights), 1.0, rel_tol=1e-12):
        raise ValueError("Require positive normalized draw weights")
    if method == "iid" and (len(ids) < 2 or min(weights) != max(weights)):
        raise ValueError("Require at least two equally weighted iid draws")
    return unique(ids), set(sampled)


def uncertainty(rows, common, additional, sampled):
    """Use joint native-coordinate blocks. Independent sources may each span all epochs."""
    if not isinstance(common, list) or not common or not isinstance(additional, list):
        raise ValueError("Declare shared measurement uncertainty and additional sources")
    ids = [row["row_id"] for row in rows]
    units = [row["units"] for row in rows]
    sources = []
    for block in common + additional:
        _fields(block, "source_id order units covariance provenance")
        name = text(block["source_id"])
        if name in sampled:
            raise ValueError("Sampled uncertainty cannot also enter the predictive covariance")
        if block["order"] != ids or block["units"] != units:
            raise ValueError("Covariance component order or units mismatch")
        raw = np.asarray(block["covariance"])
        if raw.shape != (len(ids), len(ids)) or raw.dtype.kind not in "iuf":
            raise ValueError("Expected a full joint native covariance block")
        sources.append(
            UncertaintySource(
                name, "native", raw, units=units, scope="prediction", provenance=text(block["provenance"])
            )
        )
    ledger = UncertaintyLedger(tuple(sources))
    ledger.assert_single_use({"native": ledger.source_ids})
    cov = ledger.covariance()
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Require positive definite joint prediction covariance") from exc
    packet = build_uncertainty_packet(ledger=ledger, metadata=dict(order=ids, units=units))
    return cov.tolist(), packet
