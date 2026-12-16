"""Issue policy for continuous OD. Only causal filter evidence enters the decision.

Position uncertainty is the square root of the trace of the position covariance.
This formal RMS radius has no implicit coverage probability or flight qualification.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from sim.estimation.covariance import validate_covariance

_REQUIRED = {"max_age_s", "max_position_sigma_m", "max_rejected_fraction"}
_DEFAULTS = dict(min_accepted_epochs=3, warning_fraction=0.9, min_nis_per_dof=None, max_nis_per_dof=None)


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def validate_policy(policy):
    """Return a copy with explicit defaults. The three physical limits have no defaults."""
    if not isinstance(policy, Mapping) or not _REQUIRED <= policy.keys() <= _REQUIRED | _DEFAULTS.keys():
        raise ValueError(
            "Specify max_age_s, max_position_sigma_m and max_rejected_fraction with only known quality limits"
        )
    p = {**_DEFAULTS, **policy}
    if _count(p["min_accepted_epochs"], "min_accepted_epochs") < 3:
        raise ValueError("At least three accepted epochs are required")
    for name in _REQUIRED | {"warning_fraction"}:
        _number(p[name], name)
    if p["max_rejected_fraction"] > 1 or not 0 < p["warning_fraction"] <= 1:
        raise ValueError("Invalid policy fraction")
    if p["max_position_sigma_m"] == 0:
        raise ValueError("max_position_sigma_m must be positive")
    lo, hi = p["min_nis_per_dof"], p["max_nis_per_dof"]
    if lo is not None:
        _number(lo, "min_nis_per_dof")
    if hi is not None:
        _number(hi, "max_nis_per_dof")
        if hi == 0 or (lo is not None and lo > hi):
            raise ValueError("Invalid NIS per degree of freedom limits")
    return p


def _radius(state, covariance, dimension):
    x = np.asarray(state, dtype=float)
    if x.shape != (dimension,) or not np.isfinite(x).all():
        raise ValueError("Invalid state dimension or value")
    p = validate_covariance(covariance, dimension)
    radius = math.sqrt(float(np.trace(p[:3, :3]))) * 1000
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Expected finite, positive position uncertainty")
    return radius


def assess_solution(report, policy, *, issued_at_s, ephemeris=()):
    """Apply explicit issue limits to verified continuous OD results and forecast samples.

    All epochs use the same seconds since the problem epoch. Rejected observations
    contribute to NIS and never reset the data age. No holdout residual is used.
    Invalid or incomplete inputs raise before a disposition can be produced.
    """
    p = validate_policy(policy)
    issued = _number(issued_at_s, "issued_at_s")
    ident = report["identifiability"]
    dimension = _count(ident["dimension"], "dimension")
    rank = _count(ident["data_rank"], "data_rank")
    if not 6 <= dimension or rank > dimension:
        raise ValueError("Invalid OD rank or state dimension")
    rows = report["records"]
    if not rows:
        raise ValueError("Missing filter epochs")
    previous = -1.0
    accepted = dof = 0
    last = None
    nis = 0.0
    for row in rows:
        t = _number(row["time_s"], "time_s")
        if not previous < t <= issued:
            raise ValueError("Filter epochs must increase and cannot exceed issue time")
        previous = t
        if type(row["measurement_accepted"]) is not bool:
            raise ValueError("Missing measurement decision")
        if row["measurement_accepted"]:
            last = t
            accepted += 1
        n = _count(row["measurement_dimension"], "measurement_dimension")
        if n < 1 or n != len(row["innovation"]):
            raise ValueError("Inconsistent innovation dimension")
        dof += n
        nis += _number(row["nis"], "nis")
    if _count(report["accepted_count"], "accepted_count") != accepted or not math.isfinite(nis):
        raise ValueError("Inconsistent filter statistics")
    sigma = _radius(rows[-1]["filtered_state"], rows[-1]["filtered_covariance"], dimension)
    peak, peak_time = sigma, previous
    for index, sample in enumerate(ephemeris):
        t = _number(sample["time_s"], "ephemeris time_s")
        if t < previous or (index and t == previous):
            raise ValueError("Ephemeris epochs must increase from the terminal epoch")
        previous = t
        radius = _radius(sample["state"], sample["covariance"], dimension)
        if radius > peak:
            peak, peak_time = radius, t

    age = None if last is None else issued - last
    rejected_fraction = (len(rows) - accepted) / len(rows)
    ratio = nis / dof
    metrics = dict(
        accepted_epochs=accepted,
        rejected_epochs=len(rows) - accepted,
        last_accepted_s=last,
        age_s=age,
        rejected_fraction=rejected_fraction,
        nis_per_dof=ratio,
        data_rank=rank,
        dimension=dimension,
        position_sigma_m=sigma,
        peak_position_sigma_m=peak,
        peak_time_s=peak_time,
        evaluated_through_s=previous,
    )
    checks = []
    failures = {}

    def check(name, value, comparison, limit, on_failure):
        passed = value is not None and (value <= limit if comparison == "<=" else value >= limit)
        checks.append(dict(name=name, value=value, comparison=comparison, limit=limit, passed=passed))
        if not passed:
            failures[name] = on_failure

    check("accepted_epochs", accepted, ">=", p["min_accepted_epochs"], "rejected")
    check("data_rank", rank, ">=", dimension, "unobservable")
    check("age_s", age, "<=", p["max_age_s"], "stale")
    check("peak_position_sigma_m", peak, "<=", p["max_position_sigma_m"], "rejected")
    check("rejected_fraction", rejected_fraction, "<=", p["max_rejected_fraction"], "rejected")
    for bound, op in (("min", ">="), ("max", "<=")):
        limit = p[f"{bound}_nis_per_dof"]
        if limit is not None:
            check(f"{bound}_nis_per_dof", ratio, op, limit, "review_required")

    gates = report["quality_gates"]
    if gates["covariance_symmetric_psd"] is not True or gates.get("slr_above_horizon", True) is not True:
        failures["invalid_filter_evidence"] = "rejected"
    if gates["evidence_status"] != "ready_for_statistical_campaign":
        failures["filter_review"] = "review_required"
    if ident["parameter_claim_gate_passed"] is not True or ident["weak_estimated_parameters"]:
        failures["weak_parameters"] = "review_required"
    if rows[-1].get("maneuver_confirmed") or rows[-1].get("reinitialized"):
        failures["terminal_change_point"] = "review_required"
    for metric, key in (
        ("age_s", "max_age_s"),
        ("peak_position_sigma_m", "max_position_sigma_m"),
        ("rejected_fraction", "max_rejected_fraction"),
    ):
        if metrics[metric] is not None and p[key] * p["warning_fraction"] < metrics[metric] <= p[key]:
            failures[f"approaching_{key}"] = "degraded"

    status = next(
        (s for s in ("rejected", "unobservable", "stale", "review_required", "degraded") if s in failures.values()),
        "accepted",
    )
    return dict(
        status=status,
        can_issue=status == "accepted",
        reasons=list(failures),
        metrics=metrics,
        checks=checks,
        policy=p,
        issued_at_s=issued,
    )
