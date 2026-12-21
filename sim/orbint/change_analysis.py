"""Compare previously issued alternatives on the same delivered range samples."""

from __future__ import annotations

import numpy as np

from sim.estimation.forecast_tools import _id
from sim.estimation.partitioning import validate_selected_observations
from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import score_uncertainty_prediction

from .change_forecast import ISSUE, range_metadata
from .change_timeline import detect_changes
from .competition import _number
from .delivery import _open, _seal, delivery_packet, select_snapshot, verify_snapshot
from .prediction import gaussian_log_score


def _compare(issue, records):
    ids = [r["measurement_id"] for r in records]
    if not ids:
        return dict(preferred_id=None, scores=[], margin_nats=None, reason="no_common_coverage")
    ix = [r["index"] for r in records]
    values = np.array([r["observed_km"] for r in records])
    design = issue["design"]
    scores = []
    for name, f in issue["forecasts"].items():
        cov = np.asarray(f["covariance_km2"])[np.ix_(ix, ix)]
        delta = values - np.asarray(f["ranges_km"])[ix]
        result = score_uncertainty_prediction(delta, cov, sample_ids=ids, arc_id="range_change")
        tail, nis = result["upper_tail_probability"], result["joint_nis"]
        scores.append(
            dict(
                id=name,
                kind=f["kind"],
                upper_tail_probability=tail,
                joint_nis=nis,
                adequate=tail >= design["min_upper_tail"],
                log_score=gaussian_log_score(nis, cov),
                rmse_km=float(np.sqrt(np.mean(delta**2))),
                score_sha256=result["score_digest"],
            )
        )
    scores.sort(key=lambda r: (-r["log_score"], r["id"]))
    top = scores[0]
    margin = top["log_score"] - scores[1]["log_score"]
    reason = None
    if not top["adequate"]:
        reason = "best_forecast_inadequate"
    elif margin < design["min_margin_nats"]:
        reason = "unresolved_margin"
    elif len({r["time_s"] for r in records}) < 3:
        reason = "insufficient_epochs"
    persistence = np.array([issue["stations"][r["station_id"]]["last_range_km"] for r in records])
    return dict(
        preferred_id=None if reason else top["id"],
        margin_nats=margin,
        reason=reason,
        scores=scores,
        persistence_rmse_km=float(np.sqrt(np.mean((values - persistence) ** 2))),
    )


def _observations(issue, data):
    p = data["problem"]
    rows = {r["measurement_id"]: r for r in p["measurements"]}
    passive = next(f for f in issue["forecasts"].values() if f["kind"] == "passive")
    records, excluded = [], []
    for i, plan in enumerate(issue["schedule"]):
        key = plan["measurement_id"]
        r = rows.get(key)
        reason = None
        if not issue["visible"][i]:
            reason = "below_horizon_in_forecast"
        elif r is None:
            reason = "not_yet_due" if plan["time_s"] > data["cutoff_s"] else "unavailable"
        if reason:
            excluded.append(dict(plan, reason=reason))
            continue
        validate_selected_observations([r], fitting=False)
        station = issue["stations"][plan["station_id"]]
        if any(r.get(k) != v for k, v in plan.items()) or range_metadata(r, p) != station["metadata"]:
            raise ValueError("Range no longer matches the issued schedule or station")
        observed = _number(r["values"]["range_km"])
        records.append(
            dict(
                plan,
                index=i,
                available_s=data["available_s"][key],
                group=station["group"],
                observed_km=observed,
                passive_residual_km=observed - passive["ranges_km"][i],
                passive_sigma_km=float(np.sqrt(passive["covariance_km2"][i][i])),
            )
        )
    return records, excluded


def _contrasts(issue, records, digest):
    """Test linear combinations of fixed forecast differences, never physical derivatives."""
    forecasts = issue["forecasts"]
    base = next(f for f in forecasts.values() if f["kind"] == "passive")
    signals = sorted(name for name, f in forecasts.items() if f["kind"] in ("impulse", "density"))
    if not signals or not records:
        return None
    nuisance = sorted(name for name, f in forecasts.items() if f["kind"] in ("clock", "calibration"))
    names = signals + nuisance
    ix = [r["index"] for r in records]
    matrix = np.column_stack([np.subtract(forecasts[n]["ranges_km"], base["ranges_km"]) for n in names])
    return analyze_physical_observability(
        dict(
            design=matrix[ix].tolist(),
            parameter_names=names,
            row_ids=[r["measurement_id"] for r in records],
            parameter_units=["1"] * len(names),
            physical_names=signals,
            nuisance_names=nuisance,
            source_digest=digest,
            model=dict(
                basis="fixed range differences from passive",
                covariance="passive joint forecast",
                scope="Linear contrast amplitudes only. No parameter or cause estimates.",
            ),
            measurement_covariance=np.asarray(base["covariance_km2"])[np.ix_(ix, ix)].tolist(),
        )
    )


def _timeline(issue, records, cutoff, forecast):
    rows = [
        dict(
            measurement_id=r["measurement_id"],
            source=r["station_id"],
            group=r["group"],
            time_s=r["time_s"],
            available_s=r["available_s"],
            residual=r["observed_km"] - forecast["ranges_km"][r["index"]],
            sigma=float(np.sqrt(forecast["covariance_km2"][r["index"]][r["index"]])),
        )
        for r in records
    ]
    return detect_changes(
        dict(
            rows=rows,
            cutoff_s=cutoff,
            policy=issue["timeline_policy"],
            cadence_control=[dict(r, residual=0.0) for r in rows],
        )
    )


def assess_changes(issued, later, *, expected_sha256, later_sha256):
    """Score without refitting. A conditional preference cannot establish cause."""
    _id(expected_sha256)
    _id(later_sha256)
    issue = _open(issued, ISSUE, expected_sha256)
    data = verify_snapshot(later, expected_sha256=later_sha256)
    archive = delivery_packet(
        data["problem"],
        available_s=data["available_s"],
        model_available_s=data["model_available_s"],
        independent_epochs=data["independent_epochs"],
    )
    if (
        data["cutoff_s"] <= issue["cutoff_s"]
        or select_snapshot(archive, cutoff_s=issue["cutoff_s"])["sha256"] != issue["discovery_sha256"]
    ):
        raise ValueError("Require a later snapshot with unchanged discovery data and delivery clocks")
    records, excluded = _observations(issue, data)
    comparison = _compare(issue, records)
    groups = sorted({r["group"] for r in records})
    drops = {g: _compare(issue, [r for r in records if r["group"] != g]) for g in groups}
    preferred = comparison["preferred_id"]
    stable = bool(preferred and len(groups) >= 2 and all(x["preferred_id"] == preferred for x in drops.values()))
    alternatives = {}
    for name, forecast in issue["forecasts"].items():
        diagnostic = _timeline(issue, records, data["cutoff_s"], forecast)
        if forecast["kind"] == "passive":
            timeline = diagnostic
        alternatives[name] = dict(
            supported_event_count=diagnostic["supported_event_count"],
            event_brackets_s=[e["event_bracket_s"] for e in diagnostic["events"] if e["supported"]],
        )

    contrasts = _contrasts(issue, records, expected_sha256)
    candidate = bool(
        stable
        and issue["forecasts"][preferred]["kind"] == "impulse"
        and not alternatives[preferred]["supported_event_count"]
        and timeline["supported_event_count"]
        and contrasts
        and preferred in contrasts["data_only"]["individually_supported_parameters"]
    )
    return _seal(
        dict(
            schema="oel.orbint.range_change_assessment.v1",
            issue_sha256=expected_sha256,
            snapshot_sha256=later_sha256,
            object_id=issue["object_id"],
            cutoff_s=data["cutoff_s"],
            used_ids=[r["measurement_id"] for r in records],
            records=records,
            excluded=excluded,
            comparison=comparison,
            without_group=drops,
            stable_across_groups=stable,
            physical_change_candidate=candidate,
            timeline=timeline,
            residual_checks=alternatives,
            contrast_observability=contrasts,
            navigation_alternative="open",
            decision_epoch_s=None,
            cause="unresolved",
            covariance_qualified=False,
            intent_established=False,
        )
    )
