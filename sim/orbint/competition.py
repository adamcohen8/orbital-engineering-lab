"""Issue a bounded set of ONP forecasts, then compare them on one new Cartesian arc."""

from __future__ import annotations

import math
from collections import defaultdict
from copy import deepcopy

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_correlated_innovations, verify_forecast_partition
from sim.estimation.measurement_evidence import PV
from sim.estimation.partitioning import validate_selected_observations
from sim.pro_tracking_od.continuous import validate_problem

from .delivery import _open, _seal, delivery_packet, screen_limit, select_snapshot, verify_snapshot
from .intake import seconds
from .prediction import fit_variant, gaussian_log_score
from .sequences import diagnosis, penalized_score

DESIGN = "oel.orbint.competition.v1"
ISSUE = "oel.orbint.forecasts.v1"
REPORT = "oel.orbint.comparison.v1"
MAX_VARIANTS = 64
_ERRORS = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise ValueError(f"Expected exactly these fields: {names}")


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite JSON number")
    return float(x) or 0.0


def _variant(spec, p, *, sequence=None):
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if kind == "sequence" and sequence:
        _fields(spec, "kind events")
        if not isinstance(spec["events"], list) or not 2 <= len(spec["events"]) <= sequence["max_events"]:
            raise ValueError("Invalid impulse sequence size")
        events = []
        previous = 0
        for event in spec["events"]:
            _fields(event, "at_s delta_v_km_s")
            entry = _variant(dict(kind="impulse", **event), p)
            del entry["kind"]
            if entry["at_s"] <= previous:
                raise ValueError("Sequence events must increase strictly")
            previous = entry["at_s"]
            events.append(entry)
        return dict(kind=kind, events=events)
    if kind == "passive":
        _fields(spec, "kind")
        return dict(kind=kind)
    if kind not in ("density", "impulse", "bias"):
        raise ValueError("Use passive, density, impulse or bias")
    at = _number(spec.get("at_s"))
    if not 0 < at <= p["fit_through_s"]:
        raise ValueError("Changes must start in discovery after the initial observation")
    if kind == "density":
        _fields(spec, "kind at_s until_s factor")
        stop, factor = _number(spec["until_s"]), _number(spec["factor"])
        sim = p["scenario"]["simulator"]
        if not (at < stop <= sim["duration_s"] and factor > 0):
            raise ValueError("Require an ordered density interval and a positive multiplier")
        if not sim["dynamics"]["orbit"].get("drag") or _number(sim["environment"].get("density_kg_m3")) <= 0:
            raise ValueError("Density comparisons require drag and a positive baseline density")
        return dict(kind=kind, at_s=at, until_s=stop, factor=factor)
    key, size = ("delta_v_km_s", 3) if kind == "impulse" else ("offset_km_km_s", 6)
    _fields(spec, "kind at_s " + key)
    if not isinstance(spec[key], list) or len(spec[key]) != size:
        raise ValueError(f"Expected {size} components in {key}")
    return {"kind": kind, "at_s": at, key: list(map(_number, spec[key]))}


def _validate_forecast(design, times, data):
    if _number(design["min_margin_nats"]) <= 0 or not 0 < _number(design["min_upper_tail"]) < 1:
        raise ValueError("Require positive separation and an upper-tail floor between zero and one")
    p = data["problem"]
    if not isinstance(times, list) or not 1 <= len(times) <= 32:
        raise ValueError("Plan 1 to 32 forecast epochs")
    previous = data["cutoff_s"]
    for t in times:
        if not previous < seconds(t) <= min(30 * 86400, p["scenario"]["simulator"]["duration_s"]):
            raise ValueError("Forecast epochs must increase strictly after issue inside the scenario")
        previous = t


def _design(design, data, *, sequence=None):
    _fields(design, "schema times_s min_margin_nats min_upper_tail hypotheses")
    if design["schema"] != DESIGN:
        raise ValueError("Unknown comparison design")
    _validate_forecast(design, design["times_s"], data)
    p = data["problem"]
    hypotheses = design["hypotheses"]
    if not isinstance(hypotheses, list) or not 2 <= len(hypotheses) <= 16:
        raise ValueError("Declare 2 to 16 hypotheses")
    groups, names, total = {}, set(), 0
    for entry in hypotheses:
        _fields(entry, "id variants")
        name, variants = entry["id"], entry["variants"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Require distinct nonempty hypothesis IDs")
        names.add(name)
        if not isinstance(variants, list) or not variants or len(variants) + total > MAX_VARIANTS:
            raise ValueError("Use nonempty grids and at most 64 total variants")
        total += len(variants)
        grid = [_variant(v, p, sequence=sequence) for v in variants]
        if len({v["kind"] for v in grid}) != 1:
            raise ValueError("Each hypothesis grid covers a single mechanism")
        unique = {canonical_digest(v): v for v in grid}
        ordered = [unique[h] for h in sorted(unique)]
        group = groups.setdefault(canonical_digest(ordered), dict(ids=[], variants=ordered))
        group["ids"].append(name)
    if len(groups) < 2 or not any(g["variants"] == [dict(kind="passive")] for g in groups.values()):
        raise ValueError("Include a passive control and a distinct alternative")
    return [dict(ids=sorted(groups[k]["ids"]), variants=groups[k]["variants"]) for k in sorted(groups)]


def _cartesian(snapshot, expected_sha256=None):
    data = verify_snapshot(snapshot, expected_sha256=expected_sha256)
    reason = screen_limit(data)
    if reason:
        raise ValueError(reason)
    return data


def _fit_group(group, p, times, *, refine=False, joint=False):
    trials, best = [], None
    best_score = -math.inf
    for variant in group["variants"]:
        try:
            fit = (
                fit_variant(p, variant, times, refine=refine, joint=joint)
                if refine or joint
                else fit_variant(p, variant, times)
            )
            trial = dict(variant=variant, fit_log_score=fit["fit_log_score"])
            metric = fit["fit_log_score"]
            if variant["kind"] == "sequence":
                metric = penalized_score(variant, metric, len(p["measurements"]))
                trial["penalized_log_score"] = metric
            trials.append(trial)
            if metric > best_score:
                best, best_score = fit, metric
        except _ERRORS as exc:
            trials.append(dict(variant=variant, error=str(exc)))
    result = dict(ids=group["ids"], trials=trials)
    if any("error" in t for t in trials):
        return dict(result, error="Incomplete discovery grid")
    if sum(abs(t.get("penalized_log_score", t["fit_log_score"]) - best_score) <= 1e-9 for t in trials) > 1:
        return dict(result, error="Discovery grid tie. Compare tied variants as separate hypotheses")
    return dict(result, **best)


def issue(snapshot, design, *, expected_sha256=None):
    """Fit on an as-delivered discovery snapshot. No later measurements are accepted here."""
    return _issue(snapshot, design, expected_sha256=expected_sha256, refine=False)


def _issue(snapshot, design, *, expected_sha256, refine, sequence=None):
    data = _cartesian(snapshot, expected_sha256)
    p = data["problem"]
    groups = _design(design, data, sequence=sequence)
    rows = validate_problem(p)[0]
    for r in rows:
        for component in r["vector"]:
            _number(component)
    forecasts = [_fit_group(g, p, design["times_s"], refine=refine, joint=sequence is not None) for g in groups]
    extra = {}
    if sequence:
        pattern = diagnosis(
            p,
            forecasts,
            sequence,
            data["cutoff_s"],
            design["times_s"][-1],
            design["min_margin_nats"],
            design["min_upper_tail"],
        )
        extra["pattern"] = pattern
        if pattern["status"] == "forecast_issued":
            # Only the sealed discovery fit can supply the extrapolated command.
            history = next(f for f in forecasts if f["ids"] == ["sequence"])
            variant = dict(
                kind="recurrence",
                events=history["variant"]["events"],
                next_event=pattern["next_event"],
                repeat_jacobian=pattern["repeat_jacobian"],
            )
            derived = _fit_group(dict(ids=["recurrence"], variants=[variant]), p, design["times_s"], refine=refine)
            forecasts.append(derived)
    return _seal(
        dict(
            **extra,
            schema=ISSUE,
            discovery_sha256=snapshot["sha256"],
            cutoff_s=data["cutoff_s"],
            object_id=p["object_id"],
            frame=p["inertial_frame"],
            epoch_jd_utc=p["epoch_jd_utc"],
            fit_count=len(rows),
            fit_end_s=rows[-1]["time_s"],
            measurement_covariance=deepcopy(rows[-1]["covariance"]),
            design=deepcopy(design),
            forecasts=forecasts,
        )
    )


def _evaluate(model, rows, floor):
    predicted = np.asarray(model["predictions"])
    residual = np.asarray([r["vector"] for r in rows]) - predicted
    ids = [f"{r['measurement_id']}/{field}" for r in rows for field in PV]
    cov = model["joint_covariance"]
    diagnostics = score_correlated_innovations(residual.ravel(), cov, sample_ids=ids, arc_id="holdout")
    score = gaussian_log_score(diagnostics["joint_nis"], cov)
    return dict(
        **{key: model[key] for key in ("impulse_uncertainty", "parameter_uncertainty") if key in model},
        ids=model["ids"],
        variant=model["variant"],
        fit_log_score=model["fit_log_score"],
        forecast_sha256=canonical_digest([model["predictions"], cov]),
        log_score=score,
        adequate=diagnostics["upper_tail_probability"] >= floor,
        upper_tail=diagnostics["upper_tail_probability"],
        joint_nis=diagnostics["joint_nis"],
        dof=diagnostics["dof"],
        residuals_km_km_s=residual.tolist(),
        whitened=diagnostics["whitened_innovations"],
    )


def _decision(scores, margin):
    by_forecast = defaultdict(list)
    for s in scores:
        by_forecast[s["forecast_sha256"]].extend(s["ids"])
    equivalent = [sorted(ids) for ids in by_forecast.values() if len(ids) > 1]
    ranked = sorted(scores, key=lambda s: (-s["log_score"], s["forecast_sha256"]))
    top = ranked[0]
    delta = top["log_score"] - ranked[1]["log_score"]
    if not any(s["adequate"] for s in ranked):
        verdict = "no_supported_hypothesis"
    elif not top["adequate"] or delta < margin:
        verdict = "ambiguous"
    else:
        verdict = "resolved_within_model_set"
    return dict(
        status="complete",
        outcome=verdict,
        preferred_ids=top["ids"] if verdict == "resolved_within_model_set" else [],
        margin_nats=delta,
        equivalent_predictions=equivalent,
        ranking=[s["ids"] for s in ranked],
    )


def score(issued, later, *, expected_sha256, later_sha256=None):
    """Score the externally pinned issue. No refitting or forecast updates."""
    if not expected_sha256:
        raise ValueError("Pin the original forecast digest before scoring")
    frozen = _open(issued, ISSUE, expected_sha256)
    design = frozen["design"]
    data = _cartesian(later, later_sha256)
    p = data["problem"]
    archive = delivery_packet(
        p,
        available_s=data["available_s"],
        model_available_s=data["model_available_s"],
        independent_epochs=data["independent_epochs"],
    )
    cutoff = frozen["cutoff_s"]
    if data["cutoff_s"] <= cutoff or select_snapshot(archive, cutoff_s=cutoff)["sha256"] != frozen["discovery_sha256"]:
        raise ValueError("Later snapshot does not extend the issued discovery data and model")
    plan = design["times_s"]
    times = set(plan)
    rows = [r for r in p["measurements"] if r["time_s"] in times]
    summary = dict(
        issue_sha256=expected_sha256,
        later_sha256=later["sha256"],
        cutoff_s=cutoff,
        fit_count=frozen["fit_count"],
        hypothesis_count=len(design["hypotheses"]) + int(frozen.get("pattern", {}).get("status") == "forecast_issued"),
        unique_grid_count=len(frozen["forecasts"]),
        excluded_after_cutoff_ids=[
            r["measurement_id"]
            for r in p["measurements"]
            if data["available_s"][r["measurement_id"]] > cutoff and r["time_s"] not in times
        ],
        check_count=len(rows),
        planned_count=len(plan),
        min_margin_nats=design["min_margin_nats"],
        min_upper_tail=design["min_upper_tail"],
        preferred_ids=[],
        outcome=None,
        scope="Conditional Cartesian forecast comparison. No cause, intent or posterior probability.",
    )
    uncertainty = frozen.get("behavior", {}).get("settings", {}).get("uncertainty")
    if "behavior" in frozen:
        summary["behavior"] = frozen["behavior"]
        if frozen["behavior"]["status"] != "issued":
            return dict(
                schema=REPORT,
                summary=dict(summary, status="insufficient_history", outcome="insufficient_history"),
                scores=[],
            )
    if "pattern" in frozen:
        summary["pattern"] = frozen["pattern"]
    missing = sorted(times - {r["time_s"] for r in rows})
    if missing:
        return dict(schema=REPORT, summary=dict(summary, status="not_ready", missing_s=missing), scores=[])
    validate_selected_observations(rows, fitting=False)
    for r in rows:
        if str(r.get("partition")).strip().lower() == "fit" or not np.array_equal(
            r["covariance"], frozen["measurement_covariance"]
        ):
            raise ValueError("Forecast measurement role or covariance differs from the issue")
        if (
            "time_jd_utc" in r
            and abs((_number(r["time_jd_utc"]) - frozen["epoch_jd_utc"]) * 86400 - r["time_s"]) > 5e-5
        ):
            raise ValueError("Forecast UTC and elapsed epochs disagree")
        for component in r["vector"]:
            _number(component)
    fit = [r for r in p["measurements"] if data["available_s"][r["measurement_id"]] <= cutoff]
    partition = verify_forecast_partition(
        fit_times_s=[r["time_s"] for r in fit],
        forecast_times_s=[r["time_s"] for r in rows],
        forecast_origin_s=cutoff,
        fit_sample_ids=[r["measurement_id"] for r in fit],
        forecast_sample_ids=[r["measurement_id"] for r in rows],
    )
    if not partition["passed"]:
        raise ValueError("Invalid discovery and forecast partition")
    scores, errors = [], []
    for model in frozen["forecasts"]:
        if "error" in model:
            errors.append(dict(ids=model["ids"], error=model["error"]))
            continue
        try:
            if uncertainty:
                from .mixture import evaluate_mixture

                scores.append(
                    evaluate_mixture(model, rows, design["min_upper_tail"], uncertainty["min_adequate_weight"])
                )
            else:
                scores.append(_evaluate(model, rows, design["min_upper_tail"]))
        except _ERRORS as exc:
            errors.append(dict(ids=model["ids"], error=str(exc)))
    summary.update(
        dict(status="review_required", failures=errors) if errors else _decision(scores, design["min_margin_nats"])
    )
    summary["evidence"] = [
        {k: v for k, v in s.items() if k not in ("whitened", "residuals_km_km_s", "forecast_sha256")} for s in scores
    ]
    return dict(
        schema=REPORT,
        summary=summary,
        partition=partition,
        observations=[dict(time_s=r["time_s"], measurement_id=r["measurement_id"], vector=r["vector"]) for r in rows],
        scores=scores,
    )
