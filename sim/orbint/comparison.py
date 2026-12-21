"""Freeze native forecasts first, then open an independently pinned observation arc."""

from copy import deepcopy
from math import fsum, sqrt

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_calibration import read_calibration
from .comparison_contract import (
    ISSUE,
    OBSERVATIONS,
    PROFILES,
    RESULT,
    calibration_domain,
    digest,
    draw_design,
    observation_packet,
    schedule,
    text,
    uncertainty,
    unique,
)
from .comparison_likelihood import paired_margin_error, score_draws
from .comparison_observables import extract_observable
from .competition import _fields, _number
from .delivery import _open, _seal


def _component(packet, row, operators):
    profile = row["profile"]
    item = extract_observable(packet, measurement_id=row["measurement_id"], component=row["component"], profile=profile)
    if item["units"] != row["units"] or item["epoch_s"] != row["epoch_s"]:
        raise ValueError("Native units or epoch mismatch")
    if profile in {"ground", "optical", "pv"}:
        if row["frame"] != packet["frame"]:
            raise ValueError("Prediction frame mismatch")
        source = next(r for r in packet["rows"] if r["measurement_id"] == row["measurement_id"])
        if source.get("partition") in {"fit", "excluded"}:
            raise ValueError("Fit and excluded rows cannot be used as holdout evidence")
        if source["provenance"].get("time_system", "UTC") != row["time_system"]:
            raise ValueError("Prediction time system mismatch")
        operator = {k: v for k, v in packet["model"].items() if k not in ("sha256", "dynamics")}
        identity = (packet["object_id"], item["request_sha256"], canonical_digest(operator))
    elif profile == "camera":
        if any(e["time_scale"] != row["time_system"] or e["frame"] != row["frame"] for e in packet["endpoints"]):
            raise ValueError("Camera endpoint frame or time system mismatch")
        identity = item["request_sha256"]
    else:
        # Unlike the request hash, this excludes the candidate receiver state,
        # clock adjustments and forecast dynamics events.
        if profile == "gnss_code":
            if row["time_system"] != "GPS" or row["frame"] not in {"ITRF", "ECEF"}:
                raise ValueError("GNSS code requires GPS time and an Earth-fixed frame")
        elif row["time_system"] != "UTC" or row["frame"] not in {"EME2000", "GCRF"}:
            raise ValueError("Earth signal comparison requires UTC and a named inertial frame")
        identity = digest(packet.get("schedule_sha256"))
    rid = row["row_id"]
    binding = (packet["schema"], identity, item["period"])
    if operators.setdefault(rid, binding) != binding:
        raise ValueError("Observation operator or schedule differs across candidates")
    return dict(**item, operator=packet["schema"], operator_sha256=canonical_digest(binding))


def _candidate(candidate, active, plan, sampled, operators):
    _fields(candidate, "id origin_sha256 runs")
    origin = digest(candidate["origin_sha256"])
    runs = candidate["runs"]
    if not isinstance(runs, dict) or set(runs) - {draw["id"] for draw in plan["draws"]}:
        raise ValueError("Unexpected candidate draw")
    attempts = []
    for draw in plan["draws"]:
        key = draw["id"]
        if key not in runs:
            attempts.append(dict(id=key, status="missing"))
            continue
        run = runs[key]
        if "error" in run:
            _fields(run, "status error")
            if run["status"] not in ("failed", "not_evaluated"):
                raise ValueError("Unknown execution failure")
            attempts.append(dict(id=key, status=run["status"], error=text(run["error"])))
            continue
        _fields(run, "draw_sha256 packets additional")
        if digest(run["draw_sha256"]) != canonical_digest(draw):
            raise ValueError("Shared parameter draw replaced")
        packets = run["packets"]
        if not isinstance(packets, dict) or set(packets) != {r["measurement_id"] for r in active}:
            raise ValueError("Candidates must predict exactly the same observation records")
        trajectories = {p["trajectory_sha256"] for p in packets.values() if "trajectory_sha256" in p}
        if len(trajectories) > 1:
            raise ValueError("Cannot switch trajectories within one shared draw")
        covariance, ledger = uncertainty(active, plan["noise"], run["additional"], sampled)
        projections = [_component(packets[r["measurement_id"]], r, operators) for r in active]
        # One laser return can be expressed in time or distance. Changing
        # its external label must not create another independent datum.
        laser = [p["operator_sha256"] for p in projections if p["profile"] == "laser"]
        if len(laser) != len(set(laser)):
            raise ValueError("Duplicate laser schedule")
        attempts.append(
            dict(
                id=key,
                status="complete",
                prediction=[p["value"] for p in projections],
                components=projections,
                covariance=covariance,
                uncertainty=ledger,
            )
        )
    statuses = {a["status"] for a in attempts}
    status = next((s for s in ("failed", "not_evaluated", "missing") if s in statuses), "complete")
    return dict(id=candidate["id"], origin_sha256=origin, status=status, attempts=attempts)


def issue_comparison(plan, candidates, calibration, *, calibration_sha256):
    """Bind an observation schedule, independent calibration and all attempted runs."""
    _fields(plan, "arc_id regime rows noise draws method control")
    arc = text(plan["arc_id"])
    active = schedule(plan["rows"])
    _, sampled = draw_design(plan["draws"], plan["method"])
    if not isinstance(candidates, list):
        raise ValueError("Expected a candidate list")
    ids = unique(c["id"] for c in candidates)
    if len(ids) < 2 or plan["control"] not in ids:
        raise ValueError("Require competing hypotheses and a named control")
    unsupported = sorted({r["profile"] for r in active} - PROFILES)
    operators = {}
    records = []
    if unsupported or not active:
        status = "review_required" if unsupported else "not_ready"
        records = [dict(id=k, status="not_evaluated", attempts=[]) for k in ids]
        gates = None
    else:
        gates = read_calibration(
            calibration,
            expected_sha256=digest(calibration_sha256),
            domain=calibration_domain(plan["rows"], plan["regime"]),
            arc_id=arc,
        )
        uncertainty(active, plan["noise"], [], sampled)
        records = [_candidate(c, active, plan, sampled, operators) for c in candidates]
        states = {c["status"] for c in records}
        if states & {"failed", "not_evaluated"}:
            status = "review_required"
        elif "missing" in states:
            status = "not_ready"
        else:
            status = "issued"
    return _seal(
        deepcopy(
            dict(
                schema=ISSUE,
                plan=plan,
                schedule_sha256=canonical_digest(plan["rows"]),
                calibration_sha256=calibration_sha256,
                gates=gates,
                status=status,
                unsupported_profiles=unsupported,
                candidates=records,
                planned=len(ids) * len(plan["draws"]),
                attempted=sum(a["status"] != "missing" for c in records for a in c["attempts"]),
                completed=sum(a["status"] == "complete" for c in records for a in c["attempts"]),
            )
        )
    )


def _score(candidate, plan, gates, observed, ids):
    runs = candidate["attempts"]
    score = score_draws(
        observed,
        [a["prediction"] for a in runs],
        [a["covariance"] for a in runs],
        [d["weight"] for d in plan["draws"]],
        [p["period"] for p in runs[0]["components"]],
        sample_ids=ids,
        arc_id=plan["arc_id"],
    )
    # A diagnostic conditional on the sampled predictions. Never add the sampled
    # variation to each draw's covariance a second time.
    terms = [(d["posterior_contribution"], d["mahalanobis_sq"] / len(ids)) for d in score["draws"]]
    nis = fsum(p * q for p, q in terms)
    se = 0.0
    if plan["method"] == "iid":
        se = sqrt(len(terms) / (len(terms) - 1) * fsum((p * (q - nis)) ** 2 for p, q in terms))
    return dict(
        id=candidate["id"],
        log_score=score["log_score"],
        score=score,
        nis_per_component=nis,
        nis_standard_error=se,
        adequate=nis <= gates["max_nis_per_component"],
    )


def _decision(scores, plan, gates):
    first = scores[0]
    limit = gates["margin_nats"]
    unstable = any(
        0 < 2 * s["nis_standard_error"]
        and abs(s["nis_per_component"] - gates["max_nis_per_component"]) <= 2 * s["nis_standard_error"]
        for s in scores
    )
    margins = []
    for rival in scores[1:]:
        gap = first["log_score"] - rival["log_score"]
        se = paired_margin_error(first["score"], rival["score"]) if plan["method"] == "iid" else 0.0
        margins.append(dict(against=rival["id"], margin_nats=gap, standard_error=se))
        unstable |= se > 0 and abs(gap - limit) <= 2 * se
    if not any(s["adequate"] for s in scores):
        outcome = "no_supported_hypothesis"
    elif not first["adequate"] or margins[0]["margin_nats"] <= limit:
        outcome = "ambiguous"
    else:
        outcome = "resolved_within_model_set"
    # A paired estimate may appear precise when both likelihoods collapse
    # onto the very same sample. Do not use it to make a decision.
    if plan["method"] == "iid" and any(s["score"]["effective_sample_size"] < 2 - 1e-12 for s in scores):
        return dict(status="review_required", reason="concentrated_draw_weights", margins=margins)
    if unstable:
        return dict(status="review_required", reason="numerical_uncertainty", margins=margins)
    return dict(
        status="complete",
        outcome=outcome,
        margins=margins,
        preferred=first["id"] if outcome == "resolved_within_model_set" else None,
    )


def compare_observations(issue, observations, *, expected_sha256, observations_sha256):
    """Score once per complete draw on one common held-out vector."""
    frozen = _open(issue, ISSUE, digest(expected_sha256))
    data = _open(observations, OBSERVATIONS, digest(observations_sha256))
    plan = frozen["plan"]
    if observation_packet(plan["arc_id"], plan["rows"], data["values"])["sha256"] != observations_sha256:
        raise ValueError("Observation schedule or arc mismatch")
    ids = [r["row_id"] for r in schedule(plan["rows"])]
    missing = [k for k in ids if k not in data["values"]]
    result = dict(
        schema=RESULT,
        issue_sha256=expected_sha256,
        observations_sha256=observations_sha256,
        arc_id=plan["arc_id"],
        order=ids,
        missing=missing,
        control=plan["control"],
        status=frozen["status"],
        outcome=None,
        preferred=None,
        scores=[],
        intent_established=False,
        probability_calibrated=False,
        calibration_sha256=frozen["calibration_sha256"],
        thresholds={k: frozen["gates"][k] for k in ("max_nis_per_component", "margin_nats", "purpose")}
        if frozen["gates"]
        else None,
        unsupported_profiles=frozen["unsupported_profiles"],
        execution=[dict(id=c["id"], status=c["status"]) for c in frozen["candidates"]],
        **{k: frozen[k] for k in ("planned", "attempted", "completed")},
    )
    if frozen["status"] == "issued":
        if missing:
            result.update(status="not_ready")
        else:
            values = [data["values"][k] for k in ids]
            scores = [_score(c, plan, frozen["gates"], values, ids) for c in frozen["candidates"]]
            scores.sort(key=lambda s: (-s["log_score"], s["id"]))
            result.update(scores=scores, **_decision(scores, plan, frozen["gates"]))
    return _seal(deepcopy(result))


def challenge_comparison(reference, trials, *, expected_sha256):
    """Check numerical refinements and bracket one-axis sensitivity on identical evidence."""
    base = _open(reference, RESULT, digest(expected_sha256))
    if base["status"] != "complete" or not trials:
        raise ValueError("Require a completed reference and challenge records")
    rows = []
    nearest = {}
    review = False
    for trial in trials:
        _fields(trial, "kind axis units delta result sha256")
        kind = trial["kind"]
        axis = text(trial["axis"])
        units = text(trial["units"])
        delta = _number(trial["delta"])
        other = _open(trial["result"], RESULT, digest(trial["sha256"]))
        if kind not in ("numerical", "assumption") or not delta or other["issue_sha256"] == base["issue_sha256"]:
            raise ValueError("Require an actual numerical or assumption change")
        if any(other[k] != base[k] for k in ("observations_sha256", "control", "order")) or {
            c["id"] for c in other["execution"]
        } != {c["id"] for c in base["execution"]}:
            raise ValueError("Comparison challenge changed observations or candidate set")
        changed = (base["outcome"], base["preferred"]) != (other["outcome"], other["preferred"])
        reversal = bool(changed and base["preferred"] and other["preferred"])
        row = dict(
            kind=kind,
            axis=axis,
            units=units,
            delta=delta,
            sha256=trial["sha256"],
            status=other["status"],
            preferred=other["preferred"],
            outcome=other["outcome"],
            reversal=reversal,
        )
        rows.append(row)
        if other["status"] != "complete" or (kind == "numerical" and changed):
            review = True
        if kind == "assumption" and reversal:
            key = (axis, units)
            if key not in nearest or abs(nearest[key]["delta"]) > abs(delta):
                nearest[key] = row
    return _seal(
        dict(
            schema="oel.orbint.native_challenge.v1",
            reference_sha256=expected_sha256,
            status="review_required" if review else "complete",
            trials=rows,
            smallest_tested_reversals=list(nearest.values()),
        )
    )


def verify_comparison(issue, observations, result, *, expected_sha256, observations_sha256, result_sha256):
    """Recompute all scores and the outcome from the two frozen inputs."""
    _open(result, RESULT, digest(result_sha256))
    replay = compare_observations(
        issue, observations, expected_sha256=expected_sha256, observations_sha256=observations_sha256
    )
    if replay["sha256"] != result_sha256:
        raise ValueError("Native comparison replay mismatch")
    return dict(verified=True, sha256=result_sha256, physical_accuracy_established=False)


def issue_policy_comparison(projection, plan, calibration, *, projection_sha256, calibration_sha256):
    """Compare every frozen policy with its projected state error and shared sensor noise."""
    from .comparison_policy import SCHEMA

    native = _open(projection, SCHEMA, digest(projection_sha256))
    rows = schedule(plan["rows"])
    order = [[r["measurement_id"], r["component"]] for r in rows]
    if len(plan["draws"]) != 1 or plan["draws"][0]["parameters"]:
        raise ValueError("Policy projection already includes the initial state uncertainty")
    draw = plan["draws"][0]
    candidates = []
    for name, prediction in native["hypotheses"].items():
        if prediction["status"] != "predicted":
            run = dict(status="failed", error=prediction["failure"]["message"])
        else:
            if prediction["covariance_order"] != order or prediction["covariance_kind"] != "state_only":
                raise ValueError("Require matching state-only projection in the scored component order")
            block = dict(
                source_id="policy_state",
                order=[r["row_id"] for r in rows],
                units=[r["units"] for r in rows],
                covariance=prediction["covariance"],
                provenance=projection_sha256,
            )
            run = dict(
                draw_sha256=canonical_digest(draw),
                packets={key: prediction["packet"] for key in native["request_ids"]},
                additional=[block],
            )
        candidates.append(dict(id=name, origin_sha256=prediction["origin_sha256"], runs={draw["id"]: run}))
    return issue_comparison(plan, candidates, calibration, calibration_sha256=calibration_sha256)
