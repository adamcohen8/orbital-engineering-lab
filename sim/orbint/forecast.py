"""Archive a forecast, measure its errors, then fork a new testable claim."""

from copy import deepcopy

from .comparison import compare_observations
from .comparison_contract import OBSERVATIONS, digest, text
from .competition import _fields, _number
from .delivery import _open, _seal
from .forecast_contract import bind_origins, check_plan, contrary, disposition, extend_lineage, native
from .forecast_events import range_events

FORECAST = "oel.orbint.forecast.v1"
DELIVERY = "oel.orbint.forecast_delivery.v1"
ASSESSMENT = "oel.orbint.forecast_assessment.v1"


def _vintage(packet, pin):
    from .forecast_vintage import verify_forecast_vintage

    return verify_forecast_vintage(packet, expected_sha256=digest(pin))


def _freeze(vintage, comparison, plan, selection_result, lineage, *, parent=None):
    from .forecast_opportunities import propose_opportunities

    view = vintage["data"]
    native_issue = comparison["data"]
    check_plan(plan, native_issue, view["cutoff_s"])
    bind_origins(native_issue, vintage, plan)
    proposal = None
    if plan["opportunities"] is not None:
        proposal = propose_opportunities(comparison, plan["opportunities"], expected_sha256=comparison["sha256"])
    gates = native_issue["gates"]
    claim = dict(
        id=plan["claim_id"],
        scope=plan["scope"],
        model=plan["model"],
        contrary=contrary(selection_result, plan["model"]),
        falsifier=dict(
            rule="inadequate_or_resolved_rival_on_complete_arc",
            max_nis_per_component=gates["max_nis_per_component"],
            margin_nats=gates["margin_nats"],
        ),
        earliest_useful=proposal["data"]["earliest_useful"] if proposal else None,
        missing_information=plan["missing_information"],
    )
    return _seal(
        deepcopy(
            dict(
                schema=FORECAST,
                revision=len(lineage["claims"]) - 1,
                lineage=lineage,
                parent=parent,
                plan=plan,
                vintage=vintage,
                selection_result=selection_result,
                comparison=comparison,
                events=range_events(native_issue, plan["horizons"], plan["passive"]),
                proposal=proposal,
                claim=claim,
                intent_established=False,
                probability_calibrated=False,
            )
        )
    )


def issue_forecast(vintage, selection, observed, confirmation, plan, *, pins):
    """Select on a closed arc. No confirmation measurements are accepted here."""
    _fields(pins, "vintage selection observed confirmation selection_available_s")
    view = _vintage(vintage, pins["vintage"])
    early = native(selection, pins["selection"])
    late = native(confirmation, pins["confirmation"])
    epochs = [r["epoch_s"] for r in early["plan"]["rows"]]
    if not (
        view["cutoff_s"] < min(epochs)
        and max(epochs) <= _number(pins["selection_available_s"]) <= _number(plan["issued_s"])
    ):
        raise ValueError("Require discovery before selection and selection delivery before issue")
    if (
        early["plan"]["regime"] != late["plan"]["regime"]
        or early["plan"]["control"] != late["plan"]["control"]
        or {c["id"] for c in early["candidates"]} != {c["id"] for c in late["candidates"]}
    ):
        raise ValueError("Preserve all policies, control and regime through confirmation")
    lineage = extend_lineage({}, view, [early, late], plan)
    bind_origins(early, vintage, plan)
    ranking = compare_observations(
        selection, observed, expected_sha256=pins["selection"], observations_sha256=pins["observed"]
    )
    decision = ranking["data"]
    if (
        decision["status"] != "complete"
        or decision["outcome"] == "no_supported_hypothesis"
        or (decision["preferred"] and decision["preferred"] != plan["model"])
        or not any(s["id"] == plan["model"] and s["adequate"] for s in decision["scores"])
    ):
        raise ValueError("Require a complete selection arc and a supported selection candidate")
    lineage["selection_available_s"] = pins["selection_available_s"]
    return _freeze(vintage, confirmation, plan, ranking, lineage)


def forecast_delivery(observations, *, observations_sha256, delivered_s, supersedes=None):
    """Record the archive version and when it became available."""
    _open(observations, OBSERVATIONS, digest(observations_sha256))
    return _seal(
        deepcopy(
            dict(
                schema=DELIVERY,
                observations=observations,
                delivered_s=_number(delivered_s),
                supersedes=digest(supersedes) if supersedes is not None else None,
            )
        )
    )


def assess_forecast(issued, delivery, *, expected_sha256, delivery_sha256):
    """Score the original comparison set without reading any updated model."""
    evidence = _open(delivery, DELIVERY, digest(delivery_sha256))
    if evidence["supersedes"] is not None:
        raise ValueError("Use correct_forecast with the superseded assessment")
    return _assess(issued, delivery, expected_sha256, delivery_sha256)


def _assess(issued, delivery, expected_sha256, delivery_sha256):
    from .forecast_diagnostics import horizon_diagnostics
    from .forecast_opportunities import realized_opportunities

    record = _open(issued, FORECAST, digest(expected_sha256))
    evidence = _open(delivery, DELIVERY, digest(delivery_sha256))
    _fields(evidence, "schema observations delivered_s supersedes")
    issue = record["comparison"]
    obs = evidence["observations"]
    if (
        forecast_delivery(
            obs,
            observations_sha256=obs["sha256"],
            delivered_s=evidence["delivered_s"],
            supersedes=evidence["supersedes"],
        )["sha256"]
        != delivery_sha256
    ):
        raise ValueError("Invalid delivery")
    plan = record["plan"]
    if evidence["delivered_s"] < plan["horizons"][-1]["end_s"]:
        raise ValueError("Wait for the confirmation interval to close before assessment")
    pins = dict(expected_sha256=issue["sha256"], observations_sha256=obs["sha256"])
    result = compare_observations(issue, obs, **pins)
    diagnostics = horizon_diagnostics(issue, obs, plan["horizons"], **pins)
    proposal = record["proposal"]
    realized = (
        realized_opportunities(
            proposal, issue, obs, expected_sha256=proposal["sha256"], observations_sha256=obs["sha256"]
        )
        if proposal
        else None
    )
    model = record["claim"]["model"]
    return _seal(
        deepcopy(
            dict(
                schema=ASSESSMENT,
                issued_sha256=expected_sha256,
                delivery=delivery,
                result=result,
                status=disposition(result, model),
                contrary=contrary(result, model),
                horizons=diagnostics,
                realized=realized,
                events=range_events(issue["data"], plan["horizons"], plan["passive"], values=obs["data"]["values"]),
                intent_established=False,
                probability_calibrated=False,
            )
        )
    )


def verify_forecast(issued, assessment, *, expected_sha256, assessment_sha256):
    """Replay the assessment from trusted issued predictions and archived delivery."""
    checked = _open(assessment, ASSESSMENT, digest(assessment_sha256))
    delivery = checked["delivery"]
    replay = _assess(issued, delivery, expected_sha256, delivery["sha256"])
    if replay["sha256"] != assessment_sha256:
        raise ValueError("Forecast assessment replay mismatch")
    return dict(
        verified=True,
        issued_sha256=expected_sha256,
        assessment_sha256=assessment_sha256,
        physical_accuracy_established=False,
    )


def correct_forecast(issued, assessment, delivery, *, expected_sha256, assessment_sha256, delivery_sha256):
    """Check a later version against the same issue while preserving the previous result."""
    verify_forecast(issued, assessment, expected_sha256=expected_sha256, assessment_sha256=assessment_sha256)
    new = _open(delivery, DELIVERY, digest(delivery_sha256))
    if (
        new["supersedes"] != assessment_sha256
        or _number(new["delivered_s"]) <= assessment["data"]["delivery"]["data"]["delivered_s"]
    ):
        raise ValueError("Require a later correction naming the previous assessment")
    return _assess(issued, delivery, expected_sha256, delivery_sha256)


def revise_forecast(parent, assessment, vintage, confirmation, plan, *, pins):
    """Require replay of the previous errors before admitting an updated forecast."""
    _fields(pins, "parent assessment vintage confirmation decision")
    verify_forecast(parent, assessment, expected_sha256=pins["parent"], assessment_sha256=pins["assessment"])
    old = parent["data"]
    outcome = assessment["data"]
    view = _vintage(vintage, pins["vintage"])
    fresh = native(confirmation, pins["confirmation"])
    if view["cutoff_s"] < outcome["delivery"]["data"]["delivered_s"]:
        raise ValueError("Child vintage predates verification evidence")
    if plan["history_id"] != old["plan"]["history_id"] or any(
        view[key] != old["vintage"]["data"][key] for key in ("object_id", "frame", "epoch_jd_utc")
    ):
        raise ValueError("A revision must follow the same history, object, frame and clock")
    lineage = extend_lineage(old["lineage"], view, [fresh], plan)
    prior = old["claim"]["id"]
    link = dict(
        issued_sha256=pins["parent"],
        assessment_sha256=pins["assessment"],
        claim_id=prior,
        decision=text(pins["decision"]),
        status=outcome["status"],
        contrary=outcome["contrary"],
        withdrawals=[prior] if outcome["status"] == "contradicted" else [],
        retired_models=sorted(
            {c["id"] for c in old["comparison"]["data"]["candidates"]} - {c["id"] for c in fresh["candidates"]}
        ),
    )
    return _freeze(vintage, confirmation, plan, outcome["result"], lineage, parent=link)
