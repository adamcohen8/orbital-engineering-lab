"""Causal partitions and claim checks for an orbital forecast series."""

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_contract import ISSUE, digest, schedule, text, unique
from .competition import _fields, _number
from .delivery import _open


def forecast_origin(vintage_sha256, model, policy):
    """Source identity to supply when issuing each native comparison candidate."""
    _fields(policy, "kind description parameters")
    text(policy["kind"])
    text(policy["description"])
    if not isinstance(policy["parameters"], dict):
        raise ValueError("Declare policy parameters as a JSON object")
    return canonical_digest(dict(vintage_sha256=digest(vintage_sha256), model=text(model), policy=policy))


def bind_origins(comparison, vintage, plan):
    policies = plan["policies"]
    if not isinstance(policies, dict) or set(policies) != {c["id"] for c in comparison["candidates"]}:
        raise ValueError("Identify every policy in the comparison set")
    for candidate in comparison["candidates"]:
        model = candidate["id"]
        if candidate["origin_sha256"] != forecast_origin(vintage["sha256"], model, policies[model]):
            raise ValueError("Native prediction does not match the declared vintage and policy")
    if policies[plan["passive"]]["kind"] != "passive_onp" or policies[plan["persistence"]]["kind"] != "persistence":
        raise ValueError("Identify the passive ONP and persistence controls")


def native(packet, pin):
    data = _open(packet, ISSUE, digest(pin))
    if data["status"] != "issued":
        raise ValueError("Require a complete comparison issue")
    return data


def check_plan(plan, comparison, cutoff):
    _fields(
        plan,
        "history_id issued_s passive persistence horizons scope claim_id model missing_information opportunities policies",
    )
    for key in ("history_id", "scope", "claim_id", "missing_information"):
        text(plan[key])
    if _number(plan["issued_s"]) < cutoff:
        raise ValueError("Cannot issue before the input cutoff")
    ids = unique(c["id"] for c in comparison["candidates"])
    roles = unique([plan["passive"], plan["persistence"]])
    if len(ids) < 3 or not set(roles) <= set(ids) or plan["model"] not in ids:
        raise ValueError("Include passive ONP, persistence, the claim and a competing policy")
    if comparison["plan"]["control"] != plan["passive"]:
        raise ValueError("Use passive ONP as the common control")
    if plan["opportunities"] is not None and _number(plan["opportunities"]["cutoff_s"]) != plan["issued_s"]:
        raise ValueError("Opportunity cutoff differs from forecast issue")
    rows = comparison["plan"]["rows"]
    if min(r["epoch_s"] for r in rows) <= plan["issued_s"]:
        raise ValueError("Confirmation must follow issue")
    active = {r["row_id"]: r["epoch_s"] for r in schedule(rows)}
    horizons = plan["horizons"]
    if not isinstance(horizons, list) or [h["id"] for h in horizons] != ["pass", "cycle", "long"]:
        raise ValueError("Declare the next pass, independent cycle and longer horizon in order")
    end = plan["issued_s"]
    for h in horizons:
        _fields(h, "id start_s end_s row_ids")
        if not end < _number(h["start_s"]) <= _number(h["end_s"]):
            raise ValueError("Require successive, disjoint future horizons")
        end = h["end_s"]
        if not isinstance(h["row_ids"], list):
            raise ValueError("Expected horizon row IDs")
        for key in h["row_ids"]:
            if key not in active or not h["start_s"] <= active.pop(key) <= end:
                raise ValueError("Repeated, unknown or misplaced horizon row")
    if active:
        raise ValueError("Every active confirmation row needs a horizon")


def extend_lineage(lineage, vintage, issues, plan):
    """Retain ancestry even across multiple forks and changes of schedule."""
    sources = set(lineage.get("sources", []))
    sources.update(vintage["source_ids"])
    claims = unique([*lineage.get("claims", []), plan["claim_id"]])
    arcs = list(lineage.get("arcs", []))
    units = set(lineage.get("calibration_units", []))
    for issue in issues:
        arc = issue["plan"]
        fresh = {r[k] for r in arc["rows"] for k in ("source_id", "measurement_id")}
        if sources & fresh:
            raise ValueError("Discovery, selection and confirmation must use distinct sources")
        sources.update(fresh)
        arcs.append(arc["arc_id"])
        units.update(issue["gates"]["unit_ids"])
    if units.intersection([*arcs, plan["history_id"]]):
        raise ValueError("Threshold calibration must exclude the entire study")
    return dict(sources=sorted(sources), claims=claims, arcs=unique(arcs), calibration_units=sorted(units))


def contrary(result, model):
    """Retain the strongest rival even when it was rejected by the adequacy check."""
    scores = result["data"]["scores"]
    own = next((s for s in scores if s["id"] == model), None)
    rival = next((s for s in scores if s["id"] != model), None)
    if not rival:
        return None
    return dict(
        model=rival["id"],
        adequate=rival["adequate"],
        log_score=rival["log_score"],
        claim_minus_rival_nats=own["log_score"] - rival["log_score"] if own else None,
        result_sha256=result["sha256"],
    )


def disposition(result, model):
    data = result["data"]
    if data["status"] != "complete":
        return data["status"]
    if data["preferred"] == model:
        return "confirmed_within_model_set"
    if data["preferred"] or not next(s for s in data["scores"] if s["id"] == model)["adequate"]:
        return "contradicted"
    return "unresolved"
