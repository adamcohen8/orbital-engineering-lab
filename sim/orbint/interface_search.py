"""Local policy investigations. One atomic transition per explicit action."""

from __future__ import annotations

from sim.estimation.augmented_dynamics import canonical_digest

from . import hypotheses
from . import interface_search_store as store
from .comparison_contract import digest, text
from .competition import MAX_VARIANTS
from .delivery import _open, _seal
from .interface_core import _bounds
from .proposals import grid_size

PLAN = "oel.orbint.search_plan.v1"
BASE = "snapshot request expected_sha256 max_models confirmation_reserve"
STEP = "root handle generation"
ROUTES = {
    "plan_search": ("read", BASE, "", "Check a targeted or exhaustive policy design without propagation."),
    "propose_round": (
        "read",
        BASE + " proposal evidence_ids falsifier",
        "",
        "Check an additional policy against visible measurement IDs and coalesce aliases.",
    ),
    "start_search": (
        "write",
        "root plan expected_sha256",
        "",
        "Revalidate and checkpoint a sealed policy plan. The plan digest is the handle.",
    ),
    "inspect_search": (
        "read",
        "root handle",
        "offset limit trial_id",
        "Inspect a checkpoint or retrieve a single policy and its supporting observations.",
    ),
    "advance_search": (
        "write",
        STEP,
        "",
        "Issue the entire bounded policy batch once, before revealing either window.",
    ),
    "rank_search": (
        "write",
        STEP + " snapshot expected_sha256",
        "",
        "Rank the batch on a separate selection snapshot.",
    ),
    "confirm_search": (
        "write",
        STEP + " snapshot expected_sha256",
        "",
        "Test the frozen ranking on a later confirmation snapshot.",
    ),
    "pause_search": ("write", STEP, "", "Pause at a boundary between scientific stages."),
    "resume_search": ("write", STEP, "", "Resume at the same stage without launching a computation."),
    "cancel_search": ("write", STEP, "", "Close this handle and preserve completed science."),
    "compare_searches": (
        "read",
        "root left right",
        "",
        "Compare two completed searches using the same three vintages.",
    ),
}


def _plan(snapshot, request, expected_sha256, max_models, confirmation_reserve):
    from .delivery import verify_snapshot

    data = verify_snapshot(snapshot, expected_sha256=digest(expected_sha256))
    if any(type(v) is not int or not 0 <= v <= 32 for v in (max_models, confirmation_reserve)):
        raise ValueError("Use budgets of 0 to 32 distinct policies per stage")
    ready = hypotheses.inspect_models(snapshot, request)
    config = request["plan"]
    grid, density = grid_size(data["problem"], config.get("sequence"))
    models = ready["models"]
    active = [m for m in models if m["mechanism"] != "unknown"]
    count = len(active)
    issues = ready["issues"].copy()
    for control in ("passive_drift", "unknown"):
        if not any(m["mechanism"] == control for m in models):
            issues.append(dict(status="missing_control", mechanism=control))
    status = "planned"
    if not ready["ready"] or issues:
        status = "unsupported" if any(i["status"] == "capability_gap" for i in issues) else "missing_context"
    if config["method"] == "exhaustive" and grid > MAX_VARIANTS:
        issues.append(dict(status="grid_exceeds_limit", limit=MAX_VARIANTS, slots=grid))
        status = "budget_exhausted"
    if max_models < count or confirmation_reserve < count:
        issues.append(dict(status="insufficient_model_budget", required_per_stage=count))
        status = "budget_exhausted"
    rows = len(config["selection_s"]) + len(config["confirmation_s"])
    cost = dict(
        policies=count,
        confirmation_reserve=confirmation_reserve,
        grid_slots=grid,
        covariance_payload_bytes=2 * count * (6 * rows) ** 2 * 8,
        scope="Two dense float64 forecast covariance blocks per policy. Excludes JSON, fit history and workspace.",
    )
    return _seal(
        dict(
            schema=PLAN,
            status=status,
            issues=issues,
            cost=cost,
            cutoff_s=data["cutoff_s"],
            method=config["method"],
            per_family=config["per_family"],
            density_available=density,
            models=models,
            duplicates=len(request["models"]) - len(models) - len(ready["issues"]),
            inputs=dict(
                snapshot=snapshot,
                request=request,
                expected_sha256=expected_sha256,
                max_models=max_models,
                confirmation_reserve=confirmation_reserve,
            ),
        )
    )


def _proposal(proposal, evidence_ids, falsifier, **inputs):
    from .delivery import verify_snapshot

    visible = verify_snapshot(inputs["snapshot"], expected_sha256=digest(inputs["expected_sha256"]))
    ids = {r["measurement_id"] for r in visible["problem"]["measurements"]}
    if not isinstance(evidence_ids, list) or not evidence_ids or not set(evidence_ids) <= ids:
        raise ValueError("Cite visible discovery measurement IDs")
    request = inputs["request"]
    for current in request["models"]:
        if current["id"] == proposal["id"] and current != proposal:
            raise ValueError("Conflicting hypothesis ID")
    if proposal not in request["models"]:
        inputs["request"] = dict(request, models=[*request["models"], proposal])
    base = _plan(**inputs)
    review = dict(proposal=proposal, evidence_ids=evidence_ids, falsifier=text(falsifier))
    plan = _seal(dict(base["data"], review=review))
    return dict(
        status=plan["data"]["status"],
        plan=plan,
        plan_sha256=plan["sha256"],
        issues=plan["data"]["issues"],
        duplicates=plan["data"]["duplicates"],
        evidence_ids=evidence_ids,
        falsifier=text(falsifier),
    )


def _receipt(state):
    plan = state["plan"]
    return dict(
        handle=plan["sha256"],
        generation=len(state["actions"]),
        status=state["status"],
        cost=plan["data"]["cost"],
        stage=state["stage"],
        pins={k: state[k]["sha256"] for k in ("issue", "ranking", "result") if k in state},
    )


def _start(root, plan, expected_sha256):
    data = _open(plan, PLAN, digest(expected_sha256))
    verified = _proposal(**data["review"], **data["inputs"])["plan"] if "review" in data else _plan(**data["inputs"])
    if verified != plan or data["status"] != "planned":
        raise ValueError("Require an unchanged executable plan with a confirmation reserve")
    path = store.location(root, expected_sha256)
    with store.writer(path):
        if path.exists():
            return _receipt(store.load(path))
        state = dict(schema=store.STATE, plan=plan, status="running", stage="advance_search", actions=[])
        store.commit(path, state)
        return _receipt(state)


def _advance(action, state, inputs):
    status, stage = state["status"], state["stage"]
    if status not in {"running", "paused"}:
        raise ValueError("Search is closed")
    if action == "cancel_search":
        state["status"] = "cancelled"
    elif action == "pause_search" and status == "running":
        state["status"] = "paused"
    elif action == "resume_search" and status == "paused":
        state["status"] = "running"
    elif status != "running" or action != stage:
        raise ValueError("Inspect the checkpoint and choose the next allowed operation")
    elif action == "advance_search":
        plan = state["plan"]["data"]["inputs"]
        issue = hypotheses.issue_models(plan["snapshot"], plan["request"], expected_sha256=plan["expected_sha256"])
        state.update(issue=issue, stage="rank_search")
        if issue["data"]["status"] != "issued":
            state["status"] = "review_required"
    elif action == "rank_search":
        issue = state["issue"]
        rank = hypotheses.rank_models(
            issue,
            inputs["snapshot"],
            expected_sha256=issue["sha256"],
            selection_sha256=digest(inputs["expected_sha256"]),
        )
        state.update(ranking=rank, stage="confirm_search")
        if rank["data"]["ranking"]["data"]["report"]["summary"]["status"] != "complete":
            state["status"] = "review_required"
    elif action == "confirm_search":
        rank = state["ranking"]
        result = hypotheses.confirm_models(
            state["issue"],
            rank,
            inputs["snapshot"],
            expected_sha256=rank["sha256"],
            later_sha256=digest(inputs["expected_sha256"]),
        )
        state.update(result=result, status=result["data"]["summary"]["status"], stage="finished")
    else:
        raise ValueError("Invalid transition")


def _step(action, root, handle, generation, **inputs):
    if type(generation) is not int or not 0 <= generation < 256:
        raise ValueError("Use a generation from 0 through 255")
    path = store.location(root, handle)
    with store.writer(path):
        state = store.load(path)
        key = canonical_digest([action, inputs])
        actions = state["actions"]
        if generation < len(actions) and actions[generation] == key:
            return _receipt(state)
        if generation != len(actions):
            raise ValueError("Stale generation. Inspect the handle before continuing")
        _advance(action, state, inputs)
        actions.append(key)
        store.commit(path, state)
        return _receipt(state)


def _windows(state):
    if "ranking" in state:
        yield "selection", state["ranking"]["data"]["ranking"]["data"]["report"]
    if "result" in state:
        yield "confirmation", state["result"]["data"]["report"]


def _inspect(root, handle, **filters):
    state = store.load(store.location(root, handle))
    plan = state["plan"]["data"]
    offset, limit = _bounds(filters)
    models = plan["models"]
    receipt = _receipt(state)
    receipt.update(
        method=plan["method"],
        proposal_review=plan.get("review"),
        cutoff_s=plan["cutoff_s"],
        total=len(models),
        offset=offset,
        next_offset=offset + limit if offset + limit < len(models) else None,
        issues=state.get("issue", {}).get("data", {}).get("issues", []),
        trials=[
            dict(id=m["id"], mechanism=m["mechanism"], aliases=m["aliases"]) for m in models[offset : offset + limit]
        ],
        confirmed_ids=[],
        intent_established=False,
    )
    for window, report in _windows(state):
        summary = report["summary"]
        receipt[window] = {k: summary.get(k) for k in ("outcome", "preferred_ids", "margin_nats", "ranking", "status")}
        scores = sorted(report["scores"], key=lambda s: -s["log_score"])
        leader = receipt["selection"]["preferred_ids"] or []
        rival = next((s for s in scores if not set(s["ids"]).intersection(leader)), None)
        if rival and leader:
            receipt["strongest_alternative"] = dict(window=window, ids=rival["ids"], log_score=rival["log_score"])
    if "result" in state:
        summary = state["result"]["data"]["summary"]
        receipt.update(confirmed_ids=summary["confirmed_ids"], outcome=summary["outcome"])
    if "trial_id" in filters:
        trial = digest(filters["trial_id"])
        model = next((m for m in models if m["id"] == trial), None)
        if model is None:
            raise ValueError("Unknown trial ID")
        detail = dict(model=model, discovery=plan["inputs"]["snapshot"]["data"]["problem"]["measurements"])
        if "issue" in state:
            forecasts = state["issue"]["data"]["search"]["data"]["issued"]["data"]["forecasts"]
            detail["forecast"] = next((f for f in forecasts if trial in f["ids"]), None)
        for window, report in _windows(state):
            detail[window] = dict(
                rows=report.get("observations", []),
                score=next((s for s in report["scores"] if trial in s["ids"]), None),
            )
        receipt["trial"] = detail
    return receipt


def _compare(root, left, right):
    states = [store.load(store.location(root, h)) for h in (left, right)]
    if any(s["status"] != "complete" for s in states):
        raise ValueError("Compare completed searches only")

    def common(s):
        inputs = s["plan"]["data"]["inputs"]
        plan = inputs["request"]["plan"]
        return [
            inputs["expected_sha256"],
            s["ranking"]["data"]["ranking"]["data"]["selection_sha256"],
            s["result"]["data"]["later_sha256"],
            plan["selection_s"],
            plan["confirmation_s"],
        ]

    if common(states[0]) != common(states[1]):
        raise ValueError("Mismatched snapshots, cutoffs or held-out windows")
    requests = [s["plan"]["data"]["inputs"]["request"] for s in states]
    changed = [k for k in requests[0] if requests[0][k] != requests[1][k]]
    a, b = [{m["id"] for m in s["plan"]["data"]["models"]} for s in states]
    return dict(
        status="review_required" if changed else "matched",
        changed_inputs=changed,
        only_left=sorted(a - b),
        only_right=sorted(b - a),
        searches=[_inspect(root, h) for h in (left, right)],
    )


def dispatch(name, args):
    handlers = {
        "plan_search": _plan,
        "propose_round": _proposal,
        "start_search": _start,
        "inspect_search": _inspect,
        "compare_searches": _compare,
    }
    if name in handlers:
        return handlers[name](**args)
    return _step(name, **args)
