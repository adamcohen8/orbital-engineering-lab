"""Resumable cross-policy search over frozen, separately released observations."""

from __future__ import annotations

from copy import deepcopy
from math import log
from numbers import Real
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from sim.estimation.augmented_dynamics import canonical_digest

from . import discovery, hypotheses
from . import interface_search_store as store
from .comparison_contract import digest
from .competition import _cartesian, _evaluate
from .delivery import _open, read_document
from .interface_core import _bounds
from .survey_design import DESIGN, compile_survey, pairs

STEP = "root handle generation"
ROUTES = {
    "compile_survey": (
        "read",
        "snapshot request expected_sha256 offsets_km_km_s mode budget_pairs",
        "parent_sha256",
        "Count canonical F concepts, physical variants and matched sensor draws without simulation.",
    ),
    "start_survey": (
        "write",
        "root plan expected_sha256",
        "limits",
        "Bind an executable survey to its content address and optional local resource caps.",
    ),
    "advance_survey": (
        "write",
        STEP,
        "",
        "Execute the next bounded discovery batch before opening either test interval.",
    ),
    "rank_survey": ("write", STEP + " snapshot expected_sha256", "", "Score one batch on a common selection interval."),
    "confirm_survey": (
        "write",
        STEP + " snapshot expected_sha256",
        "",
        "Check one batch against a fresh extension of the selection history.",
    ),
    "control_survey": ("write", STEP + " command", "", "Pause, resume or cancel between batches."),
    "inspect_survey": (
        "read",
        "root handle",
        "offset limit",
        "Page the design, scientific receipts and current disposition.",
    ),
    "calibrate_survey": (
        "compute",
        "controls observed_gain_nats protocol_sha256",
        "",
        "Calibrate the maximum selected improvement against independent full-search maxima.",
    ),
}

_LIMIT_FIELDS = (
    "max_elapsed_s",
    "max_batches",
    "max_retries",
    "max_retained_bytes",
    "max_pair_attempts",
)
_BATCH_ACTIONS = frozenset(("advance_survey", "rank_survey", "confirm_survey"))


def _resource_limits(value):
    """Validate one optional, local resource budget.

    A limit is attached to the first durable start and is immutable for the
    life of that survey.  Omitting ``limits`` preserves the original survey
    state schema and execution behavior.
    """

    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("limits must be a non-empty object when supplied")
    unknown = set(value) - set(_LIMIT_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported survey resource limit(s): {sorted(unknown)}")
    result = {}
    for name in _LIMIT_FIELDS:
        if name not in value or value[name] is None:
            continue
        item = value[name]
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"{name} must be a finite number")
        item = float(item)
        if not np.isfinite(item):
            raise ValueError(f"{name} must be finite")
        if name == "max_elapsed_s":
            if item <= 0:
                raise ValueError("max_elapsed_s must be positive")
            result[name] = item
        else:
            if item < 0 or item != int(item):
                raise ValueError(f"{name} must be a nonnegative integer")
            if name == "max_retries":
                result[name] = int(item)
            else:
                if item == 0:
                    raise ValueError(f"{name} must be positive")
                result[name] = int(item)
    if not result:
        raise ValueError("limits must contain at least one active cap")
    return result


def _retained_bytes(checkpoint, state):
    """Count one survey, including interrupted writes in its own directory."""
    folder = checkpoint.parent
    if folder.name == checkpoint.stem:
        files = folder.rglob("*")
    else:
        # Legacy surveys share a content-addressed directory. Charge each
        # reachable artifact once, even if another survey references it too.
        pins = {checkpoint.stem}
        if "base" in state:
            pins.add(state["base"])
        for batch in state["batches"]:
            for key in ("issue", "rank", "check", "selection", "confirmation"):
                if key in batch:
                    pins.add(batch[key])
        files = (store.location(folder, pin) for pin in pins)
    total = 0
    for path in files:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            total += path.stat().st_size
        except OSError as exc:
            raise ValueError(f"Unable to inspect survey storage: {path.name}") from exc
    return total


def _next_pair_charge(state, action):
    """Count the complete score batch that would be opened by an action."""

    if action not in {"rank_survey", "confirm_survey"} or not state.get("batches"):
        return 0
    plan = state["plan"]["data"]
    batch = state["batches"][state["cursor"]]
    model_count = len(plan["order"])
    quotient, extra = divmod(plan["counts"]["scheduled"], model_count)
    return sum(quotient + int(index < extra) for index in range(batch["start"], batch["end"]))


def _resource_violation(state, path, action=None):
    resource = state.get("resources")
    if not resource:
        return None
    limits = resource["limits"]
    cost = state["cost"]
    resource["storage_bytes"] = _retained_bytes(path, state)
    if resource["elapsed_s"] >= limits.get("max_elapsed_s", float("inf")):
        return "max_elapsed_s"
    if resource["batches"] >= limits.get("max_batches", float("inf")):
        return "max_batches"
    if cost["failures"] > limits.get("max_retries", float("inf")):
        return "max_retries"
    pair_limit = limits.get("max_pair_attempts", float("inf"))
    if cost["pair_attempts"] >= pair_limit:
        return "max_pair_attempts"
    if cost["pair_attempts"] + _next_pair_charge(state, action) > pair_limit:
        return "max_pair_attempts"
    if resource["storage_bytes"] > limits.get("max_retained_bytes", float("inf")):
        return "max_retained_bytes"
    return None


def _stop_for_resource(state, path, action):
    """Close a capped survey before starting another scientific batch."""

    if action == "control_survey" or not state.get("resources"):
        return False
    reason = _resource_violation(state, path, action)
    if reason is None:
        return False
    state["status"] = "budget_exhausted"
    issues = state.setdefault("issues", [])
    entry = {"status": "resource_limit", "limit": reason}
    if entry not in issues:
        issues.append(entry)
    store.commit(path, state)
    return True


def _ensure_accounting(state):
    """Add the bounded work ledger when opening a pre-ledger survey state."""
    state.setdefault("attempts", [])
    defaults = dict(
        planned_pairs=state["plan"]["data"]["counts"]["scheduled"],
        pair_attempts=0,
        pair_completed=0,
        discovery_batches=0,
        selection_batches=0,
        confirmation_batches=0,
        retries=0,
        failures=0,
    )
    cost = state.setdefault("cost", {})
    for key, value in defaults.items():
        cost.setdefault(key, value)
    return state


def _path(root, handle):
    folder = store.location(root, handle).parent / "surveys"
    legacy = store.location(folder, handle)
    if legacy.is_symlink():
        raise ValueError("Refuse a linked survey checkpoint")
    if legacy.exists():
        return legacy
    return store.location(folder / digest(handle), handle)


def _receipt(state):
    plan = state["plan"]
    receipt = dict(
        handle=plan["sha256"],
        generation=len(state["actions"]),
        status=state["status"],
        stage=state["stage"],
        counts=plan["data"]["counts"],
        batches=len(state["batches"]),
        completed=state["cursor"],
        selection=state.get("selection"),
        confirmation=state.get("confirmation"),
        outcome=state.get("outcome"),
        issues=state.get("issues", []),
        # These are accounting records, not a claim about wall-clock or
        # monetary cost.  A caller can combine them with a local rate card
        # without mistaking a planned pair for a completed simulation.
        cost=state.get("cost", {}),
        attempts=state.get("attempts", []),
        intent_established=False,
    )
    if state.get("resources") is not None:
        receipt["resources"] = deepcopy(state["resources"])
    return receipt


def start(root, plan, expected_sha256, limits=None):
    limits = _resource_limits(limits)
    data = _open(plan, DESIGN, digest(expected_sha256))
    if data["status"] != "planned" or compile_survey(**data["inputs"]) != plan:
        raise ValueError("Recompile the permitted survey")
    path = _path(root, expected_sha256)
    with store.writer(path):
        if path.exists():
            existing = _ensure_accounting(store.load(path))
            if limits is not None and existing.get("resources", {}).get("limits") != limits:
                raise ValueError("Survey resource limits are immutable after start")
            return _receipt(existing)
        state = dict(
            schema=store.STATE,
            plan=plan,
            actions=[],
            status="running",
            stage="advance_survey",
            cursor=0,
            batches=[],
            attempts=[],
            cost=dict(
                planned_pairs=data["counts"]["scheduled"],
                pair_attempts=0,
                pair_completed=0,
                discovery_batches=0,
                selection_batches=0,
                confirmation_batches=0,
                retries=0,
                failures=0,
            ),
        )
        if limits is not None:
            state["resources"] = {
                "limits": limits,
                "elapsed_s": 0.0,
                "batches": 0,
                "storage_bytes": 0,
                "checks": [],
            }
        store.commit(path, state)
        if limits is not None:
            state["resources"]["storage_bytes"] = _retained_bytes(path, state)
            if state["resources"]["storage_bytes"] > limits.get("max_retained_bytes", float("inf")):
                state["status"] = "budget_exhausted"
                state["issues"] = [{"status": "resource_limit", "limit": "max_retained_bytes"}]
            store.commit(path, state)
        return _receipt(state)


def _record(path, packet):
    target = store.location(path.parent, packet["sha256"])
    if target.exists():
        if read_document(target) != packet:
            raise ValueError("Conflicting result at content address")
    else:
        store.commit(target, packet["data"])
    return packet["sha256"]


def _read(path, pin, schema):
    packet = read_document(store.location(path.parent, pin))
    _open(packet, schema, digest(pin))
    return packet


def _issue(path, state):
    plan = state["plan"]["data"]
    args = plan["inputs"]
    config = args["request"]["plan"]
    if not state["batches"]:
        base = discovery.discover(
            args["snapshot"],
            {k: v for k, v in config.items() if k != "behavior"},
            expected_sha256=args["expected_sha256"],
        )
        state["base"] = _record(path, base)
    else:
        base = _read(path, state["base"], discovery.SEARCH)
    start = state["cursor"]
    end = min(start + 30, len(plan["order"]))
    if len(plan["order"]) - end == 1:
        end += 1
    models = [plan["models"][k] for k in plan["order"][start:end]]
    study = dict(plan=config, times_s=config["selection_s"] + config["confirmation_s"], models=models, issues=[])
    issue = hypotheses._issue(_cartesian(args["snapshot"], args["expected_sha256"]), study, base)
    state["batches"].append(dict(start=start, end=end, issue=_record(path, issue)))
    state["cost"]["discovery_batches"] += 1
    state["cursor"] = end
    if issue["data"]["issues"]:
        state.update(status="review_required", issues=issue["data"]["issues"])
    elif end == len(plan["order"]):
        state.update(stage="rank_survey", cursor=0)


def _scores(plan, issue, report, confirmation):
    config = plan["inputs"]["request"]["plan"]
    split = len(config["selection_s"])
    block = slice(6 * split, None) if confirmation else slice(None, 6 * split)
    window = slice(split, None) if confirmation else slice(None, split)
    index = {k: i for i, k in enumerate(plan["order"])}
    quotient, extra = divmod(plan["counts"]["scheduled"], len(index))
    results = {}
    for model in issue["data"]["search"]["data"]["issued"]["data"]["forecasts"]:
        key = model["ids"][0]
        predictions = np.asarray(model["predictions"][window])
        cov = [r[block] for r in model["joint_covariance"][block]]
        draws = []
        for i, offset in enumerate(plan["draws"][: quotient + int(index[key] < extra)]):
            forecast = dict(model, predictions=(predictions + offset).tolist(), joint_covariance=cov)
            row = _evaluate(forecast, report["observations"], config["min_upper_tail"])
            draws.append(
                dict(
                    index=i,
                    log_score=row["log_score"],
                    adequate=row["adequate"],
                    forecast_sha256=row["forecast_sha256"],
                )
            )
        results[key] = draws
    return results


def _summarize(path, state, phase):
    plan = state["plan"]["data"]
    by_model = {}
    for batch in state["batches"]:
        data = _read(path, batch[phase], "oel.orbint.scored_batch.v1")["data"]
        by_model.update(data["scores"])
    if set(by_model) != set(plan["order"]) or sum(map(len, by_model.values())) != plan["counts"]["scheduled"]:
        raise ValueError("Incomplete trial ledger")
    concepts = []
    for concept, models in plan["groups"].items():
        values = [logsumexp([r["log_score"] for r in by_model[k]]) - log(len(by_model[k])) for k in models]
        best, key = max(((r, k) for k in models for r in by_model[k]), key=lambda item: item[0]["log_score"])
        concepts.append(
            dict(
                id=concept,
                mechanism=plan["models"][key]["mechanism"],
                log_score=float(logsumexp(values) - log(len(values))),
                best_model=key,
                best_draw=best["index"],
                adequate=best["adequate"],
                prediction=best["forecast_sha256"],
            )
        )
    concepts.sort(key=lambda c: (-c["log_score"], c["id"]))
    top, second = concepts[:2]
    margin = top["log_score"] - second["log_score"]
    tied = [c["id"] for c in concepts if c["prediction"] == top["prediction"]]
    challenge = dict(
        leading=top["id"],
        strongest_alternative=second["id"],
        equivalent=tied,
        deferred_draws=plan["counts"]["deferred"],
        action="Use a fresh, predeclared extension to challenge the leading concept; this recommendation is not itself evidence.",
    )
    outcome = "ambiguous"
    if not any(c["adequate"] for c in concepts):
        outcome = "no_supported_hypothesis"
    elif (
        top["adequate"]
        and len(tied) == 1
        and margin > 0
        and margin >= plan["inputs"]["request"]["plan"]["min_margin_nats"]
    ):
        outcome = "resolved_within_model_set"
    return dict(
        outcome=outcome,
        leader=top,
        alternative=second,
        margin_nats=margin,
        ranking=concepts,
        equivalent_best_predictions=tied,
        challenge=challenge,
        coverage=plan["counts"]["scheduled"] / plan["counts"]["pairs"],
    )


def _score(path, state, snapshot, expected_sha256, confirmation):
    phase = "confirmation" if confirmation else "selection"
    if state.setdefault(phase + "_sha256", digest(expected_sha256)) != expected_sha256:
        raise ValueError("Cannot change test data mid-round")
    batch = state["batches"][state["cursor"]]
    issue = _read(path, batch["issue"], hypotheses.ISSUE)
    if confirmation:
        rank = _read(path, batch["rank"], hypotheses.RANK)
        check = hypotheses.confirm_models(
            issue, rank, snapshot, expected_sha256=rank["sha256"], later_sha256=expected_sha256
        )
        report = check["data"]["report"]
        batch["check"] = _record(path, check)
    else:
        rank = hypotheses.rank_models(
            issue, snapshot, expected_sha256=issue["sha256"], selection_sha256=expected_sha256
        )
        report = rank["data"]["ranking"]["data"]["report"]
        batch["rank"] = _record(path, rank)
    if report["summary"]["status"] != "complete":
        state.update(status="review_required", issues=[report["summary"]])
        return
    from .delivery import _seal

    rows = _scores(state["plan"]["data"], issue, report, confirmation)
    batch[phase] = _record(
        path,
        _seal(
            dict(
                schema="oel.orbint.scored_batch.v1",
                phase=phase,
                issue=batch["issue"],
                snapshot=expected_sha256,
                scores=rows,
            )
        ),
    )
    row_count = sum(len(rows) for rows in rows.values())
    state["cost"]["pair_attempts"] += row_count
    state["cost"]["pair_completed"] += row_count
    state["cost"][phase + "_batches"] += 1
    state["cursor"] += 1
    if state["cursor"] == len(state["batches"]):
        result = _summarize(path, state, phase)
        state[phase] = result
        if not confirmation:
            state.update(stage="confirm_survey", cursor=0)
        else:
            first = state["selection"]
            outcome = "ambiguous"
            if "no_supported_hypothesis" in (first["outcome"], result["outcome"]):
                outcome = "no_supported_hypothesis"
            elif first["outcome"] == result["outcome"] == "resolved_within_model_set":
                outcome = (
                    "confirmed_within_tested_subset" if first["leader"]["id"] == result["leader"]["id"] else "reversed"
                )
            state.update(stage="finished", status="complete", outcome=outcome)


def _step(action, root, handle, generation, **args):
    path = _path(root, handle)
    with store.writer(path):
        state = _ensure_accounting(store.load(path))
        checkpoint = deepcopy(state)
        actions = state["actions"]
        key = canonical_digest([action, args])
        if type(generation) is not int or generation < 0:
            raise ValueError("Expected a nonnegative generation")
        if generation < len(actions) and actions[generation] == key:
            return _receipt(state)
        if generation != len(actions) or state["status"] not in ("running", "paused"):
            raise ValueError("Stale generation or closed survey")
        if _stop_for_resource(state, path, action):
            return _receipt(state)
        started = perf_counter()
        try:
            if action == "control_survey":
                transitions = {
                    ("running", "pause"): "paused",
                    ("paused", "resume"): "running",
                    ("running", "cancel"): "cancelled",
                    ("paused", "cancel"): "cancelled",
                }
                state["status"] = transitions[state["status"], args["command"]]
            elif action != state["stage"] or state["status"] != "running":
                raise ValueError("Inspect the survey before continuing")
            elif action == "advance_survey":
                _issue(path, state)
            else:
                _score(path, state, **args, confirmation=action == "confirm_survey")
        except Exception as exc:
            # Preserve a failed attempt without advancing the generation.  A
            # caller may correct a stale/corrupt input and retry the same
            # scientific work unit; the retry is visible and charged once it
            # completes.  The partially mutated in-memory state is discarded.
            state = checkpoint
            state["attempts"].append(
                dict(
                    generation=generation,
                    action=action,
                    request_sha256=key,
                    status="failed",
                    error=str(exc)[:500],
                )
            )
            state["cost"]["failures"] += 1
            if state.get("resources") is not None:
                elapsed = perf_counter() - started
                state["resources"]["elapsed_s"] += elapsed
                state["resources"]["storage_bytes"] = _retained_bytes(path, state)
                state["resources"]["checks"].append(
                    {"generation": generation, "action": action, "elapsed_s": elapsed, "status": "failed"}
                )
                reason = _resource_violation(state, path, action)
                if reason is not None:
                    state["status"] = "budget_exhausted"
                    state.setdefault("issues", []).append({"status": "resource_limit", "limit": reason})
            store.commit(path, state)
            raise
        if state.get("resources") is not None:
            elapsed = perf_counter() - started
            state["resources"]["elapsed_s"] += elapsed
            if action in _BATCH_ACTIONS:
                state["resources"]["batches"] += 1
            state["resources"]["storage_bytes"] = _retained_bytes(path, state)
            state["resources"]["checks"].append(
                {
                    "generation": generation,
                    "action": action,
                    "elapsed_s": elapsed,
                    "status": "completed",
                    "storage_bytes": state["resources"]["storage_bytes"],
                }
            )
        state["attempts"].append(dict(generation=generation, action=action, request_sha256=key, status="completed"))
        if any(
            attempt["generation"] == generation and attempt["action"] == action and attempt["status"] == "failed"
            for attempt in state["attempts"][:-1]
        ):
            state["cost"]["retries"] += 1
        actions.append(key)
        if state.get("resources") is not None and state["status"] not in ("complete", "cancelled"):
            reason = _resource_violation(state, path, action)
            if reason is not None:
                state["status"] = "budget_exhausted"
                entry = {"status": "resource_limit", "limit": reason}
                if entry not in state.setdefault("issues", []):
                    state["issues"].append(entry)
        store.commit(path, state)
        return _receipt(state)


def inspect(root, handle, **filters):
    state = _ensure_accounting(store.load(_path(root, handle)))
    plan = state["plan"]["data"]
    offset, limit = _bounds(filters)
    total = plan["counts"]["scheduled"]
    # Pages index model/draw pairs. A batch owns a range in the model
    # order, which repeats for every draw, including a partial final one.
    positions = {i % len(plan["order"]) for i in range(offset, min(offset + limit, total))}
    return dict(
        _receipt(state),
        offset=offset,
        total=total,
        next_offset=offset + limit if offset + limit < total else None,
        items=[
            dict(model_id=k, draw=i, offset_km_km_s=plan["draws"][i], variant_id=canonical_digest([handle, k, i]))
            for k, i in pairs(plan, offset, offset + limit)
        ],
        receipts=[batch for batch in state["batches"] if any(batch["start"] <= i < batch["end"] for i in positions)],
    )


def calibrate(controls, observed_gain_nats, protocol_sha256):
    from .competition import _fields, _number

    digest(protocol_sha256)
    seen = set()
    gains = []
    for c in controls:
        _fields(c, "history_sha256 protocol_sha256 gains_nats")
        h = digest(c["history_sha256"])
        if (
            h in seen
            or c["protocol_sha256"] != protocol_sha256
            or not isinstance(c["gains_nats"], list)
            or not c["gains_nats"]
        ):
            raise ValueError("Require distinct control histories and one frozen search protocol")
        seen.add(h)
        gains.append(max(map(_number, c["gains_nats"])))
    observed = _number(observed_gain_nats)
    if not gains:
        raise ValueError("No control searches")
    count = sum(g >= observed for g in gains)
    maxima = sorted(gains, reverse=True)
    return dict(
        null_searches=len(gains),
        exceedances=count,
        observed_gain_nats=observed,
        control_maxima_nats=maxima,
        empirical_tail=(1 + count) / (1 + len(gains)),
        resolution=1 / (1 + len(gains)),
        protocol_sha256=protocol_sha256,
        scope="Conditional on supplied independent, exchangeable complete null searches. No posterior or automatic promotion.",
    )


def dispatch(name, args):
    handlers = dict(
        compile_survey=compile_survey, start_survey=start, inspect_survey=inspect, calibrate_survey=calibrate
    )
    return handlers[name](**args) if name in handlers else _step(name, **args)
