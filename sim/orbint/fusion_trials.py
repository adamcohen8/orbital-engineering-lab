"""Forecast custody for matched native-measurement trials across OD initializations."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import product
from math import prod

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.fusion_measurements import number, vector
from sim.estimation.observation_fusion import issue_fusion, open_packet, score_fusion, seal

SCHEMA = "oel.orbint.fusion_trials.v1"


def inventory(design):
    budget = design["budget"]
    if type(budget) is not int or not 1 <= budget <= 256:
        raise ValueError("Expected bounded candidate budget")
    items = deepcopy(design["controls"])
    if design["mode"] == "targeted":
        items += deepcopy(design["candidates"])
    elif design["mode"] == "exhaustive":
        grid = design["grid"]
        axes = [grid[k] for k in ("bodies", "times_s", "vectors_km_s")]
        if not all(axes) or prod(map(len, axes)) + len(items) > budget:
            raise ValueError("Invalid or over-budget grid")
        for i, (body, t, dv) in enumerate(product(*axes)):
            items.append(dict(id=f"impulse-{i}", family="impulse", body=body, time_s=t, delta_v_km_s=dv))
    else:
        raise ValueError("Unknown trial mode")
    if (
        not 2 <= len(items) <= budget
        or len({c["id"] for c in items}) != len(items)
        or not any(c["family"] == "passive" for c in design["controls"])
    ):
        raise ValueError("Require distinct trials and a passive control")
    return items


def _variant(problem, candidate):
    p = deepcopy(problem)
    family = candidate["family"]
    if family == "impulse":
        body = candidate["body"]
        if body not in p["objects"]:
            raise ValueError("Unknown impulse object")
        vehicle = ("chief", "deputy")[p["objects"].index(body)]
        p["forces"].setdefault(vehicle, {}).setdefault("impulses", []).append(
            dict(time_s=number(candidate["time_s"]), delta_v_km_s=vector(candidate["delta_v_km_s"], 3).tolist())
        )
    elif family in ("density", "drag", "maintenance"):
        p["forces"] = candidate["forces"]
    elif family == "feedback":
        p["feedback"] = candidate["feedback"]
    elif family == "initial_state":
        if "history" in p["catalog"]:
            raise ValueError("State-offset controls require a Cartesian prior")
        offset = vector(candidate["offset"], 6 * len(p["objects"]))
        p["catalog"]["state"] = (offset + p["catalog"]["state"]).tolist()
    elif family == "association":
        if len(p["objects"]) != 2:
            raise ValueError("Swap needs two bodies")
        for row in p["schedule"]:
            if row["station"] == candidate["station"]:
                row["object"] = p["objects"][1 - p["objects"].index(row["object"])]
    elif family not in ("passive", "sensor_bias", "clock_jump"):
        raise ValueError("Unsupported explanation")
    issue = issue_fusion(p, sensitivities=False)["data"]
    issue["schedule"] = deepcopy(problem["schedule"])
    if family in ("sensor_bias", "clock_jump"):
        for arm in issue["arms"].values():
            if "predicted" not in arm:
                continue
            offset = 0
            for row in issue["schedule"]:
                n = len(row["units"])
                if row["station"] == candidate["station"] and row["time_s"] >= number(candidate["time_s"]):
                    if family == "clock_jump":
                        change = number(candidate["jump_s"]) * vector(candidate["rates"][row["id"]], n)
                    else:
                        change = vector(candidate["bias"], n)
                    arm["predicted"][offset : offset + n] = (change + arm["predicted"][offset : offset + n]).tolist()
                offset += n
    return issue


def _recommend(issues, schedule, confirmation):
    """Largest forecast separation per future pass, with no measured values."""
    ranks = defaultdict(float)
    start = 0
    for row in schedule:
        end = start + len(row["units"])
        if row["pass_id"] in confirmation:
            for arm in ("observations", "fused", "catalog"):
                predictions = [v["arms"][arm] for v in issues.values() if "predicted" in v["arms"][arm]]
                if len(predictions) < 2:
                    continue
                values = np.array([a["predicted"][start:end] for a in predictions])
                sigma = np.array([a["sigma"][start:end] for a in predictions])
                ranks[row["pass_id"]] = max(
                    ranks[row["pass_id"]], float(np.max(np.ptp(values, axis=0) / sigma.max(axis=0)))
                )
    return sorted(ranks.items(), key=lambda x: (-x[1], x[0]))


def issue_trials(problem, design):
    candidates = inventory(design)
    schedule = deepcopy(problem["schedule"])
    confirmation = set(design["confirmation_passes"])
    confirm = [r for r in schedule if r["pass_id"] in confirmation]
    select = [r for r in schedule if r["pass_id"] not in confirmation]
    if (
        not confirm
        or not select
        or {r["pass_id"] for r in confirm} != confirmation
        or max(r["time_s"] for r in select) >= min(r["time_s"] for r in confirm)
        or {r["night"] for r in select} & {r["night"] for r in confirm}
        or {k for r in select for k in r["shared"]} & {k for r in confirm for k in r["shared"]}
    ):
        raise ValueError("Require disjoint ordered selection and confirmation passes")
    forecasts, failures = {}, {}
    for item in candidates:
        try:
            forecasts[item["id"]] = _variant(problem, item)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
            failures[item["id"]] = type(exc).__name__
    return seal(
        dict(
            schema=SCHEMA,
            design=deepcopy(design),
            inventory=candidates,
            trials=len(candidates),
            schedule=schedule,
            forecasts=forecasts,
            failures=failures,
            recommended_passes=_recommend(forecasts, schedule, confirmation),
        )
    )


def _score(data, later, confirmation):
    chosen = set(data["design"]["confirmation_passes"])
    schedule = data["schedule"]
    keep = [(r["pass_id"] in chosen) == confirmation for r in schedule]
    rows = [r for r, use in zip(schedule, keep, strict=True) if use]
    mask = np.repeat(keep, [len(r["units"]) for r in schedule])
    scores = defaultdict(dict)
    for cid, forecast in data["forecasts"].items():
        arms = {}
        for name, a in forecast["arms"].items():
            if "predicted" in a:
                arms[name] = dict(
                    predicted=np.asarray(a["predicted"])[mask].tolist(),
                    forecast_covariance=np.asarray(a["forecast_covariance"])[np.ix_(mask, mask)].tolist(),
                )
        packet = seal(dict(schedule=rows, arms=arms, ogp=None))
        result = score_fusion(packet, later, expected_sha256=packet["sha256"])
        for name, score in result["data"]["arms"].items():
            scores[name][cid] = score
    return dict(scores)


def _rank(data, scores):
    families = {item["id"]: item["family"] for item in data["inventory"]}
    margin = number(data["design"]["margin_nats"])
    if margin <= 0:
        raise ValueError("Require a positive frozen separation threshold")
    ranking = {}
    for name, table in scores.items():
        order = sorted(table, key=lambda k: (table[k]["nll"], k))
        by_family = {}
        for key in order:
            by_family.setdefault(families[key], key)
        winners = list(by_family.values())
        best = winners[0]
        decisive = (
            len(table) == data["trials"]
            and len(winners) > 1
            and table[winners[1]]["nll"] - table[best]["nll"] >= margin
            and table[best]["upper_tail_probability"] >= 0.001
        )
        ranking[name] = dict(best=best, by_family=by_family, supported=best if decisive else None)
    return ranking


def select_trials(issue, observations, *, expected_sha256):
    data = open_packet(issue, expected_sha256)
    scores = _score(data, observations, False)
    return seal(
        dict(
            issue_sha256=expected_sha256,
            observations_sha256=canonical_digest(observations),
            scores=scores,
            selections=_rank(data, scores),
        )
    )


def confirm_trials(issue, selection, observations, *, expected_sha256, selection_sha256):
    data = open_packet(issue, expected_sha256)
    frozen = open_packet(selection, selection_sha256)
    if frozen["issue_sha256"] != expected_sha256:
        raise ValueError("Selection refers to another forecast")
    scores = _score(data, observations, True)
    rank = _rank(data, scores)
    results = {}
    for name, table in scores.items():
        old = frozen["selections"][name]
        fixed = {family: table[key] for family, key in old["by_family"].items()}
        accepted = old["supported"] and old["supported"] == rank[name]["supported"]
        results[name] = dict(
            fixed=fixed, switched=old["best"] != rank[name]["best"], confirmed=old["supported"] if accepted else None
        )
    cross_arm = sorted({v["best"] for v in rank.values()})
    return seal(
        dict(
            issue_sha256=expected_sha256,
            selection_sha256=selection_sha256,
            differing_winners=len(cross_arm) > 1,
            winner_ids=cross_arm,
            observations_sha256=canonical_digest(observations),
            scores=scores,
            ranking=rank,
            results=results,
            command_attribution=False,
            gain_claim=False,
        )
    )


def evaluate_cases(cases):
    """Score independent, truth-labeled cases only after confirmation is frozen."""
    results = defaultdict(list)
    seen = set()
    for case in cases:
        if not case["case_id"] or case["case_id"] in seen:
            raise ValueError("Duplicate or missing case identity")
        seen.add(case["case_id"])
        issue = open_packet(case["issue"], case["issue_sha256"])
        report = open_packet(case["report"], case["report_sha256"])
        if report["issue_sha256"] != case["issue_sha256"]:
            raise ValueError("Forecast and outcome mismatch")
        inventory_by_id = {v["id"]: v for v in issue["inventory"]}
        truth = case["truth"]
        actual = truth["family"] == "impulse"
        for name, row in report["results"].items():
            candidate = inventory_by_id.get(row["confirmed"])
            detected = bool(candidate and candidate["family"] == "impulse")
            item = dict(
                case_id=case["case_id"],
                abstained=candidate is None,
                false_alarm=detected and not actual,
                missed=actual and not detected,
                switched=row["switched"],
                detected=detected,
            )
            if detected and actual:
                item.update(
                    wrong_body=candidate["body"] != truth["body"],
                    timing_error_s=number(candidate["time_s"]) - number(truth["time_s"]),
                    magnitude_error_km_s=float(
                        np.linalg.norm(vector(candidate["delta_v_km_s"], 3))
                        - np.linalg.norm(vector(truth["delta_v_km_s"], 3))
                    ),
                )
            results[name].append(item)
    return dict(cases=len(seen), rows=dict(results), independent_rate_claim=False)
