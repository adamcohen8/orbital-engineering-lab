"""Prespecified checks over the existing engineering-confidence trial ledger."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

from sim.analysis.convergence import verify_convergence_evidence
from sim.analysis.engineering_margins import Requirement, evaluate_requirement
from sim.analysis.study_lifecycle import _domain_digest, _semantic_sha256

Record = dict[str, Any]
_FIELDS = {
    "deterministic": {"requirement", "iteration"},
    "statistical": set(),
    "percentile": {"requirement", "quantile", "method"},
    "robust": {"requirement", "domain", "iterations"},
    "comparative": {"requirement", "pairs", "aggregation", "difference"},
    "numerical": {"iteration", "plan_semantic_sha256"},
}


def _validate_pair(candidate, reference, options):
    """Only the declared model option may differ within a common draw."""
    left, right = candidate["sampled_parameters"].copy(), reference["sampled_parameters"].copy()
    if options is not None:
        if (
            not isinstance(options, dict)
            or set(options) != {"candidate", "reference"}
            or any(not isinstance(v, dict) or not v for v in options.values())
            or options["candidate"].keys() != options["reference"].keys()
            or options["candidate"] == options["reference"]
        ):
            raise ValueError("Expected distinct model options on the same paths.")
        for name, values in (("candidate", left), ("reference", right)):
            for path, value in options[name].items():
                if path not in values or _semantic_sha256(values.pop(path)) != _semantic_sha256(value):
                    raise ValueError("Sample differs from the declared paired option.")
    if candidate["seed"] != reference["seed"] or _semantic_sha256(left) != _semantic_sha256(right):
        raise ValueError("Pair seeds and shared conditions must match.")


def validate_checks(checks: list[Record], requirements: list[Record], trials: list[Record]) -> None:
    if not isinstance(checks, list) or not 1 <= len(checks) <= 256:
        raise ValueError("Expected 1–256 campaign checks.")
    by_id = {r["requirement_id"]: r for r in requirements}
    seen = set()

    def index(i):
        if type(i) is not int or not 0 <= i < len(trials):
            raise ValueError("Check refers to an unplanned iteration.")
        return i

    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("kind"), str):
            raise ValueError("Expected a check with a kind.")
        kind = check["kind"]
        extra = {"options"} if kind == "comparative" and "options" in check else set()
        if kind not in _FIELDS or set(check) != {"id", "kind"} | _FIELDS[kind] | extra:
            raise ValueError(f"Unsupported fields for {kind} check.")
        name = check["id"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Checks require unique nonempty IDs.")
        seen.add(name)
        if "iteration" in check:
            index(check["iteration"])
        if kind == "statistical":
            continue
        if kind == "numerical":
            _domain_digest(check["plan_semantic_sha256"], "refinement plan")
            continue
        if not isinstance(check["requirement"], str) or check["requirement"] not in by_id:
            raise ValueError("Unknown scalar requirement.")
        req = by_id[check["requirement"]]
        if kind == "robust":
            ids = check["iterations"]
            if (
                not isinstance(check["domain"], str)
                or not check["domain"].strip()
                or not isinstance(ids, list)
                or not ids
                or len({index(i) for i in ids}) != len(ids)
            ):
                raise ValueError("Robust checks require a named finite set of unique iterations.")
        elif kind == "percentile":
            q = check["quantile"]
            if type(q) not in (int, float) or not 0 < q < 1 or check["method"] not in ("nearest_rank", "one_sided"):
                raise ValueError("Expected a quantile in (0,1) and a supported percentile method.")
            if check["method"] == "one_sided" and req["operator"] == "equals":
                raise ValueError("A one-sided bound cannot establish equality.")
        elif kind == "comparative":
            if (
                check["aggregation"] not in ("mean", "minimum", "maximum")
                or not isinstance(check["pairs"], list)
                or not check["pairs"]
            ):
                raise ValueError("Expected explicit pairs and a supported difference aggregation.")
            _difference(req, check["difference"])
            used, keys = set(), set()
            for pair in check["pairs"]:
                if not isinstance(pair, dict) or set(pair) != {"key", "candidate", "reference"}:
                    raise ValueError("Expected key, candidate and reference per pair.")
                key = pair["key"]
                a, b = index(pair["candidate"]), index(pair["reference"])
                if not isinstance(key, str) or not key.strip() or key in keys or a == b or {a, b} & used:
                    raise ValueError("Repeated pair key or trial.")
                _validate_pair(trials[a], trials[b], check.get("options"))
                used.update((a, b))
                keys.add(key)


def _difference(req, spec):
    if (
        not isinstance(spec, dict)
        or set(spec) - {"operator", "limit", "tolerance"}
        or not {"operator", "limit"} <= set(spec)
    ):
        raise ValueError("Expected a difference operator and limit.")
    return Requirement.from_mapping(
        dict(requirement_id=req["requirement_id"], metric="difference", units=req["units"], **spec)
    )


def _rank(n, q, confidence, upper):
    """Smallest upper (largest lower) order statistic reaching the requested coverage."""
    from scipy.stats import binom

    # Upper coverage P(Bin(n,q) < k), lower coverage P(Bin(n,q) >= k).
    lo, hi = 1, n + 1
    while lo < hi:
        k = (lo + hi) // 2
        move_left = binom.cdf(k - 1, n, q) >= confidence if upper else binom.sf(k - 1, n, q) < confidence
        if move_left:
            hi = k
        else:
            lo = k + 1
    rank = lo if upper else lo - 1
    return rank if 1 <= rank <= n else None


def _compare(req, value):
    return evaluate_requirement(
        req, {req.metric: value, "metric_availability": {req.metric: {"status": "evaluated", "units": req.units}}}
    )


def _unknown(reason):
    return dict(status="inconclusive", reason=reason)


def _rows_for_checks(checks, findings):
    # Only index plain ledger records. Direct callers may supply malformed
    # rows or one-shot iterables. Let the per-check scan handle those in
    # the original order, including ignoring unrelated unhashable IDs.
    if type(checks) is not list or type(findings) is not list:
        return None
    groups: dict[str, dict[int, Record]] = {}
    for check in checks:
        if type(check) is not dict:
            return None
        if "requirement" in check:
            name = check["requirement"]
            if type(name) is not str:
                return None
            groups[name] = {}
    if not groups:
        return groups
    for finding in findings:
        if (
            type(finding) is not dict
            or type(finding.get("iteration")) is not int
            or type(finding.get("results")) is not list
        ):
            return None
        for row in finding["results"]:
            if type(row) is not dict or type(row.get("requirement_id")) is not str:
                return None
            group = groups.get(row["requirement_id"])
            if group is not None:
                group[finding["iteration"]] = row
    return groups


def _evaluate(check, packet, indexed, *, groups=None):
    plan = packet["plan"]
    kind = check["kind"]
    if kind == "statistical":
        if packet["lower_bound"] is None:
            return _unknown("fixed_independent_complete_population_required")
        return dict(
            status="passed" if packet["decision"] == "demonstrated" else "not_demonstrated",
            method="exact_one_sided",
            confidence=plan["confidence"],
            observed=packet["lower_bound"],
            limit=plan["target"],
            margin=packet["lower_bound"] - plan["target"],
            units="fraction",
            counts=packet["counts"],
        )
    if kind == "numerical":
        case = indexed.get(check["iteration"])
        evidence = (case or {}).get("evidence") or {}
        result = evidence.get("convergence")
        if not isinstance(result, dict):
            return _unknown("refinement_missing")
        verified = verify_convergence_evidence(result)
        if result["plan"]["base_problem"].get("config_hash") != case["config_hash"]:
            raise ValueError("Refinement belongs to a different trial.")
        if result["plan_semantic_sha256"] != check["plan_semantic_sha256"]:
            raise ValueError("Refinement plan mismatch.")
        if not result["plan"]["require_event_sequence"] or not result["plan"]["decision_fields"]:
            return _unknown("event_and_decision_checks_required")
        return dict(
            status="passed" if verified["passed"] else "inconclusive",
            disposition=verified["disposition"],
            semantic_sha256=verified["semantic_sha256"],
        )
    req = next(r for r in plan["requirements"] if r["requirement_id"] == check["requirement"])
    if groups is None:
        rows = {
            f["iteration"]: row
            for f in packet["findings"]
            for row in f["results"]
            if row["requirement_id"] == check["requirement"]
        }
    else:
        rows = groups[check["requirement"]]
    if kind == "deterministic":
        return rows.get(check["iteration"], _unknown("trial_unavailable"))
    if kind == "robust":
        ids = check["iterations"]
        failed = [i for i in ids if rows.get(i, {}).get("status") == "violated"]
        missing = [i for i in ids if rows.get(i, {}).get("status") not in ("passed", "violated")]
        return dict(
            status="violated" if failed else "inconclusive" if missing else "passed",
            scope="listed_cases_only",
            counterexamples=failed,
            unresolved=missing,
            outside_set="untested",
        )
    if kind == "comparative":
        deltas = {}
        for pair in check["pairs"]:
            a, b = (rows.get(pair[k], {}).get("observed") for k in ("candidate", "reference"))
            if a is None or b is None:
                return _unknown("incomplete_pair") | {"pair_key": pair["key"]}
            deltas[pair["key"]] = a - b
        op = {"mean": lambda xs: math.fsum(xs) / len(xs), "minimum": min, "maximum": max}[check["aggregation"]]
        return _compare(_difference(req, check["difference"]), op(deltas.values())) | {
            "candidate_minus_reference": deltas
        }
    n = len(plan["trials"])
    if len(rows) != n or any("observed" not in row for row in rows.values()):
        return _unknown("incomplete_metric_population")
    ordered = sorted((row["observed"], i) for i, row in rows.items())
    q = check["quantile"]
    rank = math.ceil(Decimal(str(q)) * n)
    if check["method"] == "one_sided":
        if packet["lower_bound"] is None:
            return _unknown("fixed_independent_complete_population_required")
        rank = _rank(n, q, plan["confidence"], req["operator"].startswith("less"))
        if rank is None:
            return _unknown("insufficient_order_statistics") | {"samples": n}
    value, i = ordered[rank - 1]
    scalar = Requirement.from_mapping({**req, "metric": "quantile_value", "evidence": None})
    finding = _compare(scalar, value) | {"samples": n, "rank": rank, "witness": i}
    if check["method"] == "one_sided":
        finding.update(confidence=plan["confidence"], bound="upper" if req["operator"].startswith("less") else "lower")
        if finding["status"] == "violated":
            finding["status"] = "not_demonstrated"
    return finding


def evaluate_checks(packet: Record, indexed: dict[int, Record]) -> list[Record]:
    """Report separately scoped findings. No simultaneous confidence claim."""
    checks = packet["plan"]["checks"]
    groups = _rows_for_checks(checks, packet.get("findings")) if type(packet) is dict else None
    return [
        {"id": check["id"], "kind": check["kind"], **_evaluate(check, packet, indexed, groups=groups)}
        for check in checks
    ]
