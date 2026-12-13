"""Domain, independent evidence and dependent-claim controls."""

from copy import deepcopy

import pytest

from examples.engineering_confidence.transfer_contracts import ceiling, contract, declaration, history
from sim.analysis.confidence import assess, make_plan, record_case, verify_assessment
from sim.analysis.confidence_applicability import METHODS, preflight
from sim.analysis.convergence import run_convergence
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.tests.test_convergence import _plan, _runner

CONFIG = "0" * 64
TRIALS = [dict(iteration=i, config_hash=CONFIG, seed=5, sampled_parameters={}) for i in range(2)]
REQS = [ceiling("peak_temp_k", "K", 620), ceiling("fuel_kg", "kg", 10)]


def _inputs():
    spec = contract()
    spec["dependencies"] = {"mean_k": ["wall_k"], "peak_temp_k": ["mean_k"]}
    spec["claims"] = {"peak_temp_k": "independent_measurement", "fuel_kg": "domain"}
    hot = declaration(
        CONFIG,
        "test.plate",
        "panel-A",
        "full",
        ["wall_k"],
        {"wall": ("output", "K", "body", [200, 600]), "ceiling": ("input", "K", "body", [200, 600])},
        "Wall below interface limit",
        end=2,
        gap=1,
    )
    hot.update(less_equal=[["wall", "ceiling"]], references=["bench"])
    fuel = declaration(
        CONFIG,
        "test.balance",
        "tank",
        "full",
        ["fuel_kg"],
        {"mass": ("output", "kg", "scalar", [0, 100])},
        "Closed tank",
        end=0,
        gap=1,
    )
    spec["by_config"][CONFIG] = {"plate": hot, "tank": fuel}
    spec["references"]["bench"] = dict(
        scope_sha256=_semantic_sha256(hot["scope"]),
        metric="peak_temp_k",
        method="independent_measurement",
        source="test fixture",
        source_sha256="e" * 64,
        tested={"wall": [250, 500], "ceiling": [200, 600]},
        units="K",
        tolerance=2,
        residual=1,
        disposition="accepted",
        valid_from="2026-01-01",
        valid_until="2026-12-31",
        supersedes=[],
    )
    rows = [dict(time_s=i, wall=v, ceiling=600) for i, v in enumerate([250, 500, 300])]
    return spec, dict(plate=deepcopy(history(hot, rows)), tank=history(fuel, [dict(time_s=0, mass=25)]))


def _evaluate(spec, histories):
    refine = _plan(base_problem={"config_hash": CONFIG})
    checks = [dict(id="refine", kind="numerical", iteration=0, plan_semantic_sha256=refine.semantic_sha256)]
    for name in ("peak_temp_k", "fuel_kg"):
        checks.append(
            dict(
                id=name,
                kind="comparative",
                requirement=name,
                pairs=[dict(key="same", candidate=0, reference=1)],
                aggregation="mean",
                difference=dict(operator="less_than_or_equal", limit=0),
            )
        )
    plan = make_plan(
        question="Supported comparison?",
        requirements=REQS,
        trials=TRIALS,
        source={"test": True},
        applicability=spec,
        checks=checks,
    )
    evidence = dict(
        model_histories=histories, peak_temp_k=500, fuel_kg=4, convergence=run_convergence(refine, _runner).to_mapping()
    )
    cases = [record_case(plan, i, config_hash=CONFIG, evidence=evidence) for i in range(2)]
    packet = assess(plan, cases)
    verify_assessment(packet, expected_plan_sha256=plan["plan_sha256"])
    assert packet["checks"][0]["status"] == "passed"
    assert packet["checks"][2]["status"] == "passed"
    finding = packet["findings"][0]
    if finding["applicability"]["blocked"]:
        assert finding["status"] == "unknown"
        assert finding["results"][0]["exploratory"]["observed"] == 500
        assert packet["checks"][1]["reason"] == "incomplete_pair"
    else:
        assert finding["status"] == "passed"
        assert packet["checks"][1]["status"] == "passed"
    return finding["applicability"]


def test_endpoints_and_narrow_reference_range():
    spec, h = _inputs()
    assert not _evaluate(spec, h)["blocked"]
    h["plate"]["samples"][0]["wall"] = 200
    h["plate"]["samples"][1]["wall"] = 600
    result = _evaluate(spec, h)
    assert result["blocked"] == {"peak_temp_k": ["plate"]}
    assert result["models"]["plate"]["coverage"] == "in_domain"
    assert result["models"]["plate"]["comparisons"]["bench"] == "outside_tested_range"
    spec["claims"]["peak_temp_k"] = "domain"
    assert not _evaluate(spec, h)["blocked"]


@pytest.mark.parametrize(
    "kind", ["excursion", "coupled", "gap", "missing", "duplicate", "frame", "version", "unknown", "preflight"]
)
def test_realized_history_and_preflight(kind):
    spec, h = _inputs()
    model = spec["by_config"][CONFIG]["plate"]
    samples = h["plate"]["samples"]
    if kind == "excursion":
        samples[1]["wall"] = 601
    elif kind == "coupled":
        samples[1]["ceiling"] = 499
    elif kind == "gap":
        del samples[1]
    elif kind == "duplicate":
        samples[1]["time_s"] = 0
    elif kind == "missing":
        del h["plate"]
    elif kind == "frame":
        h["plate"]["scope"]["variables"]["wall"]["frame"] = "sensor"
    elif kind == "version":
        h["plate"]["scope"]["version"] = "2"
    elif kind == "unknown":
        model["limits"] = {}
    elif kind == "preflight":
        model["initial"] = {"wall": 180}
        assert (
            preflight(spec, [dict(requirement_id=r["id"], **r) for r in REQS], TRIALS)[CONFIG]["plate"]["value"] == 180
        )
    result = _evaluate(spec, h)
    assert result["blocked"] == {"peak_temp_k": ["plate"]}
    report = result["models"]["plate"]
    assert report["component"] == "panel-A"
    if kind in {"coupled", "excursion"}:
        assert report["coverage"] == "extrapolated"
        assert report["first_violation"]["time_s"] == report["extrema"]["wall"]["max_time_s"] == 1
    elif kind == "preflight":
        assert report["coverage"] == "extrapolated"
    elif kind in {"missing", "unknown"}:
        assert report["coverage"] == "unknown"
    else:
        assert report["coverage"] == "unsupported"
        if kind == "gap":
            assert report["gaps"] == [[0, 2]]


@pytest.mark.parametrize("method", sorted(METHODS))
def test_refinement_never_substitutes_for_reference_method(method):
    spec, h = _inputs()
    spec["references"]["bench"]["method"] = method
    assert bool(_evaluate(spec, h)["blocked"]) == (method != "independent_measurement")


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(valid_until="2026-10-01"), "stale"),
        (dict(residual=3), "unaccepted"),
        (dict(disposition="pending"), "unaccepted"),
        (dict(scope_sha256="a" * 64), "incompatible"),
    ],
)
def test_reference_dispositions(change, reason):
    spec, h = _inputs()
    spec["references"]["bench"].update(change)
    result = _evaluate(spec, h)
    assert result["blocked"] and result["models"]["plate"]["comparisons"]["bench"] == reason


def test_supersession_and_invalid_graph():
    spec, h = _inputs()
    spec["references"]["replacement"] = dict(
        spec["references"]["bench"], valid_from="2026-10-01", supersedes=["bench"], disposition="rejected"
    )
    result = _evaluate(spec, h)
    assert result["blocked"] and result["models"]["plate"]["comparisons"]["bench"] == "superseded"
    for dep in ("peak_temp_k", "unbound"):
        spec["dependencies"]["wall_k"] = [dep]
        with pytest.raises(ValueError):
            _evaluate(spec, h)
