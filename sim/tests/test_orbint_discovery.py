"""Observation-only search and two as-delivered forecast windows."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint import competition
from sim.orbint.__main__ import main
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.discovery import _verdict, confirm, discover, rank
from sim.orbint.proposals import _profile

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
PLAN = json.loads((EXAMPLES / "discovery.json").read_bytes())


def history(case, seed, cut):
    generate = runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"]
    p, _, _ = generate(case, seed=seed, trim_m_s=0.006, density_factor=4)
    p["measurements"] = [r for r in p["measurements"] if r["time_s"] <= cut + 3600]
    p["fit_through_s"] = p["closed_through_s"] = cut + 3600
    return p


def visible(problem, cutoff, *, independent=True, delayed=None):
    arrivals = {r["measurement_id"]: r["time_s"] for r in problem["measurements"]}
    arrivals.update(delayed or {})
    packet = delivery_packet(problem, available_s=arrivals, model_available_s=0, independent_epochs=independent)
    return select_snapshot(packet, cutoff_s=cutoff)


def plan(cut):
    return dict(PLAN, selection_s=[cut + 600 * i for i in (1, 2, 3)], confirmation_s=[cut + 600 * i for i in (4, 5, 6)])


def evaluate(p, cut, design):
    search = discover(visible(p, cut), design)
    ranking = rank(search, visible(p, cut + 1800), expected_sha256=search["sha256"])
    result = confirm(search, ranking, visible(p, cut + 3600), expected_sha256=ranking["sha256"])
    return search, ranking, result


@pytest.mark.parametrize(
    "case,seed,cut,expected",
    [("trims", 510, 18000, ["impulse"]), ("density", 516, 34800, ["density"]), ("passive", 511, 18000, [])],
)
def test_no_hint_recovery_and_quiet_control(case, seed, cut, expected):
    p = history(case, seed, cut)
    search, _, result = evaluate(p, cut, plan(cut))
    summary = result["summary"]
    assert summary["confirmed_ids"] == expected
    assert summary["outcome"] == ("confirmed_within_model_set" if expected else "ambiguous")
    ledger = search["data"]["search"]
    assert ledger["grid_size"] == len(ledger["trials"]) + 1
    assert ledger["exact_count"] == 1 + sum(t["shortlisted"] for t in ledger["trials"]) <= 7
    assert ledger["rejected_count"] == sum("rejection" in t for t in ledger["trials"])
    if expected:
        variant = next(e["variant"] for e in summary["confirmation"]["evidence"] if e["ids"] == expected)
        if case == "trims":
            assert variant["at_s"] == 14400
            assert np.linalg.norm(variant["delta_v_km_s"]) * 1000 == pytest.approx(0.006, abs=0.0005)
        else:
            assert ledger["grid_size"] > 1000
            assert (variant["at_s"], variant["until_s"]) == (25200, 32400)
            assert variant["factor"] == pytest.approx(4, abs=0.05)


@pytest.fixture(scope="module")
def biased():
    p = history("passive", 515, 4200)
    for row in p["measurements"][3:]:
        row["vector"][0] += 0.02
    return p


@pytest.fixture(scope="module")
def short(biased):
    return evaluate(biased, 4200, plan(4200))


def test_exhaustive_replays_every_eligible_slot(biased, short):
    full, _, other = evaluate(biased, 4200, dict(plan(4200), method="exhaustive", per_family=None))
    search = full["data"]["search"]
    assert search["grid_size"] == 23 == search["exact_count"] + search["rejected_count"]
    assert all(t["shortlisted"] or t["rejection"] for t in search["trials"])
    assert short[0]["data"]["search"]["exact_count"] < search["exact_count"]
    assert other["summary"]["confirmed_ids"] == short[2]["summary"]["confirmed_ids"] == ["bias"]
    for result in (other, short[2]):
        best = next(t["variant"] for t in result["report"]["scores"] if t["ids"] == ["bias"])
        assert best["at_s"] == 1800
        assert best["offset_km_km_s"][0] == pytest.approx(0.02, abs=0.003)


def test_frozen_marginal_scores(short, biased, monkeypatch):
    search, ranking, result = short
    monkeypatch.setattr(competition, "fit_variant", lambda *args: pytest.fail("refit"))
    assert confirm(search, ranking, visible(biased, 7800), expected_sha256=ranking["sha256"]) == result
    forecasts = search["data"]["issued"]["data"]["forecasts"]
    for report, block in [(ranking["data"]["report"], slice(None, 18)), (result["report"], slice(18, None))]:
        for score, frozen in zip(report["scores"], forecasts, strict=True):
            cov = np.array(frozen["joint_covariance"])[block, block]
            y = np.ravel([r["vector"] for r in report["observations"]]) - np.ravel(frozen["predictions"])[block]
            assert score["joint_nis"] == pytest.approx(y @ np.linalg.solve(cov, y), rel=1e-8)


def test_hidden_mutation_and_selection_revision(short, biased):
    search, ranking, _ = short
    alt = deepcopy(biased)
    alt["measurements"][-1]["vector"][1] += 0.1
    assert discover(visible(alt, 4200), plan(4200)) == search
    assert rank(search, visible(alt, 6000), expected_sha256=search["sha256"]) == ranking
    summary = confirm(search, ranking, visible(alt, 7800), expected_sha256=ranking["sha256"])["summary"]
    assert summary["selection"]["preferred_ids"] == ["bias"]
    assert summary["outcome"] == "no_supported_hypothesis" and not summary["confirmed_ids"]
    alt["measurements"][-4]["vector"][1] += 0.1
    with pytest.raises(ValueError, match="exact selection"):
        confirm(search, ranking, visible(alt, 7800), expected_sha256=ranking["sha256"])


def test_missing_and_overlapping_windows(short, biased):
    search, ranking, _ = short
    with pytest.raises(ValueError, match="before confirmation"):
        rank(search, visible(biased, 6600), expected_sha256=search["sha256"])
    partial = rank(search, visible(biased, 5400), expected_sha256=search["sha256"])
    with pytest.raises(ValueError, match="incomplete"):
        confirm(search, partial, visible(biased, 7800), expected_sha256=partial["sha256"])
    late = visible(biased, 7800, delayed={"pv-7200": 8000})
    summary = confirm(search, ranking, late, expected_sha256=ranking["sha256"])["summary"]
    assert summary["confirmation"]["missing_s"] == [7200]
    assert summary["status"] == "not_ready" and not summary["confirmed_ids"]


def test_pins(short, biased):
    search, ranking, _ = short
    for pin in (None, "0" * 64):
        with pytest.raises(ValueError):
            rank(search, visible(biased, 6000), expected_sha256=pin)
        with pytest.raises(ValueError):
            confirm(search, ranking, visible(biased, 7800), expected_sha256=pin)
    changed = deepcopy(search)
    changed["data"]["plan"]["min_margin_nats"] = 1
    with pytest.raises(ValueError, match="digest"):
        confirm(changed, ranking, visible(biased, 7800), expected_sha256=ranking["sha256"])


def test_preflight_and_limits(biased):
    for bad in [
        dict(at_s=1800),
        dict(selection_s=[]),
        dict(confirmation_s=[6000]),
        dict(per_family=True),
        dict(per_family=0),
        dict(method="exhaustive"),
        dict(min_margin_nats=0),
        dict(method="unknown"),
    ]:
        with pytest.raises(ValueError):
            discover(visible(biased, 4200), dict(plan(4200), **bad))
    with pytest.raises(ValueError, match="independent|dependence"):
        discover(visible(biased, 4200, independent=False), plan(4200))
    with pytest.raises(ValueError, match="limit 64"):
        discover(visible(biased, 7800), dict(plan(7800), method="exhaustive", per_family=None))
    with pytest.raises(ValueError, match="5 to 160"):
        discover(visible(biased, 1800), plan(1800))


def test_exclusions_and_reversals(biased):
    p = deepcopy(biased)
    p["scenario"]["simulator"]["dynamics"]["orbit"]["drag"] = False
    ledger = discover(visible(p, 4200), plan(4200))["data"]["search"]
    assert ledger["density_exclusion"] and ledger["grid_size"] == 9
    assert _profile(np.ones(6), np.zeros((6, 1)), "density", 1, 2)["rejection"] == "rank_deficient"
    assert _profile(-2 * np.ones(6), np.ones((6, 1)), "density", 1, 2)["rejection"] == "nonpositive_density"
    first = dict(status="complete", outcome="resolved_within_model_set", preferred_ids=["bias"])
    verdict = _verdict(first, dict(first, preferred_ids=["passive"]))
    assert verdict["outcome"] == "reversed" and not verdict["confirmed_ids"]


def test_cli(tmp_path, biased, capsys):
    def call(action, *args, pin=None):
        paths = []
        for i, obj in enumerate(args):
            path = tmp_path / f"{i}.json"
            path.write_text(json.dumps(obj))
            paths.append(str(path))
        if pin:
            paths += ["--sha256", pin]
        if action == "confirm":
            paths.append("--summary")
        assert main([action, *paths]) == 0
        return json.loads(capsys.readouterr().out)

    search = call("discover", visible(biased, 4200), plan(4200))
    ranking = call("rank", search, visible(biased, 6000), pin=search["sha256"])
    result = call("confirm", search, ranking, visible(biased, 7800), pin=ranking["sha256"])
    assert result["confirmed_ids"] == ["bias"]
