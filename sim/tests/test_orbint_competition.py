"""Paired tests of discovery, forecast custody, scoring and abstention."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint import competition
from sim.orbint.__main__ import main
from sim.orbint.competition import DESIGN, issue, score
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.prediction import gaussian_log_score

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"


@pytest.fixture(scope="module")
def raw():
    problem, _, _ = runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"]("passive", seed=401)
    problem["measurements"] = problem["measurements"][:8]
    problem["fit_through_s"] = problem["closed_through_s"] = 4200
    return problem


def snapshot(problem, cutoff=4200, *, delayed=None, independent=True):
    arrivals = {r["measurement_id"]: r["time_s"] for r in problem["measurements"]}
    arrivals.update(delayed or {})
    packet = delivery_packet(problem, available_s=arrivals, model_available_s=0, independent_epochs=independent)
    return select_snapshot(packet, cutoff_s=cutoff)


def bias(value):
    return dict(kind="bias", at_s=1200, offset_km_km_s=[value, 0, 0, 0, 0, 0])


@pytest.fixture
def design():
    return dict(
        schema=DESIGN,
        times_s=[2400, 3000, 3600],
        min_margin_nats=5,
        min_upper_tail=0.001,
        hypotheses=[
            dict(id="coast", variants=[dict(kind="passive")]),
            dict(id="offset", variants=[bias(0.02), bias(0.04)]),
        ],
    )


@pytest.fixture(scope="module")
def biased(raw):
    p = deepcopy(raw)
    for row in p["measurements"][2:]:
        row["vector"][0] += 0.02
    return p


def result(frozen, later):
    return score(frozen, later, expected_sha256=frozen["sha256"], later_sha256=later["sha256"])


def test_blind_grid_and_joint_log_score(initiated, biased):
    report = result(initiated, snapshot(biased))
    assert report["partition"]["passed"]
    assert report["summary"]["preferred_ids"] == ["offset"]
    assert report["summary"]["outcome"] == "resolved_within_model_set"
    assert report["summary"]["excluded_after_cutoff_ids"] == ["pv-4200"]
    rows = report["observations"]
    assert [r["measurement_id"] for r in rows] == ["pv-2400", "pv-3000", "pv-3600"]
    expected = []
    for f, s in zip(initiated["data"]["forecasts"], report["scores"], strict=True):
        if f["ids"] == ["offset"]:
            assert f["variant"] == bias(0.02)
            assert f["fit_log_score"] == max(t["fit_log_score"] for t in f["trials"])
        cov = np.array(f["joint_covariance"])
        assert np.any(cov[:6, 6:] != 0)
        r = (np.array([o["vector"] for o in rows]) - f["predictions"]).ravel()
        nis = r @ np.linalg.solve(cov, r)
        ll = -0.5 * (nis + np.linalg.slogdet(cov)[1] + len(r) * np.log(2 * np.pi))
        assert s["joint_nis"] == pytest.approx(nis, rel=1e-9)
        assert s["log_score"] == pytest.approx(ll, rel=1e-9)
        expected.append(ll)
    assert report["summary"]["margin_nats"] == pytest.approx(abs(expected[0] - expected[1]))


@pytest.fixture
def initiated(biased, design):
    return issue(snapshot(biased, 1800), design)


def test_normalization_penalizes_inflated_variance():
    assert gaussian_log_score(1, [[1]]) == pytest.approx(-0.5 * (1 + np.log(2 * np.pi)))
    assert gaussian_log_score(0.01, [[100]]) < gaussian_log_score(1, [[1]])


def test_later_rows_do_not_change_issue_or_reenter_fit(initiated, biased, design, monkeypatch):
    alt = deepcopy(biased)
    alt["measurements"][5]["vector"][0] += 2
    assert issue(snapshot(alt, 1800), design) == initiated
    monkeypatch.setattr(competition, "fit_variant", lambda *a: pytest.fail("refit"))
    monkeypatch.setattr(competition, "validate_problem", lambda *a: pytest.fail("loaded scenario"))
    missed = result(initiated, snapshot(alt))
    assert missed["summary"]["outcome"] == "no_supported_hypothesis"
    assert not missed["summary"]["preferred_ids"]
    assert all(not r["adequate"] for r in missed["scores"])


def test_identity_clocks_eligibility_and_missing_checks(initiated, biased):
    later = snapshot(biased)
    for bad in (None, "0" * 64):
        with pytest.raises(ValueError):
            score(initiated, later, expected_sha256=bad)
    corrupt = deepcopy(initiated)
    corrupt["data"]["forecasts"][0]["predictions"][0][0] += 1
    with pytest.raises(ValueError, match="digest"):
        result(corrupt, later)
    with pytest.raises(ValueError, match="dependence"):
        result(initiated, snapshot(biased, independent=False))
    with pytest.raises(ValueError, match="extend"):
        result(initiated, snapshot(biased, delayed={"pv-1200": 1350}))
    missing = result(initiated, snapshot(biased, delayed={"pv-3000": 4500}))
    assert missing["summary"]["status"] == "not_ready" and missing["summary"]["missing_s"] == [3000]
    assert missing["scores"] == []
    changed = deepcopy(biased)
    changed["measurements"][4]["covariance"] = np.eye(6).tolist()
    with pytest.raises(ValueError, match="covariance"):
        result(initiated, snapshot(changed))
    changed = deepcopy(biased)
    changed["measurements"][4]["partition"] = "fit"
    with pytest.raises(ValueError, match="role"):
        result(initiated, snapshot(changed))


def test_aliases_permutations_equivalence_and_near_ties(raw, design):
    early, later = snapshot(raw, 1800), snapshot(raw)
    a = result(issue(early, design), later)
    assert a["summary"]["preferred_ids"] == ["coast"]
    entries = design["hypotheses"]
    entries[0]["id"] = "renamed"
    entries[1]["variants"].reverse()
    entries.append(dict(id="alias", variants=[dict(kind="passive")] * 2))
    entries.reverse()
    b = result(issue(early, design), later)
    assert b["summary"]["preferred_ids"] == ["alias", "renamed"]
    assert b["summary"]["margin_nats"] == a["summary"]["margin_nats"]
    entries.append(dict(id="degenerate", variants=[bias(0)]))
    c = result(issue(early, design), later)
    assert c["summary"]["outcome"] == "ambiguous"
    assert c["summary"]["equivalent_predictions"] == [["alias", "degenerate", "renamed"]]
    entries[-1]["variants"] = [bias(1e-6)]
    d = result(issue(early, design), later)
    assert d["summary"]["outcome"] == "ambiguous" and 0 < d["summary"]["margin_nats"] < 5


def test_failed_candidate_blocks_decision(raw, design, monkeypatch):
    original = competition.fit_variant

    def fail(p, v, t):
        if v == bias(0.04):
            raise RuntimeError("numerical failure")
        return original(p, v, t)

    monkeypatch.setattr(competition, "fit_variant", fail)
    frozen = issue(snapshot(raw, 1800), design)
    report = result(frozen, snapshot(raw))
    assert report["summary"]["status"] == "review_required"
    assert not report["summary"]["preferred_ids"]
    assert report["summary"]["failures"][0]["ids"] == ["offset"]
    assert len(report["scores"]) == 1
    assert "numerical failure" in json.dumps(frozen)


@pytest.mark.parametrize(
    "change",
    [
        dict(times_s=[1800]),
        dict(times_s=[2400, 2400]),
        dict(times_s=[]),
        dict(min_margin_nats=0),
        dict(min_upper_tail=1),
        dict(min_upper_tail=True),
        dict(arbitrary_plugin="not permitted"),
        dict(hypotheses=[{"id": "a", "variants": [bias(0.01)]}] * 2),
    ],
)
def test_invalid_design(raw, design, change):
    with pytest.raises(ValueError):
        issue(snapshot(raw, 1800), design | change)


def test_predeclared_density_and_impulse_controls(raw, design):
    early = snapshot(raw, 1800)
    grid = design["hypotheses"][1]["variants"]
    for variant in [
        dict(kind="unknown"),
        dict(kind="bias", at_s=2400),
        dict(kind="impulse", at_s=1200, delta_v_km_s=[0, 1]),
        dict(kind="density", at_s=300, until_s=250, factor=2),
    ]:
        grid[:] = [variant]
        with pytest.raises(ValueError):
            issue(early, design)
    grid[:] = [dict(kind="density", at_s=1800, until_s=3300, factor=f) for f in (2, 4)]
    design["hypotheses"].append(
        dict(id="jump", variants=[dict(kind="impulse", at_s=900, delta_v_km_s=[0, 0.00001, 0])])
    )
    report = result(issue(early, design), snapshot(raw))
    assert report["summary"]["status"] == "review_required"
    assert "tie" in report["summary"]["failures"][0]["error"]
    assert len(report["scores"]) == 2


def test_cli(raw, design, tmp_path, capsys):
    early, plan, path, later = [tmp_path / name for name in ("early", "plan", "issue", "later")]
    early.write_text(json.dumps(snapshot(raw, 1800)))
    later.write_text(json.dumps(snapshot(raw)))
    plan.write_text(json.dumps(design))
    assert main(["issue", str(early), str(plan)]) == 0
    path.write_text(capsys.readouterr().out)
    digest = json.loads(path.read_text())["sha256"]
    assert main(["score", str(path), str(later), "--sha256", digest, "--summary"]) == 0
    assert json.loads(capsys.readouterr().out)["preferred_ids"] == ["coast"]


def test_worked_density_case_and_discovery_only_selection():
    p, arrivals, _ = runpy.run_path(str(EXAMPLES / "long_history.py"))["generate"](
        "density", seed=401, density_factor=4
    )
    archive = delivery_packet(p, available_s=arrivals, model_available_s=0, independent_epochs=True)
    design = json.loads((EXAMPLES / "competition.json").read_text())
    early = select_snapshot(archive, cutoff_s=26400)
    frozen = issue(early, design)
    forecast = next(f for f in frozen["data"]["forecasts"] if f["ids"] == ["density_step"])
    assert forecast["variant"]["factor"] == 4
    report = result(frozen, select_snapshot(archive, cutoff_s=30000))
    assert report["summary"]["preferred_ids"] == ["density_step"]
    assert report["summary"]["check_count"] == 6
    assert all(s["dof"] == 36 for s in report["scores"])


def test_late_discovery_record_is_never_scored(raw, design):
    release = {"pv-600": 2700}
    early = snapshot(raw, 1800, delayed=release)
    later = snapshot(raw, 3600, delayed=release)
    report = result(issue(early, design), later)
    assert report["summary"]["excluded_after_cutoff_ids"] == ["pv-600"]
    assert report["partition"]["fit_count"] == report["partition"]["forecast_count"] == 3
    assert report["summary"]["preferred_ids"] == ["coast"]
