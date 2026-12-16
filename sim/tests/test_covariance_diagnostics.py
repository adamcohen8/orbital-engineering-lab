"""Shared OD review surface, independent scale checks and invalid data controls."""

import hashlib
import json

import numpy as np
import pytest
from scipy.stats import f

from sim.estimation.covariance_diagnostics import SCHEMA, diagnose
from sim.estimation.od_dynamics import CartesianEstimate, ODFrame
from sim.estimation.predictive_distribution import StudentTPrediction, score_prediction
from sim.review.od import main, make_packet


def _estimate(t, scale):
    frame = ODFrame("NAIF:399", "EME2000", "2451545.0", t, "UTC JD anchor + scenario seconds", "unit test")
    return CartesianEstimate(frame, [0, 7000, 0, -7, 0, 0], scale * np.diag([1, 4, 9, 16, 25, 36]) * 1e-6).to_dict()


def _packet():
    return dict(
        schema=SCHEMA,
        object_id="test",
        forecast_origin_s=0,
        forecast=[_estimate(60, 1), _estimate(120, 4)],
        whitened_design=[[1, 0], [0, 1], [1, 1]],
        innovations=[
            dict(
                arc_id="a",
                sample_ids=["a1", "a2"],
                innovations=[1, 2],
                joint_covariance=[[2, 1], [1, 3]],
                day="2016-04-01",
                horizon_s=60,
            )
        ],
    )


def test_diagnose_scores_full_covariance_and_growth():
    packet = _packet()
    result = diagnose(packet)
    assert result == diagnose(packet)
    assert result["schema"] == "oel.od_covariance_report.v1"
    assert result["summary"]["dof"] == 2
    assert result["summary"]["joint_nis"] == pytest.approx(1.4)
    row = result["growth"][1]
    assert row["position_ratio_to_first"] == 2
    assert row["position_rss_m"] == pytest.approx(2 * np.sqrt(14))
    assert row["position_rtn_sigma_m"] == pytest.approx([4, 2, 6])
    assert row["velocity_rtn_sigma_m_s"] == pytest.approx([10, 8, 12])
    assert result["observability"]["rank"] == 2
    assert not result["state_qualified"]
    assert any("independent state" in w for w in result["warnings"])


def test_student_uses_actual_covariance_and_exact_joint_f_quantiles():
    packet = _packet()
    model = StudentTPrediction(6, 2)
    assert model.covariance_multiplier == 3
    c = packet["innovations"][0]["joint_covariance"]
    np.testing.assert_allclose(model.covariance(c), np.array(c) * 3)
    result = diagnose(dict(packet, model=dict(nu=6, shape_multiplier=2, training_end="2016-03-31")))
    score = result["innovations"][0]
    assert score["lower_tail_probability"] == pytest.approx(f.cdf(1.4 / 4, 2, 6))
    assert score["joint_nis"] == pytest.approx(1.4 / 3)
    assert np.linalg.norm(score["whitened_innovations"]) ** 2 == pytest.approx(score["joint_nis"])
    for item in score["containment"]:
        assert item["nis_limit"] == pytest.approx(4 * f.ppf(item["probability"], 2, 6) / 3)
    with pytest.raises(ValueError, match="follow"):
        diagnose(dict(packet, model=dict(nu=6, shape_multiplier=2, training_end="2016-04-01")))
    for nu, scale in [(2, 1), (3, 0), (3, float("nan"))]:
        with pytest.raises(ValueError):
            StudentTPrediction(nu, scale)


def test_rank_deficiency_and_extreme_innovations_are_visible():
    p = _packet()
    p["whitened_design"] = [[1, 2, 0], [3, 6, 0]]
    p["innovations"][0]["innovations"] = [1, 9999]
    r = diagnose(p)
    assert r["observability"]["unobservable_dimensions"] == 2
    assert r["observability"]["normalized_condition"] is None
    assert any("unusually large" in x for x in r["warnings"])
    assert not r["innovations"][0]["containment"][-1]["inside"]


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "wrong"},
        {"object_id": ""},
        {"innovations": []},
        {"forecast_origin_s": 61},
        {"forecast": [_estimate(1, 1)] * 2},
        {"whitened_design": [["x"]]},
        {"path": "ignored"},
        {"model": {"nu": 3}},
    ],
)
def test_reject_invalid_packets(change):
    with pytest.raises(ValueError):
        diagnose(dict(_packet(), **change))


def test_individual_measurements_cannot_stand_in_for_a_joint_forecast():
    p = _packet()
    p["innovations"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        diagnose(p)
    p["innovations"].pop()
    p["innovations"][0]["joint_covariance"] = [[1, 1], [1, 1]]
    with pytest.raises(ValueError, match="positive definite"):
        diagnose(p)
    with pytest.raises(ValueError):
        score_prediction(arc_id="a", sample_ids=["a"], innovations=[0], joint_covariance=[[1]], model="t")


def test_cli_bytes_and_review_replay(tmp_path, capsys):
    packet = _packet()
    path = tmp_path / "test.json"
    payload = json.dumps(packet, indent=2).replace("\n", "\r\n").encode()
    path.write_bytes(payload)
    main(["diagnose-covariance", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report.pop("source_sha256") == hashlib.sha256(payload).hexdigest()
    assert report == diagnose(packet)
    main(["diagnose-covariance", str(path), "--text"])
    assert "Measurement design rank 2 of 2" in capsys.readouterr().out
    data = make_packet(
        object_id="test",
        solution="forecast",
        direction="none",
        reference="unavailable",
        source_sha256="a" * 64,
        command="test",
        assumptions="test",
        samples=[dict(estimate=x, reference_position_km=None) for x in packet["forecast"]],
    )
    path.write_text(json.dumps(data))
    main(["diagnose-covariance", str(path)])
    replay = json.loads(capsys.readouterr().out)
    assert replay["od_review_sha256"] == data["sha256"]
    assert replay["growth"][0]["horizon_s"] is None
    assert replay["summary"] is None
    data["data"]["object_id"] = "different"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(["diagnose-covariance", str(path)])
