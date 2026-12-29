"""Hand-checkable discrimination controls. The revision tests exercise real ONP/U1 packets."""

from copy import deepcopy
from math import log

import pytest

from sim.orbint.comparison_contract import ISSUE, observation_packet
from sim.orbint.delivery import _seal
from sim.orbint.forecast_opportunities import REQUEST, propose_opportunities, realized_opportunities


def _case(offsets=(2.0, 6.0), rho=0.0):
    rows = []
    candidates = []
    for key, t in (("early", 200.0), ("later", 300.0)):
        rows.append(
            dict(
                row_id=key,
                source_id=key,
                measurement_id=key,
                profile="ground",
                component="range_km",
                epoch_s=t,
                frame="EME2000",
                time_system="UTC",
                units="km",
                mask=True,
                reason=None,
            )
        )
        candidates.append(
            dict(
                id=key,
                row_ids=[key],
                tracking_pass=dict(
                    pass_id=key,
                    station_id=key,
                    start_s=t,
                    end_s=t + 5,
                    cadence_s=5.0,
                    cost_station_minutes=1.0,
                    quality_sigma_km=1.0,
                    geometry_matrix=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                    forecast_issue_s=100.0,
                    sensor="range",
                ),
            )
        )
    plan = dict(arc_id="study", rows=rows, draws=[dict(id="fixed", weight=1.0)])
    models = []
    for name, values in (("a", [0.0, 0.0]), ("b", list(offsets))):
        attempt = dict(
            prediction=values,
            covariance=[[1.0, rho], [rho, 1.0]],
            components=[dict(provenance=dict(station_id=r["row_id"])) for r in rows],
        )
        models.append(dict(id=name, attempts=[attempt]))
    issue = _seal(dict(schema=ISSUE, plan=plan, candidates=models, status="issued"))
    request = dict(
        schema=REQUEST,
        arc_id="study",
        cutoff_s=100.0,
        objective="hypothesis_discrimination",
        budget=dict(max_count=1, max_cost=1.0),
        network=dict(constraints=dict(horizon_start_s=100.0, horizon_end_s=500.0), candidates=candidates),
        seed=93,
        samples=64,
    )
    return issue, request


def propose(issue, request):
    return propose_opportunities(issue, request, expected_sha256=issue["sha256"])


def test_earliest_useful_differs_from_highest_gain_and_no_reveal_leakage():
    issue, request = _case()
    request["model_weights"] = dict(a=0.5, b=0.5)
    packet = propose(issue, request)
    choice = packet["data"]
    assert choice["earliest_useful"]["candidate_id"] == "early"
    assert choice["selected"]["id"] == "later"
    assert choice["strongest_alternative"]["id"] == "early"
    assert choice["selected"]["expected_gain_nats"] == pytest.approx(log(2), abs=0.05)
    for value in (0.0, 3.0, 6.0):
        observed = observation_packet("study", issue["data"]["plan"]["rows"], dict(later=value))
        result = realized_opportunities(
            packet, issue, observed, expected_sha256=packet["sha256"], observations_sha256=observed["sha256"]
        )["data"]
        assert result["missing_counterfactuals"] == ["early"]
        assert result["selected"]["realized_gain_nats"] == pytest.approx(0 if value == 3 else log(2), abs=1.0e-5)
        assert result["selected"]["residuals"] == {"a": [value], "b": [value - 6]}
    assert packet == propose(issue, request)


@pytest.mark.parametrize("offsets,status", [((0.0, 0.0), "no_useful"), ((5.0, 5.0), "tie")])
def test_equivalent_and_tied_predictions(offsets, status):
    issue, request = _case(offsets)
    data = propose(issue, request)["data"]
    assert data["status"] == status
    assert data["selected"] is None
    assert (data["earliest_useful"] is None) == (status == "no_useful")
    assert data["no_observation"]["expected_gain_nats"] == 0


def test_exhaustive_joint_schedules_preserve_shared_covariance():
    separations = []
    for rho in (0.0, 0.95):
        issue, request = _case((10.0, 10.0), rho)
        request["budget"] = dict(max_cost=2.0, max_count=2)
        result = propose(issue, request)["data"]
        assert [r["id"] for r in result["alternatives"]] == ["early", "later", "early+later"]
        pair = result["alternatives"][-1]
        assert pair["expected_gain_nats"] is None
        separations.append(pair["pairwise"][0]["separation_nats"])
    assert separations == pytest.approx([100.0, 100.0 / 1.95], abs=5.0)


def test_outage_cost_and_zero_budget():
    issue, request = _case()
    request["network"]["constraints"]["station_outages"] = {"later": [[299.0, 310.0]]}
    result = propose(issue, request)["data"]
    assert result["selected"]["id"] == "early"
    assert result["alternatives"][1]["feasibility_reasons"] == ["station_outage"]
    request["budget"]["max_cost"] = 0
    result = propose(issue, request)["data"]
    assert result["earliest_useful"] is None and result["status"] == "no_feasible"


def test_measurement_on_closing_boundary_cannot_escape_station_outage():
    issue, request = _case()
    request["network"]["constraints"]["station_outages"] = {"later": [[300.0, 310.0]]}
    booking = request["network"]["candidates"][1]["tracking_pass"]
    booking.update(start_s=295.0, end_s=300.0)
    with pytest.raises(ValueError, match="station or time"):
        propose(issue, request)
    # The row at 300 s belongs to the next slot, which is blocked.
    booking.update(start_s=300.0, end_s=305.0)
    result = propose(issue, request)["data"]
    assert result["selected"]["id"] == "early"
    assert result["alternatives"][1]["feasibility_reasons"] == ["station_outage"]


def test_forecasts_must_match_schedule_and_come_from_pinned_issue():
    issue, request = _case()
    with pytest.raises(ValueError, match="Unsupported"):
        propose(issue, dict(request, predictive_mixtures={}))
    wrong = deepcopy(request)
    wrong["network"]["candidates"][0]["tracking_pass"]["start_s"] = 201.0
    with pytest.raises(ValueError, match="station or time"):
        propose(issue, wrong)
    with pytest.raises(ValueError, match="digest"):
        propose_opportunities(issue, request, expected_sha256="0" * 64)
