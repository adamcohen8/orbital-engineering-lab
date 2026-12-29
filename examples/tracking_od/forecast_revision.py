"""Revisit a synthetic mapping forecast after contradictory ground ranges."""

import runpy
from pathlib import Path

import numpy as np
import yaml

from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.forecast import assess_forecast, forecast_delivery, issue_forecast, revise_forecast
from sim.orbint.forecast_opportunities import REQUEST
from sim.orbint.forecast_vintage import issue_forecast_vintage
from sim.orbint.prediction import fit_variant
from sim.pro_tracking_od.continuous import SCHEMA, validate_problem

HERE = Path(__file__).resolve()
OWNER = runpy.run_path(str(HERE.with_name("forecast_passes.py")))


def _vintage(cutoff):
    """Fit a short initial Cartesian arc. Keep later ranges out of the state estimate."""
    initial = OWNER["INITIAL_STATE"]
    target_id = OWNER["OBJECT_ID"]
    epoch = OWNER["EPOCH_JD_UTC"]
    scene = yaml.safe_load((HERE.parents[2] / "configs/automation_smoke.yaml").read_text(encoding="utf-8"))
    target = scene["objects"]["target"]
    scene["objects"] = {target_id: target}
    target["initial_state"] = dict(position_eci_km=initial[:3].tolist(), velocity_eci_km_s=initial[3:].tolist())
    target["specs"]["mass_kg"] = 100.0
    simulator = scene["simulator"]
    simulator.update(duration_s=86400.0, initial_jd_utc=epoch)
    simulator["dynamics"]["attitude"]["enabled"] = False
    simulator["dynamics"]["orbit"]["numeric_backend"] = "rust"
    dynamics = OWNER["_dynamics"]()
    rows = [
        dict(
            kind="pv",
            time_s=t,
            measurement_id=f"nav-{int(t)}",
            vector=dynamics.propagate_mean(initial, 0.0, t).tolist(),
            covariance=np.diag([1.0e-10] * 3 + [1.0e-18] * 3).tolist(),
        )
        for t in (0.0, 10.0, 20.0)
    ]
    problem = dict(
        schema=SCHEMA,
        scenario=scene,
        object_id=target_id,
        initial_state=initial.tolist(),
        initial_covariance=OWNER["INITIAL_COVARIANCE"].tolist(),
        parameters=[],
        measurements=rows,
        epoch_jd_utc=epoch,
        inertial_frame=OWNER["FRAME"],
        independent_measurements=True,
        step_s=OWNER["STEP_S"],
        acceleration_spectral_density=[0.0] * 3,
        maneuver_control=dict(schema=CONTROL, commands=[]),
        analysis_mode="continuous",
        fit_through_s=20.0,
        closed_through_s=20.0,
    )
    validate_problem(problem)
    archive = delivery_packet(
        problem,
        available_s={r["measurement_id"]: r["time_s"] for r in rows},
        model_available_s=0.0,
        independent_epochs=True,
    )
    snapshot = select_snapshot(archive, cutoff_s=cutoff, expected_sha256=archive["sha256"])
    fit = fit_variant(snapshot["data"]["problem"], dict(kind="passive"), [30.0])
    state = dict(
        state=fit["filtered_state"],
        covariance=fit["filtered_covariance"],
        state_epoch_s=20.0,
        solution="filtered",
        frame=OWNER["FRAME"],
        object_id=target_id,
        epoch_jd_utc=epoch,
        source_ids=[r["measurement_id"] for r in rows],
    )
    return issue_forecast_vintage(
        snapshot,
        state,
        expected_snapshot_sha256=snapshot["sha256"],
        context=dict(
            dynamics="Two-body ONP, no weather input", state_uncertainty="Condition on the nominal filtered trajectory"
        ),
    )


def _plan(case, *, issued_s, model, claim_id):
    data = case["issue"]["data"]
    rows = data["plan"]["rows"]
    components = data["candidates"][0]["attempts"][0]["components"]
    candidates = []
    cadence_s = 60.0
    for h in case["horizons"]:
        i = next(i for i, r in enumerate(rows) if r["row_id"] == h["row_ids"][0])
        station = components[i]["provenance"]["station_id"]
        # Forecast horizons include the last row. Reserve its entire cadence
        # slot in the half-open tracking pass and charge for that slot too.
        end_s = h["end_s"] + cadence_s
        candidates.append(
            dict(
                id=h["id"],
                row_ids=h["row_ids"],
                tracking_pass=dict(
                    pass_id=h["id"],
                    station_id=station,
                    start_s=h["start_s"],
                    end_s=end_s,
                    forecast_issue_s=issued_s,
                    cadence_s=cadence_s,
                    cost_station_minutes=(end_s - h["start_s"]) / 60.0,
                    quality_sigma_km=OWNER["RANGE_SIGMA_KM"],
                    sensor="range",
                    geometry_matrix=[
                        case["geometry"][r["measurement_id"]] for r in rows if r["row_id"] in h["row_ids"]
                    ],
                ),
            )
        )
    opportunities = dict(
        schema=REQUEST,
        arc_id=data["plan"]["arc_id"],
        cutoff_s=issued_s,
        objective="hypothesis_discrimination",
        budget=dict(max_cost=3.0, max_count=1),
        network=dict(
            constraints=dict(horizon_start_s=issued_s, horizon_end_s=candidates[-1]["tracking_pass"]["end_s"]),
            candidates=candidates,
        ),
        seed=71,
        samples=32,
    )
    return dict(
        history_id="synthetic-mapping",
        policies=case["policies"],
        issued_s=issued_s,
        passive="passive",
        persistence="persistence",
        horizons=case["horizons"],
        scope="Conditional on three trajectory models and the declared range noise.",
        claim_id=claim_id,
        model=model,
        missing_information="Independent tracking with separately calibrated station clocks.",
        opportunities=opportunities,
    )


def _assess(issued, case):
    obs = case["observations"]
    packet = forecast_delivery(obs, observations_sha256=obs["sha256"], delivered_s=case["horizons"][-1]["end_s"])
    return assess_forecast(issued, packet, expected_sha256=issued["sha256"], delivery_sha256=packet["sha256"])


def generate():
    """The evaluator supplies an adversarial first pass, then passive ranges."""
    vintage = _vintage(20.0)
    exercise = OWNER["generate"](
        truths=("active", "passive", "passive"), vintage=vintage, phases=("selection", "confirmation")
    )
    selection, confirmation = exercise["selection"], exercise["confirmation"]
    issue_time = selection["horizons"][-1]["end_s"]
    inputs = dict(
        vintage=vintage,
        selection=selection["issue"],
        observed=selection["observations"],
        confirmation=confirmation["issue"],
        plan=_plan(confirmation, issued_s=issue_time, model="active", claim_id="correction"),
    )
    inputs["pins"] = dict({k: v["sha256"] for k, v in inputs.items() if k != "plan"}, selection_available_s=issue_time)
    issued = issue_forecast(**inputs)
    assessment = _assess(issued, confirmation)
    updated_time = assessment["data"]["delivery"]["data"]["delivered_s"]
    updated = _vintage(updated_time)
    fresh = OWNER["generate"](truths=("active", "passive", "passive"), vintage=updated, phases=("fresh",))["fresh"]
    revised = dict(
        parent=issued,
        assessment=assessment,
        vintage=updated,
        confirmation=fresh["issue"],
        plan=_plan(fresh, issued_s=updated_time, model="passive", claim_id="coast"),
    )
    revised["pins"] = dict(
        {k: v["sha256"] for k, v in revised.items() if k != "plan"},
        decision="Reopen the passive prediction after measuring the error. Retain the same initial navigation arc.",
    )
    child = revise_forecast(**revised)
    return dict(
        inputs=inputs,
        issued=issued,
        assessment=assessment,
        revision_inputs=revised,
        child=child,
        fresh=_assess(child, fresh),
    )


if __name__ == "__main__":
    study = generate()
    for key in ("assessment", "fresh"):
        data = study[key]["data"]
        print(key, data["status"], data["result"]["data"]["preferred"])
