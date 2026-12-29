"""Hand-calculated charge, discharge and service across consecutive load changes."""

import pytest

from sim.analysis.spacecraft_power import assess_spacecraft_power
from sim.dynamics.orbit.epoch import AU_KM
from sim.spacecraft_resources import SpacecraftResources
from sim.tests.test_spacecraft_power import _constant_history, _problem
from sim.tests.test_spacecraft_resources import ENV, specs, truth


def _cycle_problem():
    problem = _problem(horizon_s=240.0)
    problem["solar_array"]["area_m2"] = 10.0  # Pin generation at the 200 W cap.
    problem["battery"].update(
        capacity_wh=2.0, minimum_soc_fraction=0.25, maximum_soc_fraction=0.75,
        maximum_charge_power_w=90.0, maximum_discharge_power_w=96.0,
        charge_efficiency=0.8, discharge_efficiency=0.6,
    )
    problem["activities"] = [
        dict(activity_id=name, category="payload", start_s=start, end_s=start + 60.0,
             load_power_w=power, source_product_sha256=None)
        for name, start, power in [("first", 60.0, 148.0), ("second", 180.0, 220.0)]
    ]
    return problem


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("step_s", [7.0, 30.0, 60.0])
def test_lossy_battery_cycle_reports_each_distinct_shortfall(backend, step_s):
    problem = _cycle_problem()
    problem.update(numeric_backend=backend, integration_step_s=step_s)
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=240.0))

    # Four one-minute loads of 100, 248, 100 and 320 W against 200 W generation.
    # Charging at 72 stored W fills 0.5 and 1 Wh in 25 and 50 s. Each discharge
    # delivers 0.6 Wh, first at 48 W for 45 s, then rate-limited to 96 W for
    # 22.5 s. The second deficit exceeds the rate limit from the outset.
    assert result.summary["totals"] == pytest.approx({
        "generated_energy_wh": 48000 / 3600,
        "load_energy_wh": 46080 / 3600,
        "served_load_energy_wh": 40320 / 3600,
        "unmet_load_energy_wh": 5760 / 3600,
        "curtailed_energy_wh": 5250 / 3600,
        "charged_battery_energy_wh": 1.5,
        "discharged_battery_energy_wh": 2.0,
    }, abs=1e-12)
    assert result.summary["battery"]["final_energy_wh"] == pytest.approx(0.5, abs=1e-12)
    assert result.summary["feasibility"] == "infeasible"
    assert all(abs(value) < 1e-12 for value in result.summary["conservation_residuals_wh"].values())
    for kind, expected in [
        ("battery_maximum_soc", [25.0, 170.0]),
        ("battery_minimum_soc", [105.0, 202.5]),
        ("unmet_load_start", [105.0, 180.0]),
    ]:
        assert [event.time_s for event in result.events if event.event_kind == kind] == pytest.approx(expected, abs=1e-10)


def test_rate_shortfall_can_clear_and_recur_within_one_discharge():
    problem = _cycle_problem()
    first, second = problem["activities"]
    first.update(start_s=0.0, end_s=9.0, load_power_w=220.0)
    second.update(start_s=9.0, end_s=30.0, load_power_w=136.0)
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=240.0))

    # 96 bus W for 9 s depletes 0.4 of 0.5 usable Wh. Demand then drops
    # below the rate limit and the remaining 0.1 Wh supports 36 W for 6 s.
    assert result.summary["totals"]["unmet_load_energy_wh"] == pytest.approx(756 / 3600, abs=1e-12)
    onsets = [event.time_s for event in result.events if event.event_kind == "unmet_load_start"]
    assert onsets == pytest.approx([0.0, 15.0], abs=1e-10)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_resource_step_lossy_battery_cycle_energy_ledger(backend):
    # Apply the same cycle to the in-simulation resource owner with a 1 Wh
    # usable battery and the Sun exactly 1 AU from the panel. The panel
    # generates 250 W before conversion and the bus can draw up to 200 W.
    power = specs()["power"]
    power.update(
        battery_capacity_wh=1.0, max_charge_w=90.0, max_discharge_w=96.0,
        charge_efficiency=0.8, discharge_efficiency=0.6, conversion_efficiency=0.8,
        solar_irradiance_w_m2=1000.0,
        panels=[dict(area_m2=1.0, efficiency=0.25, normal_body=[1, 0, 0])],
        load_schedule=[dict(time_s=t, load_w=w) for t, w in [(60, 248), (120, 100), (180, 320)]],
    )
    model = SpacecraftResources.from_specs({"power": power, "numeric_backend": backend})
    environment = {**ENV, "sun_pos_eci_km": [AU_KM + 7000.0, 0.0, 0.0]}
    row = model.advance(truth(), truth(t=240.0), environment, 240.0)
    # Charge input is 1.5 / 0.8 Wh. Discharge output is 2 * 0.6 Wh.
    # Converter loss is 1/4 of the uncurtailed bus energy.
    expected = {
        "solar_generation_energy_j": 48000.0,
        "load_served_energy_j": 40320.0,
        "unmet_load_energy_j": 5760.0,
        "curtailed_energy_j": 5250.0,
        "battery_charge_energy_j": 6750.0,
        "battery_discharge_energy_j": 4320.0,
        "battery_loss_energy_j": 4230.0,
        "conversion_loss_energy_j": 10687.5,
    }
    assert {key: row[key] for key in expected} == pytest.approx(expected, abs=1e-8)
    assert row["battery_energy_wh"] == pytest.approx(0.0, abs=1e-12)


def test_adjacent_grid_and_activity_times_do_not_split_a_continuous_shortfall():
    problem = _cycle_problem()
    problem.update(horizon_end_s=5.0, integration_step_s=0.1)
    first, second = problem["activities"]
    first.update(start_s=0.0, end_s=5.0, load_power_w=220.0)
    second.update(start_s=0.3, end_s=5.0, load_power_w=1.0)

    # Demand stays above the discharge limit, including the tiny interval
    # between the activity boundary 0.3 and the grid boundary 3 * 0.1.
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=5.0))
    onsets = [event.time_s for event in result.events if event.event_kind == "unmet_load_start"]
    assert onsets == [0.0]


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("step_s", [10.0, 60.0])
def test_exact_six_hour_discharge_does_not_create_a_shortfall(backend, step_s):
    # A 200 W capped array leaves 5 kW to be served by exactly 30 kWh.
    problem = _problem(horizon_s=21600.0)
    problem.update(numeric_backend=backend, integration_step_s=step_s, base_load_w=5200.0)
    problem["solar_array"]["area_m2"] = 10.0
    problem["battery"].update(capacity_wh=30000.0, initial_soc_fraction=1.0, maximum_discharge_power_w=5000.0)
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=21600.0))

    assert result.summary["feasibility"] == "feasible"
    assert result.summary["totals"]["unmet_load_energy_wh"] == 0.0
    assert result.summary["battery"]["final_energy_wh"] == 0.0
    assert [(event.event_kind, event.time_s) for event in result.events] == [
        ("battery_minimum_soc", 21600.0),
    ]
    assert max(map(abs, result.summary["conservation_residuals_wh"].values())) < 1.0e-10


@pytest.mark.parametrize("step_s", [10.0, 60.0])
def test_fine_grid_shortfalls_accumulate_only_until_service_recovers(step_s):
    problem = _problem(horizon_s=120.0)
    problem.update(integration_step_s=step_s, base_load_w=200.0)
    problem["solar_array"]["area_m2"] = 10.0
    problem["battery"]["initial_soc_fraction"] = 0.0
    # A 0.3 nW deficit is below the event threshold for 10 s, above it
    # for 30 s. The first two isolated shortfalls must not be combined.
    problem["activities"] = [
        dict(activity_id=str(start), category="payload", start_s=start, end_s=end,
             load_power_w=3.0e-10, source_product_sha256=None)
        for start, end in [(0.0, 8.0), (10.0, 18.0), (30.0, 60.0), (80.0, 110.0)]
    ]
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=120.0))
    starts = [event for event in result.events if event.event_kind == "unmet_load_start"]
    assert [(event.time_s, event.bracket_start_s) for event in starts] == [(30.0, 30.0), (80.0, 80.0)]
    assert starts[0].bracket_end_s == min(30.0 + step_s, 60.0)


def test_persistent_power_limit_shortfall_keeps_first_bracket_above_reserve():
    problem = _problem(horizon_s=7200.0)
    problem.update(integration_step_s=60.0, base_load_w=201.0000000000008)
    problem["solar_array"]["area_m2"] = 10.0
    problem["battery"]["maximum_discharge_power_w"] = 1.0
    result = assess_spacecraft_power(problem, _constant_history(horizon_s=7200.0))
    assert result.summary["totals"]["unmet_load_energy_wh"] > 1.0e-12
    assert result.summary["battery"]["final_energy_wh"] > 0.0
    starts = [event for event in result.events if event.event_kind == "unmet_load_start"]
    assert [(event.time_s, event.bracket_end_s) for event in starts] == [(0.0, 60.0)]
