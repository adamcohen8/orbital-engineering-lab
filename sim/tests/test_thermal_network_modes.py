"""Analytic forced response of a closed conductive loop with unequal thermal masses."""

from math import expm1

import numpy as np
import pytest

from sim.spacecraft_resources import SpacecraftResources
from sim.tests.test_spacecraft_resources import ENV, truth
from sim.tests.test_thermal_network import node, thermal


def _loop(backend, step):
    # The battery serves 160 of 240 W. 80 W heat A and 40 W are lost in B.
    # At 4.1 s a 120 W surface heater on C replaces both sources. The mean
    # heating rate is unchanged, so an aggregate energy check misses misrouting.
    power = {
        "enabled": True,
        "panels": [{"area_m2": 1, "normal_body": [1, 0, 0], "efficiency": 0}],
        "battery_capacity_wh": 10,
        "initial_soc": 1,
        "max_charge_w": 0,
        "max_discharge_w": 160,
        "discharge_efficiency": 0.8,
        "baseline_load_w": 240,
        "load_schedule": [{"time_s": 4.1, "load_w": 0}],
        "load_heat_fraction": 0.5,
    }
    heater = {
        "node": "C", "id": "heater", "area_m2": 0.25, "normal_body": [1, 0, 0],
        "solar_absorptivity": 0, "infrared_emissivity": 0,
        "applied_flux_schedule": [{"time_s": 4.1, "flux_w_m2": 480}, {"time_s": 9.9, "flux_w_m2": 0}],
    }
    config = thermal(
        [node("A", 300, 100), node("B", 300, 200), node("C", 300, 100)],
        links=[
            {"from": "A", "to": "B", "conductance_w_k": 5},
            {"from": "B", "to": "C", "conductance_w_k": 5},
            {"from": "C", "to": "A", "conductance_w_k": 1},
        ],
        surfaces=[heater], load_node="A", loss_node="B",
    )
    config["max_step_s"] = step
    return SpacecraftResources.from_specs({"numeric_backend": backend, "power": power, "thermal": config})


def _mode(time_s, decay, first, second):
    """Value and time integral of x' + decay*x = a piecewise constant source."""
    value = integral = 0.0
    for start, jump in ((0, first), (4.1, second - first), (9.9, -second)):
        elapsed = max(time_s - start, 0.0)
        response = -expm1(-decay * elapsed) / decay
        value += jump * response
        integral += jump * (elapsed - response) / decay
    return value, integral


def _reference(time_s):
    # T = mean*(1,1,1) + u*(1,0,-1) + v*(1,-1,1). With capacities
    # (100,200,100), the antisymmetric mode decays at (5+2*1)/100,
    # the symmetric difference at 2*5/100. Project (80,40,0) W then
    # (0,0,120) W onto these modes after dividing by node capacities.
    mean = 300 + 120 * min(time_s, 9.9) / 400
    u, iu = _mode(time_s, 0.07, 0.4, -0.6)
    v, iv = _mode(time_s, 0.10, 0.1, 0.3)
    temperatures = np.array([mean + u + v, mean - v, mean - u + v])
    # Integrate G*(T_from - T_to) around A -> B -> C -> A.
    energies = np.array([5 * (iu + 2 * iv), 5 * (iu - 2 * iv), -2 * iu])
    rates = np.array([5 * (u + 2 * v), 5 * (u - 2 * v), -2 * u])
    return temperatures, energies, rates


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_loop_heat_reversal_and_signed_transfers_match_forced_modes(backend):
    errors = []
    for step in (1 / 16, 1 / 32, 1 / 64):
        model = _loop(backend, step)
        state = model.advance(truth(), truth(t=14), ENV, 14, subdivide=True)
        assert state["load_served_energy_j"] == pytest.approx(160 * 4.1, abs=1e-8)
        assert state["unmet_load_energy_j"] == pytest.approx(80 * 4.1, abs=1e-8)
        assert state["internal_heat_energy_j"] == pytest.approx(120 * 4.1, abs=1e-8)
        assert state["applied_heat_energy_j"] == pytest.approx(120 * 5.8, abs=1e-8)
        assert state["temperature_k"] == pytest.approx(302.97, abs=1e-9)

        rows = state["resource_link_flows"]
        for row in rows:
            assert np.isfinite([row["time_s"], row["heat_w"], row["heat_energy_j"]]).all(), row
        links = ("A__B", "B__C", "C__A")
        transfer_error = rate_error = 0.0
        for time_s in (4.1, 9.9, 14):
            temperatures, energies, rates = _reference(time_s)
            endpoint = {row["link_id"]: row["heat_w"] for row in rows if row["time_s"] == time_s}
            rate_error = np.maximum(rate_error, np.max(np.abs(rates - [endpoint[link] for link in links])))
            observed = [
                sum(row["heat_energy_j"] for row in rows if row["time_s"] <= time_s and row["link_id"] == link)
                for link in links
            ]
            transfer_error = np.maximum(transfer_error, np.max(np.abs(energies - observed)))
        actual = [state[f"thermal_node.{name}.temperature_k"] for name in "ABC"]
        errors.append([np.max(np.abs(temperatures - actual)), transfer_error, rate_error])

    # For each step in forcing of size J, backward Euler's mode error
    # is bounded by |J|*h/(2*e*(1-decay*h/2)) using log(1+x) >= x-x²/2.
    # At h=1/64 the summed absolute jumps (2 and 0.6 K/s) give <0.008 K
    # and <0.047 W on each link via G*(delta_u +/- 2*delta_v).
    # Integrating the mode equation divides each error by its decay,
    # giving <0.60 J for either 5 W/K link and less for the 1 W/K link.
    assert np.isfinite(errors).all(), errors
    coarse, middle, fine = np.array(errors)
    assert np.all(fine < [0.008, 0.60, 0.047]), errors
    assert np.all(fine < 0.55 * middle) and np.all(middle < 0.55 * coarse), errors
