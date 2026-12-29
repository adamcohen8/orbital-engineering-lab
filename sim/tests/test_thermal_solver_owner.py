"""Match the serialized thermal coupling graph to the solver that executes."""

from unittest.mock import Mock

import numpy as np
import pytest
from scipy import optimize

from sim import rust_spacecraft_backend
from sim.spacecraft_resources import SpacecraftResources


@pytest.mark.parametrize("backend", [None, "rust", "python"])
@pytest.mark.parametrize("variable", [False, True])
def test_thermal_network_solver_and_balance_ownership(monkeypatch, backend, variable):
    heat_capacity = (
        [{"temperature_k": 250.0, "value": 50.0}, {"temperature_k": 350.0, "value": 150.0}] if variable else 100.0
    )
    network_spec = {
        "materials": {"test": {"specific_heat_j_kg_k": heat_capacity, "conductivity_w_m_k": 1.0}},
        "nodes": [{"id": "a", "material": "test", "mass_kg": 1.0, "initial_temperature_k": 300.0}],
    }
    specs = {"thermal": {"enabled": True, "network": network_spec}}
    if backend:
        specs["numeric_backend"] = backend
    resources = SpacecraftResources.from_specs(specs)
    network = resources.network
    reported = resources.coupling_graph().to_dict()["models"][0]["solver_owner"]
    for owner, name in (
        (network, "_solve"),
        (optimize, "root"),
        (rust_spacecraft_backend, "thermal_network_step"),
        (rust_spacecraft_backend, "thermal_material_balance"),
    ):
        monkeypatch.setattr(owner, name, Mock(wraps=getattr(owner, name)))

    # A 1 K increase stores the integral of the linear heat capacity over the interval.
    watts = np.array([100.5 if variable else 100.0])
    temperature, _, _ = network._advance_temperatures(network.initial, watts, 1.0, 1.0)
    assert temperature[0] == pytest.approx(301.0, abs=1e-10)
    rust = backend != "python"
    assert optimize.root.called == variable
    assert rust_spacecraft_backend.thermal_material_balance.called == (variable and rust)
    assert rust_spacecraft_backend.thermal_network_step.called == (not variable and rust)
    assert network._solve.called == (not variable and not rust)
    if variable:
        assert reported == "sim.spacecraft_resources.network.ThermalNetwork._advance_temperatures"
    elif rust:
        assert reported == "sim.rust_spacecraft_backend.thermal_network_step"
    else:
        assert reported == "sim.spacecraft_resources.network.ThermalNetwork._solve"


def test_thermal_network_strided_inputs_and_wire_errors():
    step = rust_spacecraft_backend.thermal_network_step
    previous = np.array([[300.0, 0.0], [290.0, 0.0]], dtype=">f8")[:, 0]
    capacity = np.array([200.0, 100.0])[::-1]
    # An asymmetric direct input makes an unintended transpose observable.
    matrix = np.array([[1.0, -1.0], [-2.0, 2.0]], order="F")
    incoming = np.array([10.0, 20.0])
    emission = np.array([0.0, 0.0])
    args = (previous, incoming, capacity, matrix, emission)
    ref = step(*(a.copy(order="C") for a in args), 1.0)
    actual = step(*args, 1.0)
    for left, right in zip(ref, actual):
        assert np.asarray(left).tobytes() == np.asarray(right).tobytes()
    for i in range(len(args)):
        bad = list(args)
        bad[i] = bad[i].copy()
        bad[i].flat[-1] = np.inf
        with pytest.raises(ValueError, match="thermal network inputs must be finite with matching dimensions"):
            step(*bad, 1.0)
    kernel = rust_spacecraft_backend._extension().resource_thermal_network_bytes
    with pytest.raises(ValueError, match="thermal network bytes must contain complete float64 values"):
        kernel(b"", b"", b"", b"x", b"", 1.0)
