import pytest

from sim.dynamics.coupling import (
    CouplingConnection,
    CouplingCoordinator,
    CouplingGraph,
    CouplingGraphError,
    CouplingModel,
    CouplingPort,
)


def model(name):
    return CouplingModel(name, "test", (
        CouplingPort(name, "in", "input", "W"),
        CouplingPort(name, "out", "output", "W"),
    ), max_step_s=2.0)


def test_interval_order_ports_and_step_limits():
    source, sink = model("z"), model("a")
    graph = CouplingGraph({"z": source, "a": sink})
    with pytest.raises(CouplingGraphError, match="declared ports"):
        graph.connect(CouplingConnection(CouplingPort("z", "out", "output", "J"),
                                         CouplingPort("a", "in", "input", "J")))
    graph.connect(CouplingConnection(source.ports[1], sink.ports[0], mode="sequential"))
    coordinator = CouplingCoordinator(graph)
    assert coordinator.prepare_interval(2, 4) == ("z", "a")
    with pytest.raises(CouplingGraphError, match="max_step"):
        coordinator.prepare_interval(2, 5)
    updates = {"z": lambda t, end, _: {"out": end - t}, "a": lambda t, end, ports: {"out": ports["in"] + 1}}
    assert coordinator.advance(2, 4, updates)["a"]["out"] == 3
    for bad in ({}, {"extra": 1}, {"out": float("nan")}):
        with pytest.raises(CouplingGraphError):
            coordinator.advance(2, 4, {**updates, "z": lambda *_, value=bad: value})


def test_feedback_routed_only_to_named_solver():
    a, b = model("a"), model("b")
    graph = CouplingGraph({"a": a, "b": b}, [
        CouplingConnection(a.ports[1], b.ports[0], "strong", "group"),
        CouplingConnection(b.ports[1], a.ports[0], "strong", "group"),
    ])
    coordinator = CouplingCoordinator(graph)
    with pytest.raises(CouplingGraphError, match="group"):
        coordinator.advance(0, 1, {})

    def solve(t, end, inputs):
        assert inputs == {"a": {}, "b": {}}
        return {"a": {"out": 2.0}, "b": {"out": 3.0}}

    assert coordinator.advance(0, 1, {}, solvers={"group": solve})["b"]["out"] == 3


@pytest.mark.parametrize("max_step, count", [(0.01, 5), (1.0, 46), (0.1, 66)])
def test_atmospheric_coupling_accepts_rounded_subintervals(max_step, count):
    from sim.spacecraft_resources import SpacecraftResources
    from sim.tests.test_physical_coupling import _environment, _state

    resources = SpacecraftResources.from_specs({
        "numeric_backend": "python",
        "aero": {"drag_area_m2": 1.0, "cd": 2.2, "nose_radius_m": 0.5},
        "thermal": {
            "enabled": True, "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 1000.0, "solar_absorptivity": 0.3,
            "infrared_emissivity": 0.8, "projected_area_m2": 1.0,
            "radiating_area_m2": 1.0, "max_step_s": max_step,
            "atmospheric_heating": {"enabled": True, "area_m2": 0.2},
        },
    })
    duration = count * max_step
    start = _state(resources, 0.0, 0.0)
    end = _state(resources, duration, 7.7 * duration)
    result = resources.advance(start, end, _environment(), duration)
    assert result["atmospheric_heat_energy_j"] > 0.0
    assert result["atmospheric_heat_energy_j"] == pytest.approx(result["atmospheric_heat_load_j_m2"] * 0.2)


@pytest.mark.parametrize("start, end", [(26.0, 27.000000000001), (1e16, 1e16 + 2.0)])
def test_coupling_clock_resolution_cannot_hide_real_overrun(start, end):
    coordinator = CouplingCoordinator(CouplingGraph({"a": CouplingModel("a", "test", max_step_s=1.0)}))
    with pytest.raises(CouplingGraphError, match="max_step"):
        coordinator.prepare_interval(start, end)
