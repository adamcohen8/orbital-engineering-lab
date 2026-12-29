from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sim.analysis.convergence import ConvergenceError
from sim.execution.refinement import (
    RefinementExecutionError,
    _scenario_resolution,
    _simulation_runner,
    _validate_resume_physical_digest,
    build_atmospheric_refinement_runner,
    build_thermal_refinement_runner,
)


def _plan(**overrides):
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "atmospheric-refinement",
        "parameter": "step_scale",
        "direction": "decreasing",
        "levels": [
            {"label": "coarse", "value": 2.0},
            {"label": "fine", "value": 1.0},
        ],
        "metrics": [
            {"name": "peak_temperature_k", "units": "K", "absolute_tolerance": 1.0},
        ],
        "minimum_successive_pairs": 1,
    }
    plan.update(overrides)
    return plan


def _case():
    return {
        "mode": "aero",
        "fidelity": "screen",
        "mass_kg": 250.0,
        "target_deg": 1.0,
        "thermal": False,
    }


def test_atmospheric_runner_records_honored_sample_cadence_and_missing_thermal(monkeypatch) -> None:
    from sim.analysis import aero_mission

    monkeypatch.setattr(aero_mission, "validate_case", lambda value: dict(value))
    monkeypatch.setattr(
        aero_mission,
        "run_case",
        lambda value: {
            "config": dict(value),
            "summary": {"status": "completed", "feasible": True, "peak_temp_k": 0.0},
            "samples": [{"dt_s": 2.0}, {"dt_s": 1.0}],
            "events": [{"phase": "entry", "time_s": 2.0}],
        },
    )
    runner = build_atmospheric_refinement_runner(_plan(), _case())
    record = runner({"label": "coarse", "value": 2.0, "controls": {}, "parameter": "step_scale"})

    assert record["status"] == "completed"
    assert record["effective_resolution"]["effective_step_s"] == 1.0
    assert record["effective_resolution"]["observed_output_step_min_s"] == 1.0
    assert record["metrics"]["peak_temperature_k"]["available"] is False
    assert record["metrics"]["peak_temperature_k"]["reason"] == "thermal_not_evaluated"
    assert len(record["events"]) == 1
    assert len(record["metadata"]["physical_base_sha256"]) == 64


def test_atmospheric_resolution_does_not_treat_scale_as_seconds(monkeypatch) -> None:
    from sim.analysis import aero_mission

    monkeypatch.setattr(aero_mission, "validate_case", lambda value: dict(value))
    monkeypatch.setattr(
        aero_mission,
        "run_case",
        lambda value: {
            "config": dict(value),
            "summary": {"status": "completed", "feasible": True},
            "samples": [],
            "events": [],
        },
    )
    runner = build_atmospheric_refinement_runner(_plan(), _case())
    record = runner({"label": "coarse", "value": 2.0, "controls": {}, "parameter": "step_scale"})
    assert record["effective_resolution"]["effective_step_s"] is None
    assert record["effective_resolution"]["effective_step_source"] == "not_recorded"


def test_convergence_cli_exposes_built_in_execute_route() -> None:
    from sim.convergence import build_parser

    args = build_parser().parse_args(["execute", "thermal", "plan.json", "scenario.json", "--trusted"])
    assert args.command == "execute"
    assert args.domain == "thermal"
    assert args.trusted is True


def test_refinement_rejects_arbitrary_level_controls(monkeypatch) -> None:
    from sim.analysis import aero_mission

    monkeypatch.setattr(aero_mission, "validate_case", lambda value: dict(value))
    plan = _plan(
        levels=[
            {"label": "coarse", "value": 2.0, "controls": {"set": {"mass_kg": 251.0}}},
            {"label": "fine", "value": 1.0},
        ]
    )
    with pytest.raises(RefinementExecutionError, match="unsupported fields"):
        build_atmospheric_refinement_runner(plan, _case())


@pytest.mark.parametrize(
    "budget, field",
    [
        ({"max_step_count": 1}, "step_count"),
        ({"max_storage_bytes": 1}, "storage_bytes"),
        ({"max_memory_bytes": 1}, "memory_bytes"),
    ],
)
def test_atmospheric_budget_is_enforced_before_owner_execution(monkeypatch, budget, field) -> None:
    from sim.analysis import aero_mission

    monkeypatch.setattr(aero_mission, "validate_case", lambda value: dict(value))
    with pytest.raises(RefinementExecutionError, match=field):
        build_atmospheric_refinement_runner(_plan(resource_budget=budget), _case())


def test_budget_rejects_unknown_fields() -> None:
    with pytest.raises(RefinementExecutionError, match="unsupported fields"):
        # Construction through the real adapter exercises budget validation,
        # even though no owner run is reached.
        build_atmospheric_refinement_runner(_plan(resource_budget={"unbounded": 1}), _case())


def test_resume_requires_physical_base_digest() -> None:
    with pytest.raises(RefinementExecutionError, match="physical_base_sha256"):
        _validate_resume_physical_digest({"records": [{"status": "completed", "metadata": {}}]}, "a" * 64)

    with pytest.raises(RefinementExecutionError, match="different physical base"):
        _validate_resume_physical_digest(
            {"records": [{"status": "completed", "metadata": {"physical_base_sha256": "b" * 64}}]},
            "a" * 64,
        )
    _validate_resume_physical_digest(
        {"records": [{"status": "incomplete", "metadata": {}}]},
        "a" * 64,
    )


def test_resume_path_is_not_accepted_as_a_directory(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    with pytest.raises((ConvergenceError, RefinementExecutionError, OSError)):
        _validate_resume_physical_digest(path, "a" * 64)


def test_simulation_adapter_validates_all_levels_before_running(monkeypatch, tmp_path: Path) -> None:
    import sim.execution.refinement as refinement

    class FakeConfig:
        def __init__(self, dt_s: float = 2.0, output_dir: str = "base") -> None:
            self.dt_s = dt_s
            self.output_dir = output_dir

        def to_dict(self):
            return {
                "simulator": {
                    "dt_s": self.dt_s,
                    "dynamics": {"orbit": {"orbit_substep_s": self.dt_s}, "attitude": {}},
                },
                "outputs": {"output_dir": self.output_dir},
            }

        def with_value(self, path, value):
            assert path == "simulator.dt_s"
            return FakeConfig(float(value), self.output_dir)

        def with_output_dir(self, output_dir):
            return FakeConfig(self.dt_s, str(output_dir))

    class FakeWorkspace:
        def __init__(self):
            self.validated = []
            self.runs = []

        def validate(self, config):
            self.validated.append(config.dt_s)
            return {"ok": True, "errors": []}

        def run(self, config):
            self.runs.append(config.dt_s)
            return type(
                "Result",
                (),
                {
                    "payload": {
                        "summary": {"status": "completed"},
                        "time_s": [0.0, 2.0],
                        "truth_by_object": {"sat": [[7000.0, 0, 0, 0, 7.5, 0]] * 2},
                    }
                },
            )()

    fake = FakeWorkspace()
    monkeypatch.setattr(refinement, "_coerce_config", lambda scenario, workspace: scenario)
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "onp-refinement",
        "parameter": "simulator.dt_s",
        "direction": "decreasing",
        "levels": [{"label": "coarse", "value": 2.0}, {"label": "fine", "value": 1.0}],
        "metrics": [{"name": "final_altitude_km", "units": "km", "absolute_tolerance": 1.0}],
        "minimum_successive_pairs": 1,
    }
    runner = _simulation_runner(
        refinement.validate_convergence_plan(plan),
        FakeConfig(),
        domain="onp",
        workspace=fake,
        output_root=tmp_path,
    )
    assert fake.validated == [2.0, 1.0]
    assert fake.runs == []
    record = runner({"label": "fine", "value": 1.0, "controls": {}, "parameter": "simulator.dt_s"})
    assert fake.runs == [1.0]
    assert record["effective_resolution"]["effective_step_s"] == 1.0
    assert record["effective_resolution"]["observed_output_step_min_s"] == 2.0
    assert record["metadata"]["budget_estimate"]["step_count"] >= 1


def test_thermal_resolution_uses_resource_interval_count_and_ignores_disabled_attitude() -> None:
    class Config:
        def to_dict(self):
            return {
                "simulator": {
                    "dt_s": 4.0,
                    "dynamics": {
                        "orbit": {"orbit_substep_s": 4.0},
                        "attitude": {"enabled": False, "attitude_substep_s": 0.01},
                    },
                },
                "objects": {"spacecraft": {"specs": {"thermal": {"enabled": True, "max_step_s": 1.5}}}},
            }

    resolution = _scenario_resolution(
        Config(),
        {"time_s": [0.0, 4.0, 8.0]},
        1.5,
        thermal=True,
    )
    assert resolution["effective_step_s"] == pytest.approx(4.0 / 3.0)
    assert resolution["resource_interval_count"] == 6
    assert resolution["attitude_substep_s"] is None
    assert resolution["effective_step_source"] == "resource_interval_count"


@pytest.mark.parametrize(
    ("times", "limit", "count", "largest_step"),
    [
        ([0.0, 0.5, 0.9375], 0.125, 8, 0.125),  # Shorter final interval, same subdivision count.
        ([0.0, 1.0, 2.125], 0.5, 5, 0.5),  # Longest interval does not give the largest step.
        ([0.0, 1.0, 1.0, float("nan"), 3.0, 2.0, 3.0], 0.5, 4, 0.5),
        ([0.0, 1.0, 2.0], 2.0**-64, 2**65, 2.0**-64),
        ([0.0, 1.0 + 5e-13], 1.0, 1, 1.0 + 5e-13),
        ([0.0, 0.0], 0.125, 0, None),
    ],
)
def test_thermal_resolution_preserves_interval_subdivisions(times, limit, count, largest_step):
    class Config:
        def to_dict(self):
            return {"objects": {"probe": {"specs": {"thermal": {"enabled": True, "max_step_s": limit}}}}}

    result = _scenario_resolution(Config(), {"time_s": times}, limit, thermal=True)
    assert type(result["resource_interval_count"]) is int
    assert result["resource_interval_count"] == count
    assert result["effective_step_s"] == result["resource_effective_step_max_s"] == largest_step


def test_trajectory_resolution_uses_exact_ceiling_and_preserves_splitter_errors(monkeypatch):
    from sim.execution import passive_history

    class Config:
        def to_dict(self):
            return {
                "simulator": {"dt_s": 2.0},
                "objects": {"probe": {
                    "runtime_profile": "trajectory_only",
                    "specs": {"thermal": {"enabled": True, "max_step_s": 1.0}},
                }},
            }

    # The trajectory grid uses an unadjusted ceiling even for one parent.
    times = [0.0, 1.0 + 5e-13, 2.0 + 1e-12]
    result = _scenario_resolution(Config(), {"time_s": times}, 1.0, thermal=True)
    assert result["effective_step_source"] == "trajectory_resource_interval_count"
    assert result["resource_interval_count"] == 4
    assert result["effective_step_s"] == times[1] / 2

    # At this epoch a 2 s increment rounds to the start and must fail.
    with pytest.raises(RuntimeError, match="nonpositive interval"):
        _scenario_resolution(Config(), {"time_s": [1e17, 1e17 + 16]}, 1.0, thermal=True)

    def custom_widths(start, stop, step):
        raise RuntimeError("custom splitter")

    monkeypatch.setattr(passive_history, "_trajectory_only_interval_widths", custom_widths)
    with pytest.raises(RuntimeError, match="custom splitter"):
        _scenario_resolution(Config(), {"time_s": times}, 1.0, thermal=True)


def test_thermal_adapter_runs_existing_owner_and_retains_resource_metric(tmp_path: Path, monkeypatch) -> None:
    import sim.execution.refinement as refinement

    class Config:
        def __init__(self, max_step_s: float = 2.0, output_dir: str = "base") -> None:
            self.max_step_s = max_step_s
            self.output_dir = output_dir

        def to_dict(self):
            return {
                "simulator": {
                    "dt_s": 4.0,
                    "dynamics": {"orbit": {"orbit_substep_s": 4.0}, "attitude": {"enabled": False}},
                },
                "objects": {"spacecraft": {"specs": {"thermal": {"enabled": True, "max_step_s": self.max_step_s}}}},
                "outputs": {"output_dir": self.output_dir},
            }

        def with_value(self, path, value):
            assert path == "objects.spacecraft.specs.thermal.max_step_s"
            return Config(float(value), self.output_dir)

        def with_output_dir(self, output_dir):
            return Config(self.max_step_s, str(output_dir))

    class Workspace:
        def validate(self, config):
            return {"ok": True, "errors": []}

        def run(self, config):
            return type(
                "Result",
                (),
                {
                    "payload": {
                        "summary": {"status": "completed"},
                        "time_s": [0.0, 4.0],
                        "spacecraft_resources": {
                            "spacecraft": [
                                {"time_s": 0.0, "thermal_node.payload.temperature_k": 300.0},
                                {"time_s": 4.0, "thermal_node.payload.temperature_k": 302.0},
                            ]
                        },
                    }
                },
            )()

    monkeypatch.setattr(refinement, "_coerce_config", lambda scenario, workspace: scenario)
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "thermal-refinement",
        "parameter": "objects.spacecraft.specs.thermal.max_step_s",
        "direction": "decreasing",
        "levels": [{"label": "coarse", "value": 2.0}, {"label": "fine", "value": 1.0}],
        "metrics": [{"name": "peak_temperature_k", "units": "K", "absolute_tolerance": 1.0}],
        "minimum_successive_pairs": 1,
    }
    runner = build_thermal_refinement_runner(plan, Config(), workspace=Workspace(), output_root=tmp_path)
    record = runner(
        {
            "label": "fine",
            "value": 1.0,
            "controls": {},
            "parameter": "objects.spacecraft.specs.thermal.max_step_s",
        }
    )
    assert record["metrics"]["peak_temperature_k"]["value"] == 302.0
    assert record["effective_resolution"]["resource_max_step_s"] == 1.0
    assert record["effective_resolution"]["effective_step_s"] == pytest.approx(1.0)


def _run_cli_refinement(tmp_path: Path, domain: str, plan: dict, problem: Path | dict) -> dict:
    plan_path = tmp_path / f"{domain}-plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    if isinstance(problem, dict):
        problem_path = tmp_path / f"{domain}-problem.json"
        problem_path.write_text(json.dumps(problem), encoding="utf-8")
    else:
        problem_path = problem
    output_path = tmp_path / f"{domain}-evidence.json"
    output_root = tmp_path / f"{domain}-runs"
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.convergence",
            "execute",
            domain,
            str(plan_path),
            str(problem_path),
            "--trusted",
            "--output-root",
            str(output_root),
            "--output",
            str(output_path),
        ],
        cwd=Path(__file__).parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return json.loads(output_path.read_text(encoding="utf-8"))


def test_cli_executes_real_onp_owner_with_physical_arrays(tmp_path: Path) -> None:
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "real-onp-cli",
        "parameter": "simulator.dt_s",
        "direction": "decreasing",
        "levels": [{"label": "coarse", "value": 0.5}, {"label": "fine", "value": 0.25}],
        "metrics": [{"name": "final_altitude_km", "units": "km", "absolute_tolerance": 1.0}],
        "minimum_successive_pairs": 1,
        "resource_budget": {"max_step_count": 100, "max_storage_bytes": 3_000_000, "max_memory_bytes": 3_000_000},
        "base_problem": {"state_form": "cartesian", "physical_arrays": True},
    }
    evidence = _run_cli_refinement(
        tmp_path,
        "onp",
        plan,
        Path(__file__).parents[2] / "examples/configs/public_coefficient_table_aero.yaml",
    )
    assert evidence["status"] == "completed"
    assert len(evidence["records"]) == 2
    for record in evidence["records"]:
        assert record["metadata"]["solver_owner"] == "sim.public_api.SimulationWorkspace"
        assert record["metadata"]["physical_base_sha256"]
        assert record["metrics"]["final_altitude_km"]["available"] is True
        assert record["effective_resolution"]["effective_step_s"] in {0.25, 0.5}


def test_cli_executes_real_thermal_owner_with_material_network(tmp_path: Path) -> None:
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "real-thermal-cli",
        "parameter": "objects.launch_vehicle.specs.thermal.max_step_s",
        "direction": "decreasing",
        "levels": [{"label": "coarse", "value": 1.0}, {"label": "fine", "value": 0.5}],
        "metrics": [{"name": "peak_temperature_k", "units": "K", "absolute_tolerance": 20.0}],
        "minimum_successive_pairs": 1,
        "resource_budget": {"max_step_count": 2_000, "max_storage_bytes": 20_000_000, "max_memory_bytes": 20_000_000},
        "base_problem": {"thermal_network": "material_pulse", "physical_arrays": True},
    }
    evidence = _run_cli_refinement(
        tmp_path,
        "thermal",
        plan,
        Path(__file__).parents[2] / "configs/thermal_material_pulse.yaml",
    )
    assert evidence["status"] == "completed"
    assert evidence["records"][-1]["metrics"]["peak_temperature_k"]["available"] is True
    assert evidence["records"][-1]["effective_resolution"]["resource_interval_count"]


def test_cli_executes_real_atmospheric_owner_and_retains_actual_steps(tmp_path: Path) -> None:
    plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "real-atmospheric-cli",
        "parameter": "step_scale",
        "direction": "decreasing",
        "levels": [{"label": "coarse", "value": 2.0}, {"label": "fine", "value": 1.0}],
        "metrics": [{"name": "duration_s", "units": "s", "absolute_tolerance": 100.0}],
        "minimum_successive_pairs": 1,
        "resource_budget": {
            "max_step_count": 100_000,
            "max_storage_bytes": 500_000_000,
            "max_memory_bytes": 500_000_000,
        },
        "base_problem": {"atmosphere": "ussa1976", "physical_arrays": True},
    }
    evidence = _run_cli_refinement(
        tmp_path,
        "atmospheric",
        plan,
        {"mode": "direct", "fidelity": "full", "mass_kg": 250.0, "target_deg": 0.0, "thermal": False},
    )
    assert evidence["status"] == "completed"
    assert evidence["records"][-1]["metadata"]["solver_owner"] == "sim.analysis.aero_mission.run_case"
    assert all(record["effective_resolution"]["effective_step_s"] is not None for record in evidence["records"])


@pytest.mark.parametrize("parent", ["orbit", "attitude"])
def test_thermal_refinement_rejects_repeated_trajectory_resource_grid(parent):
    from sim.analysis.convergence import evaluate_convergence, validate_convergence_plan
    from sim.api import SimulationConfig
    from sim.execution.refinement import (
        _estimate_simulation_budget,
        _physical_base_sha256,
        _simulation_record,
        run_thermal_refinement,
    )

    base = SimulationConfig.from_yaml(Path(__file__).parents[2] / "configs/spacecraft_resources_demo.yaml")
    if parent == "orbit":
        base = base.with_value("simulator.dynamics.orbit.orbit_substep_s", 1.0)
    else:
        # Attitude defaults to enabled in the simulator when omitted.
        base = base.with_value("simulator.dynamics.attitude", {"attitude_substep_s": 1.0})
    base = base.with_value("objects.spacecraft.specs.power.max_step_s", 10.0)
    parameter = "objects.spacecraft.specs.thermal.max_step_s"
    plan = validate_convergence_plan(_plan(
        parameter=parameter, levels=[{"value": v} for v in (5.0, 2.0, 1.0)],
    ))
    digest = _physical_base_sha256(base, plan)
    payload = {
        "time_s": [0.0, 10.0],
        "spacecraft_resources": {"spacecraft": [{"temperature_k": 290.0}]},
    }
    records = [
        _simulation_record(
            plan, level.to_mapping(), base.with_value(parameter, level.value), payload,
            domain="thermal", thermal=True, physical_base_sha256=digest, budget_estimate={},
        )
        for level in plan.levels
    ]
    result = evaluate_convergence(plan, records)
    assert not result.passed
    assert all(pair["reason"] == "effective_step_not_refined" for pair in result.pairs)
    for record in records:
        resolution = record["effective_resolution"]
        assert resolution["resource_interval_count"] == 10
        assert resolution["effective_step_s"] == 1.0
        resolution["effective_step_source"] = "resource_interval_count"
    prior = evaluate_convergence(plan, records).to_mapping()
    with pytest.raises(RefinementExecutionError, match="predates trajectory resource subdivision"):
        run_thermal_refinement(plan, base, resume_from=prior)

    # Ten one-second calls each require two thermal steps, even though
    # ceil(10 / 0.75) is only fourteen. Include a shortened final interval.
    config = base.with_value(parameter, 0.75)
    budget = _estimate_simulation_budget(config, thermal=True)
    resolution = _scenario_resolution(
        config, {"time_s": [0.0, 10.0, 11.25]}, 0.75, thermal=True, resource_object_id="spacecraft",
    )
    assert budget["resource_step_count_per_outer"] == 20
    assert budget["step_count"] == 20 * 600
    assert resolution["resource_interval_count"] == 23
    assert resolution["effective_step_s"] == 0.5
