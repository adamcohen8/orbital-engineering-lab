"""Each adapter exercises the owning OEL contract with synthetic inputs."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.analysis.confidence import make_plan
from sim.analysis.orbit_lifetime import compare_orbit_lifetime_models
from sim.config import scenario_config_from_dict
from sim.execution.confidence_designs import (
    covariance_design,
    lifetime_design,
    monte_carlo_design,
    sensitivity_design,
    stress_cases,
    stress_design,
)
from sim.execution.confidence_search import run_robust_search
from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
from sim.execution.validation import validate_generated_batch_configs

ROOT = Path(__file__).resolve().parents[2]
STATE = "objects.spacecraft.initial_state."
X = dict(
    id="x",
    parameter_path=STATE + "position_eci_km[0]",
    nominal=7000,
    units="km",
    source="fixture",
    distribution="normal",
    std=2,
)
Y = dict(X, id="y", parameter_path=STATE + "velocity_eci_km_s[0]", nominal=0, units="km/s", std=0.01)
GROUP = dict(name="state", ids=["x", "y"], correlation=[[1, 0.5], [0.5, 1]])
EPOCH = dict(object_id="spacecraft", epoch_jd_utc=2461303.5)


@pytest.fixture
def base(tmp_path):
    raw = yaml.safe_load((ROOT / "examples/engineering_confidence/computing.yaml").read_text())
    raw["outputs"]["output_dir"] = str(tmp_path / "outputs")
    return raw


def _prepare(raw, root):
    cfg = scenario_config_from_dict(raw)
    return prepare_monte_carlo_runs(cfg=cfg, root=cfg.to_dict(), outdir=root)


def test_legacy_paired_draws_linked_paths_and_rejection_attempts(base, tmp_path):
    raw = base
    area = "objects.spacecraft.specs.area_m2"
    raw["objects"]["spacecraft"]["specs"]["area_m2"] = 10
    charge = "objects.spacecraft.specs.power.initial_soc"
    raw["analysis"] = dict(
        enabled=True,
        study_type="monte_carlo",
        monte_carlo=dict(
            base_seed=27,
            comparison=dict(bundle="charge", runs_per_option=3, paired=True),
            bundles=[
                dict(
                    name="charge",
                    options=[
                        dict(label=label, values={charge: value}) for label, value in (("high", 0.95), ("low", 0.85))
                    ],
                )
            ],
            variations=[dict(parameter_path=area, mode="uniform", low=0, high=200)],
            constraints=[dict(left_path=area, op="<=", right_value=100)],
        ),
    )
    legacy = deepcopy(raw)
    settings = raw.pop("analysis")["monte_carlo"]
    v = settings.pop("variations")[0]
    item = dict(
        id="area",
        parameter_path=v["parameter_path"],
        nominal=10,
        low=0,
        high=200,
        distribution="uniform",
        source="fixture",
        units="m^2",
    )
    translated = monte_carlo_design(raw, [item], settings=settings)
    actual = _prepare(dict(raw, analysis=translated["analysis"]), tmp_path)
    assert actual == _prepare(legacy, tmp_path)
    assert len(actual) == 6 and any(p["sampling_attempts"] > 1 for p in actual)
    assert [row["seed"] for row in actual] == [27, 27, 28, 28, 29, 29]

    options = settings["bundles"][0]["options"]
    trials = [{k: r[k] for k in ("iteration", "config_hash", "sampled_parameters", "seed")} for r in actual]
    check = dict(
        id="comparison",
        kind="comparative",
        requirement="heat",
        aggregation="maximum",
        options=dict(candidate=options[0]["values"], reference=options[1]["values"]),
        pairs=[dict(key=str(i), candidate=i, reference=i + 1) for i in range(0, 6, 2)],
        difference=dict(operator="less_than", limit=0),
    )
    args = dict(
        question="Paired?",
        source={"test": "paired"},
        trials=trials,
        checks=[check],
        requirements=[dict(id="heat", metric="peak_temp_k", units="K", operator="less_than", limit=320)],
    )
    make_plan(**args)
    trials[0]["sampled_parameters"][item["parameter_path"]] += 1
    with pytest.raises(ValueError, match="must match"):
        make_plan(**args)


def test_correlated_draws_and_truncation_match_legacy(base, tmp_path):
    item = dict(
        id="mass",
        parameter_path="objects.spacecraft.specs.mass_kg",
        units="kg",
        nominal=2500,
        source="fixture",
        distribution="truncated_normal",
        low=2499,
        high=2501,
        std=2,
    )
    settings = dict(iterations=8, base_seed=10)
    legacy = dict(
        enabled=True,
        study_type="monte_carlo",
        monte_carlo=dict(
            **settings,
            variations=[
                dict(
                    mode="truncated_normal",
                    parameter_path=item["parameter_path"],
                    low=2499,
                    high=2501,
                    std=2,
                    mean=2500,
                )
            ],
            correlated_normals=[
                dict(
                    name="state",
                    parameter_paths=[X["parameter_path"], Y["parameter_path"]],
                    means=[7000, 0],
                    stds=[2, 0.01],
                    correlation=[[1, 0.5], [0.5, 1]],
                )
            ],
        ),
    )
    plan = monte_carlo_design(base, [X, Y, item], settings=settings, groups=[GROUP])
    assert _prepare(dict(base, analysis=plan["analysis"]), tmp_path) == _prepare(dict(base, analysis=legacy), tmp_path)


@pytest.mark.parametrize("method", ["one_at_a_time", "lhs", "two_parameter_grid"])
def test_sensitivity_native_preflight(base, method):
    u = base["metadata"]["uncertainty"]
    var = dict(
        id="mass",
        parameter_path="objects.spacecraft.specs.mass_kg",
        units="kg",
        nominal=2500,
        source="fixture",
        distribution="uniform",
        low=2450,
        high=2550,
    )
    plan = sensitivity_design(base, [*u, var], method=method, **(dict(samples=5, seed=12) if method == "lhs" else {}))
    assert plan["interaction"] == (method == "two_parameter_grid")
    cfg = scenario_config_from_dict(dict(base, analysis=plan["analysis"]))
    report = validate_generated_batch_configs(cfg)
    assert report["error_count"] == 0
    assert report["valid_run_count"] == report["run_count"] == (6 if method == "two_parameter_grid" else 5)


@pytest.mark.parametrize("rho", [-1, 0.5, 1])
def test_covariance_named_moments_and_singular_limit(base, rho):
    z = dict(
        id="z",
        parameter_path=STATE + "position_eci_km[2]",
        nominal=0,
        low=-3,
        high=3,
        source="fixture",
        units="km",
        distribution="uniform",
    )
    plan = covariance_design(base, [Y, z, X], **EPOCH, groups=[dict(GROUP, correlation=[[1, rho], [rho, 1]])])
    cfg = scenario_config_from_dict(dict(base, analysis=plan["analysis"]))
    matrix = np.array(cfg.analysis.covariance.objects["spacecraft"].covariance)
    expected = np.diag([4, 0, 3, 0.0001, 0, 0])
    expected[0, 3] = expected[3, 0] = 0.02 * rho
    np.testing.assert_allclose(matrix, expected)


@pytest.mark.parametrize(
    "bad",
    [
        dict(units="m"),
        dict(std=0),
        dict(std=float("nan")),
        dict(nominal=True),
        dict(nominal=0),
        dict(parameter_path="objects.unknown"),
        dict(scope="observation"),
        dict(depends_on="x"),
        dict(distribution="triangular"),
    ],
)
def test_unsupported_mappings_fail_before_execution(base, bad):
    with pytest.raises(ValueError):
        monte_carlo_design(base, [X | bad], settings=dict(iterations=4))


def test_ambiguous_or_invalid_dependence_and_projections(base):
    for g in [
        dict(GROUP, correlation=[[1, 2], [2, 1]]),
        dict(GROUP, correlation=[[1, 0.1], [0, 1]]),
        dict(GROUP, ids=["x", "x"]),
        dict(GROUP, ids=["x", "unknown"]),
    ]:
        with pytest.raises(ValueError):
            covariance_design(base, [X, Y], groups=[g], **EPOCH)
    for fields in [dict(frame="rtn"), dict(epoch_jd_utc=1), dict(object_id="other")]:
        with pytest.raises(ValueError):
            covariance_design(base, [X], **(EPOCH | fields))
    with pytest.raises(ValueError):
        covariance_design(base, [X, dict(X, id="duplicate")], **EPOCH)
    with pytest.raises(ValueError):
        stress_design(base, [X])
    bound = dict(base["metadata"]["uncertainty"][0], distribution="bounds", uncertainty_type="epistemic")
    for consumer, opts in [
        (monte_carlo_design, dict(settings={})),
        (sensitivity_design, dict(method="lhs", samples=2)),
        (covariance_design, EPOCH),
    ]:
        with pytest.raises(ValueError):
            consumer(base, [bound], **opts)


def test_bounded_schedule_is_fixed_across_each_scenario(base):
    prefix = "objects.spacecraft.specs.power.controlled_loads[0].load_schedule"
    item = dict(
        id="later",
        parameter_path=prefix + "[1].load_w",
        units="W",
        nominal=175000,
        source="fixture",
        distribution="bounds",
        low=150000,
        high=200000,
        scope="vehicle",
    )
    with pytest.raises(ValueError):
        stress_design(base, [item], budget=1)
    plan = stress_design(base, [item])
    for name, raw in stress_cases(base, plan):
        scenario_config_from_dict(raw)
        rows = raw["objects"]["spacecraft"]["specs"]["power"]["controlled_loads"][0]["load_schedule"]
        assert rows == [dict(time_s=0, load_w=250000), dict(time_s=600, load_w=item[name])]
    plan["cases"][0]["values"][item["parameter_path"]] = 0
    with pytest.raises(ValueError):
        list(stress_cases(base, plan))


def test_lifetime_runs_bounds_and_model_alternative():
    raw = json.loads((ROOT / "examples/orbit_lifetime/public_atmosphere_comparison.json").read_text())
    item = dict(
        id="rho",
        parameter_path="atmosphere.parameters.reference_density_kg_m3",
        nominal=1e-9,
        units="kg/m^3",
        source="fixture",
        distribution="bounds",
        low=0.9e-9,
        high=1.1e-9,
    )
    plan = lifetime_design(raw["base_problem"], [item], comparison_id="confidence", alternatives=raw["cases"][1:2])
    result = compare_orbit_lifetime_models(plan["problem"])
    assert {r["case_id"] for r in result.rows} == {"low", "high", raw["cases"][1]["case_id"]}


SEARCH = dict(
    schema_version="oel.aero_mission_search.v1",
    name="design",
    candidate_base=dict(mode="direct", fidelity="screen", mass_kg=220, target_deg=0.5),
    variables=[dict(name="mass", path="mass_kg", initial=220, lower=220, upper=230, values=[220, 230])],
    objective=dict(quantity="fuel_kg", sense="minimize"),
    evaluation_budget=2,
    holdout_cases=[dict(name="midpoint", overrides=dict(target_deg=0.5))],
    holdout_top_k=1,
)
TARGET = dict(
    id="target",
    parameter_path="target_deg",
    nominal=0.5,
    units="deg",
    distribution="bounds",
    low=0.4,
    high=0.6,
    source="fixture",
)


def test_search_separates_selection_errors_and_holdout():
    seen = []

    def runner(c):
        m, t = c["mass_kg"], c["target_deg"]
        seen.append((m, t))
        if m == 220 and t == 0.4:
            raise RuntimeError("failed solve")
        return dict(feasible=t != 0.5, fuel_kg=m * t)

    result = run_robust_search(SEARCH, [TARGET], runner, budget=5)["result"]
    assert seen == [(220, 0.4), (220, 0.6), (230, 0.4), (230, 0.6), (230, 0.5)]
    assert "failed solve" in result["evaluations"][0]["summary"]["stress_cases"][0]["error"]
    assert result["best"]["objective_value"] == 138
    assert not result["holdouts"][0]["feasible"] and not result["global_optimum_claim"]


def test_search_preflight_no_calls():
    for problem, budget in [
        (SEARCH, 4),
        (dict(SEARCH, holdout_cases=[]), 5),
        (dict(SEARCH, holdout_cases=[dict(name="again", overrides={"target_deg": 0.6})]), 5),
        (dict(SEARCH, variables=[dict(SEARCH["variables"][0], path="target_deg")]), 5),
    ]:
        with pytest.raises(ValueError):
            run_robust_search(problem, [TARGET], lambda c: pytest.fail("unexpected call"), budget=budget)


def test_search_with_actual_mission_runner():
    from sim.analysis.aero_mission import run_case

    packet = run_robust_search(SEARCH, [TARGET], run_case, budget=5)
    result = packet["result"]
    assert result["feasible_count"] == 2 and len(result["holdouts"]) == 1
    assert result["holdouts"][0]["feasible"]
    best = result["best"]
    assert best["summary"]["worst_case"] == "high"
    assert best["objective_value"] == max(r["objective"] for r in best["summary"]["stress_cases"])


def test_search_incomplete_evidence_and_non_worst_constraint():
    missing = run_robust_search(SEARCH, [TARGET], lambda c: dict(fuel_kg=3), budget=5)
    assert missing["result"]["best"] is None
    problem = dict(SEARCH, constraints=[dict(quantity="plane_error_deg", upper=1)])

    def run(c):
        return dict(feasible=True, plane_error_deg=2 if c["target_deg"] == 0.4 else 0, fuel_kg=c["target_deg"])

    result = run_robust_search(problem, [TARGET], run, budget=5)["result"]
    assert result["best"] is None and not result["holdouts"]
    assert result["evaluations"][0]["summary"]["stress_cases"][0]["violations"]
