from __future__ import annotations

from copy import deepcopy

import pytest

from sim.analysis.confidence_uncertainty import compile_uncertainty
from sim.config.scenario.analysis import _parse_mc_variation


@pytest.fixture
def scenario() -> dict:
    return {
        "scenario_name": "confidence_fixture",
        "objects": {
            "spacecraft": {
                "specs": {
                    "power": {"initial_soc": 0.9, "capacity_wh": 1000.0},
                    "mass_kg": 2500.0,
                },
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                },
            }
        },
    }


def _uniform(path: str, nominal: float = 2500.0, **overrides: object) -> dict:
    result = {
        "id": path.rsplit(".", 1)[-1],
        "parameter_path": path,
        "distribution": "uniform",
        "low": nominal - 10.0,
        "high": nominal + 10.0,
        "nominal": nominal,
        "units": "kg",
        "source": "synthetic acceptance assumption",
    }
    result.update(overrides)
    return result


def test_compiles_uniform_input_and_preserves_scenario(scenario: dict) -> None:
    before = deepcopy(scenario)
    definition = _uniform(
        "objects.spacecraft.specs.power.initial_soc",
        nominal=0.9,
        low=0.8,
        high=1.0,
        units="fraction",
        id="initial-soc",
    )
    result = compile_uncertainty(scenario, [definition])
    assert result == [
        {
            "parameter_path": "objects.spacecraft.specs.power.initial_soc",
            "mode": "uniform",
            "low": 0.8,
            "high": 1.0,
        }
    ]
    assert scenario == before
    assert _parse_mc_variation(result[0]).low == 0.8


def test_legacy_alias_is_compiled_and_accepted(scenario: dict) -> None:
    result = compile_uncertainty(scenario, [_uniform("spacecraft.specs.mass_kg")])
    assert result[0]["parameter_path"] == "spacecraft.specs.mass_kg"
    _parse_mc_variation(result[0])


def test_mode_alias_and_order_are_deterministic(scenario: dict) -> None:
    definition = _uniform("objects.spacecraft.specs.mass_kg", mode="uniform")
    assert compile_uncertainty(scenario, [definition]) == [
        {
            "parameter_path": "objects.spacecraft.specs.mass_kg",
            "mode": "uniform",
            "low": 2490.0,
            "high": 2510.0,
        }
    ]


@pytest.mark.parametrize(
    "definition, message",
    [
        ({key: value for key, value in _uniform("objects.spacecraft.specs.mass_kg").items() if key != "high"}, "requires low and high"),
        (_uniform("objects.spacecraft.specs.mass_kg", low=2501.0, high=2502.0), "nominal must lie"),
        (_uniform("objects.spacecraft.specs.mass_kg", low=2510.0, high=2490.0), "high must be > low"),
        (_uniform("objects.spacecraft.specs.mass_kg", distribution="normal"), "bounded uniform only"),
        (_uniform("objects.spacecraft.specs.mass_kg", correlation_group="g"), "unsupported field"),
    ],
)
def test_invalid_definitions_are_rejected(scenario: dict, definition: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compile_uncertainty(scenario, [definition])


def test_required_provenance_is_enforced(scenario: dict) -> None:
    base = _uniform("objects.spacecraft.specs.mass_kg")
    for field in ("id", "units", "nominal", "source"):
        missing = {key: value for key, value in base.items() if key != field}
        with pytest.raises(ValueError, match=field):
            compile_uncertainty(scenario, [missing])


def test_initial_soc_requires_fraction_units(scenario: dict) -> None:
    definition = _uniform(
        "objects.spacecraft.specs.power.initial_soc",
        nominal=0.9,
        low=0.8,
        high=1.0,
        units="1",
        id="initial-soc",
    )
    with pytest.raises(ValueError, match="initial_soc.*fraction"):
        compile_uncertainty(scenario, [definition])


def test_initial_soc_fraction_support_is_bounded(scenario: dict) -> None:
    definition = _uniform(
        "objects.spacecraft.specs.power.initial_soc",
        nominal=0.9,
        low=-0.1,
        high=1.0,
        units="fraction",
        id="initial-soc",
    )
    with pytest.raises(ValueError, match=r"support.*\[0, 1\]"):
        compile_uncertainty(scenario, [definition])


def test_nominal_must_match_scenario(scenario: dict) -> None:
    with pytest.raises(ValueError, match="does not match"):
        compile_uncertainty(scenario, [_uniform("objects.spacecraft.specs.mass_kg", nominal=2499.0)])


def test_unsupported_uncertainty_type_and_scope_are_rejected(scenario: dict) -> None:
    base = _uniform("objects.spacecraft.specs.mass_kg")
    with pytest.raises(ValueError, match="aleatory only"):
        compile_uncertainty(scenario, [{**base, "uncertainty_type": "epistemic"}])
    with pytest.raises(ValueError, match="trial scope only"):
        compile_uncertainty(scenario, [{**base, "scope": "lifetime"}])


def test_invalid_paths_and_conflicting_aliases_fail(scenario: dict) -> None:
    base = _uniform("objects.spacecraft.specs.mass_kg")
    with pytest.raises(ValueError, match="does not exist"):
        compile_uncertainty(scenario, [{**base, "parameter_path": "objects.spacecraft.specs.nope"}])
    with pytest.raises(ValueError, match="conflicting"):
        compile_uncertainty(scenario, [{**base, "path": "objects.spacecraft.specs.power.initial_soc"}])


def test_canonical_alias_duplicates_are_rejected(scenario: dict) -> None:
    definitions = [
        _uniform("spacecraft.specs.mass_kg"),
        _uniform("objects.spacecraft.specs.mass_kg"),
    ]
    with pytest.raises(ValueError, match="duplicates parameter path"):
        compile_uncertainty(scenario, definitions)


def test_input_contract_requires_mapping_and_list(scenario: dict) -> None:
    with pytest.raises(TypeError, match="scenario must be a mapping"):
        compile_uncertainty([], [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="inputs must be a list"):
        compile_uncertainty(scenario, ())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a mapping"):
        compile_uncertainty(scenario, ["uniform"])  # type: ignore[list-item]
