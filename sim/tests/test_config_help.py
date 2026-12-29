import sys

import pytest

import config_help
from sim.config.help import (
    CONFIG_HELP_ENTRIES,
    find_config_help,
    format_config_help,
    format_config_help_list,
    load_config_help_context,
)


def _has_pro_config_help() -> bool:
    return any(entry.path == "analysis.study_type" for entry in CONFIG_HELP_ENTRIES)


def test_config_help_fuzzy_matches_ephemeris_typo():
    matches = find_config_help("emphemeris model")

    assert matches
    assert matches[0][1].path == "simulator.environment.ephemeris_mode"

    text = format_config_help("emphemeris model")
    assert "analytic_enhanced" in text
    assert "spice" in text


def test_shadow_help_example_matches_scenario_contract():
    import yaml

    from sim.config.scenario.simulator import _normalize_dynamics_section, _normalize_environment_section

    entry = find_config_help("srp eclipse")[0][1]
    simulator = yaml.safe_load(entry.example)["simulator"]
    assert _normalize_dynamics_section(simulator["dynamics"])["orbit"]["srp"] is True
    assert entry.path == "simulator.environment.srp_shadow_model"
    assert _normalize_environment_section(simulator["environment"])["srp_shadow_model"] == "conical"
    assert "conical_ellipsoid" in {option.value for option in entry.resolved_options()}


def test_config_help_lists_dynamic_plot_topics():
    text = format_config_help("plot preset")

    assert "outputs.plots.preset" in text
    assert "rendezvous" in text


def test_config_help_includes_ground_access_and_mass_property_aliases():
    ground_text = format_config_help("ground access")

    assert "ground_stations" in ground_text
    assert "min_elevation_deg" in ground_text

    mass_text = format_config_help("mass properties")

    assert "objects.<id>.specs.mass_properties" in mass_text
    assert "inertia_reference_point" in mass_text


def test_config_help_lists_authoritative_builtin_gnc_choices():
    orbit_text = format_config_help("orbit controller")
    assert "objects.<id>.orbit_control.builtin" in orbit_text
    assert "orbit.vbar_approach" in orbit_text
    assert "orbit.robust_mpc_hook" not in orbit_text

    attitude_text = format_config_help("pointing controller")
    assert "attitude.nadir_pointing" in attitude_text
    assert "attitude.snap" not in attitude_text

    mission_text = format_config_help("mission strategy")
    assert "mission.stationkeep" in mission_text

    execution_text = format_config_help("mission execution")
    assert "execution.integrated_command" in execution_text
    assert "execution.keep_out_gate" in execution_text


def test_config_help_includes_controller_bench_workflow_alias():
    if not _has_pro_config_help():
        pytest.skip("controller-bench help is a Pro surface")

    text = format_config_help("controller bench")

    assert "controller_bench" in text
    assert "--controller-bench" in text
    assert "docs/controller-bench.md" in text


def test_config_help_routes_reentry_and_deorbit_terms():
    deorbit_text = format_config_help("deorbit")

    assert "simulator.dynamics.reentry" in deorbit_text
    assert "configs/reentry_smoke.yaml" in deorbit_text

    breakup_text = format_config_help("reentry breakup")

    assert "breakup debris" in breakup_text
    assert "not a breakup" in breakup_text


def test_config_help_routes_sensor_error_and_modeled_sensor_terms():
    sensor_text = format_config_help("sensor error")

    assert "objects.<id>.knowledge.sensor_error" in sensor_text
    assert "pos_sigma_km" in sensor_text
    assert "knowledge.sensor" in sensor_text

    optical_text = format_config_help("optical camera")

    assert "not an optical/radar camera hardware model" in optical_text
    assert "limiting magnitude" in optical_text


def test_config_help_routes_central_body_and_non_earth_terms():
    central_text = format_config_help("central body")

    assert "Field: simulator.central_body" in central_text
    assert "Earth-centered ONP" in central_text
    assert "simulator.planetary" in central_text

    mars_text = format_config_help("mars orbit")

    assert "Field: simulator.central_body" in mars_text
    assert "central_body: mars" in mars_text
    assert "docs/planetary-onp.md" in mars_text

    orbit_text = format_config_help("cislunar")

    assert "Field: simulator.dynamics.orbit.model" in orbit_text
    assert "CR3BP" in orbit_text
    assert "mu_km3_s2" in orbit_text


def test_config_help_routes_rocket_wind_and_weather_terms():
    wind_text = format_config_help("crosswind")

    assert "simulator.dynamics.rocket.wind_enu_m_s" in wind_text
    assert "configs/rocket_tvc_tracking_smoke.yaml" in wind_text

    weather_text = format_config_help("weather")

    assert "not a weather forecast" in weather_text
    assert "wind_enu_m_s" in weather_text


def test_config_help_list_includes_field_paths():
    text = format_config_help_list()

    assert "simulator.environment.ephemeris_mode" in text
    assert "outputs.plots.figure_ids" in text


def test_config_help_can_filter_pro_topics_from_public_scope():
    all_text = format_config_help_list()
    public_text = format_config_help_list(scope="public")

    assert "analysis.study_type" not in public_text
    assert "monte_carlo.variations.mode" not in public_text
    assert "simulator.environment.ephemeris_mode" in public_text

    assert find_config_help("sensitivity method", scope="public") == []
    if _has_pro_config_help():
        assert "analysis.study_type" in all_text
        assert "monte_carlo.variations.mode" in all_text
    else:
        assert "analysis.study_type" not in all_text
        assert "monte_carlo.variations.mode" not in all_text


def test_config_help_can_show_current_config_value(tmp_path):
    cfg_path = tmp_path / "example.yaml"
    cfg_path.write_text(
        """
simulator:
  environment:
    ephemeris_mode: analytic_simple
""",
        encoding="utf-8",
    )

    data = load_config_help_context(cfg_path)
    text = format_config_help("emphemeris model", config_data=data, config_path=cfg_path)

    assert "Current Config" in text
    assert "simulator.environment.ephemeris_mode: analytic_simple" in text


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (None, "No such file or directory"),
        ("simulator: [", "Invalid config YAML"),
        ("false", "root must be a mapping/object"),
        ("0", "root must be a mapping/object"),
        ("[]", "root must be a mapping/object"),
    ],
)
def test_config_help_cli_reports_unreadable_or_invalid_context(tmp_path, monkeypatch, capsys, contents, message):
    cfg_path = tmp_path / "example.yaml"
    if contents is not None:
        cfg_path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["config_help.py", "ephemeris model", "--config", str(cfg_path)])

    with pytest.raises(SystemExit) as exc_info:
        config_help.main()

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert str(cfg_path) in error
    assert message in error
    assert "Traceback" not in error


def test_config_help_accepts_empty_yaml_context(tmp_path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.touch()

    assert load_config_help_context(cfg_path) == {}


def test_config_help_context_handles_placeholder_and_list_paths():
    data = {
        "objects": {
            "target": {
                "kind": "satellite",
                "specs": {
                    "mass_properties": {
                        "center_of_mass_body_m": [0.0, 0.0, 0.0],
                        "inertia_reference_point": "center_of_mass",
                    }
                },
            },
            "rocket": {"kind": "rocket"},
        },
        "ground_stations": [{"id": "colorado_springs", "min_elevation_deg": 10.0}],
        "monte_carlo": {
            "variations": [
                {"parameter_path": "simulator.dt_s", "mode": "choice"},
                {"parameter_path": "target.specs.mass_kg", "mode": "uniform"},
            ]
        },
    }

    object_text = format_config_help("object kind", config_data=data)

    assert "objects.target.kind: satellite" in object_text
    assert "objects.rocket.kind: rocket" in object_text
    ground_text = format_config_help("ground access", config_data=data)
    assert "ground_stations: [{id: colorado_springs, min_elevation_deg: 10.0}]" in ground_text
    mass_text = format_config_help("runtime inertia", config_data=data)
    assert "objects.target.specs.mass_properties:" in mass_text
    assert "inertia_reference_point: center_of_mass" in mass_text
    if _has_pro_config_help():
        mc_text = format_config_help("variation mode", config_data=data)
        assert "monte_carlo.variations[0].mode: choice" in mc_text
        assert "monte_carlo.variations[1].mode: uniform" in mc_text


def test_exact_stock_display_selects_only_the_top_entry():
    from sim.config import help as catalog

    query = "  PLOT--style "
    ranked = find_config_help(query, limit=5, scope="public")
    assert len(ranked) > 1
    assert catalog._display_matches(query, "public") == ranked[:1]


def test_context_help_honors_replaced_lookup(monkeypatch):
    from sim.config import help as catalog

    calls = []

    def restrict(query, *, limit, scope):
        calls.append((query, limit, scope))
        return []

    monkeypatch.setattr(catalog, "find_config_help", restrict)
    assert format_config_help("central body", scope="public").startswith("No config help match")
    assert calls == [("central body", 5, "public")]


def test_context_help_uses_replaced_scorer(monkeypatch):
    from sim.config import help as catalog

    monkeypatch.setattr(catalog, "_score", lambda query, entry: 0.0)
    assert format_config_help("central body").startswith("No config help match")


def test_context_help_keeps_custom_aliases_lazy_and_unhashed(monkeypatch):
    from sim.config import help as catalog

    class Alias(str):
        __hash__ = None

    entry = catalog.ConfigHelpEntry("first", "Title", "Description", aliases=(Alias("label"), None))
    monkeypatch.setattr(catalog, "CONFIG_HELP_ENTRIES", (entry,))
    for query in ("first", "label"):
        assert find_config_help(query) == [(1.0, entry)]
        assert "Field: first" in format_config_help(query)


def test_context_help_does_not_cache_alias_subclass_normalization(monkeypatch):
    from sim.config import help as catalog

    class MutableAlias(str):
        label = "initial"

        def lower(self):
            return self.label

    alias = MutableAlias("alias")
    entry = catalog.ConfigHelpEntry("first", "Title", "Description", aliases=(alias,))
    monkeypatch.setattr(catalog, "CONFIG_HELP_ENTRIES", (entry,))
    assert find_config_help("initial") == [(1.0, entry)]
    alias.label = "changed"
    assert find_config_help("changed") == [(1.0, entry)]


def test_exact_context_help_respects_scope_and_stable_ties(monkeypatch):
    from sim.config import help as catalog

    def entry(path, visibility="public"):
        return catalog.ConfigHelpEntry(
            path, "Shared Name", "Description", aliases=("shared.alias",), visibility=visibility
        )

    hidden, first, second = entry("hidden", "pro"), entry("first"), entry("second")
    monkeypatch.setattr(catalog, "CONFIG_HELP_ENTRIES", (hidden, first, second))
    assert find_config_help("shared alias", scope="public") == [(1.0, first), (1.0, second)]

    data = {"first": "current", "second": "other"}
    for query in ("first", "Shared NAME", "  Shared--Alias "):
        rendered = format_config_help(query, scope="public", config_data=data)
        assert "Field: first" in rendered
        assert "first: current" in rendered
        assert "Other possible matches" not in rendered
    assert "Field: hidden" in format_config_help("shared alias", scope="all")
    monkeypatch.setattr(catalog, "CONFIG_HELP_ENTRIES", (second, first))
    assert "Field: second" in format_config_help("shared alias", scope="public")


def test_context_help_fuzzy_fallback_preserves_ranked_alternatives(monkeypatch):
    from sim.config import help as catalog

    entries = tuple(catalog.ConfigHelpEntry(key, key, "Description") for key in ("orbit aa", "orbit ab", "orbit ac"))
    monkeypatch.setattr(catalog, "CONFIG_HELP_ENTRIES", entries)
    assert format_config_help("orbit ax").endswith(
        "Other possible matches:\n  - orbit ab (orbit ab)\n  - orbit ac (orbit ac)"
    )
    assert format_config_help("...").startswith("No config help match")
