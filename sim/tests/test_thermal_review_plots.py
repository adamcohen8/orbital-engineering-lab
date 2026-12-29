from __future__ import annotations

from pathlib import Path

import pytest

try:
    import matplotlib

    matplotlib.use("Agg")
except Exception as exc:  # pragma: no cover - optional plotting dependency
    pytest.skip(f"matplotlib is not usable in this environment: {exc}", allow_module_level=True)

from sim.review.plot_recipes import REVIEW_PLOT_RECIPES
from sim.review.plotting import (
    ReviewPlotSpec,
    _draw_thermal_energy_balance,
    _draw_thermal_heat_flow,
    _draw_thermal_network,
    _draw_thermal_surface,
    _draw_thermal_temperature_activity,
    _validate_plot_spec,
)
from sim.review.thermal_plots import _nearest_temperature
from sim.review.workspace import ReviewQueryResult


def _result(columns: list[str], rows: list[dict[str, object]]) -> ReviewQueryResult:
    return ReviewQueryResult(columns=columns, rows=rows, row_count=len(rows))


def test_six_thermal_recipes_are_registered_with_read_only_sources() -> None:
    recipe_ids = {
        "spacecraft_thermal_temperature_activity",
        "spacecraft_thermal_heat_flow",
        "spacecraft_thermal_network",
        "spacecraft_thermal_energy_balance",
        "spacecraft_thermal_surface_loading",
        "spacecraft_thermal_comparison",
    }
    assert recipe_ids <= REVIEW_PLOT_RECIPES.keys()
    for recipe_id in recipe_ids:
        recipe = REVIEW_PLOT_RECIPES[recipe_id]
        assert recipe.sql.lstrip().upper().startswith(("SELECT", "WITH"))
        assert recipe.supported_tables
        assert recipe.required_columns


def test_thermal_network_renderer_does_not_require_unrecorded_topology() -> None:
    result = _result(
        ["node_id", "temperature_k"],
        [{"node_id": "bus", "temperature_k": 300.0}, {"node_id": "payload", "temperature_k": 315.0}],
    )
    spec = ReviewPlotSpec(
        sql="SELECT node_id, temperature_k FROM spacecraft_thermal_nodes",
        x_column="node_id",
        y_columns=["temperature_k"],
        renderer_id="thermal_network",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt

    figure = _draw_thermal_network(plt, result, spec)
    assert figure.axes
    plt.close(figure)


def test_thermal_network_renderer_draws_recorded_link_flow_arrows() -> None:
    result = _result(
        ["node_id", "temperature_k", "source_node_id", "target_node_id", "link_id", "conducted_heat_w"],
        [
            {"node_id": "bus", "temperature_k": 300.0, "source_node_id": None, "target_node_id": None, "link_id": None, "conducted_heat_w": None},
            {"node_id": "payload", "temperature_k": 315.0, "source_node_id": None, "target_node_id": None, "link_id": None, "conducted_heat_w": None},
            {"node_id": None, "temperature_k": None, "source_node_id": "bus", "target_node_id": "payload", "link_id": "bus-payload", "conducted_heat_w": 4.5},
        ],
    )
    spec = ReviewPlotSpec(
        sql="SELECT ...",
        x_column="node_id",
        y_columns=["temperature_k"],
        renderer_id="thermal_network",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    figure = _draw_thermal_network(plt, result, spec)
    assert any(isinstance(patch, FancyArrowPatch) for patch in figure.axes[0].patches)
    assert any("4.5 W" in text.get_text() for text in figure.axes[0].texts)
    plt.close(figure)


def test_surface_renderer_marks_loading_when_temperature_is_unavailable() -> None:
    result = _result(
        ["face_id", "area_m2", "applied_flux_w_m2"],
        [{"face_id": "nose", "area_m2": 0.5, "applied_flux_w_m2": 1200.0}],
    )
    spec = ReviewPlotSpec(
        sql="SELECT face_id, area_m2, applied_flux_w_m2 FROM spacecraft_thermal_faces",
        x_column="face_id",
        y_columns=["applied_flux_w_m2"],
        renderer_id="thermal_surface",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt

    figure = _draw_thermal_surface(plt, result, spec)
    assert any("No resolved surface temperature" in text.get_text() for text in figure.texts)
    plt.close(figure)


def test_surface_renderer_maps_explicit_face_mesh_fixture() -> None:
    fixture = Path(__file__).parents[2] / "examples" / "thermal" / "synthetic_surface_mesh.json"
    result = _result(
        ["face_id", "area_m2", "applied_flux_w_m2"],
        [
            {"face_id": "front", "area_m2": 1.2, "applied_flux_w_m2": 1200.0},
            {"face_id": "center", "area_m2": 1.0, "applied_flux_w_m2": 700.0},
            {"face_id": "rear", "area_m2": 1.2, "applied_flux_w_m2": 300.0},
        ],
    )
    spec = ReviewPlotSpec(
        sql="SELECT ...",
        x_column="face_id",
        y_columns=["applied_flux_w_m2"],
        renderer_id="thermal_surface",
        extra={"surface_mesh_path": str(fixture)},
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    figure = _draw_thermal_surface(plt, result, spec)
    polygons = [patch for patch in figure.axes[0].patches if isinstance(patch, Polygon)]
    assert len(polygons) == 3
    assert any("housing" in text.get_text() for text in figure.axes[0].texts)
    assert any("Explicit synthetic face-to-node" in text.get_text() for text in figure.texts)
    plt.close(figure)


@pytest.mark.parametrize(
    "times, query",
    [
        ([2.0, 4.0], 0.0),
        ([2.0, 2.0, 4.0], 2.0),
        ([2.0, 2.0, 4.0], 3.0),
        ([2.0, 4.0, 4.0], 3.5),
        ([2.0, 4.0, 4.0], 8.0),
        ([0.0, 1.0, 2.0], 1e20),  # distinct times tie after floating-point subtraction
        ([-1.7e308, -1.6e308], 1.7e308),
    ],
)
def test_thermal_event_lookup_retains_first_minimum(times, query):
    samples = [(time_s, 300.0 + index) for index, time_s in enumerate(times)]
    expected = min(samples, key=lambda sample: abs(sample[0] - query))[1]
    assert _nearest_temperature({"bus": samples}, "bus", query) == expected
    assert _nearest_temperature({"bus": samples}, "absent", query) is None


def test_temperature_activity_renderer_overlays_events_limits_and_spans() -> None:
    columns = [
        "time_s", "node_id", "temperature_k", "row_kind", "event_id", "event_kind", "event_value",
        "component_id", "limit_id", "limit_upper", "activity_id", "planned_start_s", "planned_end_s",
    ]
    result = _result(
        columns,
        [
            {"time_s": 5.0, "row_kind": "event", "event_kind": "thermal_restart", "event_component_id": "payload"},
            {"time_s": 0.0, "node_id": "payload", "temperature_k": 300.0, "row_kind": "node"},
            {"time_s": 10.0, "node_id": "payload", "temperature_k": 320.0, "row_kind": "node"},
            {"time_s": 10.0, "node_id": None, "temperature_k": None, "row_kind": "event", "event_id": "trip", "event_kind": "thermal_limit", "event_value": 320.0, "component_id": "payload"},
            {"time_s": 10.0, "node_id": None, "temperature_k": None, "row_kind": "limit", "limit_id": "payload:maximum", "limit_upper": 315.0, "component_id": "payload"},
            {"time_s": 5.0, "node_id": None, "temperature_k": None, "row_kind": "activity", "activity_id": "image-1", "planned_start_s": 4.0, "planned_end_s": 8.0},
        ],
    )
    spec = ReviewPlotSpec(
        sql="SELECT ...",
        x_column="time_s",
        y_columns=["temperature_k"],
        group_column="node_id",
        renderer_id="thermal_temperature_activity",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt

    figure = _draw_thermal_temperature_activity(plt, result, spec)
    axis = figure.axes[0]
    assert axis.collections  # event marker collection
    assert axis.collections[0].get_offsets().tolist() == [[5.0, 300.0]]
    assert axis.collections[1].get_offsets().tolist() == [[10.0, 320.0]]
    assert axis.patches  # activity span
    assert any("upper limit" in text.get_text() for text in figure.axes[0].get_legend().get_texts())
    plt.close(figure)


def test_energy_balance_renderer_separates_terms_and_accepts_optional_series() -> None:
    result = _result(
        ["time_s", "solar_heat_w", "internal_heat_w", "radiated_heat_w", "stored_heat_w"],
        [
            {"time_s": 0.0, "solar_heat_w": 10.0, "internal_heat_w": 2.0, "radiated_heat_w": 3.0, "stored_heat_w": 1.0},
            {"time_s": 1.0, "solar_heat_w": 11.0, "internal_heat_w": 2.0, "radiated_heat_w": 4.0, "stored_heat_w": 0.5},
        ],
    )
    spec = ReviewPlotSpec(
        sql="SELECT time_s, solar_heat_w FROM spacecraft_resources",
        x_column="time_s",
        y_columns=["solar_heat_w", "internal_heat_w", "radiated_heat_w", "stored_heat_w"],
        renderer_id="thermal_energy_balance",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt

    figure = _draw_thermal_energy_balance(plt, result, spec)
    assert len(figure.axes) >= 2
    plt.close(figure)


def test_heat_flow_renderer_keeps_w_rates_separate_from_j_energy() -> None:
    result = _result(
        ["time_s", "absorbed_heat_w", "conducted_heat_w", "heat_energy_j"],
        [
            {"time_s": 0.0, "absorbed_heat_w": 12.0, "conducted_heat_w": -2.0, "heat_energy_j": None},
            {"time_s": 1.0, "absorbed_heat_w": 14.0, "conducted_heat_w": -3.0, "heat_energy_j": 10.0},
        ],
    )
    spec = ReviewPlotSpec(
        sql="SELECT time_s, absorbed_heat_w, heat_energy_j FROM thermal_evidence",
        x_column="time_s",
        y_columns=["absorbed_heat_w", "conducted_heat_w", "heat_energy_j"],
        renderer_id="thermal_heat_flow",
    )
    _validate_plot_spec(spec, result)
    import matplotlib.pyplot as plt

    figure = _draw_thermal_heat_flow(plt, result, spec)
    assert len(figure.axes) >= 2
    assert any("(W)" in axis.get_ylabel() for axis in figure.axes)
    assert any("(J)" in axis.get_ylabel() for axis in figure.axes)
    plt.close(figure)
