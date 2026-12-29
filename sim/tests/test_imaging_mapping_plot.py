from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    import matplotlib

    matplotlib.use("Agg")
except Exception as exc:  # pragma: no cover - optional plotting stack
    pytest.skip(f"matplotlib is not usable in this environment: {exc}", allow_module_level=True)

import matplotlib.pyplot as plt

import sim.plotting.ground_track_plots as ground_track_plots
from sim.imaging.mapping import (
    ImagingMapConfig,
    ImagingPointObservation,
    _imaging_healpix_cell_corners,
    _imaging_metric_label,
    _imaging_split_line_dateline,
    _imaging_split_polygon_dateline,
    evaluate_imaging_map,
    write_imaging_map_plot,
)


def _result(*, include_empty_grid: bool = False):
    observations = (
        ImagingPointObservation("equator", "pass-a", 0.0, 0.0, 0.0, 2.0, {"snr_db": 12.0}),
        ImagingPointObservation("date-line", "pass-b", 180.0, 0.0, 2.0, 4.0, {"snr_db": 18.0}),
    )
    return evaluate_imaging_map(
        observations,
        ImagingMapConfig("plot", order=0, metric="snr_db", include_empty_grid=include_empty_grid),
    )


def test_metric_labels_expose_axis_names_and_db_units() -> None:
    assert _imaging_metric_label("resolution_axis_1_m") == "Cross-track resolution (m)"
    assert _imaging_metric_label("resolution_axis_2_m") == "Along-track resolution (m)"
    assert _imaging_metric_label("scr_db") == "SCR (dB)"


def test_healpix_rendering_uses_cell_corners_and_splits_date_line() -> None:
    latitude, longitude = _imaging_healpix_cell_corners(0, 6)
    assert latitude.shape == (4,)
    assert longitude.shape == (4,)
    pieces = _imaging_split_polygon_dateline(longitude, latitude)
    assert len(pieces) == 2
    assert all(np.ptp(piece[:, 0]) <= 180.0 + 1.0e-9 for piece in pieces)


def test_cell_corner_ring_reuse_preserves_quartets_and_writable_arrays() -> None:
    from sim.analysis import healpix

    # Cells 1 and 2 share the same ring, but their longitudes differ.
    z = [1.0 / 3.0, 2.0 / 3.0, 1.0 - 1.0 / 12.0, 2.0 / 3.0]
    authalic = np.array([np.arcsin(value) for value in z])
    expected = np.rad2deg(healpix.geodetic_latitude_from_authalic_rad(authalic))
    latitude, longitude = _imaging_healpix_cell_corners(1, 1)
    assert latitude.tobytes() == expected.tobytes()
    latitude[:] = np.nan
    other_latitude, other_longitude = _imaging_healpix_cell_corners(1, 2)
    assert other_latitude.tobytes() == expected.tobytes()
    assert not np.array_equal(longitude, other_longitude)
    assert not np.shares_memory(longitude, other_longitude)
    with pytest.raises(ValueError, match="cell_index must be an integer"):
        _imaging_healpix_cell_corners(1, True)


def test_cell_corner_alternate_inverse_preserves_dtype_and_runs_each_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from sim.analysis import healpix

    _imaging_healpix_cell_corners(1, 1)
    outputs = np.array([[0.25, -0.0, -0.125, 0.5], [-0.5, 0.0, 0.125, -0.25]], dtype=np.float32)
    results = iter(outputs)
    monkeypatch.setattr(healpix, "geodetic_latitude_from_authalic_rad", lambda _: next(results))
    for expected in outputs:
        latitude, _ = _imaging_healpix_cell_corners(1, 1)
        assert latitude.dtype == np.float32
        assert latitude.shape == expected.shape
        assert latitude.tobytes() == np.rad2deg(expected).tobytes()


def test_ground_track_breaks_invalid_spans_and_date_line_crossings() -> None:
    pieces = _imaging_split_line_dateline(
        np.array([179.0, -179.0, -175.0]),
        np.array([0.0, 1.0, 2.0]),
    )
    assert len(pieces) == 2
    assert pieces[0][-1, 0] == pytest.approx(180.0)
    assert pieces[1][0, 0] == pytest.approx(-180.0)


def test_plot_adds_colored_cell_collection_status_legend_and_regional_zoom(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def fake_axes(*, title: str, draw_earth_map: bool):
        figure, axes = plt.subplots(figsize=(7, 4))
        axes.set_title(title)
        captured["figure"] = figure
        captured["axes"] = axes
        return figure, axes, False

    monkeypatch.setattr(ground_track_plots, "_setup_ground_track_axes", fake_axes)
    result = _result(include_empty_grid=True)
    output = write_imaging_map_plot(
        result,
        tmp_path / "regional.png",
        draw_earth_map=False,
        region=(170.0, -170.0, -20.0, 20.0),
        show_rejected=True,
        show_unknown=True,
        status_by_cell={4: "qualifying", 6: "rejected", 0: "unknown"},
        ground_track={
            "time_s": [0.0, 1.0, 2.0, 3.0, 4.0],
            "latitude_deg": [0.0, 1.0, 2.0, 3.0, 4.0],
            "longitude_deg": [170.0, 175.0, 0.0, 179.0, -179.0],
            "valid": [True, True, False, True, True],
        },
    )
    assert output.exists()
    axes = captured["axes"]
    assert len(axes.collections) >= 3  # metric, rejected, unknown
    assert len(axes.lines) == 2  # regional view places the date line inside one span
    assert axes.get_xlim() == pytest.approx((170.0, 190.0))
    colorbar_axes = captured["figure"].axes[-1]
    assert colorbar_axes.get_ylabel() == "SNR (dB)"
    plt.close(captured["figure"])
