"""End-to-end imaging evidence from completed OEL trajectories.

These tests deliberately exercise the supported workflow boundary: validate
and execute a normal scenario, then derive EO/SAR evidence from the retained
trajectory and query the immutable product.  The evaluator is never fed a
hand-built state history.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("erfa")

from sim.imaging.api import derive_imaging, evaluate_imaging_point, query_imaging
from sim.imaging.mapping import ImagingMapConfig, read_imaging_product_map
from sim.imaging.sar_ground_response import compute_sar_ground_response
from sim.imaging.spatial import iter_grid_points
from sim.imaging.store import ImagingReviewStore, validate_imaging_product
from sim.review import derive_imaging_intervals, query_imaging_intervals

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "examples" / "imaging" / "coastal_three_mode.yaml"
REQUESTS = {
    "eo": ROOT / "examples" / "imaging" / "coastal_eo_request.json",
    "stripmap": ROOT / "examples" / "imaging" / "coastal_stripmap_request.json",
    "spotlight": ROOT / "examples" / "imaging" / "coastal_spotlight_request.json",
}


def sys_executable() -> str:
    """Return the active candidate interpreter used by this validation lane."""

    import sys

    return sys.executable


def _run_scenario(*, dt_s: float) -> Path:
    """Run one trusted fixture inside OEL's allowed output root."""

    output_root = ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix=".imaging-e2e-", dir=output_root))
    output_dir = run_root / "trajectory"
    scenario_text = SCENARIO.read_text(encoding="utf-8")
    scenario_text = scenario_text.replace("dt_s: 2.0", f"dt_s: {dt_s:.1f}").replace(
        "output_dir: outputs/examples/coastal_three_mode_imaging",
        f'output_dir: "{output_dir}"',
    )
    config_path = run_root / "coastal_three_mode.yaml"
    config_path.write_text(scenario_text, encoding="utf-8")
    try:
        subprocess.run(
            [sys_executable(), "run_simulation.py", "--config", str(config_path), "--validate-only"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys_executable(), "run_simulation.py", "--config", str(config_path)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        shutil.rmtree(run_root, ignore_errors=True)
        raise
    review = output_dir / "review" / "run.sqlite"
    assert review.is_file(), f"completed run did not publish its review store: {review}"
    return output_dir


@pytest.fixture(scope="module")
def completed_coastal_run() -> Path:
    output_dir = _run_scenario(dt_s=2.0)
    try:
        yield output_dir
    finally:
        shutil.rmtree(output_dir.parent, ignore_errors=True)


@pytest.fixture(scope="module")
def completed_coastal_run_dt4() -> Path:
    output_dir = _run_scenario(dt_s=4.0)
    try:
        yield output_dir
    finally:
        shutil.rmtree(output_dir.parent, ignore_errors=True)


def _request(mode: str) -> dict:
    return json.loads(REQUESTS[mode].read_text(encoding="utf-8"))


def _cell_centers(request: dict) -> dict[int, tuple[float, float]]:
    return {
        int(index): (float(latitude), float(longitude))
        for index, latitude, longitude in iter_grid_points(request["grid"])
    }


def _center_and_edge(request: dict) -> tuple[tuple[int, tuple[float, float]], tuple[int, tuple[float, float]]]:
    """Select spatially distinct cells from the rendered finite grid."""

    centers = _cell_centers(request)
    scene = request.get("scene") or {}
    declared_center = scene.get("center") if isinstance(scene, dict) else None
    if declared_center is None:
        bounds = request["grid"]["bounds"]
        reference = (
            0.5 * (float(bounds["latitude_min_deg"]) + float(bounds["latitude_max_deg"])),
            0.5 * (float(bounds["longitude_min_deg"]) + float(bounds["longitude_max_deg"])),
        )
    else:
        reference = (float(declared_center["latitude_deg"]), float(declared_center["longitude_deg"]))
    center_index = min(
        centers,
        key=lambda index: (centers[index][0] - reference[0]) ** 2 + (centers[index][1] - reference[1]) ** 2,
    )
    edge_index = max(
        centers,
        key=lambda index: (centers[index][0] - reference[0]) ** 2 + (centers[index][1] - reference[1]) ** 2,
    )
    assert edge_index != center_index
    return (center_index, centers[center_index]), (edge_index, centers[edge_index])


def _point_query(product_dir: Path, point: tuple[float, float], **fields):
    latitude, longitude = point
    return query_imaging(
        str(product_dir),
        {
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "ranking_metric": "coarser_axis_m",
            **fields,
        },
    )


@pytest.mark.parametrize("mode", ["eo", "stripmap", "spotlight"])
def test_coastal_modes_derive_from_one_completed_trajectory(
    completed_coastal_run: Path, tmp_path: Path, mode: str
) -> None:
    request = _request(mode)
    product_dir = tmp_path / mode
    derived = derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    manifest = validate_imaging_product(product_dir)

    assert Path(derived["database_path"]).is_file()
    assert manifest["source_run_id"]
    assert manifest["source_database_sha256"]
    assert manifest["counts"]["collections"] == 2
    # Candidate discovery may safely omit an acquisition for a cell with no
    # possible support; the declared collections remain two.  The center cell
    # below has two independent timed dwells for every acceptance fixture.
    centers = _cell_centers(request)
    assert manifest["counts"]["point_observations"] >= len(centers)
    assert manifest["counts"]["cell_observations"] == manifest["counts"]["point_observations"]

    (center_index, center), (edge_index, edge) = _center_and_edge(request)
    whole = _point_query(product_dir, center, time_selector="whole_run")
    assert whole["status"] == "available"
    assert whole["winner"] is not None
    assert whole["search"]["candidate_count"] == 2
    assert whole["search"]["qualifying_count"] == 2

    # Elapsed-time queries select each timed dwell without merging their
    # quality ledgers.
    first = request["acquisitions"][0]
    second = request["acquisitions"][1]
    first_query = _point_query(
        product_dir, center, time_selector="range", from_s=first["start_s"], to_s=first["end_s"]
    )
    second_query = _point_query(
        product_dir, center, time_selector="overlap", from_s=second["start_s"], to_s=second["end_s"]
    )
    assert first_query["status"] == "available"
    assert second_query["status"] == "available"
    assert first_query["winner"]["acquisition_id"] != second_query["winner"]["acquisition_id"]

    # Query time is half-open: the aperture start is included and its end is
    # excluded.  This catches boundary drift in the review-store adapter.
    winner = first_query["winner"]
    at_start = _point_query(product_dir, center, time_selector="at_time", time_s=winner["start_s"])
    at_end = _point_query(product_dir, center, time_selector="at_time", time_s=winner["end_s"])
    assert at_start["status"] == "available"
    assert at_end["status"] == "no_qualifying_observation"

    # A spatially distinct edge cell was materialized and rejected by either
    # the horizon/geometry gate or the EO resolution requirement.
    rejected = _point_query(product_dir, edge, time_selector="whole_run")
    # The review query intentionally reports unavailable when every matching
    # row lacks the requested resolution metric (for example a horizon or FOV
    # rejection).  Either way, it must not manufacture a winner.
    assert rejected["status"] in {"no_qualifying_observation", "unavailable", "point_not_evaluated"}
    assert rejected["winner"] is None
    assert rejected["search"]["searched_rows"] <= 2

    # A query-time threshold must not silently return the unfiltered winner.
    winning_metric = float(whole["winner"]["coarser_axis_m"])
    too_strict = _point_query(
        product_dir,
        center,
        time_selector="whole_run",
        max_resolution_m=winning_metric * 0.5,
    )
    assert too_strict["status"] == "no_qualifying_observation"

    if mode in {"stripmap", "spotlight"}:
        for name in ("snr_db", "cnr_db", "scr_db"):
            assert whole["winner"][name] is not None
        assert math.isclose(
            whole["winner"]["scr_db"],
            whole["winner"]["snr_db"] - whole["winner"]["cnr_db"],
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )

    # Read the rendered finite HEALPix selection, not a synthetic list of
    # points.  The map retains both covered and rejected cells and selects one
    # complete observation per cell.
    map_config = ImagingMapConfig(
        analysis_id=request["analysis_id"],
        order=request["grid"]["order"],
        metric="coarser_axis_m",
        metric_direction="min",
        cell_indices=tuple(centers),
    )
    mapped = read_imaging_product_map(product_dir, map_config).result
    positions = {int(cell): index for index, cell in enumerate(mapped.cell_indices)}
    assert mapped.covered.any()
    assert (~mapped.covered).any()
    assert mapped.covered[positions[center_index]]
    assert not mapped.covered[positions[edge_index]]
    assert mapped.qualifying_observation_count[positions[center_index]] >= 1
    assert mapped.qualifying_observation_count[positions[edge_index]] == 0


def test_coastal_literal_point_and_reproducible_two_pass_product(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    request = _request("spotlight")
    product_dir = tmp_path / "spotlight"
    first = derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    second = derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    assert first["manifest"]["manifest_sha256"] == second["manifest"]["manifest_sha256"]

    # Ask for a literal point not present in the finite map.  This uses the
    # parent product's bound request and source identity, then creates a new
    # immutable point product from the same completed trajectory.
    _, grid_center = _center_and_edge(request)[0]
    literal = (grid_center[0] + 0.02, grid_center[1] + 0.02)
    literal_dir = tmp_path / "literal"
    evaluate_imaging_point(
        str(completed_coastal_run), str(product_dir), literal[0], literal[1], output_dir=str(literal_dir)
    )
    literal_query = _point_query(literal_dir, literal, time_selector="whole_run")
    assert literal_query["status"] == "available"
    assert literal_query["winner"] is not None
    assert literal_query["search"]["candidate_count"] == 2

    grid_query = _point_query(product_dir, grid_center, time_selector="whole_run")
    assert grid_query["status"] == "available"
    # The nearby literal point remains in the same resolved footprint.  This
    # is a spatial convergence check on the evaluator rather than a cell
    # centroid assertion.
    assert math.isclose(
        literal_query["winner"]["coarser_axis_m"],
        grid_query["winner"]["coarser_axis_m"],
        rel_tol=0.05,
    )

    # A separate geometry-only product proves that resolution coverage does
    # not depend on a scene radiometry threshold.  Keep the spotlight scene
    # center as a pointing target, but remove the distributed sigma raster and
    # all SNR/CNR/SCR thresholds; the same trajectory still returns resolution
    # while the radiometric metrics are explicitly unavailable.
    resolution_request = dict(request)
    scene = resolution_request.pop("scene")
    resolution_request["scene_center"] = scene["center"]
    resolution_request["analysis_id"] = "coastal_sar_spotlight_resolution_only"
    for threshold_name in ("minimum_snr_db", "minimum_cnr_db", "minimum_scr_db"):
        resolution_request.pop(threshold_name, None)
    resolution_dir = tmp_path / "resolution_only"
    derive_imaging(str(completed_coastal_run), resolution_request, output_dir=str(resolution_dir))
    resolution_query = _point_query(resolution_dir, grid_center, time_selector="whole_run")
    assert resolution_query["status"] == "available"
    assert resolution_query["winner"] is not None
    assert resolution_query["winner"]["coarser_axis_m"] is not None
    assert resolution_query["winner"]["snr_db"] is None
    assert resolution_query["winner"]["cnr_db"] is None
    assert resolution_query["winner"]["scr_db"] is None


def test_same_trajectory_two_tabulated_nesz_calibrations_round_trip(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    """Keep calibration identity and a known NESZ offset in review evidence."""

    request = _request("spotlight")
    request.pop("grid")
    request["points"] = [{"latitude_deg": 16.0, "longitude_deg": -95.0}]
    request["analysis_id"] = "coastal_sar_calibration_pair"
    request.pop("sensitivity")
    # Apply the two calibration revisions to the same trajectory interval and
    # literal point.  This makes the known NESZ offset separable from any
    # changing look geometry; the time-scoped query still exercises review
    # selection over both retained rows.
    request["acquisitions"][1]["start_s"] = request["acquisitions"][0]["start_s"]
    request["acquisitions"][1]["end_s"] = request["acquisitions"][0]["end_s"]
    calibrations = (
        {"table_id": "synthetic-nesz-a", "processing_version": "calibration-v1", "nesz_db": -22.0},
        {"table_id": "synthetic-nesz-b", "processing_version": "calibration-v2", "nesz_db": -20.0},
    )
    for acquisition, calibration in zip(request["acquisitions"], calibrations, strict=True):
        acquisition["sensitivity"] = {
            "kind": "table",
            "coordinate": "incidence_rad",
            "x_values": [0.0, 1.0],
            "nesz_db_values": [calibration["nesz_db"], calibration["nesz_db"]],
            "table_id": calibration["table_id"],
            "processing_version": calibration["processing_version"],
        }
    product_dir = tmp_path / "calibration-pair"
    derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    point = {"latitude_deg": 16.0, "longitude_deg": -95.0}
    whole = query_imaging(
        str(product_dir),
        {
            **point,
            "time_selector": "whole_run",
            "ranking_metric": "snr_db",
            "metric_group": "radiometry",
            "rank_direction": "max",
        },
    )
    assert whole["status"] == "available"
    assert whole["search"]["time_selector"] == "whole_run"
    assert whole["search"]["candidate_count"] == 2
    assert whole["winner"]["acquisition_id"] == "spotlight_coastal_dwell_01"
    assert whole["winner"]["snr_db"] == pytest.approx(17.0)
    assert whole["winner"]["cnr_db"] == pytest.approx(10.5)
    assert whole["winner"]["scr_db"] == pytest.approx(6.5)
    first_quality = json.loads(whole["winner"]["quality_json"])
    assert first_quality["nesz_table_id"] == "synthetic-nesz-a"
    assert first_quality["nesz_processing_version"] == "calibration-v1"
    assert first_quality["nesz_db"] == pytest.approx(-22.0)

    second = query_imaging(
        str(product_dir),
        {
            **point,
            "time_selector": "at_time",
            "time_s": 90.0,
            "ranking_metric": "snr_db",
            "metric_group": "radiometry",
            "rank_direction": "max",
        },
    )
    assert second["status"] == "available"
    assert second["search"]["time_selector"] == "at_time"
    assert second["request"]["time_selector"] == "at_time"
    assert second["request"]["time_s"] == pytest.approx(90.0)
    assert second["winner"]["acquisition_id"] == "spotlight_coastal_dwell_01"
    assert second["winner"]["snr_db"] == pytest.approx(17.0)
    assert second["winner"]["cnr_db"] == pytest.approx(10.5)
    assert second["winner"]["scr_db"] == pytest.approx(6.5)
    second_quality = json.loads(second["winner"]["quality_json"])
    assert second_quality["nesz_table_id"] == "synthetic-nesz-a"
    assert second_quality["nesz_processing_version"] == "calibration-v1"
    assert second_quality["nesz_db"] == pytest.approx(-22.0)

    # The weaker calibration row remains independently readable after the
    # stronger row wins both whole-run and time-scoped selection, rather than
    # being overwritten by a point cache.
    with ImagingReviewStore(product_dir) as store:
        stored_rows = store.query(
            """
            SELECT acquisition_id, start_s, end_s, ground_range_m, azimuth_m,
                   snr_db, cnr_db, scr_db, quality_json
            FROM imaging_point_observations
            ORDER BY acquisition_id
            """
        )
    assert len(stored_rows) == 2
    first_row, old_row = stored_rows
    assert first_row["acquisition_id"] == "spotlight_coastal_dwell_01"
    assert old_row["acquisition_id"] == "spotlight_coastal_dwell_02"
    assert old_row["start_s"] == pytest.approx(first_row["start_s"])
    assert old_row["end_s"] == pytest.approx(first_row["end_s"])
    assert old_row["ground_range_m"] == pytest.approx(first_row["ground_range_m"])
    assert old_row["azimuth_m"] == pytest.approx(first_row["azimuth_m"])
    assert old_row["snr_db"] == pytest.approx(15.0)
    assert old_row["cnr_db"] == pytest.approx(8.5)
    assert old_row["scr_db"] == pytest.approx(6.5)
    old_quality = json.loads(old_row["quality_json"])
    assert old_quality["nesz_table_id"] == "synthetic-nesz-b"
    assert old_quality["nesz_processing_version"] == "calibration-v2"
    assert old_quality["nesz_db"] == pytest.approx(-20.0)
    assert first_row["snr_db"] - old_row["snr_db"] == pytest.approx(2.0)


def test_directional_half_power_ground_axes_round_trip_from_retained_trajectory(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    """Opt-in ground cuts use retained ECEF geometry and survive review queries."""

    request = deepcopy(_request("spotlight"))
    request["analysis_id"] = "coastal_sar_directional_ground"
    (center_index, _), _ = _center_and_edge(request)
    request["grid"] = {"order": request["grid"]["order"], "cell_indices": [center_index]}
    request["points"] = [{"latitude_deg": 16.0, "longitude_deg": -95.0}]
    request["payload"].update(
        {
            "ground_resolution_convention": "directional_half_power",
            "resolution_criterion": "three_db_width",
            "processing_weight": "uniform",
        }
    )
    product_dir = tmp_path / "directional-ground"
    derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))

    result = query_imaging(
        str(product_dir),
        {
            "latitude_deg": 16.0,
            "longitude_deg": -95.0,
            "time_selector": "whole_run",
            "ranking_metric": "coarser_axis_m",
        },
    )
    assert result["status"] == "available"
    winner = result["winner"]
    assert winner is not None
    assert winner["ground_resolution_convention"] == "directional_half_power"
    assert winner["ground_resolution_disposition"] == "available"
    assert winner["ground_azimuth_m"] == pytest.approx(winner["azimuth_m"])
    assert winner["slant_azimuth_m"] == pytest.approx(
        json.loads(winner["quality_json"])["slant_azimuth_resolution_m"]
    )
    assert winner["range_projection_m"] == pytest.approx(
        json.loads(winner["quality_json"])["range_projection_resolution_m"]
    )
    quality = json.loads(winner["quality_json"])
    assert quality["ground_resolution_convention"] == "directional_half_power"
    assert quality["ground_resolution_provenance"]["source"] == "retained_trajectory_ecef"
    assert "sicd" not in json.dumps(quality["ground_resolution_provenance"]).lower()
    assert "grid" not in json.dumps(quality["ground_resolution_provenance"]).lower()
    row_provenance = json.loads(winner["provenance_json"])
    assert row_provenance["ground_resolution"]["provenance"]["source"] == "retained_trajectory_ecef"
    assert winner["coarser_axis_m"] == pytest.approx(
        max(winner["ground_range_m"], winner["ground_azimuth_m"])
    )

    ground_query = query_imaging(
        str(product_dir),
        {
            "latitude_deg": 16.0,
            "longitude_deg": -95.0,
            "time_selector": "whole_run",
            "ranking_metric": "ground_azimuth_resolution_m",
        },
    )
    assert ground_query["status"] == "available"
    assert ground_query["winner"]["observation_id"] == winner["observation_id"]

    with ImagingReviewStore(product_dir) as store:
        cell_row = store.query(
            "SELECT metric_json, extra_json FROM imaging_cell_observations "
            "WHERE disposition = 'qualifying' ORDER BY start_s LIMIT 1"
        )[0]
        cell_metrics = json.loads(cell_row["metric_json"])
        assert json.loads(cell_row["extra_json"])["ground_resolution_convention"] == "directional_half_power"
        for field in ("ground_azimuth_m", "slant_azimuth_m", "range_projection_m"):
            assert cell_metrics[field] > 0.0
        # Public review queries are SELECT-only; this schema discovery query
        # also proves the convention is a typed winner-row field, not only a
        # nested JSON convention.
        assert all(
            store.has_point_observation_column(column)
            for column in (
                "ground_azimuth_m",
                "slant_azimuth_m",
                "range_projection_m",
                "ground_resolution_convention",
            )
        )

    unsupported_request = deepcopy(request)
    unsupported_request["analysis_id"] = "coastal_sar_directional_ground_unavailable"
    unsupported_request["payload"].pop("resolution_criterion")
    unsupported_dir = tmp_path / "directional-ground-unavailable"
    derive_imaging(str(completed_coastal_run), unsupported_request, output_dir=str(unsupported_dir))
    unavailable = query_imaging(
        str(unsupported_dir),
        {
            "latitude_deg": 16.0,
            "longitude_deg": -95.0,
            "time_selector": "whole_run",
            "ranking_metric": "coarser_axis_m",
        },
    )
    assert unavailable["status"] == "unavailable"
    assert unavailable["winner"] is None
    with ImagingReviewStore(unsupported_dir) as store:
        row = store.query(
            "SELECT ground_resolution_convention, ground_resolution_disposition, "
            "ground_resolution_reason, ground_range_m, slant_azimuth_m "
            "FROM imaging_point_observations ORDER BY observation_id LIMIT 1"
        )[0]
    assert row["ground_resolution_convention"] == "directional_half_power"
    assert row["ground_resolution_disposition"] == "unavailable"
    assert "unsupported_half_power_resolution_criterion" in row["ground_resolution_reason"]
    assert row["ground_range_m"] is None
    assert row["slant_azimuth_m"] is not None


def test_directional_ground_response_honors_explicit_width_factors_once(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    """Explicit SAR width calibrations are passed through without re-broadening."""

    request = deepcopy(_request("spotlight"))
    request["analysis_id"] = "coastal_sar_directional_ground_calibrated"
    (center_index, _), _ = _center_and_edge(request)
    request["grid"] = {"order": request["grid"]["order"], "cell_indices": [center_index]}
    request["points"] = [{"latitude_deg": 16.0, "longitude_deg": -95.0}]
    request["payload"].update(
        {
            "ground_resolution_convention": "directional_half_power",
            "resolution_criterion": "three_db_width",
            "processing_weight": "uniform",
            "range_resolution_factor": 1.5,
            "azimuth_resolution_factor": 0.65,
        }
    )
    product_dir = tmp_path / "directional-ground-calibrated"
    derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    result = query_imaging(
        str(product_dir),
        {
            "latitude_deg": 16.0,
            "longitude_deg": -95.0,
            "time_selector": "whole_run",
            "ranking_metric": "coarser_axis_m",
        },
    )
    assert result["status"] == "available"
    winner = result["winner"]
    assert winner is not None
    quality = json.loads(winner["quality_json"])
    provenance = quality["ground_resolution_provenance"]
    assert quality["range_width_factor"] == pytest.approx(1.5)
    assert quality["azimuth_width_factor"] == pytest.approx(0.65)
    assert provenance["range_width_factor"] == pytest.approx(1.5)
    assert provenance["azimuth_width_factor"] == pytest.approx(0.65)

    expected = compute_sar_ground_response(
        convention="directional_half_power",
        row_axis_ecef=provenance["slant_range_axis_ecef"],
        col_axis_ecef=provenance["slant_azimuth_axis_ecef"],
        surface_normal_ecef=provenance["surface_normal_ecef"],
        slant_range_resolution_m=quality["slant_range_resolution_m"],
        slant_azimuth_resolution_m=quality["slant_azimuth_resolution_m"],
        processing_weight="uniform",
        resolution_criterion="three_db_width",
        range_width_factor=1.5,
        azimuth_width_factor=0.65,
        legacy_ground_range_resolution_m=quality["range_projection_resolution_m"],
    )
    assert expected.available
    assert winner["ground_range_m"] == pytest.approx(expected.ground_range_resolution_m)
    assert winner["ground_azimuth_m"] == pytest.approx(expected.ground_azimuth_resolution_m)
    assert winner["coarser_axis_m"] == pytest.approx(expected.coarser_resolution_m)


def test_coastal_temporal_convergence_from_dt2_to_dt4(
    completed_coastal_run: Path, completed_coastal_run_dt4: Path, tmp_path: Path
) -> None:
    request = _request("spotlight")
    _, center = _center_and_edge(request)[0]
    point_request = dict(request)
    point_request.pop("grid")
    point_request["points"] = [{"latitude_deg": center[0], "longitude_deg": center[1]}]
    fine_dir = tmp_path / "fine"
    coarse_dir = tmp_path / "coarse"
    derive_imaging(str(completed_coastal_run), point_request, output_dir=str(fine_dir))
    derive_imaging(str(completed_coastal_run_dt4), point_request, output_dir=str(coarse_dir))
    fine = _point_query(fine_dir, center, time_selector="whole_run")
    coarse = _point_query(coarse_dir, center, time_selector="whole_run")
    assert fine["status"] == "available"
    assert coarse["status"] == "available"
    assert math.isclose(
        fine["winner"]["coarser_axis_m"],
        coarse["winner"]["coarser_axis_m"],
        rel_tol=0.02,
        abs_tol=1.0e-6,
    )


def test_coastal_free_start_opportunity_derives_and_queries_literal_point(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    """The normal post-processor evaluates generated windows with the same store query."""
    request = _request("eo")
    # Keep this as a literal point on the retained coastal trajectory.  The
    # example grid is intentionally free to change resolution/order; an
    # opportunity regression should exercise the post-processor, not a grid
    # cell-index convention.
    center = _center_and_edge(request)[0][1]
    first = request["acquisitions"][0]
    last = request["acquisitions"][-1]
    request.update({
        "analysis_id": "coastal_eo_opportunity",
        "view_kind": "collection_opportunities",
        "opportunity_window_s": [float(first["start_s"]), float(last["end_s"])],
        "opportunity_cadence_s": 1.0,
        "max_windows_per_interval": 4,
        "points": [{"latitude_deg": center[0], "longitude_deg": center[1], "point_id": "coast"}],
    })
    request.pop("acquisitions")
    request.pop("grid")
    product_dir = tmp_path / "opportunity"
    derived = derive_imaging(str(completed_coastal_run), request, output_dir=str(product_dir))
    assert derived["manifest"]["counts"]["evaluated_points"] == 1
    queried = _point_query(
        product_dir, center, time_selector="whole_run", view_kind="collection_opportunities"
    )
    assert queried["status"] in {"available", "no_qualifying_observation", "unavailable"}
    assert queried["search"]["point"]["latitude_deg"] == pytest.approx(center[0])
    assert queried["search"]["searched_rows"] > 0
    assert queried["search"]["opportunity_search"]["status"] == "partial"
    assert queried["search"]["opportunity_search"]["partial"] is True
    assert queried["winner"] is not None
    assert queried["winner"]["view_kind"] == "collection_opportunities"


def test_portable_native_run_parent_and_direct_quality_products_agree(
    completed_coastal_run: Path, tmp_path: Path
) -> None:
    """Exercise the full native run -> parent -> quality map/point path."""
    point = {"latitude_deg": 16.0, "longitude_deg": -95.0, "altitude_km": 0.0}
    request = _request("spotlight")
    request.pop("grid")
    request["analysis_id"] = "portable_quality_parent"
    request["points"] = [dict(point)]
    request["acquisitions"] = [
        {"acquisition_id": "good1", "start_s": 84.0, "end_s": 90.0},
        {
            "acquisition_id": "bad",
            "start_s": 90.0,
            "end_s": 92.0,
            "sensitivity": {"kind": "constant", "nesz_db": 100.0},
            "payload": {"minimum_aperture_duration_s": 0.0, "minimum_aperture_angle_rad": 0.0},
        },
        {"acquisition_id": "good2", "start_s": 92.0, "end_s": 98.0},
    ]
    parent_product = tmp_path / "portable-parent"
    parent_receipt = derive_imaging(str(completed_coastal_run), request, output_dir=str(parent_product))
    assert parent_receipt["manifest"]["counts"]["point_observations"] == 3

    with sqlite3.connect(parent_product / "imaging_review.sqlite") as connection:
        observations = list(connection.execute(
            "SELECT acquisition_id, start_s, end_s, disposition, snr_db "
            "FROM imaging_point_observations ORDER BY start_s"
        ))
    assert [row[0] for row in observations] == ["good1", "bad", "good2"]
    assert observations[1][3] != "qualifying"
    assert observations[1][4] < 0.0

    # Bound the quality query to the actual complete support emitted by the
    # native parent. This makes the middle non-qualifying acquisition an
    # established, rather than unresolved, two-second gap.
    start_s, end_s = observations[0][1], observations[-1][2]
    quality_request = {
        "analysis_id": "portable_quality_parent_result",
        "thresholds": {"coarser_axis_m": 10.0, "snr_db": 0.0},
        "resolution_criterion": "ideal",
        "ground_resolution_convention": "range_projection",
        "start_s": start_s,
        "end_s": end_s,
        "cadence_s": 2.0,
        "tolerance_s": 1.0e-3,
        "max_evaluations": 100,
        "points": [dict(point)],
    }
    parent_quality = tmp_path / "portable-quality-parent"
    parent_quality_receipt = derive_imaging_intervals(
        completed_coastal_run,
        parent_product,
        quality_request,
        output_dir=parent_quality,
    )

    direct_quality = tmp_path / "portable-quality-direct"
    direct_request = {
        **{key: value for key, value in quality_request.items() if key != "points"},
        "analysis_id": "portable_quality_direct_result",
        "imaging_request": request,
    }
    direct_quality_receipt = derive_imaging_intervals(
        completed_coastal_run,
        None,
        direct_request,
        output_dir=direct_quality,
    )

    point_results = []
    map_results = []
    for product, receipt in ((parent_quality, parent_quality_receipt), (direct_quality, direct_quality_receipt)):
        point_response = query_imaging_intervals(
            product,
            latitude_deg=point["latitude_deg"],
            longitude_deg=point["longitude_deg"],
            altitude_km=point["altitude_km"],
        )
        map_response = query_imaging_intervals(product)
        assert point_response["status"] == "completed"
        assert map_response["status"] == "completed"
        target = point_response["target"]
        assert target["status"] == "complete"
        assert target["summary"]["maximum_gap_status"] == "established"
        assert target["summary"]["verified_max_gap_s"] == pytest.approx(2.0)
        maximum = target["result"]["maximum_gap"]
        assert maximum["duration_s"] == pytest.approx(2.0)
        assert maximum["before"]["end_s"] == pytest.approx(90.0)
        assert maximum["after"]["start_s"] == pytest.approx(92.0)
        assert maximum["before"]["end_witness"]["acquisition_id"] == "good1"
        assert maximum["after"]["start_witness"]["acquisition_id"] == "good2"
        assert len(map_response["targets"]) == 1
        assert map_response["targets"][0]["verified_max_gap_s"] == pytest.approx(
            target["summary"]["verified_max_gap_s"]
        )
        point_results.append(target["result"])
        map_results.append(map_response["targets"][0])
        assert receipt["manifest"]["source_database_sha256"] == parent_receipt["manifest"]["source_database_sha256"]

    assert [
        (item["start_s"], item["end_s"])
        for item in point_results[0]["qualifying_intervals"]
    ] == [
        (item["start_s"], item["end_s"])
        for item in point_results[1]["qualifying_intervals"]
    ]
    assert map_results[0]["point_lat_deg"] == pytest.approx(point["latitude_deg"])
    assert map_results[0]["point_lon_deg"] == pytest.approx(point["longitude_deg"])
