from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from sim.data_io.api import convert, export_review
from sim.data_io.catalog import read_catalog
from sim.data_io.cli import main
from sim.data_io.contracts import DataIOError
from sim.data_io.materialize import materialize_scenario
from sim.data_io.products import opm_from_trajectory, tdm_from_measurements, trajectory_from_state_product
from sim.data_io.review import read_review, select_review_sample
from sim.data_io.tables import export_review_table
from sim.data_io.time import parse_time
from sim.tests.data_io_helpers import make_review

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "format",
    [
        "oem-kvn",
        "oem-xml",
        "opm-kvn",
        "opm-xml",
        "trajectory-json",
        "trajectory-csv",
        "trajectory-parquet",
        "stk-ephemeris",
        "aem-kvn",
        "apm-kvn",
        "stk-attitude",
        "czml",
    ],
)
def test_exports_read_saved_evidence_without_modifying_it(tmp_path, format):
    if format.endswith("parquet"):
        pytest.importorskip("pyarrow")
    run = make_review(tmp_path / "run")
    db = run / "review/run.sqlite"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    options = {"sample_index": 1}
    if format == "czml":
        options["target_frame"] = "GCRF"
    result = export_review(run, tmp_path / "output", format=format, options=options)
    assert result["source"]["source_run_id"] == "io-test-run"
    assert result["simulation_executed"] is False
    assert result["output"]["sha256"] == hashlib.sha256((tmp_path / "output").read_bytes()).hexdigest()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    ("default", "override", "achieved"),
    [("general", "", False), ("special", "general", False), ("general", "special", True)],
)
def test_review_does_not_export_static_ogp_attitude(tmp_path, default, override, achieved):
    from sim.data_io.objects import export_object

    run = make_review(tmp_path / "run", frame="ECI")
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        config = json.loads(conn.execute("SELECT config_json FROM run_metadata").fetchone()[0])
        config["simulator"]["dynamics"]["orbit"] = {"propagation_method": default}
        config["objects"] = {"SAT": {"propagation_method": override}}
        raw = json.dumps(config, sort_keys=True)
        conn.execute(
            "UPDATE run_metadata SET config_json=?, config_sha256=?",
            (raw, hashlib.sha256(raw.encode()).hexdigest()),
        )
        conn.execute("INSERT INTO time_samples SELECT sample_index, time_s FROM object_state")

    assert read_review(run).trajectory.states.shape == (3, 6)
    output = tmp_path / "attitude.aem"
    if achieved:
        export_review(run, output, format="aem-kvn")
        assert output.is_file()
    else:
        with pytest.raises(DataIOError, match="OGP"):
            export_review(run, output, format="aem-kvn")
        assert not output.exists()

    power = tmp_path / "power.json"
    export_object(run, power, format="power-history", object_id="SAT")
    history = json.loads(power.read_text())
    assert history["attitude_source_kind"] == ("achieved" if achieved else "not_required")
    assert len(history["samples"]) == 3
    assert all((sample["attitude_quat_bn"] is not None) == achieved for sample in history["samples"])


def test_review_covariance_and_exact_selection_preserve_cross_terms(tmp_path):
    run = make_review(tmp_path / "run", covariance=True)
    selection = read_review(run, start_s=30, stop_s=60)
    assert selection.receipt["sample_indices"] == [1, 2]
    assert selection.trajectory.covariances[0, 0, 3] == 2e-7
    assert not any(row["calibrated"] for row in selection.receipt["covariance_dispositions"])
    message = opm_from_trajectory(selection.trajectory, sample_index=1)
    assert message.covariance.matrix[0][3] == 2e-7


def test_exact_review_export_aligns_covariance_within_the_clock_tolerance(tmp_path):
    run = make_review(tmp_path / "run", times=[0.0, 1.0, 2.0], covariance=True)
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("UPDATE object_state_covariance SET time_s = 1.0000000005 WHERE sample_index = 1")

    output = tmp_path / "state.opm"
    export_review(run, output, format="opm-kvn", sample_index=1)
    assert "COV_REF_FRAME" in output.read_text()


def test_review_exports_use_si_elapsed_time_across_a_utc_leap(tmp_path):
    run = make_review(tmp_path / "run", times=[86399, 86401, 86403], initial_jd_utc=2457753.5)
    history = read_review(run, include_attitude=True)
    assert history.trajectory.times_s.tolist() == [86399, 86402, 86404]
    assert history.attitude.times_s.tolist() == history.trajectory.times_s.tolist()
    for format in ("opm-kvn", "apm-kvn"):
        output = tmp_path / format
        export_review(run, output, format=format, sample_index=1)
        assert "EPOCH = 2017-01-01T00:00:01" in output.read_text().splitlines()


def test_narrow_review_interval_retrieves_only_selected_covariances(tmp_path):
    run = make_review(tmp_path / "run", times=list(range(14_000)), covariance=True)
    selection = read_review(run, start_s=30, stop_s=30)
    assert selection.receipt["sample_indices"] == [30]
    assert selection.receipt["covariance_sample_indices"] == [30]
    assert selection.trajectory.covariance_times_s.tolist() == [30.0]

    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("UPDATE object_state_covariance SET time_s = 31 WHERE sample_index = 30")
    with pytest.raises(DataIOError, match="Covariance and state sample epochs disagree"):
        read_review(run, start_s=30, stop_s=30)

    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("DELETE FROM object_state_covariance WHERE sample_index = 30")
    selection = read_review(run, start_s=30, stop_s=30)
    assert selection.receipt["covariance_sample_indices"] == []
    assert selection.trajectory.covariances is None


def test_review_range_compares_numeric_bounds_in_api(tmp_path):
    run = make_review(tmp_path / "run", times=[0, 9, 10, 11])
    selected = read_review(run, start_s="9", stop_s="10")
    assert selected.receipt["sample_indices"] == [1, 2]


@pytest.mark.parametrize("selector", [{"sample_index": 1}, {"options": {"sample_index": 1}}])
def test_exact_review_sample_keeps_only_its_covariance_and_disposition(tmp_path, selector):
    run = make_review(tmp_path / "run", times=[0.0, 5e-10, 1.0], covariance=True)
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute(
            "UPDATE object_state_covariance SET calibrated=1, calibration_scope='sample-1' WHERE sample_index=1"
        )
        conn.execute("DELETE FROM object_state_covariance WHERE sample_index=2")

    history = read_review(run)
    selected = select_review_sample(history, sample_index=1)
    assert selected.receipt["sample_indices"] == [1]
    assert selected.receipt["covariance_sample_indices"] == [1]
    assert selected.receipt["covariance_dispositions"] == [{"calibrated": True, "scope": "sample-1"}]
    assert selected.trajectory.covariance_times_s.tolist() == [5e-10]
    assert selected.trajectory.metadata["review"] == selected.receipt
    exported = export_review(run, tmp_path / "selected.json", format="trajectory-json", **selector)
    assert exported["source"] == selected.receipt

    final = select_review_sample(history, final=True)
    assert final.receipt["sample_indices"] == [2]
    assert final.receipt["covariance_sample_indices"] == []
    assert final.receipt["covariance_dispositions"] == []
    assert final.trajectory.covariances is None


@pytest.mark.parametrize("fault", ["hash", "epoch", "frame", "order", "nan"])
def test_review_fails_closed_on_invalid_source_semantics(tmp_path, fault):
    run = make_review(tmp_path / "run")
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        if fault == "hash":
            conn.execute("UPDATE run_metadata SET config_sha256='changed'")
        elif fault == "epoch":
            raw = "{}"
            conn.execute(
                "UPDATE run_metadata SET config_json=?, config_sha256=?",
                (raw, hashlib.sha256(raw.encode()).hexdigest()),
            )
        elif fault == "frame":
            conn.execute("UPDATE object_state_frame SET state_frame='cr3bp_rotating'")
        elif fault == "order":
            conn.execute("UPDATE object_state SET time_s=0 WHERE sample_index=1")
        else:
            conn.execute("UPDATE object_state SET pos_x_eci_km=NULL WHERE sample_index=1")
    with pytest.raises((DataIOError, TypeError, ValueError)):
        read_review(run)


def test_ambiguous_object_selection_is_never_silently_first(tmp_path):
    run = make_review(tmp_path / "run")
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("INSERT INTO object_state (sample_index,time_s,object_id) VALUES (0,0,'OTHER')")
    with pytest.raises(DataIOError, match="Explicit object"):
        read_review(run)
    assert read_review(run, object_id="SAT").trajectory.object_id == "SAT"


@pytest.mark.parametrize("format", ["csv", "json", "parquet"])
def test_review_table_exports_accessible_to_other_tools_with_provenance(tmp_path, format):
    if format == "parquet":
        pytest.importorskip("pyarrow")
    run = make_review(tmp_path / "run")
    query = "SELECT time_s, object_id, pos_x_eci_km FROM object_state ORDER BY time_s"
    result = export_review_table(run, tmp_path / "table", query=query, format=format)
    assert result["row_count"] == 3
    assert result["query"] == query
    with pytest.raises(DataIOError, match="truncated"):
        export_review_table(run, tmp_path / "short", query=query, max_rows=1)


def test_export_table_uses_review_read_only_query_enforcement(tmp_path):
    run = make_review(tmp_path / "run")
    with pytest.raises(ValueError):
        export_review_table(run, tmp_path / "unsafe", query="DELETE FROM object_state")
    assert not (tmp_path / "unsafe").exists()


def test_catalog_materialization_validates_native_mean_elements_without_simulating(tmp_path):
    record = read_catalog(ROOT / "sim/interchange/examples/oel_sgp4_mean_elements_v3.omm", format="omm-kvn")[0]
    result = materialize_scenario(
        [record],
        tmp_path / "scenario.yaml",
        scenario_name="io_materialization",
        output_dir=tmp_path / "simulation",
        duration_s=60,
        step_s=10,
        start_epoch=parse_time("2024-01-01T00:00:00"),
    )
    assert result["validation"]["ok"]
    assert result["simulation_executed"] is False
    assert "ogp_mean_elements:" in (tmp_path / "scenario.yaml").read_text()
    assert not (tmp_path / "simulation").exists()


def test_review_state_can_seed_a_separate_validated_onp_study(tmp_path):
    run = make_review(tmp_path / "run")
    result = materialize_scenario(
        read_review(run).trajectory,
        tmp_path / "scenario.yaml",
        scenario_name="io_onp",
        output_dir=tmp_path / "new-run",
        duration_s=60,
        step_s=10,
    )
    assert result["validation"]["ok"]
    assert not (tmp_path / "new-run").exists()


def test_cli_exposes_the_same_separate_operations(tmp_path, capsys):
    assert main(["formats"]) == 0
    assert "export-review" in json.loads(capsys.readouterr().out)["operations"]
    run = make_review(tmp_path / "run")
    assert main(["export-review", str(run), str(tmp_path / "orbit.oem"), "--format", "oem-kvn"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["simulation_executed"] is False
    assert main(["export-review", str(run), str(tmp_path / "orbit.oem"), "--format", "oem-kvn"]) == 2
    assert "Refusing" in capsys.readouterr().err


@pytest.mark.parametrize("format", ["opm-kvn", "apm-kvn"])
def test_cli_sample_export_receipt_matches_epoch_and_covariance(tmp_path, capsys, format):
    run = make_review(tmp_path / "run", covariance=True)
    output = tmp_path / "sample.txt"
    assert main(
        ["export-review", str(run), str(output), "--format", format, "--start-s", "30", "--sample-index", "1"]
    ) == 0
    result = json.loads(capsys.readouterr().out)
    assert "EPOCH = 2024-01-01T00:01:00" in output.read_text().splitlines()
    assert result["source"]["selected_row_index"] == 1
    assert result["source"]["sample_indices"] == [2]
    assert result["source"]["covariance_sample_indices"] == [2]
    assert result["input_metadata"]["review"] == result["source"]
    assert result["options"]["sample_index"] == 1
    if format == "opm-kvn":
        assert result["sample_index"] == 1


def test_opm_from_completed_run_product_preserves_the_selected_mass(tmp_path):
    from sim.handoff import export_completed_run_state

    run = make_review(tmp_path / "run")
    with sqlite3.connect(run / "review/run.sqlite") as db:
        config = json.loads(db.execute("SELECT config_json FROM run_metadata").fetchone()[0])
        config["objects"] = {"SAT": {"kind": "satellite", "role": "target", "specs": {"mass_kg": 120.0}}}
        text = json.dumps(config, sort_keys=True)
        db.execute(
            "UPDATE run_metadata SET config_json=?, config_sha256=?, review_schema_version='1'",
            (text, hashlib.sha256(text.encode()).hexdigest()),
        )
    path = tmp_path / "state.json"
    export_completed_run_state(run, output_path=path, object_id="SAT")
    trajectory = trajectory_from_state_product(path)
    assert trajectory.metadata["object_specs"]["mass_kg"] == 120.0
    assert trajectory.metadata["resource_state"]["mass_kg"] == 100.0
    assert float(opm_from_trajectory(trajectory, sample_index=0).physical["MASS"]) == 100.0


def test_state_product_exports_preserve_product_quality_without_reexecution(tmp_path):
    product = ROOT / "sim/interchange/examples/state_estimate_accepted_current.json"
    trajectory = trajectory_from_state_product(product)
    assert trajectory.metadata["quality"]["disposition"] == "accepted"
    result = convert(
        product,
        tmp_path / "state.opm",
        input_format="oel-state-product",
        output_format="opm-kvn",
        options={"sample_index": 0},
    )
    assert result["simulation_executed"] is False


def test_synthetic_measurements_serialize_with_explicit_reduction_semantics():
    rows = [
        {
            "epoch_utc": "2024-01-01T00:00:00",
            "observable": keyword,
            "value": value,
            "measurement_semantics": "reduced_geometric",
        }
        for keyword, value in (("ANGLE_1", 20), ("ANGLE_2", 30), ("RANGE", 100))
    ]
    message = tdm_from_measurements(rows, station_id="SITE", object_id="SAT")
    assert len(message.segments[0].observations) == 3
    rows[0]["measurement_semantics"] = "raw"
    with pytest.raises(DataIOError, match="reduced-geometric"):
        tdm_from_measurements(rows, station_id="SITE", object_id="SAT")


@pytest.mark.parametrize("format", ["csv", "json", "parquet"])
def test_export_table_column_precision(tmp_path, format):
    if format == "parquet":
        pq = pytest.importorskip("pyarrow.parquet")
    run = make_review(tmp_path / "source")
    output = tmp_path / ("compact." + format)
    sql = "SELECT 1.15 AS exact, -0.009 AS small, 1.234567890123 AS full, NULL AS missing"
    args = ["export-table", str(run), str(output), "--query", sql, "--format", format,
            "--column-decimal-places", "exact=2", "--column-decimal-places", "small=2"]
    assert main(args) == 0
    receipt = json.loads(output.with_name(output.name + ".receipt.json").read_text())
    assert receipt["precision"] == {
        "mode": "truncate_toward_zero", "column_decimal_places": {"small": 2, "exact": 2},
    }
    expected = [{"exact": 1.15, "small": 0.0, "full": 1.234567890123, "missing": None}]
    if format == "json":
        payload = json.loads(output.read_text())
        assert payload["rows"] == expected
        assert payload["precision"] == receipt["precision"]
    elif format == "parquet":
        table = pq.read_table(output)
        assert table.to_pylist() == expected
        assert json.loads(table.schema.metadata[b"oel.review-table"])["precision"] == receipt["precision"]
    else:
        assert output.read_text().splitlines()[1] == r"1.15,0.0,1.234567890123,\N"


def test_export_table_precision_rejects_invalid_requests_even_on_empty_results(tmp_path):
    run = make_review(tmp_path / "source")
    for args in [{"column_decimal_places": {"typo": 2}}, {"decimal_places": -1},
                 {"column_decimal_places": {"x": True}}, {"decimal_places": 325}]:
        with pytest.raises(ValueError, match="precision override column|Decimal places"):
            export_review_table(run, tmp_path / "output", query="SELECT 1.0 AS x WHERE 0", **args)
        assert not (tmp_path / "output").exists()


def test_single_sample_cannot_be_published_as_power_history(tmp_path):
    from sim.data_io.objects import export_object

    run = make_review(tmp_path / "run", times=[0.0])
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("INSERT INTO time_samples SELECT sample_index, time_s FROM object_state")
    output = tmp_path / "power.json"
    with pytest.raises(DataIOError, match="History samples must contain between 2 and"):
        export_object(run, output, format="power-history", object_id="SAT")
    assert not output.exists()
