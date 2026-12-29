import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from sim.analysis.access_chains import Link, evaluate_chain, parse_chain
from sim.api import SimulationConfig, SimulationSession
from sim.review.__main__ import main as review_main
from sim.review.access_chains import _link_evidence, evaluate_completed_run
from sim.review.workspace import ReviewWorkspace


def _window(index, start, end, *, disposition="provider_refined"):
    return {
        "interval_index": index, "start_s": start, "end_s": end,
        "start_censored": start == 0, "end_censored": end == 60,
        "acquisition_disposition": "study_start_censored" if start == 0 else disposition,
        "loss_disposition": "study_end_censored" if end == 60 else disposition,
        "acquisition_reason": "below_threshold", "loss_reason": "below_threshold",
    }


def test_access_chain_blank_object_selector_preserves_station_exclusion():
    link = Link.from_scenario({
        "tx_object_id": "sat", "rx_object_id": "  ", "rx_ground_station_id": "site",
        "tx_terminal": {"terminal_id": "sat.tx"}, "rx_terminal": {"terminal_id": "site.rx"},
        "data_rate_bps": 1,
    })
    catalog = {"downlink": link}
    chain = parse_chain({
        "analysis_id": "service", "service_rate_bps": 1,
        "paths": [{"path_id": "direct", "links": ["downlink"]}],
    }, catalog, {})
    data = {"downlink": {
        "windows": [_window(0, 0, 60)],
        "samples": [{"time_s": t, "available": True, "margin_db": 1} for t in (0, 60)],
        "input_evidence_sha256": "fixture", "semantic_sha256": "fixture",
    }}
    result = evaluate_chain(chain, catalog, data, exclude_ground_stations=["site"])
    assert result["summary"]["lost_service_duration_s"] == 60
    assert result["service_windows"] == []
    assert result["ranked_samples"] == []


def test_access_chains_known_answer():
    imager, a, b = [("spacecraft", key) for key in ("imager", "a", "b")]
    denver, boulder = [("fixed_wgs84_site", key) for key in ("denver", "boulder")]
    catalog = {
        "imager_a": Link(imager, a, 1_000_000, "a.rx", "imager.tx"),
        "imager_b": Link(imager, b, 1_000_000, "b.rx", "imager.tx"),
        "a_denver": Link(a, denver, 1_000_000, "denver.rx", "a.tx"),
        "b_boulder": Link(b, boulder, 1_000_000, "boulder.rx", "b.tx"),
        "a_touch": Link(a, denver, 1_000_000, "denver.rx", "a.tx"),
    }
    spec = {
        "analysis_id": "live_downlink", "service_rate_bps": 1_000_000,
        "simultaneous_relays": ["a", "b"],
        "paths": [
            {"path_id": "a", "links": ["imager_a", "a_denver"]},
            {"path_id": "b", "links": ["imager_b", "b_boulder"]},
            {"path_id": "touch", "links": ["imager_a", "a_touch"]},
        ],
        "sensor_gate": {"coverage_analysis_id": "imaging", "cell_index": 8},
    }
    coverage = {"imaging": ("imager", 5)}
    chain = parse_chain(spec, catalog, coverage)
    times = [0, 10, 20, 25, 30, 31, 32, 38, 40, 45, 55, 60]
    data = {}
    for key, (start, stop) in {
        "imager_a": (10, 40), "a_denver": (25, 55), "imager_b": (30, 45),
        "b_boulder": (10, 60), "a_touch": (40, 60),
    }.items():
        data[key] = {
            "windows": [_window(0, start, stop)],
            "samples": [
                {"time_s": t, "available": start <= t < stop,
                 "margin_db": 5 if key.startswith("imager") else (4 if (key == "a_denver") == (t != 31) else 3)}
                for t in times
            ],
            "input_evidence_sha256": "fixture", "semantic_sha256": "fixture",
        }
    sensor = {
        "times_s": times,
        "available": [t < 32 or 38 <= t < 55 for t in times],
        "windows": [_window(0, 0, 32, disposition="sample_bounded"), _window(1, 38, 55)],
        "provenance": {"target_kind": "healpix_cell_center"},
    }
    result = evaluate_chain(chain, catalog, data, sensor=sensor)
    assert result["service_windows"] == [{"start_s": 25, "end_s": 32}, {"start_s": 38, "end_s": 45}]
    assert result["summary"]["available_duration_s"] == 14
    assert result["summary"]["redundant_duration_s"] == 4
    assert result["paths"][2]["windows"] == []
    assert result["paths"][0]["windows"][0]["end_evidence"] == [{
        "analysis_id": "sensor:imaging", "interval_index": 0, "censored": False,
        "disposition": "sample_bounded", "reason": "below_threshold",
    }]
    ranks = {row["time_s"]: row["path_id"] for row in result["ranked_samples"]}
    assert (ranks[30], ranks[31]) == ("a", "b")
    outage = evaluate_chain(chain, catalog, data, sensor=sensor, exclude_ground_stations=["denver"])
    assert outage["lost_service_segments"] == [{"start_s": 25, "end_s": 30, "path_ids": ["a"]}]
    assert outage["summary"]["lost_service_duration_s"] == 5
    assert outage["summary"]["available_duration_s"] == 9

    discovered_spec = {key: value for key, value in spec.items() if key != "paths"}
    discovered_spec["discover"] = {
        "source_object_id": "imager", "destination_ground_station_ids": ["denver", "boulder"], "max_hops": 2,
    }
    discovered = parse_chain(discovered_spec, catalog, coverage)
    assert {route.links for route in discovered.paths} == {route.links for route in chain.paths}
    with pytest.raises(ValueError, match="simultaneous relay"):
        parse_chain({**spec, "simultaneous_relays": ["a"]}, catalog, coverage)
    with pytest.raises(ValueError, match="below service_rate"):
        parse_chain({**spec, "service_rate_bps": 2_000_000}, catalog, coverage)
    with pytest.raises(ValueError, match="disconnected"):
        parse_chain({**spec, "paths": [{"path_id": "bad", "links": ["a_denver", "imager_a"]}]}, catalog, coverage)
    with pytest.raises(ValueError, match="same retained epochs"):
        altered = {**data, "imager_a": {**data["imager_a"], "samples": data["imager_a"]["samples"][1:]}}
        evaluate_chain(chain, catalog, altered, sensor=sensor)


@pytest.mark.parametrize("target", [{"latitude_deg": 90.0, "longitude_deg": 0.0}, {"cell_index": 1023}])
def test_access_chain_completed_run_replay(tmp_path, target):
    example = Path(__file__).resolve().parents[2] / "examples/configs/public_access_chains.yaml"
    config = yaml.safe_load(example.read_text())
    output = config["outputs"]
    output["output_dir"] = str(tmp_path / "scenario")
    section = output["orbital_analysis"]
    spec = section.pop("access_chains")[0]
    spec["sensor_gate"].pop("latitude_deg")
    spec["sensor_gate"].pop("longitude_deg")
    spec["sensor_gate"].update(target)
    spec["include_timeline"] = False
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    db = Path(output["output_dir"]) / "review/run.sqlite"
    digest = hashlib.sha256(db.read_bytes()).digest()
    _, from_review = evaluate_completed_run(db, spec)
    assert from_review["paths"]
    assert from_review["summary"]["available_duration_s"] > 0
    assert "access_chains" not in section
    assert hashlib.sha256(db.read_bytes()).digest() == digest
    if "latitude_deg" in target:
        derived = tmp_path / "outage"
        assert review_main([
            "access-chains", str(db), "--request-json", json.dumps({**spec, "include_timeline": True}),
            "--exclude-ground-station", "north_site", "--output-dir", str(derived),
        ]) == 0
        assert json.loads((derived / "access_chain.json").read_text())["summary"]["lost_service_duration_s"] > 0
        assert (derived / "access_chain_review.html").is_file()
        assert (derived / "access_chain_timeline.quality.json").is_file()
    section["access_chains"] = [spec]
    output["output_dir"] = str(tmp_path / "with_chain")
    result = SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    stored = json.loads(Path(result.artifacts["orbital_analysis"]["access_chains"][0]["evidence_json"]).read_text())
    from_review.pop("source_run")
    assert stored == json.loads(json.dumps(from_review))
    with ReviewWorkspace.open(output["output_dir"]) as workspace:
        assert workspace.query("SELECT available_duration_s FROM access_chain_summary").rows == [{
            "available_duration_s": stored["summary"]["available_duration_s"]
        }]
        assert workspace.query("SELECT * FROM access_chain_windows").row_count

    # A provider can retain a zero-duration interval when availability is first
    # acquired at the final retained sample.  Replay must preserve that boundary
    # evidence and let interval composition discard its empty service duration.
    with sqlite3.connect(db) as connection:
        summary_json, = connection.execute(
            "SELECT summary_json FROM link_summary WHERE analysis_id = ?",
            ("relay_a_to_north",),
        ).fetchone()
        horizon_end = json.loads(summary_json)["horizon_end_s"]
        connection.execute(
            "UPDATE link_windows SET start_s = ?, end_s = ?, duration_s = 0.0, "
            "start_censored = 0, end_censored = 1, "
            "acquisition_disposition = 'sample_bounded', loss_disposition = 'study_end_censored' "
            "WHERE analysis_id = ? AND interval_index = 0",
            (horizon_end, horizon_end, "relay_a_to_north"),
        )
        connection.commit()
    with ReviewWorkspace.open(db) as workspace:
        record, = workspace.query(
            "SELECT * FROM link_summary WHERE analysis_id = ?",
            ("relay_a_to_north",),
        ).rows
        evidence = _link_evidence(workspace, "relay_a_to_north", record, 13)
        assert evidence["windows"][0]["start_s"] == horizon_end
        assert evidence["windows"][0]["end_s"] == horizon_end
    _, boundary_replay = evaluate_completed_run(db, spec)
    assert boundary_replay["paths"]

    # A review summary is part of the replay identity.  A stale count must not
    # be silently paired with an otherwise complete sample ledger.
    with sqlite3.connect(db) as connection:
        summary_json, = connection.execute(
            "SELECT summary_json FROM link_summary WHERE analysis_id = ?",
            ("imager_to_relay_a",),
        ).fetchone()
        summary = json.loads(summary_json)
        summary["sample_count"] += 1
        connection.execute(
            "UPDATE link_summary SET summary_json = ? WHERE analysis_id = ?",
            (json.dumps(summary, sort_keys=True, separators=(",", ":")), "imager_to_relay_a"),
        )
        connection.commit()
    with pytest.raises(ValueError, match="incomplete window evidence"):
        evaluate_completed_run(db, spec)


def test_access_chain_review_store_binds_each_alternate_path(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/configs/public_access_chains.yaml"
    config = yaml.safe_load(example.read_text())
    config["outputs"]["output_dir"] = str(tmp_path / "scenario")
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    db = Path(config["outputs"]["output_dir"]) / "review/run.sqlite"
    with sqlite3.connect(db) as connection:
        summary = connection.execute(
            "SELECT source_object_id, participant_object_ids_json FROM access_chain_summary "
            "WHERE analysis_id = 'live_downlink'"
        ).fetchone()
        assert summary == ("satellite_a", '["satellite_a","satellite_b","satellite_c"]')
        path_participants = {
            path_id: json.loads(participants)
            for path_id, participants in connection.execute(
                "SELECT path_id, participant_object_ids_json FROM access_chain_windows "
                "WHERE analysis_id = 'live_downlink'"
            )
        }
        assert {tuple(value) for value in path_participants.values()} == {
            ("satellite_a", "satellite_b"), ("satellite_a", "satellite_c"),
        }


def test_access_chain_replay_rejects_mismatched_link_identity(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/configs/public_access_chains.yaml"
    config = yaml.safe_load(example.read_text())
    config["outputs"]["output_dir"] = str(tmp_path / "scenario")
    section = config["outputs"]["orbital_analysis"]
    spec = section.pop("access_chains")[0]
    spec.pop("sensor_gate")
    section["directed_links"][0]["link_id"] = "physical_link"
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    db = tmp_path / "scenario" / "review" / "run.sqlite"
    evaluate_completed_run(db, spec)
    with sqlite3.connect(db) as connection:
        summary_json, = connection.execute(
            "SELECT summary_json FROM link_summary WHERE analysis_id = 'imager_to_relay_a'"
        ).fetchone()
        for field in ("tx_terminal_id", "rx_terminal_id", "rx_asset_id", "link_id"):
            summary = json.loads(summary_json)
            if field == "link_id":
                summary[field] = "other_link"
            else:
                summary["direction"][field] = "other"
            connection.execute(
                "UPDATE link_summary SET summary_json = ? WHERE analysis_id = 'imager_to_relay_a'",
                (json.dumps(summary),),
            )
            connection.commit()
            with pytest.raises(ValueError, match="link identity"):
                evaluate_completed_run(db, spec)


def _shared_access_legs():
    source, relay = ("spacecraft", "src"), ("spacecraft", "relay")
    catalog = {
        "sr": Link(source, relay, 1.0, "relay.rx", "src.tx"),
        "re": Link(relay, ("fixed_wgs84_site", "east"), 1.0, "east.rx", "relay.tx"),
        "rw": Link(relay, ("fixed_wgs84_site", "west"), 1.0, "west.rx", "relay.tx"),
    }
    chain = parse_chain({
        "analysis_id": "downlink", "service_rate_bps": 1.0, "simultaneous_relays": ["relay"],
        "paths": [{"path_id": "west", "links": ["sr", "rw"]},
                  {"path_id": "east", "links": ["sr", "re"]}],
    }, catalog, {})
    return chain, catalog


def test_shared_access_legs_preserve_rank_order_and_sample_errors():
    chain, catalog = _shared_access_legs()
    flags = {"sr": [False, True, True], "re": [0, 0, 1], "rw": [True, True, True]}
    starts = {"sr": 30, "re": 60, "rw": 0}
    data = {
        key: {
            "samples": [{"time_s": i * 30, "available": flag, "margin_db": 3.0}
                        for i, flag in enumerate(values)],
            "windows": [_window(0, starts[key], 60)],
            "input_evidence_sha256": key, "semantic_sha256": key,
        }
        for key, values in flags.items()
    }
    # A zero-duration last interval still contributes a sample. Ties use ID.
    data["re"]["samples"][1]["margin_db"] = None
    expected = [
        {"time_s": 30, "path_id": "west", "weakest_leg_margin_db": 3.0},
        {"time_s": 60, "path_id": "east", "weakest_leg_margin_db": 3.0},
    ]
    assert evaluate_chain(chain, catalog, data)["ranked_samples"] == expected
    assert evaluate_chain(chain, catalog, data, exclude_ground_stations=["west"])["ranked_samples"] == expected[1:]

    data["sr"]["samples"][0]["available"] = True
    assert evaluate_chain(chain, catalog, data)["ranked_samples"][0]["time_s"] == 0
    data["sr"]["samples"][0]["available"] = False

    # Malformed rows retain scalar short-circuit behavior and error precedence.
    del data["re"]["samples"][0]["available"]
    assert evaluate_chain(chain, catalog, data)["ranked_samples"] == expected
    data["sr"]["samples"][0]["available"] = True
    with pytest.raises(KeyError, match="available"):
        evaluate_chain(chain, catalog, data)
    data["sr"]["samples"][0]["available"] = False
    data["re"]["samples"][1]["available"] = 1
    with pytest.raises(ValueError, match="finite RF margin"):
        evaluate_chain(chain, catalog, data)


def test_shared_legs_custom_sample_behavior_stays_in_scalar_order():
    chain, catalog = _shared_access_legs()
    data = {
        key: {
            "samples": [{"time_s": i, "available": True, "margin_db": 2.0} for i in range(2)],
            "windows": [], "input_evidence_sha256": key, "semantic_sha256": key,
        }
        for key in catalog
    }

    class Margin(float):
        def __lt__(self, other):
            data["sr"]["samples"][1]["available"] = False
            return super().__lt__(other)

    class Available:
        def __bool__(self):
            raise StopIteration("unavailable")

    data["re"]["samples"][0]["margin_db"] = Margin(1.0)
    result = evaluate_chain(chain, catalog, data)
    assert [row["time_s"] for row in result["ranked_samples"]] == [0]

    data["re"]["samples"][0]["margin_db"] = 1.0
    data["sr"]["samples"][0]["available"] = Available()
    with pytest.raises(StopIteration, match="unavailable"):
        evaluate_chain(chain, catalog, data)
