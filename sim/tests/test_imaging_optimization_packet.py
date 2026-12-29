"""Native evidence publication, time queries, and recovery at the ranking boundary."""

import hashlib
import json
import math
import sqlite3

import pytest

from sim.imaging import constellation_optimization as optimizer
from sim.imaging.optimization_evidence import read_window, write_score
from sim.tests.test_imaging_constellation_search_oracle import _install_member_loader, _problem


def test_window_store_distinguishes_closed_endpoint_from_both_open_neighbours(tmp_path):
    path = tmp_path / "score.sqlite"
    windows = [
        {"window_start_end_s": bounds, "lower_fraction": lower, "upper_fraction": 1.0}
        for bounds, lower in [([1, 1], 0.5), ([1, 2], 0), ([2, 2], 1), ([2, 3], 0.25), ([3, 3], 0.5)]
    ]
    record = write_score(path, {"cells": [], "windows": windows})
    for start, expected in [(math.nextafter(2, 1), 0), (2, 1), (math.nextafter(2, 3), 0.25)]:
        assert read_window(path, record, start)["lower_fraction"] == expected
    assert read_window(path, record, 0) is None


def test_retry_after_ranking_failure_and_sqlite_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(optimizer, "require_pro_feature", lambda _: None)
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    source = tmp_path / "problem.json"
    output = tmp_path / "out"
    source.write_text(json.dumps(payload))
    rank = optimizer.rank_candidates

    def interrupt(*args):
        raise RuntimeError("interrupted during ranking")

    monkeypatch.setattr(optimizer, "rank_candidates", interrupt)
    with pytest.raises(RuntimeError, match="during ranking"):
        optimizer.run(source, output)
    assert not output.exists()
    monkeypatch.setattr(optimizer, "rank_candidates", rank)
    result = optimizer.run(source, output, resume=True)
    assert optimizer.replay(output)["result_semantic_sha256"] == result["result_semantic_sha256"]
    winner = result["recommended_design_id"]
    window = optimizer.query_window(output, 0, winner)["window"]
    assert window["status"] == "pass"
    assert optimizer.query_window(output, -1, winner)["status"] == "outside_start_domain"
    index = json.loads((output / "map_index.json").read_text())
    path = output / "maps" / index[winner]["filename"]
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM cells")
    with pytest.raises(ValueError, match="receipt"):
        optimizer.query(output, winner)


def test_replay_rejects_a_summary_forgery_with_an_updated_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(optimizer, "require_pro_feature", lambda _: None)
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    source = tmp_path / "problem.json"
    output = tmp_path / "out"
    source.write_text(json.dumps(payload))
    optimizer.run(source, output)

    summary_path = output / "imaging_constellation_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["service"]["window_s"] = 1.0
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest_path = output / "imaging_constellation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data = summary_path.read_bytes()
    manifest["artifacts"]["imaging_constellation_summary.json"] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="scientific decision"):
        optimizer.replay(output)


@pytest.mark.parametrize("nested", [False, True])
def test_coupled_member_evidence_is_scoped_to_each_evaluated_fleet(tmp_path, monkeypatch, nested):
    monkeypatch.setattr(optimizer, "require_pro_feature", lambda _: None)
    payload, members = _problem(tmp_path)
    payload["propagation"] = {"mode": "onp"}
    controls = payload["propagation"] if nested else payload
    controls["execution"] = {"coupled": True}
    payload["design_space"] = {"designs": [{"design_id": "alone", "members": ["A"]},
                                         {"design_id": "coupled", "members": ["A", "B"]}]}
    observed = []

    def member_run(problem, specs, base, cache):
        import copy

        assert len(specs) == 1
        design = specs[0]
        observed.append(design["design_id"])
        records = {m: copy.deepcopy(members[m]) for m in design["member_ids"]}
        if design["design_id"] == "coupled":
            # Member A's observations change with membership in this joint scenario.
            records["A"]["cells"][0]["qualified"].extend(records["B"]["cells"][0]["qualified"])
            records["B"]["cells"][0]["qualified"] = []
        return records, {}, optimizer.validate_member_compatibility(list(records.values()))

    monkeypatch.setattr(optimizer, "_prepare", member_run)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload))
    result = optimizer.run(problem_path, tmp_path / "coupled-result")
    assert result["recommended_design_id"] == "coupled"
    assert result["minimum_count"] == 2
    assert len(result["member_scientific_sha256"]) == 3
    assert {"alone", "coupled"} == set(observed)
