from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest


def _member(member_id: str, completions: list[float], *, unknown: list[tuple[float, float]] | None = None) -> dict[str, object]:
    """Small immutable member fixture used as an independent score oracle."""

    return {
        "member_id": member_id,
        "epoch": 2451545.0,
        "start_s": 0.0,
        "end_s": 86400.0,
        "semantics": "independent_opportunity",
        "grid": {"kind": "literal", "weight_source": "uniform"},
        "gate": {"mode": "sar_stripmap", "resolution_max_m": 1.0, "snr_min_db": 10.0},
        "cells": [
            {
                "id": "cell-0",
                "latitude_deg": 0.0,
                "longitude_deg": 0.0,
                "weight": 1.0,
                "qualified": [
                    {"start_s": value, "end_s": value, "observation_id": f"{member_id}-{value:g}"}
                    for value in completions
                ],
                "unknown": [
                    {"start_s": start, "end_s": end, "reason": "trajectory_gap"}
                    for start, end in (unknown or [])
                ],
            }
        ],
    }


def _problem(tmp_path: Path, *, required_fraction: float = 1.0) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    members = {
        "A": _member("A", [0.0, 28800.0, 57600.0, 86400.0]),
        "B": _member("B", [14400.0, 43200.0, 72000.0]),
        "C": _member("C", [0.0, 28800.0, 57600.0, 86400.0]),
    }
    paths: dict[str, str] = {}
    for member_id in members:
        path = tmp_path / f"{member_id}.quality.json"
        path.write_text(json.dumps({"member_id": member_id}), encoding="utf-8")
        paths[member_id] = str(path)
    payload: dict[str, object] = {
        "schema_version": "oel.imaging_constellation_optimization.v1",
        "analysis_id": "oracle-small-catalog",
        "members": paths,
        # Fixed design descriptors are separate from the product paths.  This
        # keeps the problem contract explicit: the optimizer reads immutable
        # products, while design expansion only enumerates member IDs.
        "design_space": {
            "designs": [
                {"design_id": "A", "member_ids": ["A"]},
                {"design_id": "B", "member_ids": ["B"]},
                {"design_id": "C", "member_ids": ["C"]},
                {"design_id": "A+B", "member_ids": ["A", "B"]},
                {"design_id": "A+C", "member_ids": ["A", "C"]},
                {"design_id": "B+C", "member_ids": ["B", "C"]},
                {"design_id": "A+B+C", "member_ids": ["A", "B", "C"]},
            ]
        },
        "service": {"window_s": 21600.0, "required_fraction": required_fraction, "selector": "same_cells"},
        "search": {"method": "exhaustive", "seed": 17, "max_generated_candidates": 7, "max_evaluations": 7},
        "cost_model": {"fixed_cost": 0.0, "satellite_unit_cost": 1.0, "pattern_costs": {}},
    }
    return payload, members


@pytest.fixture
def optimizer(monkeypatch: pytest.MonkeyPatch):
    from sim.imaging import constellation_optimization as module

    monkeypatch.setattr(module, "require_pro_feature", lambda _feature: None)
    return module


def _install_member_loader(monkeypatch: pytest.MonkeyPatch, module, members: dict[str, dict[str, object]]) -> None:
    def fake_loader(_path, *, member_id):
        return copy.deepcopy(members[member_id])

    monkeypatch.setattr(module, "load_member", fake_loader)


def _independent_gap(completions: list[float], *, start: float = 0.0, end: float = 86400.0) -> float:
    ordered = sorted(set(completions))
    return max((right - left for left, right in zip(ordered, ordered[1:])), default=end - start)


def test_exhaustive_catalog_matches_independent_subset_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)

    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    result = optimizer.run(problem_path, tmp_path / "evidence")

    expected_status = {
        "A": "fail",
        "B": "fail",
        "C": "fail",
        "A+B": "pass",
        "A+C": "fail",
        "B+C": "pass",
        "A+B+C": "pass",
    }
    assert {row["id"]: row["status"] for row in result["candidates"]} == expected_status
    assert result["recommended_design_id"] == "A+B"
    assert result["minimum_proven"] is True
    assert result["minimum_count"] == 2
    assert result["tied_design_ids"] == ["A+B", "B+C"]

    # Independent Pareto oracle.  The production ranking orders by count,
    # cost, service fraction, then gap, so a row dominates another only when
    # it is no worse in every dimension and strictly better in one.
    def dominates(left: dict[str, object], right: dict[str, object]) -> bool:
        left_key = (left["count"], left["cost"], -left["lower_fraction"], left["worst_gap_s"])
        right_key = (right["count"], right["cost"], -right["lower_fraction"], right["worst_gap_s"])
        return all(a <= b for a, b in zip(left_key, right_key)) and left_key != right_key

    rows = result["candidates"]
    expected_frontier = {
        row["id"]
        for row in rows
        if not any(other["id"] != row["id"] and dominates(other, row) for other in rows)
    }
    assert set(result["pareto_design_ids"]) == expected_frontier

    for row in result["candidates"]:
        event_times = [
            event["end_s"]
            for member_id in row["members"]
            for event in members[member_id]["cells"][0]["qualified"]  # type: ignore[index]
        ]
        assert row["worst_gap_s"] == _independent_gap(event_times)


def test_duplicate_member_does_not_change_the_fleet_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    result = optimizer.run(problem_path, tmp_path / "evidence")
    rows = {row["id"]: row for row in result["candidates"]}
    assert rows["A+C"]["worst_gap_s"] == rows["A"]["worst_gap_s"] == 28800.0
    assert rows["A+C"]["lower_fraction"] == rows["A"]["lower_fraction"]


def test_service_threshold_change_reuses_physical_score_and_only_changes_disposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path, required_fraction=1.0)
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    strict = optimizer.run(problem_path, tmp_path / "strict")
    relaxed_payload = copy.deepcopy(payload)
    relaxed_payload["service"]["required_fraction"] = 0.0  # type: ignore[index]
    relaxed_path = tmp_path / "relaxed.json"
    relaxed_path.write_text(json.dumps(relaxed_payload), encoding="utf-8")
    relaxed = optimizer.run(relaxed_path, tmp_path / "relaxed")

    strict_rows = {row["id"]: row for row in strict["candidates"]}
    relaxed_rows = {row["id"]: row for row in relaxed["candidates"]}
    assert {item: strict_rows[item]["worst_gap_s"] for item in strict_rows} == {
        item: relaxed_rows[item]["worst_gap_s"] for item in relaxed_rows
    }
    assert {item: strict_rows[item]["score_sha256"] for item in strict_rows} == {
        item: relaxed_rows[item]["score_sha256"] for item in relaxed_rows
    }
    assert all(row["status"] == "pass" for row in relaxed["candidates"])


def test_shuffled_member_and_design_input_order_is_byte_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    first = optimizer.run(problem_path, tmp_path / "first")
    shuffled = copy.deepcopy(payload)
    shuffled["members"] = {key: shuffled["members"][key] for key in ("C", "B", "A")}  # type: ignore[index]
    shuffled["design_space"]["designs"] = list(reversed(shuffled["design_space"]["designs"]))  # type: ignore[index]
    shuffled_path = tmp_path / "shuffled.json"
    shuffled_path.write_text(json.dumps(shuffled), encoding="utf-8")
    second = optimizer.run(shuffled_path, tmp_path / "second")
    # Completion order is a transport detail.  Candidate status, score
    # digest, witnesses, and ranking must remain identical even if the
    # evidence packet's scientific member digest records source ordering.
    assert first["candidates"] == second["candidates"]


def test_shuffled_completion_order_is_not_a_proof_or_ranking_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    _install_member_loader(monkeypatch, optimizer, members)
    first = optimizer.run(problem_path, tmp_path / "ordered")

    shuffled_members = copy.deepcopy(members)
    for record in shuffled_members.values():
        record["cells"][0]["qualified"] = list(reversed(record["cells"][0]["qualified"]))  # type: ignore[index]
    _install_member_loader(monkeypatch, optimizer, shuffled_members)
    second = optimizer.run(problem_path, tmp_path / "completion-shuffled")
    # Source ordering is transport metadata.  The scored candidates and their
    # immutable physical score digests must remain identical.
    assert first["candidates"] == second["candidates"]


def test_seeded_search_is_repeatable_but_does_not_claim_a_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    payload["search"] = {"method": "seeded_sample", "seed": 31, "max_generated_candidates": 7, "max_evaluations": 3}
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    first = optimizer.run(problem_path, tmp_path / "seeded-first")
    second = optimizer.run(problem_path, tmp_path / "seeded-second")
    assert first["result_semantic_sha256"] == second["result_semantic_sha256"]
    assert first["generated_by_count"] == {"1": 3, "2": 3, "3": 1}
    assert len(first["candidates"]) == 3
    assert first["minimum_proven"] is False
    assert first["untested_by_count"]
    assert first["untested_smaller_by_count"]
    assert first["proof_scope"]["complete"] is False
    assert first["proof_scope"]["declared_by_count"] == {"1": 3, "2": 3, "3": 1}


def test_mixed_known_and_unknown_area_withholds_minimum_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    payload["design_space"]["designs"] = [{"design_id": "A", "member_ids": ["A"]}]  # type: ignore[index]
    payload["search"] = {"method": "exhaustive", "seed": 17, "max_generated_candidates": 1, "max_evaluations": 1}
    payload["service"]["required_fraction"] = 0.95  # type: ignore[index]
    mixed = _member("A", [0.0, 14400.0, 28800.0, 43200.0, 57600.0, 72000.0, 86400.0])
    mixed["cells"] = [
        {
            "id": "known-93",
            "latitude_deg": 0.0,
            "longitude_deg": 0.0,
            "weight": 0.93,
            "qualified": copy.deepcopy(mixed["cells"][0]["qualified"]),  # type: ignore[index]
            "unknown": [],
        },
        {
            "id": "unknown-04",
            "latitude_deg": 1.0,
            "longitude_deg": 1.0,
            "weight": 0.04,
            "qualified": [],
            "unknown": [{"start_s": 0.0, "end_s": 86400.0, "reason": "trajectory_gap"}],
        },
        {
            "id": "known-fail-03",
            "latitude_deg": 2.0,
            "longitude_deg": 2.0,
            "weight": 0.03,
            "qualified": [],
            "unknown": [],
        },
    ]
    members["A"] = mixed
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "mixed.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    result = optimizer.run(problem_path, tmp_path / "mixed-output")
    row = result["candidates"][0]
    assert row["status"] == "unresolved"
    assert row["lower_fraction"] == pytest.approx(0.93)
    assert row["upper_fraction"] == pytest.approx(0.97)
    assert result["minimum_proven"] is False
    assert result["minimum_count"] is None


def test_fleet_cache_hits_preserve_score_and_are_visible_in_execution_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    problem_path = tmp_path / "cache.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    first = optimizer.run(problem_path, tmp_path / "cache-first")
    second = optimizer.run(problem_path, tmp_path / "cache-second")
    first_execution = json.loads((tmp_path / "cache-first" / "execution.json").read_text(encoding="utf-8"))
    second_execution = json.loads((tmp_path / "cache-second" / "execution.json").read_text(encoding="utf-8"))
    assert first["result_semantic_sha256"] == second["result_semantic_sha256"]
    assert first_execution["fleet_cache_hits_this_invocation"] == 0
    assert second_execution["fleet_cache_hits_this_invocation"] == len(payload["design_space"]["designs"])  # type: ignore[index]


def test_resume_replay_and_tampered_packet_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    output = tmp_path / "resumable"
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    partial = optimizer.run(problem_path, output, max_new_evaluations=1)
    assert partial["status"] == "in_progress"
    completed = optimizer.run(problem_path, output, resume=True)
    assert completed["status"] == "complete"
    replayed = optimizer.replay(output)
    assert replayed["status"] == "verified"

    summary = output / "imaging_constellation_summary.json"
    summary.write_bytes(summary.read_bytes() + b" ")
    with pytest.raises((ValueError, OSError), match="receipt|digest|mismatch"):
        optimizer.replay(output)


def test_query_returns_map_and_exact_cell_from_the_same_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer
) -> None:
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    output = tmp_path / "evidence"
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(payload), encoding="utf-8")
    optimizer.run(problem_path, output)

    map_result = optimizer.query(output, "A+B")
    point_result = optimizer.query(output, "A+B", cell_id="cell-0")
    assert map_result["status"] == "completed"
    assert map_result["score"]["status"] == point_result["score"]["status"] == "pass"
    assert len(map_result["cells"]) == 1
    assert point_result["cell"]["cell_id"] == "cell-0"
