from __future__ import annotations

from types import SimpleNamespace

import pytest

from sim.imaging.quality_search import search_quality_intervals


def _classify(row):
    return row["status"], {"observation_id": row.get("observation_id")}


def test_quality_search_returns_raw_overlapping_windows_and_preserves_witnesses():
    qualifying, unknown, metadata = search_quality_intervals(
        source=object(), request={}, point={"latitude_deg": 1.0}, receipt={
            "status": "complete", "searched_start_s": 0.0, "searched_end_s": 100.0,
        }, rows=(
            {"start_s": 10.0, "end_s": 20.0, "status": "qualifying", "observation_id": "a"},
            {"start_s": 18.0, "end_s": 25.0, "status": "qualifying", "observation_id": "b"},
            {"start_s": 60.0, "end_s": 70.0, "status": "qualifying", "observation_id": "c"},
        ), classify=_classify, start_s=0.0, end_s=100.0,
        cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=10,
    )
    assert [(item["start_s"], item["end_s"]) for item in qualifying] == [(10.0, 20.0), (18.0, 25.0), (60.0, 70.0)]
    assert [item["evidence"]["observation_id"] for item in qualifying[:2]] == ["a", "b"]
    assert qualifying[0]["start_witness"]["observation_id"] == "a"
    assert qualifying[1]["end_witness"]["observation_id"] == "b"
    assert unknown
    assert metadata["status"] == "partial"
    assert metadata["evaluations"] == 3


def test_quality_search_keeps_a_short_real_gap_between_qualified_windows():
    qualifying, _unknown, _metadata = search_quality_intervals(
        source=None, request={}, point=None,
        receipt={"status": "complete", "searched_start_s": 0.0, "searched_end_s": 10.0},
        rows=(
            {"start_s": 1.0, "end_s": 2.0, "status": "qualifying"},
            {"start_s": 2.0005, "end_s": 3.0, "status": "qualifying"},
        ), classify=_classify, start_s=0.0, end_s=10.0,
        cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=2,
    )
    assert [(item["start_s"], item["end_s"]) for item in qualifying] == [(1.0, 2.0), (2.0005, 3.0)]


def test_cadence_estimate_reuses_reducer_and_keeps_gap_witnesses():
    _qualifying, _unknown, metadata = search_quality_intervals(
        source=None,
        request={},
        point=None,
        receipt={"status": "complete", "searched_start_s": 0.0, "searched_end_s": 20.0},
        rows=(
            {"start_s": 1.0, "end_s": 2.0, "status": "qualifying", "observation_id": "before"},
            {"start_s": 5.0, "end_s": 6.0, "status": "qualifying", "observation_id": "after"},
        ),
        classify=_classify,
        start_s=0.0,
        end_s=20.0,
        cadence_s=2.0,
        tolerance_s=1.0e-3,
        max_evaluations=2,
    )
    assert metadata["estimated_max_gap_s"] == pytest.approx(3.0)
    estimate = metadata["estimated_max_gap"]
    assert estimate["start_witness"]["observation_id"] == "before"
    assert estimate["end_witness"]["observation_id"] == "after"
    assert metadata["cadence_approximation"]["gap_reduction"]["maximum_gap"]["duration_s"] == pytest.approx(3.0)


def test_quality_search_does_not_call_unobserved_candidate_complements_failures():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None, request={}, point=None, receipt={"status": "complete", "searched_start_s": 0.0, "searched_end_s": 100.0},
        rows=({"start_s": 20.0, "end_s": 30.0, "status": "nonqualifying"},),
        classify=_classify, start_s=0.0, end_s=100.0,
        cadence_s=10.0, tolerance_s=1.0e-3, max_evaluations=1,
    )
    assert qualifying == []
    assert [(item["start_s"], item["end_s"]) for item in unknown] == [(0.0, 20.0), (30.0, 100.0)]
    assert metadata["nonqualifying_intervals"] == [{"start_s": 20.0, "end_s": 30.0, "reason": "unknown_quality"}]


def test_quality_search_marks_partial_and_trajectory_gap_unknown():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None, request={}, point=None,
        receipt={
            "status": "partial", "partial": True, "searched_start_s": 10.0, "searched_end_s": 90.0,
            "provenance": {"partial_due_to_history_gap": True},
        }, rows=({"start_s": 40.0, "end_s": 50.0, "status": "qualifying"},),
        classify=_classify, start_s=0.0, end_s=100.0,
        cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=1,
    )
    assert len(qualifying) == 1
    assert qualifying[0]["start_s"] == 40.0
    assert qualifying[0]["end_s"] == 50.0
    assert qualifying[0]["evidence"]["observation_id"] is None
    assert any("trajectory_gap" in item["reason"] for item in unknown)
    assert metadata["partial"] is True
    assert metadata["quality_continuity_established"] is False


def test_quality_search_allows_zero_shared_budget_and_records_evaluations():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None, request={}, point=None,
        receipt={"status": "complete", "searched_start_s": 0.0, "searched_end_s": 10.0},
        rows=({"start_s": 1.0, "end_s": 2.0, "status": "qualifying"},),
        classify=_classify, start_s=0.0, end_s=10.0,
        cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=0,
    )
    assert qualifying == []
    assert metadata["evaluations"] == 0
    assert metadata["budget_truncated"] is True
    assert "quality_evaluation_budget_truncated" in unknown[0]["reason"]


def test_quality_search_rejects_invalid_classifier_and_bounds():
    with pytest.raises(ValueError, match="unsupported status"):
        search_quality_intervals(
            None, {}, None, {"status": "complete"}, ({"start_s": 0.0, "end_s": 1.0},),
            lambda _row: "maybe", 0.0, 2.0, cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=1,
        )


def test_source_backed_search_uses_native_candidate_cadence_and_exact_rows(monkeypatch):
    source = SimpleNamespace(history=object(), frames=object())
    seen = []

    def fake_search(history, frames, point, request, **kwargs):
        seen.append(kwargs)
        count = 3 if kwargs["candidate_cadence_s"] <= 1.0 else 2
        candidates = []
        for index in range(count):
            start = float(10 + 2 * index)
            candidate = SimpleNamespace(
                candidate_id=f"c{index}", acquisition_id=None,
                start_s=start, end_s=start + 1.0, support_start_s=start,
                support_end_s=start + 1.0, center_s=start + 0.5,
                support=SimpleNamespace(),
            )
            candidate.resolved_acquisition = lambda request, parent, candidate_id, _start=start: {
                "acquisition_id": candidate_id, "start_s": _start,
                "end_s": _start + 1.0, "payload": dict(request["payload"]),
                "pointing": {"mode": "nadir"},
            }
            candidates.append(candidate)
        return SimpleNamespace(
            candidates=tuple(candidates), status="complete", partial=False,
            rejected_intervals=0, provenance={}
        )

    def fake_evaluate(history, frames, point, request, support):
        acquisition = request["acquisitions"][0]
        return [{
            "start_s": acquisition["start_s"], "end_s": acquisition["end_s"],
            "observation_id": acquisition["acquisition_id"],
            "acquisition_id": acquisition["acquisition_id"], "mode": "stripmap",
            "status": "qualifying",
        }]

    monkeypatch.setattr("sim.imaging.opportunities.search_opportunities", fake_search)
    monkeypatch.setattr("sim.imaging.evaluator._evaluate_resolved_point", fake_evaluate)
    request = {"payload": {"mode": "stripmap"}, "acquisitions": []}
    def classify(row):
        del row
        return "qualifying", {"snr_db": 12.0}
    first = search_quality_intervals(
        source, request, None, None, (), classify, 0.0, 20.0,
        cadence_s=2.0, tolerance_s=1.0e-3, max_evaluations=10,
    )
    second = search_quality_intervals(
        source, request, None, None, (), classify, 0.0, 20.0,
        cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=10,
    )
    assert len(first[0]) == 2
    assert len(second[0]) == 3
    assert seen[0]["time_bounds_s"] == (0.0, 20.0)
    assert seen[0]["transition_tolerance_s"] == pytest.approx(1.0e-3)
    assert second[2]["native_evaluations"] == 3


def test_source_backed_search_retains_stored_aperture_straddling_report_window(monkeypatch):
    source = SimpleNamespace(history=object(), frames=object())

    candidate = SimpleNamespace(
        candidate_id="native-inside",
        acquisition_id=None,
        start_s=4.0,
        end_s=6.0,
        support_start_s=4.0,
        support_end_s=6.0,
        center_s=5.0,
        support=SimpleNamespace(),
    )
    candidate.resolved_acquisition = lambda request, parent, candidate_id: {
        "acquisition_id": candidate_id,
        "start_s": 4.0,
        "end_s": 6.0,
        "payload": dict(request["payload"]),
        "pointing": {"mode": "nadir"},
    }

    def fake_search(*_args, **_kwargs):
        return SimpleNamespace(
            candidates=(candidate,),
            status="complete",
            partial=False,
            rejected_intervals=0,
            provenance={"searched_window_count": 1},
            intervals=(),
        )

    def fake_evaluate(*_args, **kwargs):
        acquisition = kwargs.get("request", _args[3])["acquisitions"][0]
        return [{
            "start_s": acquisition["start_s"],
            "end_s": acquisition["end_s"],
            "observation_id": "native-inside",
            "mode": "framing",
            "status": "qualifying",
        }]

    monkeypatch.setattr("sim.imaging.opportunities.search_opportunities", fake_search)
    monkeypatch.setattr("sim.imaging.evaluator._evaluate_resolved_point", fake_evaluate)
    qualifying, _unknown, metadata = search_quality_intervals(
        source,
        {"payload": {"mode": "framing"}, "acquisitions": []},
        None,
        {"status": "complete", "searched_start_s": 3.0, "searched_end_s": 7.0},
        ({
            "start_s": 1.0,
            "end_s": 9.0,
            "observation_id": "stored-boundary",
            "mode": "framing",
            "status": "qualifying",
        },),
        _classify,
        3.0,
        7.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=2,
    )
    assert [row["evidence"]["observation_id"] for row in qualifying] == ["stored-boundary", "native-inside"]
    assert qualifying[0]["start_s"] == 3.0
    assert qualifying[0]["end_s"] == 7.0
    assert qualifying[0]["start_censored"] is True
    assert qualifying[0]["end_censored"] is True
    assert metadata["evaluated_row_count"] == 2


def test_source_backed_quality_crossing_is_bisected_with_native_epoch_probes(monkeypatch):
    source = SimpleNamespace(history=object(), frames=object())
    calls = []

    def make_candidate(center, candidate_id):
        candidate = SimpleNamespace(
            candidate_id=candidate_id, acquisition_id="parent", source_interval_index=0,
            start_s=center - 0.25, end_s=center + 0.25,
            support_start_s=0.0, support_end_s=4.0,
            support=SimpleNamespace(), center_s=center,
        )
        candidate.resolved_acquisition = lambda request, parent, resolved_id, _center=center: {
            "acquisition_id": resolved_id, "start_s": _center - 0.25,
            "end_s": _center + 0.25, "payload": dict(request["payload"]),
            "pointing": {"mode": "fixed_off_nadir", "off_nadir_rad": 0.2},
        }
        return candidate

    def fake_search(history, frames, point, request, **kwargs):
        epoch = request.get("opportunity_epoch_s")
        calls.append(epoch)
        if epoch is None:
            candidates = (make_candidate(1.0, "left"), make_candidate(3.0, "right"))
        else:
            candidates = (make_candidate(float(epoch), f"probe-{epoch:.6f}"),)
        return SimpleNamespace(
            candidates=candidates, status="complete", partial=False,
            rejected_intervals=0, provenance={"search": "independent_target_broadside_fixed_roll"},
            intervals=({"start_s": 0.0, "end_s": 4.0, "acquisition_id": "parent", "segment_index": 0},),
        )

    def fake_evaluate(history, frames, point, request, support):
        acquisition = request["acquisitions"][0]
        center = 0.5 * (acquisition["start_s"] + acquisition["end_s"])
        return [{
            "start_s": acquisition["start_s"], "end_s": acquisition["end_s"],
            "observation_id": acquisition["acquisition_id"],
            "acquisition_id": acquisition["acquisition_id"], "mode": "stripmap",
            "status": "qualifying" if center >= 2.0 else "nonqualifying",
        }]

    monkeypatch.setattr("sim.imaging.opportunities.search_opportunities", fake_search)
    monkeypatch.setattr("sim.imaging.evaluator._evaluate_resolved_point", fake_evaluate)
    qualifying, unknown, metadata = search_quality_intervals(
        source,
        {"payload": {"mode": "stripmap"}, "acquisitions": [], "pointing": {"mode": "independent_target"}},
        None,
        None,
        (),
        lambda row: (row["status"], {"threshold": 2.0}),
        0.0,
        5.0,
        cadence_s=2.0,
        tolerance_s=0.001,
        max_evaluations=16,
    )
    assert qualifying
    assert metadata["quality_bracket_count"] == 1
    bracket = metadata["quality_threshold_brackets"][0]
    assert bracket["disposition"] == "refined"
    assert bracket["refined_start_s"] <= 2.0 <= bracket["refined_end_s"]
    assert bracket["refined_end_s"] - bracket["refined_start_s"] <= 0.001
    assert metadata["quality_probe_evaluations"] > 0
    assert any(epoch is not None for epoch in calls)
    assert metadata["strict_verified_intervals"] == qualifying
    with pytest.raises(ValueError, match="end_s must exceed"):
        search_quality_intervals(
            None, {}, None, None, (), _classify, 2.0, 1.0,
            cadence_s=1.0, tolerance_s=1.0e-3, max_evaluations=1,
        )


def test_complete_stripmap_support_classifies_inter_broadside_gaps():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={"payload": {"mode": "stripmap"}},
        point=None,
        receipt={
            "status": "complete",
            "searched_start_s": 0.0,
            "searched_end_s": 40.0,
            "provenance": {
                "search": "independent_target_broadside_fixed_roll",
                "searched_window_count": 1,
                "declared_segments": False,
            },
            "intervals": [
                {"start_s": 10.0, "end_s": 11.0},
                {"start_s": 30.0, "end_s": 31.0},
            ],
        },
        rows=(
            {"start_s": 10.0, "end_s": 11.0, "status": "qualifying", "observation_id": "pass-a"},
            {"start_s": 30.0, "end_s": 31.0, "status": "qualifying", "observation_id": "pass-b"},
        ),
        classify=_classify,
        start_s=0.0,
        end_s=40.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=2,
    )
    assert qualifying
    assert unknown == []
    assert [(row["start_s"], row["end_s"]) for row in metadata["nonqualifying_intervals"]] == [
        (0.0, 10.0), (11.0, 30.0), (31.0, 40.0)
    ]


def test_complete_eo_support_classifies_outside_geometry_but_not_inside_sampling_gaps():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={"payload": {"mode": "framing"}},
        point=None,
        receipt={
            "status": "complete",
            "searched_start_s": 0.0,
            "searched_end_s": 40.0,
            "provenance": {
                "search": "evaluator_predicate_continuous_support_then_sliding_windows",
                "searched_window_count": 1,
                "declared_segments": False,
            },
            "intervals": [{"start_s": 10.0, "end_s": 30.0}],
        },
        rows=({"start_s": 10.0, "end_s": 11.0, "status": "qualifying", "observation_id": "look"},),
        classify=_classify,
        start_s=0.0,
        end_s=40.0,
        cadence_s=5.0,
        tolerance_s=1.0e-3,
        max_evaluations=2,
    )
    assert qualifying[0]["evidence"]["observation_id"] == "look"
    assert metadata["nonqualifying_intervals"] == []
    assert [(row["start_s"], row["end_s"]) for row in unknown] == [(0.0, 10.0), (11.0, 40.0)]


def test_receipt_disjoint_from_requested_window_is_full_window_unknown():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={},
        point=None,
        receipt={
            "status": "complete",
            "searched_start_s": 100.0,
            "searched_end_s": 110.0,
            "provenance": {"searched_window_count": 1},
        },
        rows=(),
        classify=_classify,
        start_s=0.0,
        end_s=10.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=1,
    )
    assert qualifying == []
    assert unknown == [{"start_s": 0.0, "end_s": 10.0, "reason": "outside_search_window"}]
    assert metadata["search_window_disjoint_from_receipt"] is True
    assert metadata["status"] == "partial"


def test_no_opportunity_with_multiple_search_windows_remains_unresolved():
    qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={},
        point=None,
        receipt={
            "status": "no_opportunity",
            "searched_start_s": 0.0,
            "searched_end_s": 40.0,
            "provenance": {"searched_window_count": 2, "declared_segments": False},
        },
        rows=(),
        classify=_classify,
        start_s=0.0,
        end_s=40.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=1,
    )
    assert qualifying == []
    assert metadata["nonqualifying_intervals"] == []
    assert unknown == [{"start_s": 0.0, "end_s": 40.0, "reason": "quality_not_evaluated_between_candidates"}]


def test_complete_no_opportunity_requires_certified_geometry_negative():
    base = {
        "status": "no_opportunity",
        "searched_start_s": 0.0,
        "searched_end_s": 40.0,
        "provenance": {"searched_window_count": 1, "declared_segments": False, "search": "evaluator_predicate_continuous_support_then_sliding_windows"},
    }
    _qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={},
        point=None,
        receipt=base,
        rows=(),
        classify=_classify,
        start_s=0.0,
        end_s=40.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=1,
    )
    assert metadata["nonqualifying_intervals"] == []
    assert unknown == [{"start_s": 0.0, "end_s": 40.0, "reason": "quality_not_evaluated_between_candidates"}]

    certified = {**base, "provenance": {**base["provenance"], "no_opportunity_certified": True}}
    _qualifying, unknown, metadata = search_quality_intervals(
        source=None,
        request={},
        point=None,
        receipt=certified,
        rows=(),
        classify=_classify,
        start_s=0.0,
        end_s=40.0,
        cadence_s=1.0,
        tolerance_s=1.0e-3,
        max_evaluations=1,
    )
    assert unknown == []
    assert metadata["nonqualifying_intervals"][0]["reason"] == "no_opportunity"
