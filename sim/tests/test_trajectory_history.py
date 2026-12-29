from __future__ import annotations

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory, history_from_review_store
from sim.imaging.source import load_source
from sim.tests.test_data_io_products import _civil_review_engine
from sim.trajectory import (
    TrajectoryEvent,
    TrajectoryHistoryError,
    trajectory_history_from_mapping,
    trajectory_history_to_mapping,
)


def _history() -> AnalysisHistory:
    return AnalysisHistory(
        object_id="SAT-A",
        product_kind="test",
        state_provider_id="test:trajectory",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.array([0.0, 10.0, 20.0, 30.0]),
        position_eci_km=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.02, 0.0]]),
        velocity_eci_km_s=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.002, 0.0], [1.0, 0.002, 0.0]]),
        events=(TrajectoryEvent(
            event_id="burn-1", object_id="SAT-A", sample_index=2, time_s=20.0,
            kind="impulsive_maneuver", frame="eci",
            pre_state_eci=(20.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            post_state_eci=(20.0, 0.0, 0.0, 1.0, 0.002, 0.0),
            delta_v_eci_m_s=(0.0, 2.0, 0.0),
        ),),
    )


def test_analysis_history_uses_incoming_velocity_before_an_event() -> None:
    history = _history()
    before = history.state_at(15.0)
    np.testing.assert_allclose(before.position_eci_km, [15.0, 0.0, 0.0])
    np.testing.assert_allclose(before.velocity_eci_km_s, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(history.state_at(20.0, side="left").velocity_eci_km_s, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(history.state_at(20.0).velocity_eci_km_s, [1.0, 0.002, 0.0])


def test_trajectory_event_validates_velocity_jump_units() -> None:
    event = _history().events[0]
    np.testing.assert_allclose(
        np.asarray(event.post_state_eci[3:]) - np.asarray(event.pre_state_eci[3:]),
        np.asarray(event.delta_v_eci_m_s) / 1000.0,
    )
    with pytest.raises(TrajectoryHistoryError, match="velocity jump"):
        TrajectoryEvent(
            event_id="bad", object_id="SAT-A", sample_index=2, time_s=20.0,
            kind="impulsive_maneuver", frame="eci",
            pre_state_eci=event.pre_state_eci, post_state_eci=(20.0, 0.0, 0.0, 1.0, 2.0, 0.0),
            delta_v_eci_m_s=event.delta_v_eci_m_s,
        )


def test_trajectory_history_event_round_trip_is_content_exact() -> None:
    history = _history()
    payload = trajectory_history_to_mapping(history)
    restored = trajectory_history_from_mapping(payload)
    assert trajectory_history_to_mapping(restored) == payload
    assert restored.events[0].event_id == "burn-1"


def test_review_analysis_and_imaging_use_pre_event_state_at_nineteen_seconds(tmp_path) -> None:
    coast_run = tmp_path / "coast"
    coast_engine = _civil_review_engine(coast_run, duration_s=40)
    coast_engine.run()

    burn_run = tmp_path / "burn"
    burn_engine = _civil_review_engine(burn_run, duration_s=40)
    burn_engine.step()
    burn_engine.step()
    impulse = burn_engine.apply_impulse("satellite", [0.0, 2.0, 0.0], maneuver_id="test-impulse")
    burn_engine.run()

    coast = history_from_review_store(coast_run, object_id="satellite")
    analysis = history_from_review_store(burn_run, object_id="satellite")
    imaging = load_source(burn_run, "satellite").history
    assert len(analysis.events) == 1
    assert analysis.events[0].post_state_eci == tuple(impulse["post_state_eci"])
    np.testing.assert_allclose(analysis.state_at(19.0).velocity_eci_km_s, coast.state_at(19.0).velocity_eci_km_s)
    np.testing.assert_allclose(imaging.state_at(19.0).position_eci_km, coast.state_at(19.0).position_eci_km)
    np.testing.assert_allclose(imaging.state_at(19.0).velocity_eci_km_s, coast.state_at(19.0).velocity_eci_km_s)
    np.testing.assert_allclose(analysis.state_at(20.0, side="left").velocity_eci_km_s, impulse["pre_state_eci"][3:])
    np.testing.assert_allclose(imaging.state_at(20.0).velocity_eci_km_s, impulse["post_state_eci"][3:])



def test_trajectory_context_and_gap_policy_round_trip():
    from dataclasses import replace

    from sim.analysis.spacecraft_power import power_history_from_mapping, power_history_to_dict

    history = replace(_history(), frame_model="simple", time_scale_model="utc_only", max_gap_s=5.0)
    payload = trajectory_history_to_mapping(history)
    assert payload["schema_version"] == "oel.trajectory_history.v1"
    for loaded in (trajectory_history_from_mapping(payload), power_history_from_mapping(power_history_to_dict(history))):
        assert loaded.frame_model == "simple_gmst"
        assert loaded.time_scale_model == "utc_only"
        assert loaded.state_at(20.0, side="left").velocity_eci_km_s[1] == 0.0
        with pytest.raises(ValueError, match="max_gap_s"):
            loaded.state_at(19.0)
    for key, bad in (("asset_id", None), ("epoch_jd_utc", True), ("max_gap_s", -1), ("events", {})):
        with pytest.raises(TrajectoryHistoryError):
            trajectory_history_from_mapping({**payload, key: bad})


def test_pre_event_arc_uses_both_incoming_position_and_velocity():
    from dataclasses import replace

    history = _history()
    positions = history.position_eci_km.copy()
    positions[2:, 0] += 100.0
    event = replace(
        history.events[0], kind="state_reset", delta_v_eci_m_s=None,
        post_state_eci=(*positions[2], *history.velocity_eci_km_s[2]),
    )
    changed = replace(history, position_eci_km=positions, events=(event,))
    restored = trajectory_history_from_mapping(trajectory_history_to_mapping(changed))
    before = restored.state_at(15.0)
    np.testing.assert_allclose(before.position_eci_km, [15.0, 0.0, 0.0])
    np.testing.assert_allclose(before.velocity_eci_km_s, [1.0, 0.0, 0.0])
    assert restored.state_at(20.0, side="left").position_eci_km[0] == 20.0
    assert restored.state_at(20.0).position_eci_km[0] == 120.0
    assert restored.state_at(25.0).position_eci_km[0] == 125.0


def test_stacked_impulses_preserve_review_order_and_validate_chain(tmp_path):
    import sqlite3
    from dataclasses import replace

    from sim.reporting.review_store import _insert_impulsive_maneuvers
    from sim.tests.data_io_helpers import make_review

    run = make_review(tmp_path / "stacked")
    before = [7000, 225, 0, 0, 7.5, 0]
    middle = [7000, 225, 0, 0, 7.6, 0]
    knot = dict(object_id="SAT", sample_index=1, time_s=30.0, frame="eci")
    burns = [
        dict(knot, maneuver_id="z", delta_v_eci_m_s=[0, 100, 0], pre_state_eci=before, post_state_eci=middle),
        dict(knot, maneuver_id="a", delta_v_eci_m_s=[0, -100, 0], pre_state_eci=middle, post_state_eci=before),
    ]
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute("INSERT INTO time_samples SELECT sample_index, time_s FROM object_state")
        _insert_impulsive_maneuvers(conn, payload={"impulsive_maneuvers": burns})

    history = history_from_review_store(run, object_id="SAT")
    restored = trajectory_history_from_mapping(trajectory_history_to_mapping(history))
    assert [e.event_id for e in history.events] == ["z", "a"]
    assert restored.events == load_source(run, "SAT").history.events == history.events
    assert history.state_at(15.0).velocity_eci_km_s[1] == pytest.approx(7.5)
    assert history.state_at(30.0, side="left").velocity_eci_km_s[1] == 7.5
    assert history.state_at(30.0).velocity_eci_km_s[1] == 7.5

    first, last = history.events
    with pytest.raises(ValueError, match="post_state_eci"):
        replace(history, events=(last, first))
    with pytest.raises(ValueError, match="continuous chain"):
        replace(history, events=(first, replace(first, event_id="other"), last))
    with pytest.raises(ValueError, match="identifiers"):
        replace(history, events=(first, replace(last, event_id=first.event_id)))
    with pytest.raises(ValueError, match="continuous chain"):
        replace(history, events=(first, replace(last, kind="state_reset")))
    with pytest.raises(ValueError, match="continuous chain"):
        replace(history, events=(first, replace(last, time_s=30.0 + 1e-10)))
    with pytest.raises(ValueError, match="continuous chain"):
        replace(history, events=(first, replace(last, event_id="noop", post_state_eci=middle,
                                               delta_v_eci_m_s=(0, 0, 0)), last))
