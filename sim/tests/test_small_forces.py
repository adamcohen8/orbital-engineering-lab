from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.small_forces import (
    SmallForcesSchedule,
    attach_small_forces_schedule,
    audit_nav018_forecast,
    read_nav018_sff,
)


def _write_sff(tmp_path: Path, *, rows: str) -> Path:
    path = tmp_path / "sample.sff"
    path.write_text(
        "\n".join(
            (
                "MISSION_NAME = TEST",
                "SPACECRAFT_NAME = Probe",
                "DSN_SPACECRAFT_ID = 74",
                "PRODUCTION_TIME = 2026-01-01 00:00:00",
                "PRODUCER_ID = test",
                "$$EOH",
                rows,
                "",
            )
        ),
        encoding="ascii",
    )
    return path


def test_nav018_reader_preserves_header_extra_fields_and_receipt(tmp_path):
    path = _write_sff(
        tmp_path,
        rows="1, P, 2026-01-01 00:00:01, 2026-01-02 00:00:00.000, 2026-01-02 00:00:00.000, 0.000, 0.000000, 1.0, 2.0, 3.0, extra, 9",
    )
    product = read_nav018_sff(path, expected_spacecraft_id=74)
    assert product.header["MISSION_NAME"] == "TEST"
    assert product.records[0].delta_v_m_s == (1.0, 2.0, 3.0)
    assert product.records[0].delta_v_km_s == (0.001, 0.002, 0.003)
    assert product.records[0].additional_fields == ("extra", "9")
    assert product.to_dict()["sha256"]
    assert product.to_dict()["record_sha256"] == product.record_sha256


def test_schedule_rejects_ambiguous_overlap_and_sum_is_explicit(tmp_path):
    path = _write_sff(
        tmp_path,
        rows="\n".join(
            (
                "1, R, 2026-01-01 00:00:01, 2026-01-01 00:00:00.000, 2026-01-01 00:00:02.000, 2.000, 0.000000, 2.0, 0.0, 0.0",
                "2, R, 2026-01-01 00:00:02, 2026-01-01 00:00:01.000, 2026-01-01 00:00:03.000, 2.000, 0.000000, 0.0, 2.0, 0.0",
            )
        ),
    )
    product = read_nav018_sff(path)
    epoch = lambda value: {  # noqa: E731
        "2026-01-01 00:00:00.000": 0.0,
        "2026-01-01 00:00:01.000": 1.0,
        "2026-01-01 00:00:02.000": 2.0,
        "2026-01-01 00:00:03.000": 3.0,
    }[value]
    with pytest.raises(ValueError, match="overlap"):
        SmallForcesSchedule.from_file(product, epoch)
    schedule = SmallForcesSchedule.from_file(product, epoch, overlap_policy="sum")
    np.testing.assert_allclose(schedule.acceleration(np.zeros(6), 1.5), [0.001, 0.001, 0.0])
    assert schedule.overlap_pairs == ((1, 2),)
    assert schedule.identity()["overlap_policy"] == "sum"


def test_predicted_impulse_is_applied_at_stop_in_km_per_second(tmp_path):
    path = _write_sff(
        tmp_path,
        rows="1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:00.900, 2026-01-01 00:00:01.000, 0.100, 0.000000, 1.0, -2.0, 0.5",
    )
    product = read_nav018_sff(path)
    epoch = lambda value: {  # noqa: E731
        "2026-01-01 00:00:00.900": 9.9,
        "2026-01-01 00:00:01.000": 10.0,
    }[value]
    schedule = SmallForcesSchedule.from_file(product, epoch)
    state = np.zeros(6)
    schedule.jump(state, 9.9, 1.0)
    np.testing.assert_allclose(state, np.zeros(6))
    schedule.jump(state, 10.0, 1.0)
    np.testing.assert_allclose(state[3:], [0.001, -0.002, 0.0005])
    before = state.copy()
    schedule.jump(state, 10.01, 1.0)
    np.testing.assert_allclose(state, before)
    with pytest.raises(ValueError, match="direction"):
        schedule.jump(state, 10.0, 0.0)
    before = state.copy()
    with pytest.raises(ValueError, match="transition"):
        schedule.jump(state, 10.0, 1.0, transition=np.zeros((5, 5)))
    np.testing.assert_array_equal(state, before)


def test_predicted_duration_is_metadata_and_does_not_move_application_epoch(tmp_path):
    # NAV018 permits a predicted event's DTIME to be an estimated accumulation
    # duration.  It is not required to equal STOPTIM-STARTTIM; ODP still
    # applies the event at STOPTIM.
    path = _write_sff(
        tmp_path,
        rows="1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:00.000, 2026-01-01 00:00:10.000, 1.000, 0.000000, 1.0, 0.0, 0.0",
    )
    product = read_nav018_sff(path)
    schedule = SmallForcesSchedule.from_file(
        product,
        lambda value: {"2026-01-01 00:00:00.000": 0.0, "2026-01-01 00:00:10.000": 10.0}[value],
    )
    assert schedule.predicted[0].application_s == 10.0
    np.testing.assert_allclose(schedule.predicted[0].delta_v_km_s, [0.001, 0.0, 0.0])


def test_attach_schedule_requires_empty_oel_schedule(tmp_path):
    path = _write_sff(
        tmp_path,
        rows="1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:01.000, 2026-01-01 00:00:01.000, 0.000, 0.000000, 1.0, 0.0, 0.0",
    )
    schedule = SmallForcesSchedule.from_file(read_nav018_sff(path), lambda _: 3.0)

    class Dynamics:
        schedule = None
        boundaries = [1.0]

    dynamics = attach_small_forces_schedule(Dynamics(), schedule)
    assert dynamics.schedule is schedule
    assert dynamics.boundaries == [1.0, 3.0]
    with pytest.raises(ValueError, match="replace"):
        attach_small_forces_schedule(dynamics, schedule)


def test_attached_schedule_runs_through_oel_augmented_mean(tmp_path):
    path = _write_sff(
        tmp_path,
        rows="1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:03.000, 2026-01-01 00:00:03.000, 0.000, 0.000000, 1.0, 0.0, 0.0",
    )
    schedule = SmallForcesSchedule.from_file(read_nav018_sff(path), lambda _: 3.0)
    dynamics = AugmentedONPDynamics(
        propagator=OrbitPropagator(model="two_body", numeric_backend="python", integrator="rk4"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        step_s=1.0,
    )
    baseline_dynamics = AugmentedONPDynamics(
        propagator=OrbitPropagator(model="two_body", numeric_backend="python", integrator="rk4"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        step_s=1.0,
    )
    attach_small_forces_schedule(dynamics, schedule)
    initial = np.asarray([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])
    result = dynamics.propagate_mean(initial, 0.0, 6.0)
    baseline = baseline_dynamics.propagate_mean(initial, 0.0, 6.0)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[3] - baseline[3], 0.001, atol=2.0e-8)


@pytest.mark.parametrize(
    "bad_row",
    [
        "1, A, 2026-01-01 00:00:01, 2026-01-01 00:00:00.000, 2026-01-01 00:00:00.000, 0.000, 0.000000, 0.0, 0.0, 0.0",
    ],
)
def test_reader_or_schedule_fails_closed(bad_row, tmp_path):
    path = _write_sff(tmp_path, rows=bad_row)
    if ", A," in bad_row:
        with pytest.raises(ValueError, match="P and R"):
            read_nav018_sff(path)


def test_forecast_audit_identifies_late_records_and_reconstruction_leakage(tmp_path):
    product = read_nav018_sff(
        _write_sff(
            tmp_path,
            rows="\n".join(
                (
                    "1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:05, 2026-01-01 00:00:06, 1.0, 0.0, 1.0, 0, 0",
                    "2, R, 2026-01-01 00:00:02, 2026-01-01 00:00:01, 2026-01-01 00:00:04, 3.0, 0.0, 0.0, 1.0, 0.0",
                )
            ),
        )
    )

    def convert(tag):
        return float(tag[-2:])

    audit = audit_nav018_forecast(
        product,
        convert,
        utc_to_seconds=convert,
        issue_s=3.0,
        available_s=2.0,
    )
    assert not audit.admitted
    assert audit.late_record_indices == ()
    assert audit.future_reconstruction_indices == (2,)
    assert audit.reasons == ("reconstruction_ends_after_generation",)
    assert audit.to_dict()["predicted_count"] == 1

    late = read_nav018_sff(
        _write_sff(
            tmp_path,
            rows="1, P, 2026-01-01 00:00:03, 2026-01-01 00:00:05, 2026-01-01 00:00:06, 1.0, 0.0, 1.0, 0, 0",
        )
    )
    late_audit = late.forecast_audit(convert, utc_to_seconds=convert, issue_s=4.0, available_s=2.0)
    assert late_audit.late_record_indices == (1,)
    assert late_audit.reasons == ("record_generated_after_availability",)


def test_forecast_admits_plans_and_rejects_future_reconstruction_and_late_file(tmp_path):
    row = "1, P, 2026-01-01 00:00:01, 2026-01-01 00:00:05, 2026-01-01 00:00:06, 1.0, 0.0, 1.0, 0, 0"
    product = read_nav018_sff(_write_sff(tmp_path, rows=row))

    def convert(tag):
        return float(tag[-2:])

    def admit(product, available):
        return SmallForcesSchedule.for_forecast(
            product, convert, utc_to_seconds=convert, issue_s=3.0, available_s=available
        )

    assert admit(product, 2).receipt()["forecast"] == {"issue_s": 3.0, "available_s": 2.0, "produced_s": 0.0}
    assert admit(product, 2).receipt()["forecast_audit"]["admitted"] is True
    assert admit(product, 2).control["forecast_audit"]["admitted"] is True
    with pytest.raises(ValueError, match="arrived after"):
        admit(product, 4)
    with pytest.raises(ValueError, match="generated after"):
        admit(product, 0)
    reconstruction = read_nav018_sff(_write_sff(tmp_path, rows=row.replace(", P,", ", R,")))
    with pytest.raises(ValueError, match="after its generation"):
        admit(reconstruction, 2)
