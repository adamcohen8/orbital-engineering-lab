"""Contract tests for explicit mission-state continuity."""

from copy import deepcopy

import pytest

from sim.execution.confidence_continuity import (
    ContinuityError,
    compare_states,
    make_state_bundle,
    negotiate_state,
    state_field,
    validate_state_bundle,
)


def _bundle(**changes):
    fields = dict(
        position=state_field([7000.0, 1.0, 2.0], units="km", frame="ECI"),
        velocity=state_field([0.0, 7.5, 0.1], units="km/s", frame="ECI"),
        battery_energy=state_field(84.0, units="Wh", frame=None),
        thermal_nodes=state_field({"payload": 301.0}, units="K", frame="thermal_nodes"),
    )
    fields.update(changes.pop("fields", {}))
    return make_state_bundle(
        producer_id="run/producer",
        producer_sha256="a" * 64,
        object_id="spacecraft",
        event_id="deployment",
        epoch_s=600.0,
        epoch_jd_utc=2460310.75,
        fields=fields,
        metadata={"reset_policy": "explicit"},
        **changes,
    )


def test_state_bundle_is_content_bound_and_reopened():
    bundle = _bundle()
    assert validate_state_bundle(bundle, required_fields=("position", "velocity"))["object_id"] == "spacecraft"
    edited = deepcopy(bundle)
    edited["fields"]["position"]["value"][0] += 1e-3
    with pytest.raises(ContinuityError, match="digest"):
        validate_state_bundle(edited)


def test_required_missing_state_is_explicitly_blocked():
    bundle = _bundle(
        fields={"battery_energy": state_field(None, units="Wh", required=True, status="unavailable")}
    )
    with pytest.raises(ContinuityError, match="required"):
        validate_state_bundle(bundle, required_fields=("battery_energy",))
    decision = negotiate_state(bundle, {"battery_energy": {"units": "Wh", "required": True}})
    assert decision["status"] == "incompatible"
    assert decision["decisions"]["battery_energy"]["disposition"] == "unavailable"


def test_units_and_frames_cannot_be_silently_converted():
    bundle = _bundle()
    result = negotiate_state(
        bundle,
        {
            "position": {"units": "km", "frame": "RIC", "required": True},
            "controller_memory": {"units": "opaque", "required": False},
        },
    )
    assert result["status"] == "incompatible"
    assert result["decisions"]["position"]["reason"] == "units_or_frame"
    assert result["decisions"]["controller_memory"]["disposition"] == "unavailable"


def test_reset_requires_reason_and_is_distinct_from_carry():
    bundle = _bundle()
    with pytest.raises(ContinuityError, match="reason"):
        negotiate_state(bundle, {"controller": {"disposition": "reset"}})
    result = negotiate_state(
        bundle,
        {"controller": {"disposition": "reset", "reason": "consumer starts a new flight mode"}},
    )
    assert result["status"] == "compatible"
    assert result["decisions"]["controller"]["disposition"] == "reset"


def test_split_run_parity_reports_field_margins_and_failures():
    expected = _bundle()
    actual = _bundle(
        fields={
            "position": state_field([7000.000001, 1.0, 2.0], units="km", frame="ECI"),
            "battery_energy": state_field(83.9, units="Wh"),
        }
    )
    result = compare_states(expected, actual, {"position": 1e-5, "battery_energy": 0.05})
    assert result["status"] == "failed"
    assert result["fields"]["position"]["status"] == "passed"
    assert result["fields"]["battery_energy"]["max_abs"] == pytest.approx(0.1)
    assert result["failures"] == ["battery_energy"]


def test_compare_rejects_different_object_identity():
    expected = _bundle()
    actual = deepcopy(expected)
    actual["object_id"] = "other"
    actual["bundle_sha256"] = make_state_bundle(
        producer_id=actual["producer_id"],
        producer_sha256=actual["producer_sha256"],
        object_id="other",
        event_id=actual["handoff"]["event_id"],
        epoch_s=actual["handoff"]["epoch_s"],
        epoch_jd_utc=actual["handoff"]["epoch_jd_utc"],
        fields=actual["fields"],
        metadata=actual["metadata"],
    )["bundle_sha256"]
    with pytest.raises(ContinuityError, match="object"):
        compare_states(expected, actual, {"position": 1e-6})


def test_public_orbital_delivery_split_run_has_initial_state_parity(tmp_path):
    from examples.engineering_confidence.continuity import run

    report = run(tmp_path / "public-continuity")
    assert report["parity"]["status"] == "passed"
    assert report["parity"]["fields"]["position"]["max_abs"] == 0.0
    assert report["expected"]["fields"]["battery"]["status"] == "unavailable"
