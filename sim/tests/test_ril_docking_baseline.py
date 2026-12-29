"""Headless reference for Render in the Loop. No renderer or transport required."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from sim.api import SimulationConfig, SimulationSession
from sim.review.scene.geometry import attitude, local_m
from sim.utils.quaternion import quaternion_to_dcm_bn

_CONFIGS = Path(__file__).resolve().parents[2] / "examples" / "configs"
_SEED = 123
_MATE = ["first_contact", "soft_capture", "hard_mate"]


def _session(case, output, hz):
    example = "flight_software" if case in ("stack", "withhold") else case
    raw = yaml.safe_load((_CONFIGS / f"public_docking_{example}.yaml").read_text())
    raw["outputs"]["output_dir"] = str(output)
    raw["metadata"]["seed"] = _SEED
    if example == "flight_software":
        assert raw["simulator"]["dt_s"] == 1 / hz
        if case == "withhold":
            raw["objects"]["target"]["flight_software"]["params"]["request_hard_mate"] = False
    else:
        raw["simulator"]["dt_s"] = 1 / hz
    return SimulationSession.from_config(SimulationConfig.from_dict(raw))


def _outcome(result, phase, events):
    docking = result.payload["docking"]
    assert docking["summary"]["phase"] == phase
    assert [e["event"] for e in docking["events"]] == events
    return docking["events"]


def _compare_rates(reference, film):
    # Integer strides give 51 common epochs without interpolating across contact.
    np.testing.assert_allclose(reference.time_s[::6], film.time_s[::5], rtol=0, atol=1e-9)
    assert len(reference.time_s[::6]) == 51

    def relative_m(result, stride):
        truth = result.truth
        return 1000 * (truth["chaser"][::stride, :3] - truth["target"][::stride, :3])

    error = relative_m(reference, 6) - relative_m(film, 5)
    assert np.max(np.linalg.norm(error, axis=1)) < 1e-4
    for obj in ("target", "chaser"):
        # scipy takes xyzw. Relative rotations make the comparison invariant to q -> -q.
        a = Rotation.from_quat(reference.truth[obj][::6, [7, 8, 9, 6]])
        b = Rotation.from_quat(film.truth[obj][::5, [7, 8, 9, 6]])
        assert np.max(np.degrees((a.inv() * b).magnitude())) < 0.01


@pytest.mark.parametrize(("case", "hz", "steps", "phase", "events"), [
    ("mate", 60, 300, "mated", _MATE),
    ("rebound", 60, 300, "separated", ["first_contact", "rebound"]),
    ("stack", 10, 200, "mated", _MATE),
    ("withhold", 10, 200, "captured", ["first_contact", "soft_capture"]),
])
def test_docking_observer_baseline(tmp_path, case, hz, steps, phase, events):
    reference = _session(case, tmp_path / "reference", hz).run()
    expected = _outcome(reference, phase, events)
    assert reference.num_steps == steps + 1
    if hz == 60:
        film = _session(case, tmp_path / "film", 50).run()
        _outcome(film, phase, events)
        _compare_rates(reference, film)

    session = _session(case, tmp_path / "stepped", hz)
    snapshot = session.reset(seed=_SEED)
    for tick in range(steps + 1):
        if tick:
            snapshot = session.step()
        assert snapshot.step_index == tick
        assert snapshot.time_s == pytest.approx(tick / hz, abs=1e-9)
        assert session.done == (tick == steps)
        assert snapshot.object_ids == ("chaser", "target")
        for obj in snapshot.object_ids:
            state = snapshot.truth[obj]
            assert np.isfinite(state).all()
            np.testing.assert_array_equal(state, reference.truth[obj][tick])
            assert np.linalg.norm(state[6:10]) == pytest.approx(1, abs=1e-9)
            for field in ("applied_thrust", "applied_torque"):
                command = getattr(snapshot, field)[obj]
                # At tick zero no preceding interval has been integrated.
                assert np.isfinite(command).all() if tick else np.isnan(command).all()
                np.testing.assert_array_equal(command, getattr(reference, field)[obj][tick])
        if tick == steps // 2:
            # A caller can edit its copy. This must never affect the solver or its history.
            snapshot.truth["chaser"][:] = 0

    # Finishing a stepped session assembles evidence without a second integration.
    completed = session.run()
    assert _outcome(completed, phase, events) == expected
    for obj in snapshot.object_ids:
        np.testing.assert_array_equal(completed.truth[obj], reference.truth[obj])


def test_docking_view_conventions():
    # A 10 cm offset at orbital radius is lost if converted to float32 too soon.
    np.testing.assert_allclose(local_m((7000.0001, 0, 0), (7000, 0, 0)),
                               (0.1, 0, 0), atol=1e-9, rtol=0)
    q = np.sqrt(0.5) * np.array([1, 0, 0, 1])
    active = attitude(-q, previous=q)
    np.testing.assert_allclose(active, q, atol=1e-15, rtol=0)
    world = Rotation.from_quat(np.roll(active, -1)).as_matrix()
    np.testing.assert_allclose(world[:, 0], (0, 1, 0), atol=1e-15, rtol=0)
    np.testing.assert_allclose(world, quaternion_to_dcm_bn(q).T, atol=1e-15, rtol=0)
