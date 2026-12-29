"""The renderer check must verify saved evidence even if all in-memory centroids match."""

import pytest

from examples.ril.instrument_check import loop
from sim.api import SimulationSession


class _Pattern:
    def exchange(self, ticket, **kwargs):
        return (bytes(3 * 107) + b"\xff\0\0" * 2 + bytes(3 * 211)) * 240


def test_check_rejects_failed_review_on_symlink(tmp_path):
    destination = tmp_path / "destination"
    destination.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(destination, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlink privilege unavailable")
    with pytest.raises(RuntimeError, match="Camera review unavailable"):
        loop(_Pattern(), alias, replay=False)


def test_check_binds_playback_to_its_own_review(tmp_path, monkeypatch):
    # Use the same scene, seed, and frames. A different output root still has a different receipt.
    run = SimulationSession.run
    saved = []

    def substitute(self, **kwargs):
        result = run(self, **kwargs)
        receipt = result.payload["receipt_verification"]
        if not saved:
            saved.append(receipt["observed_sha256"])
        else:
            assert saved[0] != receipt["observed_sha256"]
            receipt["observed_sha256"] = saved[0]
        return result

    monkeypatch.setattr(SimulationSession, "run", substitute)
    loop(_Pattern(), tmp_path, replay=False)
    with pytest.raises(RuntimeError, match="Camera review identity mismatch"):
        loop(None, tmp_path, replay=True)


def test_check_requires_camera_digests_in_saved_review(tmp_path, monkeypatch):
    from sim.reporting import review_store

    monkeypatch.setattr(review_store, "_input_event_detail", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="Camera review delivery mismatch"):
        loop(_Pattern(), tmp_path, replay=False)


def test_replay_rejects_different_pixels_with_the_same_centroid(tmp_path):
    class Alternate(_Pattern):
        def exchange(self, ticket, **kwargs):
            return b"\0\xff\0" + super().exchange(ticket, **kwargs)[3:]

    original = tmp_path / "original"
    other = tmp_path / "other"
    assert loop(_Pattern(), original, replay=False) == loop(Alternate(), other, replay=False)
    # Both recordings are valid for the same geometry, tick, and seed.
    alternate = (other / "frames/2.rgb8").read_bytes()
    frame = original / "frames/2.rgb8"
    assert frame.read_bytes() != alternate
    frame.write_bytes(alternate)
    with pytest.raises(RuntimeError, match="Camera review delivery mismatch"):
        loop(None, original, replay=True)
