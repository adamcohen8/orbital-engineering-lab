"""Contract checks for the v1.6 demonstration-study smoke driver."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SOURCE = Path(__file__).parents[2] / "examples/tracking_od/release_six_studies.py"
_SPEC = importlib.util.spec_from_file_location("release_six_studies", _SOURCE)
assert _SPEC and _SPEC.loader
studies = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(studies)


def test_six_study_contract_is_explicit():
    assert studies.STUDY_NAMES == (
        "receiver_forecast",
        "tracking_network",
        "imaging_handoff",
        "mars_orbit",
        "cislunar_navigation",
        "earth_mars_continuity",
    )


def test_command_matrix_covers_each_study(tmp_path):
    examples = tmp_path / "examples"
    examples.mkdir()
    for name in (
        "spaceborne_gnss.py",
        "tracking_network_design.py",
        "imaging_handoff.py",
        "mars_study4.py",
        "cislunar_joint_od.py",
        "cislunar_model_comparison.py",
        "earth_mars_transfer.py",
    ):
        (examples / name).write_text("# fixture\n", encoding="utf-8")
    output = tmp_path / "output"
    assert len(studies._command("receiver_forecast", "python", examples, output, False)) == 1
    assert len(studies._command("tracking_network", "python", examples, output, False)) == 1
    assert len(studies._command("imaging_handoff", "python", examples, output, False)) == 1
    assert len(studies._command("mars_orbit", "python", examples, output, False)) == 1
    assert len(studies._command("cislunar_navigation", "python", examples, output, False)) == 2
    transfer = studies._command("earth_mars_continuity", "python", examples, output, True)
    assert len(transfer) == 3
    assert all("--long" in command for command in transfer)


def test_prefixed_json_output_is_decoded():
    import tempfile

    with tempfile.TemporaryDirectory() as path:
        output = Path(path) / "stdout.txt"
        output.write_text('wrote output\n{"status": "ok"}\n', encoding="utf-8")
        assert studies._parse_stdout(output) == {"status": "ok"}


def test_changed_artifact_fails_verification(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        studies.verify(output)
