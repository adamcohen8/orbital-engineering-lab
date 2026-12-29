from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_simulation

CLI = Path(run_simulation.__file__)


def _run_cli(config: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), "--config", str(config), *options],
        cwd=CLI.parent,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def passive_config(tmp_path: Path) -> Path:
    source = CLI.parent / "agents/examples/public_agent_single_satellite.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["simulator"]["duration_s"] = 10.0
    config["outputs"]["output_dir"] = str(tmp_path / "run")
    path = tmp_path / "passive.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_ogp_absolute_stop_records_one_short_final_step(tmp_path: Path) -> None:
    from sim.review import ReviewWorkspace

    fixture = CLI.parent / "agents/examples/public_agent_ogp_sgp4_propagation.yaml"
    cfg = yaml.safe_load(fixture.read_text(encoding="utf-8"))
    simulator = cfg["simulator"]
    del simulator["duration_s"]
    start = simulator["initial_jd_utc"]
    stop = start + 23 / 86400.0
    simulator.update(dt_s=10.0, end_jd_utc=stop)
    cfg["outputs"]["output_dir"] = str(tmp_path / "run")
    path = tmp_path / "stop.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    for options in [("--validate-only",), ()]:
        result = _run_cli(path, *options)
        assert result.returncode == 0, result.stdout + result.stderr
    with ReviewWorkspace.open(tmp_path / "run") as review:
        rows = review.query("SELECT time_s FROM time_samples ORDER BY sample_index").rows
    assert [row["time_s"] for row in rows] == [0.0, 10.0, 20.0, (stop - start) * 86400.0]


def test_cli_output_guard_refuses_nonempty_directory(tmp_path: Path, passive_config: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    prior = output / "prior.txt"
    prior.write_text("durable evidence", encoding="utf-8")

    result = _run_cli(passive_config)

    assert result.returncode == 1
    assert "refusing to overwrite or mix prior evidence" in result.stderr
    assert "--overwrite-output" in result.stderr
    assert prior.read_text(encoding="utf-8") == "durable evidence"


def test_cli_output_guard_archives_prior_evidence_when_explicit(tmp_path: Path, passive_config: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    (output / "prior.txt").write_text("durable evidence", encoding="utf-8")

    validation = _run_cli(passive_config, "--validate-only")
    assert validation.returncode == 0, validation.stdout + validation.stderr
    result = _run_cli(passive_config, "--overwrite-output")
    assert result.returncode == 0, result.stdout + result.stderr

    archives = list(tmp_path.glob("run.previous-*"))
    assert len(archives) == 1
    assert (archives[0] / "prior.txt").read_text(encoding="utf-8") == "durable evidence"
    assert (output / "review/run.sqlite").is_file()
    assert (output / "output_replacement_manifest.json").is_file()


def test_cli_output_guard_refuses_low_disk_headroom(tmp_path: Path, passive_config: Path, monkeypatch) -> None:
    usage = SimpleNamespace(total=1024, used=1023, free=1)
    monkeypatch.setattr(run_simulation, "shutil", SimpleNamespace(disk_usage=lambda _path: usage))
    monkeypatch.setattr(sys, "argv", [str(CLI), "--config", str(passive_config)])

    with pytest.raises(SystemExit, match="insufficient filesystem headroom"):
        run_simulation.main()

    assert not (tmp_path / "run").exists()


def test_safe_validation_labels_structural_scope(tmp_path: Path, passive_config: Path) -> None:
    result = _run_cli(passive_config, "--safe-validate")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "SKIPPED (safe validation does not import plugins)" in result.stdout
    assert "STRUCTURALLY OK" in result.stdout
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("mode", ["--safe-validate", "--validate-only"])
def test_cli_validation_reports_malformed_yaml(tmp_path: Path, mode: str) -> None:
    config = tmp_path / "malformed.yaml"
    config.write_text("objects: [\n", encoding="utf-8")
    result = _run_cli(config, mode)

    assert result.returncode == 1
    assert "OEL config validation failed" in result.stderr
    assert str(config) in result.stderr
    assert "line 2" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_admission_uses_selected_review_storage(tmp_path, passive_config, monkeypatch, capsys):
    config = yaml.safe_load(passive_config.read_text())
    config["simulator"].update(duration_s=86400, dt_s=1)
    config["outputs"].update(review={"enabled": True, "detail": "standard"})
    config["outputs"]["stats"] = {"save_full_log": False}
    passive_config.write_text(yaml.safe_dump(config))
    cfg = run_simulation.load_simulation_yaml(passive_config)
    estimate = run_simulation._print_resource_estimate(cfg)
    text = capsys.readouterr().out
    assert "Est Wall Time" in text and "Est Output" in text
    assert estimate.estimated_output_mb > 400
    # The former 2 KiB/sample check would have accepted this volume.
    usage = SimpleNamespace(free=300 * 1024**2)
    monkeypatch.setattr(run_simulation, "shutil", SimpleNamespace(disk_usage=lambda _path: usage))
    with pytest.raises(SystemExit, match="insufficient filesystem headroom"):
        run_simulation._prepare_cli_output_directory(cfg, overwrite=False, allow_unsafe=False)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("workflow", ["--campaign", "--controller-bench"])
@pytest.mark.parametrize("request_flag", ["--save-study", "--export-study", "--study-set", "--study-output"])
def test_study_actions_cannot_start_a_batch_workflow(workflow, request_flag, tmp_path, monkeypatch, capsys) -> None:
    value = "simulator.dt_s=1" if request_flag == "--study-set" else str(tmp_path / "study")
    monkeypatch.setattr(sys, "argv", [str(CLI), workflow, str(tmp_path / "absent.yaml"), request_flag, value])
    with pytest.raises(SystemExit) as stopped:
        run_simulation.main()
    assert stopped.value.code == 2
    assert "study authoring" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
