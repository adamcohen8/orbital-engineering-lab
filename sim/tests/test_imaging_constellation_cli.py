from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sim.pro_constellation_optimization import __main__ as cli


def _problem(path: Path) -> None:
    path.write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_optimization.v1"}),
        encoding="utf-8",
    )


class _ImagingApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def validate(self, path: Path) -> dict[str, object]:
        self.calls.append(("validate", (path,), {}))
        return {"schema_version": "oel.imaging_constellation_optimization.v1"}

    def run(self, path: Path, output: Path, **kwargs: object) -> dict[str, object]:
        self.calls.append(("run", (path, output), kwargs))
        return {"status": "complete"}

    def replay(self, output: Path) -> dict[str, object]:
        self.calls.append(("replay", (output,), {}))
        return {"status": "replayed"}

    def query(self, output: Path, candidate_id: str | None, **kwargs: Any) -> dict[str, object]:
        self.calls.append(("query", (output, candidate_id), kwargs))
        return {"status": "ok"}

    def query_window(self, output: Path, start_s: float, *, candidate_id: str | None) -> dict[str, object]:
        self.calls.append(("query_window", (output, start_s, candidate_id), {}))
        return {"status": "ok"}


class _PlotApi:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[Path, Path, dict[str, object]]] = []

    def plot_constellation_output(self, output_dir: Path, output_path: Path, **kwargs: object) -> Path:
        self.calls.append((output_dir, output_path, kwargs))
        self.path.write_bytes(b"png")
        self.path.with_suffix(".quality.json").write_text("{}\n", encoding="utf-8")
        return self.path


class _RefinementApi:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, object], dict[str, object], str]] = []

    def compare_refinement_runs(self, baseline: dict[str, object], refined: dict[str, object], *, score_field: str) -> dict[str, object]:
        self.calls.append((baseline, refined, score_field))
        return {"status": "stable"}


def test_imaging_problem_dispatches_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    problem = tmp_path / "problem.json"
    _problem(problem)
    api = _ImagingApi()
    monkeypatch.setattr(cli, "_imaging_api", lambda: api)

    assert cli.main(["validate", str(problem)]) == 0
    assert api.calls == [("validate", (problem,), {})]
    assert json.loads(capsys.readouterr().out)["status"] == "valid"


def test_imaging_problem_dispatches_solve_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem = tmp_path / "problem.json"
    _problem(problem)
    api = _ImagingApi()
    monkeypatch.setattr(cli, "_imaging_api", lambda: api)
    output = tmp_path / "evidence"

    assert cli.main(["solve", str(problem), "--output", str(output), "--max-new-evaluations", "2"]) == 0
    assert cli.main(["resume", str(problem), "--output", str(output)]) == 0
    assert api.calls[0][0] == "run"
    assert api.calls[0][2] == {"resume": False, "max_new_evaluations": 2}
    assert api.calls[1][2] == {"resume": True, "max_new_evaluations": None}


def test_imaging_output_dispatches_replay_and_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evidence"
    output.mkdir()
    (output / "imaging_constellation_manifest.json").write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_manifest.v1"}),
        encoding="utf-8",
    )
    api = _ImagingApi()
    monkeypatch.setattr(cli, "_imaging_api", lambda: api)

    assert cli.main(["replay", str(output)]) == 0
    assert cli.main(
        [
            "query",
            str(output),
            "--latitude-deg",
            "40",
            "--longitude-deg",
            "-105",
        ]
    ) == 0
    assert api.calls[0] == ("replay", (output,), {})
    assert api.calls[1] == (
        "query",
        (output, None),
        {"cell_id": None, "latitude_deg": 40.0, "longitude_deg": -105.0},
    )


def test_query_requires_a_complete_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evidence"
    output.mkdir()
    (output / "imaging_constellation_manifest.json").write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_manifest.v1"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_imaging_api", lambda: _ImagingApi())

    with pytest.raises(SystemExit):
        cli.main(["query", str(output), "--latitude-deg", "40"])


def test_query_window_dispatches_to_indexed_window_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evidence"
    output.mkdir()
    (output / "imaging_constellation_manifest.json").write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_manifest.v1"}),
        encoding="utf-8",
    )
    api = _ImagingApi()
    monkeypatch.setattr(cli, "_imaging_api", lambda: api)

    assert cli.main(["query", str(output), "candidate-2", "--window-start-s", "3600"]) == 0
    assert api.calls[-1] == ("query_window", (output, 3600.0, "candidate-2"), {})


def test_query_window_rejects_point_selector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evidence"
    output.mkdir()
    (output / "imaging_constellation_manifest.json").write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_manifest.v1"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_imaging_api", lambda: _ImagingApi())

    with pytest.raises(SystemExit):
        cli.main(["query", str(output), "--window-start-s", "3600", "--longitude-deg", "-105"])


def test_plot_dispatches_to_native_plot_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "evidence"
    output.mkdir()
    (output / "imaging_constellation_manifest.json").write_text(
        json.dumps({"schema_version": "oel.imaging_constellation_manifest.v1"}),
        encoding="utf-8",
    )
    rendered = tmp_path / "map.png"
    owner = _PlotApi(rendered)
    monkeypatch.setattr(cli, "_imaging_plot_api", lambda: owner)

    assert cli.main(
        [
            "plot",
            str(output),
            "--output",
            str(rendered),
            "--metric",
            "gap_s",
        ]
    ) == 0
    assert owner.calls[0][0:2] == (output, rendered)
    assert owner.calls[0][2]["metric"] == "gap_s"
    assert rendered.exists()


def test_compare_dispatches_to_refinement_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = tmp_path / "baseline.json"
    refined = tmp_path / "refined.json"
    baseline.write_text(json.dumps({"scores": {"a": {"status": "pass"}}}), encoding="utf-8")
    refined.write_text(json.dumps({"scores": {"a": {"status": "pass"}}}), encoding="utf-8")
    owner = _RefinementApi()
    monkeypatch.setattr(cli, "_imaging_refinement_api", lambda: owner)

    assert cli.main(["holdout-compare", str(baseline), str(refined), "--score-field", "holdout_fraction"]) == 0
    assert owner.calls == (
        [
            ({"scores": {"a": {"status": "pass"}}}, {"scores": {"a": {"status": "pass"}}}, "holdout_fraction")
        ]
    )


def test_compare_reads_two_native_optimizer_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from sim.imaging import constellation_optimization as optimizer
    from sim.tests.test_imaging_constellation_search_oracle import _install_member_loader, _problem

    monkeypatch.setattr(optimizer, "require_pro_feature", lambda _feature: None)
    payload, members = _problem(tmp_path)
    _install_member_loader(monkeypatch, optimizer, members)
    problem = tmp_path / "problem.json"
    problem.write_text(json.dumps(payload), encoding="utf-8")
    first = tmp_path / "first"
    second = tmp_path / "second"
    optimizer.run(problem, first)
    optimizer.run(problem, second)

    assert cli.main(["compare", str(first), str(second)]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["status"] == "stable"
    assert comparison["common_candidate_ids"]


def test_discriminator_refuses_symlinked_json(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"schema_version": "oel.imaging_constellation_optimization.v1"}), encoding="utf-8")
    alias = tmp_path / "alias.json"
    alias.symlink_to(target)
    assert cli._json_object(alias) is None
