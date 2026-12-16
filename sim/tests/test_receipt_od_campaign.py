from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.receipts import od_campaign


def _source(tmp_path: Path) -> dict[str, Path]:
    path = tmp_path / "observations.csv"
    path.write_text("epoch,value\n0,1\n", encoding="utf-8")
    return {"observations": path}


def _base_settings() -> dict:
    return {"solver": {"gain": 1.0, "noise": 0.5}}


def _fake_base(
    monkeypatch: pytest.MonkeyPatch, *, calls: list[tuple[str, dict, Path]], fail_above: float | None = None
) -> None:
    def fake_validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
        assert method.startswith("fake_")
        assert "iterations" not in settings
        assert sources
        assert settings["solver"]["gain"] is not None

    def fake_run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict:
        calls.append((method, settings, output_dir))
        gain = float(settings["solver"]["gain"])
        if fail_above is not None and gain > fail_above:
            raise RuntimeError("synthetic estimator divergence")
        output_dir.mkdir(parents=True, exist_ok=True)
        return {"metrics": {"fit_error": gain}, "summary": {"gain": gain}}

    monkeypatch.setattr(od_campaign.od_dispatch, "validate_method", fake_validate)
    monkeypatch.setattr(od_campaign.od_dispatch, "run_method", fake_run)


def _mc_settings(**overrides: object) -> dict:
    settings = {
        "base_method": "fake_batch",
        "base": _base_settings(),
        "iterations": 4,
        "master_seed": 1234,
        "variations": [{"parameter_path": "solver.gain", "mode": "uniform", "low": 0.0, "high": 1.0}],
    }
    settings.update(overrides)
    return settings


def test_monte_carlo_design_is_seeded_and_failures_are_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls, fail_above=0.75)
    sources = _source(tmp_path)

    first = od_campaign.run("od_monte_carlo", _mc_settings(), sources, tmp_path / "first")
    second = od_campaign.run("od_monte_carlo", _mc_settings(), sources, tmp_path / "second")

    first_design = [(row["case_id"], row["seed"], row["sampled_parameters"]) for row in first["cases"]]
    second_design = [(row["case_id"], row["seed"], row["sampled_parameters"]) for row in second["cases"]]
    assert first_design == second_design
    assert first["case_count"] == 4
    assert first["failed_count"] >= 1
    assert first["status"] == "partial"
    assert (tmp_path / "first" / "od_campaign_receipt.json").is_file()
    assert json.loads((tmp_path / "first" / "od_campaign_receipt.json").read_text()) == first
    assert all(path.name.startswith("mc_") for _, _, path in calls)


def test_monte_carlo_impossible_constraint_is_a_retained_case_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    settings = _mc_settings(
        iterations=2,
        max_attempts=3,
        constraints=[{"left_path": "solver.gain", "op": ">", "right_value": 99.0}],
    )
    report = od_campaign.run("od_monte_carlo", settings, _source(tmp_path), tmp_path / "out")
    assert report["failed_count"] == 2
    assert not calls
    assert all(row["error"]["type"] == "ValueError" for row in report["cases"])


@pytest.mark.parametrize(
    ("design", "extra", "expected_count"),
    [
        ("one_at_a_time", {"parameters": [{"path": "solver.gain", "values": [0.1, 0.2]}]}, 2),
        (
            "lhs",
            {"samples": 3, "parameters": [{"path": "solver.gain", "distribution": "uniform", "low": 0.1, "high": 0.2}]},
            3,
        ),
        (
            "two_parameter_grid",
            {
                "parameters": [
                    {"path": "solver.gain", "values": [0.1, 0.2]},
                    {"path": "solver.noise", "values": [0.3, 0.4, 0.5]},
                ]
            },
            6,
        ),
    ],
)
def test_sensitivity_designs_are_reproducible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    design: str,
    extra: dict,
    expected_count: int,
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    settings = {"base_method": "fake_batch", "base": _base_settings(), "master_seed": 22, "design": design, **extra}
    first = od_campaign.run("od_sensitivity", settings, _source(tmp_path), tmp_path / f"{design}-one")
    second = od_campaign.run("od_sensitivity", settings, _source(tmp_path), tmp_path / f"{design}-two")
    assert first["case_count"] == expected_count
    assert [(row["seed"], row["sampled_parameters"]) for row in first["cases"]] == [
        (row["seed"], row["sampled_parameters"]) for row in second["cases"]
    ]
    assert first["sensitivity"]["ranking"]


def test_comparison_uses_common_draws_and_reports_paired_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    settings = {
        "base": _base_settings(),
        "cases": 3,
        "master_seed": 77,
        "variations": [{"parameter_path": "solver.noise", "mode": "uniform", "low": 0.0, "high": 1.0}],
        "comparison": {
            "paired": True,
            "estimators": [
                {"name": "reference", "method": "fake_reference", "settings": {}},
                {"name": "candidate", "method": "fake_candidate", "settings": {"solver": {"gain": 2.0}}},
            ],
        },
    }
    report = od_campaign.run("od_comparison", settings, _source(tmp_path), tmp_path / "out")
    assert report["case_count"] == 3
    assert report["comparison"]["paired"] is True
    assert report["comparison"]["deltas"]["candidate"]["paired_count"] == 3
    assert all(row["matched_case"] and row["disposition"] == "completed" for row in report["cases"])
    assert all(row["stream_id"] == row["common_draw_id"] for row in report["cases"])
    assert all("solver.noise" in row["sampled_parameters"] for row in report["cases"])
    assert {call[0] for call in calls} == {"fake_reference", "fake_candidate"}


def test_campaign_rejects_missing_master_seed_and_nested_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    with pytest.raises(ValueError, match="master_seed"):
        od_campaign.validate("od_monte_carlo", {"base": _base_settings(), "iterations": 1}, _source(tmp_path))
    with pytest.raises(ValueError, match="nested campaign"):
        od_campaign.validate(
            "od_monte_carlo",
            {"base": _base_settings(), "master_seed": 1, "iterations": 1, "campaign": {"campaign": {}}},
            _source(tmp_path),
        )


def test_compact_retention_keeps_digest_and_metrics_without_full_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    report = od_campaign.run(
        "od_monte_carlo",
        _mc_settings(iterations=1, retention="compact"),
        _source(tmp_path),
        tmp_path / "out",
    )
    row = report["cases"][0]
    assert row["result"] is None
    assert row["result_retained"] is False
    assert row["result_sha256"]
    assert row["metrics"]["fit_error"] is not None


def test_resume_reuses_identity_checked_case_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict, Path]] = []
    _fake_base(monkeypatch, calls=calls)
    settings = _mc_settings(iterations=2)
    first = od_campaign.run("od_monte_carlo", settings, _source(tmp_path), tmp_path / "resume")
    first_call_count = len(calls)
    resumed = od_campaign.run(
        "od_monte_carlo",
        {**settings, "resume": True},
        _source(tmp_path),
        tmp_path / "resume",
    )
    assert resumed["cases"] == first["cases"]
    assert len(calls) == first_call_count


def test_resume_refuses_corrupted_results_changed_base_and_changed_inputs(tmp_path, monkeypatch):
    calls = []
    _fake_base(monkeypatch, calls=calls)
    settings = _mc_settings(iterations=2, resume=True)
    sources = _source(tmp_path)
    target = tmp_path / "resume"
    od_campaign.run("od_monte_carlo", settings, sources, target)
    with pytest.raises(ValueError, match="resume identity"):
        od_campaign.run("od_monte_carlo", {**settings, "master_seed": 23}, sources, target)
    case = next((target / "cases").glob("*.json"))
    row = json.loads(case.read_text())
    row["disposition"] = "failed"
    case.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="integrity"):
        od_campaign.run("od_monte_carlo", settings, sources, target)
    sources["observations"].write_text("epoch,value\n0,9\n")
    with pytest.raises(ValueError, match="resume identity"):
        od_campaign.run("od_monte_carlo", settings, sources, target)
