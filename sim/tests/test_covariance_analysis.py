from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sim.execution import covariance as covariance_module
from sim.execution import run_simulation_config_file


def test_public_covariance_review_queries_are_discoverable_by_table() -> None:
    from integrations.oel_mcp.resources import _saved_query_payload
    from sim.agent_task.runner import _default_inspection_queries
    from sim.review.queries import get_saved_review_query, list_saved_review_queries

    class CovarianceWorkspace:
        def __init__(self, tables: list[str], present: dict[str, int] | None = None) -> None:
            self._tables = tables
            self._present = dict(present or {})

        def tables(self) -> list[str]:
            return list(self._tables)

        def saved_views(self) -> list[dict[str, str]]:
            return []

        def query(self, _sql: str, *, max_rows: int) -> SimpleNamespace:
            assert max_rows == 1
            return SimpleNamespace(rows=[self._present])

    tables = [
        "run_metadata",
        "covariance_state",
        "object_state_covariance",
        "relative_covariance",
        "conjunction_screening",
    ]
    names = {
        "object_covariance_summary",
        "object_covariance_provenance",
        "relative_covariance_summary",
        "relative_covariance_history",
        "closest_approach_screening",
    }
    workspace = CovarianceWorkspace(tables, {table: 1 for table in tables if table != "run_metadata"})
    available = {query.name: query for query in list_saved_review_queries(workspace=workspace)}
    assert names.issubset(available)
    assert all(available[name].maturity == "supported" for name in names)
    assert all(available[name].allow_empty for name in names)
    assert all(get_saved_review_query(name) is not None for name in names)

    public_names = {item["name"] for item in _saved_query_payload()["queries"]}
    assert names.issubset(public_names)

    covariance_only = CovarianceWorkspace(
        ["run_metadata", "covariance_state"], {"covariance_state": 1}
    )
    covariance_only_names = {
        query.name for query in list_saved_review_queries(workspace=covariance_only)
    }
    assert "object_covariance_summary" in covariance_only_names
    assert not (names - {"object_covariance_summary"}) & covariance_only_names

    default_names = set(_default_inspection_queries(workspace))
    assert "object_covariance_summary" in default_names
    assert "relative_covariance_summary" in default_names
    assert "closest_approach_screening" in default_names


def _covariance_config(output_dir: Path) -> dict:
    return {
        "scenario_name": "covariance_analysis_smoke",
        "scenario_description": "Short covariance analysis smoke case",
        "metadata": {"owner": "pro"},
        "objects": {
            "target": {
                "kind": "satellite",
                "enabled": True,
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                },
            },
            "chaser": {
                "kind": "satellite",
                "enabled": True,
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "relative_to": "target",
                    "relative_ric_rect": [1.0, 0.0, 0.0, -0.001, 0.0, 0.0],
                },
                "flight_software": {
                    "stack": "fsw.passive",
                    "hardware_profile": "hardware.passive.v1",
                },
            },
        },
        "simulator": {
            "duration_s": 2.0,
            "dt_s": 1.0,
            "termination": {"earth_impact_enabled": False},
            "dynamics": {"attitude": {"enabled": False}, "orbit": {"j2": True}},
        },
        "outputs": {
            "output_dir": str(output_dir),
            "mode": "save",
            "stats": {"print_summary": False, "save_json": True, "save_full_log": True},
            "plots": {"enabled": False, "figure_ids": []},
            "animations": {"enabled": False, "types": []},
            "review": {"enabled": True, "detail": "standard"},
        },
        "analysis": {
            "enabled": True,
            "study_type": "covariance",
            "covariance": {
                "objects": {
                    "target": {"frame": "eci", "position_sigma_km": 0.01, "velocity_sigma_km_s": 1e-5},
                    "chaser": {"frame": "eci", "position_sigma_km": 0.02, "velocity_sigma_km_s": 2e-5},
                },
                "pairs": [
                    {
                        "deputy_id": "chaser",
                        "chief_id": "target",
                        "collision_screening": {"enabled": True, "hard_body_radius_m": 20.0},
                    }
                ],
                "finite_difference": {"position_step_km": 0.001, "velocity_step_km_s": 1e-6},
            },
        },
    }


def test_covariance_uses_command_applied_over_each_interval(monkeypatch) -> None:
    captured: list[np.ndarray] = []

    def fake_stm(**kwargs):
        captured.append(np.asarray(kwargs["command_accel_eci_km_s2"], dtype=float))
        return np.eye(6)

    monkeypatch.setattr(covariance_module, "_finite_difference_stm", fake_stm)
    cfg = SimpleNamespace(
        analysis=SimpleNamespace(
            covariance=SimpleNamespace(
                finite_difference=SimpleNamespace(position_step_km=1e-3, velocity_step_km_s=1e-6),
                process_noise=SimpleNamespace(enabled=False, acceleration_sigma_km_s2=0.0),
            )
        )
    )
    engine = SimpleNamespace(
        t_s=np.array([0.0, 1.0]),
        agents={"sat": SimpleNamespace(dynamics=object())},
        base_environment={},
    )
    covariance_module._propagate_object_covariance(
        cfg=cfg,
        engine=engine,
        object_id="sat",
        truth_hist=np.array([[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [7000.0, 7.5, 0.0, 0.0, 7.5, 0.0]]),
        thrust_hist=np.array([[np.nan, np.nan, np.nan], [1e-5, 2e-5, 3e-5]]),
        initial_covariance=np.eye(6),
        numeric_backend="python",
    )

    np.testing.assert_allclose(captured, [np.array([1e-5, 2e-5, 3e-5])])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_covariance_rejects_steps_that_collapse_at_orbital_scale(backend):
    from sim.dynamics.model import OrbitalAttitudeDynamics
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2

    options = SimpleNamespace(
        finite_difference=SimpleNamespace(position_step_km=1e-16, velocity_step_km_s=1e-6),
        process_noise=SimpleNamespace(enabled=False),
    )
    cfg = SimpleNamespace(analysis=SimpleNamespace(covariance=options))
    dynamics = OrbitalAttitudeDynamics(mu_km3_s2=EARTH_MU_KM3_S2, inertia_kg_m2=np.eye(3))
    engine = SimpleNamespace(
        t_s=np.arange(3.0), agents={"sat": SimpleNamespace(dynamics=dynamics)}, base_environment={},
    )
    truth = np.tile([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], (3, 1))
    with pytest.raises(ValueError, match="not representable"):
        covariance_module._propagate_object_covariance(
            cfg=cfg, engine=engine, object_id="sat", truth_hist=truth, thrust_hist=np.zeros((3, 3)),
            initial_covariance=np.eye(6), numeric_backend=backend,
        )


def test_jacobian_covariance_rejects_floating_point_overflow() -> None:
    # Both singular values are above the numerical rank threshold, but the
    # inverse square of the weak direction cannot be represented in float64.
    # Returning inf here would turn an otherwise finite fit into a misleading
    # covariance product.
    from sim.estimation.covariance import covariance_from_jacobian

    with pytest.raises(ValueError, match="non-finite"):
        covariance_from_jacobian(
            np.diag([1.0e-145, 1.0e-160]),
            np.zeros(2),
            scale_policy="absolute",
        )


def test_covariance_analysis_writes_artifacts_and_review_tables(tmp_path: Path) -> None:
    cfg_path = tmp_path / "covariance.yaml"
    outdir = tmp_path / "covariance_output"
    cfg_path.write_text(yaml.safe_dump(_covariance_config(outdir), sort_keys=False), encoding="utf-8")

    result = run_simulation_config_file(cfg_path)

    run = dict(result["run"])
    assert run["covariance_analysis"]["method"] == "finite_difference_stm"
    assert sorted(run["covariance_analysis"]["objects"]) == ["chaser", "target"]
    assert run["covariance_analysis"]["pairs"] == ["chaser:target"]
    assert Path(run["covariance_outputs"]["summary_json"]).is_file()
    assert Path(run["covariance_outputs"]["object_history_csv"]).is_file()
    assert Path(run["covariance_outputs"]["pair_history_csv"]).is_file()
    assert Path(run["covariance_outputs"]["report_md"]).is_file()
    assert Path(run["covariance_outputs"]["object_sigma_png"]).is_file()
    assert Path(run["covariance_outputs"]["relative_screen_png"]).is_file()
    assert Path(run["covariance_outputs"]["conjunction_screening_csv"]).is_file()
    assert Path(run["covariance_outputs"]["conjunction_screening_json"]).is_file()
    assert Path(run["covariance_outputs"]["conjunction_screening_png"]).is_file()

    summary = json.loads((outdir / "master_run_summary.json").read_text(encoding="utf-8"))
    assert summary["covariance_analysis"]["object_count"] == 2
    assert "chaser:target" in summary["covariance_analysis"]["final_by_pair"]
    assert "chaser:target" in summary["covariance_analysis"]["final_by_conjunction_screen"]

    with sqlite3.connect(outdir / "review" / "run.sqlite") as conn:
        cov_count = conn.execute("SELECT COUNT(*) FROM covariance_state").fetchone()[0]
        full_cov_count = conn.execute("SELECT COUNT(*) FROM object_state_covariance").fetchone()[0]
        rel_count = conn.execute("SELECT COUNT(*) FROM relative_covariance").fetchone()[0]
        conjunction_count = conn.execute("SELECT COUNT(*) FROM conjunction_screening").fetchone()[0]
        final_sigma = conn.execute(
            "SELECT sigma_rel_pos_3d_km FROM relative_covariance ORDER BY time_s DESC LIMIT 1"
        ).fetchone()[0]
        pc = conn.execute("SELECT pc_screening FROM conjunction_screening LIMIT 1").fetchone()[0]

    assert cov_count == 6
    assert full_cov_count == 6
    assert rel_count == 3
    assert conjunction_count == 1
    assert final_sigma > 0.0
    # The two-second fixture is still closing at the final sample.
    assert pc is None

    from sim.review import ReviewWorkspace, get_saved_review_query

    with ReviewWorkspace.open(outdir) as workspace:
        for name in (
            "object_covariance_summary",
            "object_covariance_provenance",
            "relative_covariance_summary",
            "relative_covariance_history",
            "closest_approach_screening",
        ):
            query = get_saved_review_query(name, workspace=workspace)
            assert query is not None
            result = workspace.query(query.sql, max_rows=10, max_vm_steps=query.max_vm_steps)
            assert result.row_count > 0


def test_rust_covariance_trials_preserve_complete_analysis_rows(tmp_path: Path) -> None:
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "covariance_orbit_trials_bytes"):
        pytest.skip("installed Rust wheel predates covariance orbit batching")
    outputs = {}
    for backend in ("python", "rust"):
        outdir = tmp_path / backend
        config = _covariance_config(outdir)
        config["simulator"]["duration_s"] = 30.0
        config["analysis"]["covariance"]["numeric_backend"] = backend
        path = tmp_path / f"{backend}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        run_simulation_config_file(path)
        outputs[backend] = outdir
    for filename in (
        "covariance_object_history.csv", "covariance_pair_history.csv",
        "conjunction_screening.csv",
    ):
        with (outputs["python"] / filename).open(newline="", encoding="utf-8") as stream:
            python_rows = list(csv.DictReader(stream))
        with (outputs["rust"] / filename).open(newline="", encoding="utf-8") as stream:
            rust_rows = list(csv.DictReader(stream))
        assert len(rust_rows) == len(python_rows)
        for actual, expected in zip(rust_rows, python_rows, strict=True):
            assert actual.keys() == expected.keys()
            for key in actual:
                if actual[key] == expected[key]:
                    continue
                assert float(actual[key]) == pytest.approx(float(expected[key]), rel=1e-12, abs=2e-9)
