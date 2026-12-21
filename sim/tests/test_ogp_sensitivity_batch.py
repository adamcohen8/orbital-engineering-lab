"""Mixed-regime, worker, budget and status checks for both native wheels."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim import rust_ogp_backend
from sim.dynamics.orbit import OGPSensitivities, iter_ogp_sensitivity_teme, ogp_sensitivity_teme_batch
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.execution.worker_budget import worker_budget_context

CONTROLS = json.loads(
    (Path(__file__).resolve().parents[2] / "rust/oel-orbit/benchmarks/ogp_differential_v1.json").read_text()
)["controls"]
LEO, GEO, HALF = (parse_tle_lines(*CONTROLS[k]) for k in ("leo", "geo", "molniya"))


@pytest.fixture
def batch():
    try:
        return rust_ogp_backend._sensitivity_class("OGPSensitivityBatch")
    except RuntimeError as exc:
        if "requires the optional" in str(exc) or "require a current" in str(exc):
            pytest.skip(str(exc))
        raise


def check_scalar(block):
    expected_errors = []
    for i, p in enumerate(block.elements):
        for j, t in enumerate(block.minutes[i]):
            row = block.rows[i, j]
            try:
                s = OGPSensitivities(p).sample(t)
            except ValueError as exc:
                expected_errors.append((block.object_start + i, block.time_start + j, str(exc)))
                assert row["validity"] == b"Error" and not row["time_available"]
                for key in ("state", "jacobian", "time_partial_per_min"):
                    assert np.isnan(row[key]).all()
                continue
            assert row["validity"].decode() == s["validity"]
            assert row["reason"].decode() == (s["reason"] or "")
            assert row["time_available"] == (s["time_partial_per_min"] is not None)
            for key in ("state", "jacobian", "time_partial_per_min"):
                if s[key] is None:
                    assert np.isnan(row[key]).all()
                else:
                    assert row[key].tobytes() == np.asarray(s[key], dtype="<f8").tobytes()
    assert block.errors == tuple(expected_errors)


def test_mixed_native_status_axes_and_partial_final_block(batch):
    elements = [
        LEO,
        GEO,
        HALF,
        replace(LEO, eccentricity=0),
        replace(LEO, eccentricity=1),
        replace(LEO, ephemeris_type="2"),
        replace(LEO, eccentricity=1e-7),
    ]
    ids = ["shared", "shared", "half", "singular", "invalid", "unsupported", "floor"]
    grid = np.array([1441.0, 720.0, -720.0, 0.0, 0.0, np.nan, 60.0])
    dense = ogp_sensitivity_teme_batch(elements, grid, source_ids=ids)
    assert dense.jacobian.shape == (7, 7, 6, 7)
    assert dense.state.shape == dense.time_partial_per_min.shape == (7, 7, 6)
    assert dense.rows["validity"][1, 1] == b"Smooth" and not dense.rows["time_available"][1, 1]
    assert dense.rows["validity"][3, 0] == b"Undefined"
    assert dense.rows["validity"][6, 0] == b"BranchLocal"
    assert not dense.rows.flags.writeable and not dense.minutes.flags.writeable
    check_scalar(dense)
    budget = 3 * (batch.OBJECT_BUDGET + len(grid) * batch.SAMPLE_BUDGET)
    blocks = list(iter_ogp_sensitivity_teme(elements, grid, source_ids=ids, memory_budget_bytes=budget))
    assert [b.object_start for b in blocks] == [0, 3, 6]
    assert all(b.reserved_bytes <= budget for b in blocks)
    assert [key for b in blocks for key in b.source_ids] == ids
    assert tuple(error for b in blocks for error in b.errors) == dense.errors
    assert b"".join(b.rows.tobytes() for b in blocks) == dense.rows.tobytes()


def test_time_slices_cache_only_own_history_and_recover(batch):
    stress = replace(
        HALF,
        epoch_jd_utc=2453911.83215444,
        mean_motion_rev_per_day=2.00491383,
        eccentricity=0.99,
        inclination_deg=90.0,
        raan_deg=279.0717,
        argp_deg=0.0,
        mean_anomaly_deg=0.0,
        bstar=0.00011873,
    )
    grid = np.array([[60.0, 600000.0, 500000.0, -721.0, 60.0], [-721.0, 721.0, 721.0, -720.0, 0.0]])
    budget = batch.OBJECT_BUDGET + 2 * batch.SAMPLE_BUDGET
    blocks = list(iter_ogp_sensitivity_teme([stress, GEO], grid, source_ids=["a", "b"], memory_budget_bytes=budget))
    assert [(b.object_start, b.time_start) for b in blocks] == [(i, j) for i in range(2) for j in (0, 2, 4)]
    assert "semi-latus rectum" in blocks[0].errors[0][2]
    assert np.isfinite(blocks[1].state[0, 0]).all()
    for b in blocks:
        assert b.initialization_s == 0 or b.time_start == 0
        check_scalar(b)


def test_parallel_bytes_error_order_and_scoped_cap(batch):
    elements = [LEO, GEO, HALF, replace(LEO, mean_motion_rev_per_day=-1)] * 3
    grid = np.arange(12 * 401).reshape(12, 401).astype(float)
    grid[:, 13] = np.inf
    kwargs = dict(source_ids=list(map(str, range(12))))
    serial = ogp_sensitivity_teme_batch(elements, grid, workers=1, **kwargs)
    with worker_budget_context(object_workers_per_run=2, campaign_workers=2, total_process_budget=6):
        parallel = ogp_sensitivity_teme_batch(elements, grid, workers=8, **kwargs)
    assert 1 <= parallel.workers_used <= parallel.workers_allocated <= 2
    assert parallel.rows.tobytes() == serial.rows.tobytes()
    assert parallel.errors == serial.errors == tuple(sorted(serial.errors))
    assert np.isnan(serial.state[7, 6]).all()
    for i in (0, 2, 5):
        assert serial.state[i, 6].tolist() == OGPSensitivities(elements[i]).sample(grid[i, 6])["state"]


def test_refuse_before_preparing_native_rows(batch, monkeypatch):
    def unexpected(*args):
        pytest.fail("initialized an oversized request")

    monkeypatch.setattr("sim.dynamics.orbit.ogp_sensitivity_batch._numeric_elements", unexpected)
    grid = np.broadcast_to(np.array(1.0), (1_000_000_000,))
    with pytest.raises(MemoryError, match="budget"):
        ogp_sensitivity_teme_batch([LEO], grid, source_ids=["a"])
    with pytest.raises(MemoryError, match="budget"):
        next(iter_ogp_sensitivity_teme([LEO], [1.0], source_ids=["a"], memory_budget_bytes=1))
    with pytest.raises(ValueError, match="memory budget"):
        batch([None], batch.OBJECT_BUDGET + batch.SAMPLE_BUDGET).sample_bytes(b"", 100, 1)


def test_reject_malformed_axes_and_worker_requests(batch):
    for times in ([], [[0], [1]], 1.0, ["0"]):
        with pytest.raises(ValueError, match="minutes"):
            ogp_sensitivity_teme_batch([LEO], times, source_ids=["a"])
    for options in (
        dict(source_ids=[]),
        dict(source_ids=[" "]),
        dict(source_ids=["a"], workers=True),
        dict(source_ids=["a"], memory_budget_bytes=0),
    ):
        with pytest.raises(ValueError):
            ogp_sensitivity_teme_batch([LEO], [0], **options)


def test_older_extensions_fail_explicitly(monkeypatch):
    monkeypatch.setattr(rust_ogp_backend, "_extension", lambda: object())
    monkeypatch.setattr(rust_ogp_backend, "import_module", lambda _: object())
    with pytest.raises(RuntimeError, match="require a current"):
        ogp_sensitivity_teme_batch([LEO], [0], source_ids=["a"])


def test_long_range_needs_only_one_time_block(batch):
    budget = batch.OBJECT_BUDGET + 2 * batch.SAMPLE_BUDGET
    blocks = iter_ogp_sensitivity_teme([GEO], range(10**10), source_ids=["x"], memory_budget_bytes=budget)
    assert next(blocks).minutes.tolist() == [[0.0, 1.0]]
    assert next(blocks).minutes.tolist() == [[2.0, 3.0]]
    nested = ogp_sensitivity_teme_batch([LEO, HALF], [[1, 2], [3, 4]], source_ids=["a", "b"])
    check_scalar(nested)
