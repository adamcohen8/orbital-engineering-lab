"""Check optical backend selection with a nonempty collection and footprint."""

import json
from pathlib import Path

import pytest

from sim.analysis.collection_opportunity import assess_collection_opportunities


@pytest.mark.parametrize("backend", [None, "rust", "python"])
def test_collection_dispatches_selected_optical_arithmetic(monkeypatch, backend):
    import oel_rust_orbit as native

    from sim.analysis import conjunction_workflow

    path = Path(__file__).resolve().parents[2] / "examples/collection/public_equatorial_optical_collection.json"
    problem = json.loads(path.read_text(encoding="utf-8"))
    problem.update(duration_s=20.0, resources={"enabled": False})
    problem.pop("numeric_backend", None)
    if backend is not None:
        problem["numeric_backend"] = backend

    propagated = []
    original_propagator = conjunction_workflow._propagator

    def record_propagator(*args, **kwargs):
        propagated.append(kwargs["numeric_backend"])
        return original_propagator(*args, **kwargs)

    monkeypatch.setattr(conjunction_workflow, "_propagator", record_propagator)
    calls = set()

    def record(symbol):
        original = getattr(native, symbol)

        def tracked(*args, **kwargs):
            calls.add(symbol)
            return original(*args, **kwargs)

        monkeypatch.setattr(native, symbol, tracked)

    symbols = {
        "coverage_refine_transitions",
        "optical_pointing",
        "optical_gimbal_vector",
        "imaging_optical_quality_metrics",
        "coverage_intersect_rays_wgs84_bytes",
    }
    for symbol in symbols:
        record(symbol)
    result = assess_collection_opportunities(problem)
    assert result["summary"]["accepted_opportunity_count"] == 1
    assert result["opportunity_candidates"][0]["midpoint_footprint"]["disposition"] == "complete"
    assert result["normalized_problem"]["numeric_backend"] == (backend or "rust")
    assert propagated == [backend or "rust"]
    assert calls == (set() if backend == "python" else symbols)
