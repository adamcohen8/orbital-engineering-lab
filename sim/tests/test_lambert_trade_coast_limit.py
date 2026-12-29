"""The sampled transfer trade must stay inside the two-burn coast envelope."""

import pytest

from sim.trajectory_targeting import two_burn


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_over_limit_samples_are_reported_without_solver_work(backend, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an over-limit candidate reached the Lambert solver")

    monkeypatch.setattr(two_burn, "solve_lambert_universal_variable", unexpected)
    monkeypatch.setattr(two_burn, "solve_lambert_universal_variable_batch", unexpected)
    spec = two_burn.TwoBurnSpec(7000, 12000, max_coast_s=500, coast_step_s=0.1)
    result = two_burn.lambert_time_trade(spec, fractions=(0.9, 1.0, 1.1), numeric_backend=backend)
    assert result["selected_fraction"] is result["selected_delta_v_m_s"] is None
    assert [row["fraction"] for row in result["candidates"]] == [0.9, 1.0, 1.1]
    for row in result["candidates"]:
        assert row["time_of_flight_s"] > spec.max_coast_s
        assert not row["verified"]
        assert "max_coast_s" in row["failure_reason"]


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("fraction", [0.9, 1.0])
def test_exact_coast_limit_includes_lambert_and_hohmann_samples(backend, fraction):
    duration = two_burn.hohmann_reference(two_burn.TwoBurnSpec(7000, 12000))["transfer_time_s"]
    spec = two_burn.TwoBurnSpec(7000, 12000, max_coast_s=duration * fraction)
    # Interleave rejected and admissible samples to exercise batch index mapping.
    result = two_burn.lambert_time_trade(spec, fractions=(1.1, 0.9, 1.0), numeric_backend=backend)
    assert result["selected_fraction"] == fraction
    late, early, hohmann = result["candidates"]
    assert not late["verified"] and early["verified"]
    assert hohmann["verified"] is (fraction == 1.0)
