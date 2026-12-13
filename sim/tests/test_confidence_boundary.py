"""Analytic oracles for budgeted exploration, independent of any solver."""

from copy import deepcopy
from itertools import product

import pytest

from sim.analysis.confidence_boundary import boundary_plan, explore, verify_boundary

LIMIT = dict(id="thermal", metric="peak_temp_k", units="K", operator="less_than_or_equal", limit=335)


def _axis(path="x", levels=(0.0, 1.0), width=1 / 128):
    return dict(parameter_path=path, units="m", values=list(levels), width=width)


def _plan(*axes, **overrides):
    return boundary_plan(
        **(
            dict(
                axes=list(axes) or [_axis()],
                source={"model": "analytic"},
                requirements=[LIMIT],
                max_calls=50,
                max_depth=10,
                exploration_fraction=0,
            )
            | overrides
        )
    )


def _sample(value, regime="fixed"):
    return dict(status="completed", regime=regime, evidence=dict(peak_temp_k=335 + value))


def _mixed(packet):
    return [c for c in packet["cells"] if c["status"] == "mixed"]


def test_bisection_preserves_evidence_and_saves_calls_against_dense_reference():
    seen = []
    plan = _plan(holdouts=[{"x": 0.37}, {"x": 0.39}])

    def runner(p):
        seen.append(p["x"])
        return _sample(p["x"] - 0.38)

    packet = explore(plan, runner)
    assert seen[-2:] == [0.37, 0.39] and len(seen) == len(set(seen))
    assert [r["status"] for r in packet["holdouts"]] == ["passed", "failed"]
    assert packet["confirmation_trials"] == 0
    assert len(_mixed(packet)) == 1
    cell = _mixed(packet)[0]
    lo, hi = cell["bounds"][0]
    assert lo <= 0.38 < hi and hi - lo <= 1 / 128 and cell["stop"] == "width"
    dense = {i / 128: ("passed" if i / 128 <= 0.38 else "failed") for i in range(129)}
    assert packet["coverage"]["search_calls"] == 9
    assert len(dense) - len(packet["cases"]) == 120
    for row in packet["cases"]:
        assert row["status"] == dense[row["point"]["x"]]
    assert packet["worst_by_requirement"]["thermal"]["margin"] == pytest.approx(-0.62)
    assert verify_boundary(packet, expected_plan_sha256=plan["plan_sha256"]) == packet
    for field in ("cells", "holdouts", "cases"):
        bad = deepcopy(packet)
        bad[field].pop()
        with pytest.raises(ValueError):
            verify_boundary(bad, expected_plan_sha256=plan["plan_sha256"])


def test_separated_bands_and_tangent():
    levels = tuple(i / 8 for i in range(9))
    roots = (0.1, 0.3, 0.6, 0.8)
    packet = explore(_plan(_axis(levels=levels)), lambda p: _sample(min(abs(p["x"] - 0.2), abs(p["x"] - 0.7)) - 0.1))
    cells = _mixed(packet)
    assert len(cells) == 4
    for root in roots:
        assert any(c["bounds"][0][0] <= root <= c["bounds"][0][1] and c["widths"][0] <= 1 / 128 for c in cells)
    tangent = explore(_plan(_axis(levels=levels)), lambda p: _sample((p["x"] - 0.5) ** 2))
    assert len(_mixed(tangent)) == 2
    assert sum(r["status"] == "passed" for r in tangent["cases"]) == 1


@pytest.mark.parametrize(
    "stop,limits",
    [
        ("call_limit", dict(max_calls=3)),
        ("storage_limit", dict(max_storage_bytes=3 * 16384)),
        ("depth_limit", dict(max_depth=1)),
        ("reserved_holdout", dict(holdouts=[{"x": 0.5}])),
    ],
)
def test_stops_leave_honest_wide_bracket(stop, limits):
    packet = explore(_plan(**limits), lambda p: _sample(p["x"] - 0.4))
    cell = _mixed(packet)[0]
    assert cell["stop"] == stop and cell["widths"][0] > 1 / 128
    assert cell["bounds"][0][0] <= 0.4 <= cell["bounds"][0][1]


def test_2d_circle_and_cached_centers_match_independent_grid():
    axes = [_axis("x", width=1 / 8), _axis("y", width=1 / 8)]
    calls = []

    def solve(p):
        x, y = p["x"], p["y"]
        calls.append((x, y))
        return _sample((x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.3**2)

    packet = explore(_plan(*axes, max_calls=289), solve)
    dense = {(i / 16, j / 16): (i - 8) ** 2 + (j - 8) ** 2 <= 4.8**2 for i, j in product(range(17), repeat=2)}
    assert _mixed(packet) and all(c["widths"] == [1 / 8, 1 / 8] for c in _mixed(packet))
    assert len(calls) == len(set(calls)) < len(dense)
    for pt, r in zip(calls, packet["cases"], strict=True):
        assert dense[pt] == (r["status"] == "passed")
    assert sum(c["widths"][0] * c["widths"][1] for c in packet["cells"]) == 1


def test_uniform_exploration_can_find_an_island_but_cannot_exclude_one():
    axes = [_axis("x", width=0.0625), _axis("y", width=0.0625)]

    def run(x):
        return explore(
            _plan(*axes, max_calls=65, exploration_fraction=0.25),
            lambda p: _sample((p["x"] - x) ** 2 + (p["y"] - 0.25) ** 2 - 0.001),
        )

    found = run(0.25)
    assert found["coverage"]["exploration_calls"] > 0 and _mixed(found)
    missed = run(0.29)
    assert not _mixed(missed) and missed["coverage"]["disconnected_islands_possible"]
    assert missed["coverage"]["unobserved_interiors"] == "untested"


@pytest.mark.parametrize("status", ["out_of_domain", "uncertain", "error"])
def test_invalid_hole_blocks_interpolation(status):
    def runner(p):
        if p["x"] == 0.5:
            if status == "error":
                raise RuntimeError("bad solve")
            return dict(status=status, reason="unsupported or noisy")
        return _sample(p["x"] - 0.4)

    packet = explore(_plan(_axis(), _axis("y")), runner)
    assert len(packet["cases"]) == 5 and not _mixed(packet)
    assert packet["cells"][0]["status"] == status and packet["cells"][0]["stop"] == "unresolved"


def test_regime_change_is_not_a_smooth_root():
    packet = explore(_plan(), lambda p: _sample(p["x"] - 0.4, "a" if p["x"] <= 0.4 else "b"))
    assert not _mixed(packet)
    assert any(c["status"] == "discontinuous" and c["stop"] == "width" for c in packet["cells"])


def test_budget_and_frozen_inputs():
    for kwargs in [
        dict(max_calls=1),
        dict(max_calls=True),
        dict(max_depth=-1),
        dict(holdouts=[{"x": 0}]),
        dict(axes=[_axis(width=0)]),
        dict(axes=[_axis(), _axis()]),
    ]:
        with pytest.raises(ValueError):
            _plan(**kwargs)
    plan = _plan()
    plan["max_calls"] = 30
    with pytest.raises(ValueError):
        explore(plan, lambda p: pytest.fail())
    with pytest.raises(ValueError, match="storage"):
        explore(_plan(case_bytes=12), lambda p: _sample(1))


def test_asymmetric_width_preserves_center_witness_and_noisy_draws_are_rejected():
    packet = explore(
        _plan(_axis(width=1), _axis("y", width=0.5)), lambda p: _sample(-1 if p == {"x": 0.5, "y": 0.5} else 1)
    )
    assert len(_mixed(packet)) == 4
    assert all(c["transition"] for c in _mixed(packet))
    with pytest.raises(ValueError, match="noisy"):
        explore(_plan(), lambda p: dict(_sample(0), noisy=True))
