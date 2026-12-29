"""Offline ONP replay against independently propagated Orekit 13.1.7 arcs.

Regenerate from the repository root with Temurin 21.0.13.1+2 in source mode.
Use a classpath containing Orekit 13.1.7 and Hipparchus 4.0.3 only (core,
filtering, fitting, geometry, ode, optim, stat). No external data are read.

java -cp 'lib/*' sim/tests/external_references/OrekitOrbitLifetimeReference.java reference.csv 10

Changing the maximum DP853 step from 30 to 10 seconds changed the six event
times by less than 7 ns. The fixture uses the 10-second maximum. OEL uses RK4.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

from sim.analysis.orbit_lifetime import (
    OrbitLifetimeProblem,
    assess_orbit_lifetime,
    verify_orbit_lifetime_artifacts,
    write_orbit_lifetime_artifacts,
)

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1] / "examples/orbit_lifetime/public_low_orbit_decay_problem.json"
GENERATOR = HERE / "external_references/OrekitOrbitLifetimeReference.java"
REFERENCE = HERE / "fixtures/orbit_lifetime_orekit_13_1_7.csv"


@pytest.fixture(scope="module")
def orekit_rows():
    for path, digest in (
        (EXAMPLE, "2feeca6c1260658469449a2bb89bfcb331341be26ee2252bdb5d18d3280fd358"),
        (GENERATOR, "ad765d50ea69c8af769255f4c23f1d145986bd89baaba31f2e1be7b08c1a9e6d"),
        (REFERENCE, "61b52afa3b77d2c6b2cac0e000934c8027406b140405bfbe49ab744edb5cd121"),
    ):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _compare_state(row, reference, *, stock):
    # The event states are evaluated at each engine's own root. Budget the
    # corresponding phase error at <8 km/s and <10 m/s² separately from
    # the much tighter simultaneous grid positions and velocities.
    position_m, velocity_m_s = (2.0, 0.004) if stock else (0.005, 1.0e-5)
    if reference["kind"] == "sample":
        assert float(row["time_s"]) == float(reference["time_s"])
    else:
        time_budget_s = 0.020 if stock else 2.5e-5
        assert abs(float(row["time_s"]) - float(reference["time_s"])) < time_budget_s
        position_m += 8000 * time_budget_s
        velocity_m_s += 10 * time_budget_s

    position = [1000 * float(row[f"position_{k}_km"]) for k in "xyz"]
    velocity = [1000 * float(row[f"velocity_{k}_km_s"]) for k in "xyz"]
    assert math.dist(position, [float(reference[f"{k}_m"]) for k in "xyz"]) < position_m
    assert math.dist(velocity, [float(reference[f"v{k}_m_s"]) for k in "xyz"]) < velocity_m_s


@pytest.mark.parametrize(
    "case,stock",
    [("decay", True), ("decay", False), ("j2", False), ("low_density", False)],
    ids=["public-example", "refined", "multiorbit-j2", "horizon-control"],
)
def test_propagated_decay_and_first_downcrossings(tmp_path, orekit_rows, case, stock):
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if not stock:
        payload.update(integration_step_s=1.0, transition_time_tolerance_s=1e-6)
    if case == "j2":
        payload.update(include_j2=True, duration_s=43200)
        payload["atmosphere"]["parameters"]["reference_density_kg_m3"] = 2e-10
    elif case == "low_density":
        payload["atmosphere"]["parameters"]["reference_density_kg_m3"] = 1e-12

    problem = OrbitLifetimeProblem.from_mapping(payload)
    assert problem.numeric_backend == "rust"
    output = tmp_path / case
    write_orbit_lifetime_artifacts(assess_orbit_lifetime(problem), output)
    assert verify_orbit_lifetime_artifacts(output)["status"] == "verified"

    # Compare the delivered evidence, including units and the final off-grid sample.
    summary = json.loads((output / "orbit_lifetime_summary.json").read_text(encoding="utf-8"))
    with (output / "orbit_lifetime_timeseries.csv").open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    with (output / "orbit_lifetime_events.csv").open(encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))

    arc = [row for row in orekit_rows if row["case"] == case]
    crossings = [row for row in arc if row["kind"] != "sample"]
    history = [row for row in arc if row["kind"] in ("sample", "reentry")]
    if case == "low_density":
        assert not crossings
        assert summary["outcome"] == "horizon_complete"
        assert summary["final"]["time_s"] == problem.duration_s
        for kind in ("warning", "disposal", "reentry"):
            assert summary["thresholds"][kind]["reached"] is False
            assert summary["thresholds"][kind]["time_s"] is None
    else:
        assert [row["kind"] for row in crossings] == ["warning", "disposal", "reentry"]
        assert summary["outcome"] == "reentry_threshold_reached"
        assert samples[-1]["time_s"] == events[-1]["time_s"]

    for event, reference in zip(events, crossings, strict=True):
        assert event["threshold_kind"] == reference["kind"]
        assert summary["thresholds"][reference["kind"]]["time_s"] == float(event["time_s"])
        start, end = float(event["bracket_start_s"]), float(event["bracket_end_s"])
        assert start <= float(event["time_s"]) <= end
        assert end - start <= problem.transition_time_tolerance_s
        _compare_state(event, reference, stock=stock)

    axis_budget_m = 3.0 if stock else 0.001
    for sample, reference in zip(samples, history, strict=True):
        _compare_state(sample, reference, stock=stock)
        assert abs(1000 * float(sample["semi_major_axis_km"]) - float(reference["a_m"])) < axis_budget_m
        assert float(sample["density_kg_m3"]) == pytest.approx(
            float(reference["density_kg_m3"]), rel=5e-5 if stock else 5e-8, abs=0
        )
    decay_m = float(history[0]["a_m"]) - float(history[-1]["a_m"])
    assert decay_m > 0
    assert abs(1000 * summary["changes"]["semi_major_axis_km"] + decay_m) < axis_budget_m
