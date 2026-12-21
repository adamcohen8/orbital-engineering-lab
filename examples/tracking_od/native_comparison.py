"""Compare two forecasts on one fixed synthetic arc, with independent development gates."""

import runpy
from pathlib import Path

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.comparison import compare_observations, issue_comparison
from sim.orbint.comparison_calibration import synthetic_calibration
from sim.orbint.comparison_contract import calibration_domain, observation_packet

HERE = Path(__file__).parent


def documents(records, *, arc_id="development-arc", calibration_count=128):
    """Separate observations from forecasts. Each entry identifies a scalar in an owner packet."""
    rows = []
    measured = {}
    for entry in records:
        row = {
            k: entry[k] for k in ("measurement_id", "profile", "component", "epoch_s", "frame", "time_system", "units")
        }
        mid = row["measurement_id"]
        rid = f"{mid}/{row['component']}"
        rows.append(dict(**row, row_id=rid, source_id=entry.get("source_id", mid), mask=True, reason=None))
        measured[rid] = entry["observed"]
    observed = observation_packet(arc_id, rows, measured)
    offsets = records[0].get("offsets")
    draws = (
        [dict(id="fixed", parameters={}, weight=1.0)]
        if offsets is None
        else [
            dict(id=f"d{i}", parameters=dict(initial_state=offset), weight=1 / len(offsets))
            for i, offset in enumerate(offsets)
        ]
    )
    covariance = np.diag([entry["sigma"] ** 2 for entry in records]).tolist()
    noise = dict(
        source_id="receiver",
        order=[r["row_id"] for r in rows],
        units=[r["units"] for r in rows],
        covariance=covariance,
        provenance="Independent synthetic receiver errors",
    )
    plan = dict(
        arc_id=arc_id,
        rows=rows,
        draws=draws,
        method="finite" if offsets is None else "iid",
        regime="synthetic-Earth",
        noise=[noise],
        control="baseline",
    )
    candidates = []
    for name in ("baseline", "alternate"):
        runs = {}
        for i, draw in enumerate(draws):
            packets = {}
            for entry in records:
                series = entry[name]
                packet = series[i] if offsets is not None else series
                prior = packets.setdefault(entry["measurement_id"], packet)
                if prior["sha256"] != packet["sha256"]:
                    raise ValueError("Conflicting packets for one native record")
            runs[draw["id"]] = dict(draw_sha256=canonical_digest(draw), packets=packets, additional=[])
        candidates.append(dict(id=name, origin_sha256=canonical_digest(runs), runs=runs))
    calibration = synthetic_calibration(
        calibration_domain(rows, plan["regime"]), covariance, seed=93019, count=calibration_count
    )
    return plan, candidates, calibration, observed


def run(case="radio", **settings):
    if case == "ground":
        settings.setdefault("draws", 16)
        records = runpy.run_path(str(HERE / "comparison_orbit.py"))["generate"](**settings)
    else:
        signals = runpy.run_path(str(HERE / "comparison_signals.py"))["generate"]()
        records = [r for r in signals if r["profile"] == case and r["component"] != "two_way_range"]
        if not records or settings:
            raise ValueError("Use radio, gnss_code, laser or ground. Only ground has draw settings.")
    plan, candidates, calibration, observations = documents(records, arc_id=case)
    issue = issue_comparison(plan, candidates, calibration, calibration_sha256=calibration["sha256"])
    result = compare_observations(
        issue, observations, expected_sha256=issue["sha256"], observations_sha256=observations["sha256"]
    )
    return issue, observations, result
