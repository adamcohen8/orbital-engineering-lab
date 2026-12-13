"""Pack or independently read the five development studies through the local CLI.

This consumer uses only Python's standard library and installed study commands.
It never imports a simulator or a study adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

NAMES = ("computing", "imaging", "flight", "od", "rendezvous")


def command(*args):
    process = subprocess.run([sys.executable, "-m", "sim.study", *map(str, args)], capture_output=True, text=True)
    if process.returncode:
        raise ValueError((process.stdout or process.stderr)[:1024])
    return json.loads(process.stdout)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fuel_ranking(report):
    """Rank only the eligible full nominal designs in the verified flight report."""
    audit = report["numerics"]
    blocked = {"status": "blocked", "audit_sha256": audit.get("audit_sha256")}
    if audit["status"] != "stable_on_selected_cases" or report["conclusion"] == "blocked":
        return blocked
    nominal = {r["label"]: r for r in report["cases"] if r["role"] == "nominal" and r["label"].endswith("-full")}
    if set(nominal) != {"nominal-direct-full", "nominal-hybrid-full", "nominal-aero-full"}:
        return blocked
    if any(r["status"] not in ("passed", "failed") for r in nominal.values()):
        return blocked
    finalists = {name: row for name, row in nominal.items() if row["status"] == "passed"}
    if len(finalists) != 2 or len(audit["cases"]) != 2 or audit["calls"] != 6:
        return blocked
    by_config = {r["config_hash"]: r for r in audit["cases"]}
    if len(by_config) != 2 or set(by_config) != {r["config_hash"] for r in finalists.values()}:
        return blocked
    masses = {}
    for name, row in finalists.items():
        case = by_config[row["config_hash"]]
        levels = case["levels"]
        if case["status"] != "stable" or [level["label"] for level in levels] != ["base", "half", "quarter"]:
            return blocked
        measured = [level["metrics"]["fuel_kg"] for level in levels]
        if not all(m["available"] and m["units"] == "kg" and math.isfinite(m["value"]) for m in measured):
            return blocked
        values = [m["value"] for m in measured]
        baseline = next(r["observed"] for r in row["results"] if r["requirement_id"] == "fuel_kg")
        if not math.isclose(values[0], baseline, rel_tol=0, abs_tol=1e-9):
            return blocked
        if any(abs(left - right) > 0.05 for left, right in zip(values, values[1:])):
            return blocked
        masses[name] = values
    first, second = sorted(masses, key=lambda k: masses[k][0])
    separation = min(masses[second]) - max(masses[first])
    # Leave one full fuel tolerance on either side of the sampled ranges.
    if separation <= 2 * 0.05:
        return blocked
    return dict(
        status="stable_on_tested_levels",
        audit_sha256=audit["audit_sha256"],
        winner=first,
        alternative=second,
        step_scales=[1.0, 0.5, 0.25],
        fuel_kg=masses,
        minimum_separation_kg=separation,
    )


def check(name, r):
    """Recount scalar results independently of the producer's decision strings."""
    rows = r["cases"]
    by_label = {case.get("label"): case for case in rows}

    def observed(label, key):
        return next(row["observed"] for row in by_label[label]["results"] if row["requirement_id"] == key)

    if name == "computing":
        trials = len(rows)
        passed = sum(all(o["status"] == "passed" for o in row["results"]) for row in rows)
        worst = min(rows, key=lambda row: observed(row["label"], "battery"))
        value = observed(worst["label"], "battery")
        bound = r["statistics"]["lower_bound"]
        tail = math.fsum(
            math.comb(trials, k) * bound**k * (1 - bound) ** (trials - k) for k in range(passed, trials + 1)
        )
        require(
            (trials, passed) == (299, 237) and math.isclose(tail, 0.05, abs_tol=1e-10) and bound < 0.99,
            "Unexpected confirmation bound",
        )
        require(
            worst["iteration"] == 112
            and r["counterexample"]["case_id"] == worst["id"]
            and r["counterexample"]["units"] == "fraction",
            "Wrong limiting trial",
        )
        return f"{passed}/{trials} passed. The lower bound is {bound:.5%}. Trial 112 reached {value:.5%} charge."
    if name == "imaging":
        endpoints = {row["inputs"]["delivery_deadline_s"]: row["status"] for row in rows if row["role"] == "discovery"}
        last = max(t for t, state in endpoints.items() if state == "failed")
        first = min(t for t, state in endpoints.items() if state == "passed")
        require(
            (last, first) == (94.921875, 95.0)
            and [row["status"] for row in rows if row["role"] == "holdout"] == ["failed", "passed"],
            "Unexpected imaging boundary",
        )
        require(r["conclusion"] == "exploratory", "Discovery promoted to confirmation")
        return f"Delivery failed at {last} s and passed at {first} s. Both holdouts agree."
    if name == "flight":
        audit = r["numerics"]
        require(
            observed("nominal-aero-full", "plane_error_deg") > 0.01
            and by_label["nominal-direct-screen"]["status"] == "unknown",
            "Screen or plane-change result changed",
        )
        ranking = fuel_ranking(r)
        if ranking["status"] == "blocked":
            # Preserve the original coarse-grid finding when reading older packets.
            if audit["status"] == "blocked" and len(audit["cases"]) == 1:
                levels = audit["cases"][0]["levels"]
                if [level["label"] for level in levels] == ["coarse", "base", "fine"]:
                    fuel = [level["metrics"]["fuel_kg"]["value"] for level in levels]
                    require(
                        abs(fuel[0] - fuel[1]) > 0.05
                        and abs(fuel[1] - fuel[2]) <= 0.05
                        and r["conclusion"] == "blocked",
                        "Unexpected numerical qualification",
                    )
                    return f"The coarse and baseline steps disagree by {abs(fuel[0] - fuel[1]):.4f} kg. Fuel ranking remains blocked."
            raise ValueError("Fuel ranking is unresolved on the required nominal designs")
        best, other = ranking["winner"], ranking["alternative"]
        return (
            f"{best} used {ranking['fuel_kg'][best][0]:.4f} kg versus {ranking['fuel_kg'][other][0]:.4f} kg "
            f"for {other}. The tested ranges are separated by {ranking['minimum_separation_kg']:.4f} kg."
        )
    if name == "od":
        fit = observed("long", "fit_rms_m")
        holdout = observed("long", "holdout_rms_m")
        require(
            by_label["baseline"]["status"] == "passed"
            and fit <= 2
            and holdout > 10
            and observed("biased", "fit_rms_m") > 2,
            "Unexpected OD split",
        )
        return f"The baseline passed. The long case fit RMS is {fit:.3f} m and holdout RMS is {holdout:.3f} m."
    passing = [label for label in by_label if observed(label, "range_km") <= 3 and observed(label, "speed_m_s") <= 3]
    require(len(rows) == 8 and len(passing) == 8, "Unexpected waypoint results")
    along_track = "objects.chaser.initial_state.relative_to_target_ric.state[1]"
    along_velocity = "objects.chaser.initial_state.relative_to_target_ric.state[4]"
    if "plan" in r:
        trial_rows = r["plan"]["trials"]
        draw_signatures = {
            tuple(sorted((key, row["sampled_parameters"][key]) for key in (along_track, along_velocity)))
            for row in trial_rows
            if row["iteration"] in (0, 4)
        }
    else:
        draw_signatures = {
            tuple(sorted((key, case["inputs"][key]) for key in (along_track, along_velocity)))
            for case in r["cases"]
            if case["label"] in ("initial-0", "initial-1")
        }
    require(len(draw_signatures) == 2, "Paired draws were not distinct")
    checks = r["robustness"]["checks"]
    require(
        len(checks) == 3 and all(len(c["candidate_minus_reference"]) == 2 for c in checks),
        "Incomplete matched comparisons",
    )
    return "Eight of eight waypoint cases passed across two distinct matched draws."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pack", nargs=5, type=Path, metavar=("COMPUTING", "IMAGING", "FLIGHT", "OD", "RENDEZVOUS"))
    parser.add_argument("--reference-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.pack:
        args.root.mkdir(parents=True, exist_ok=False)
        receipts = {}
        for name, source in zip(NAMES, args.pack, strict=True):
            result = command(
                "assess", source, "--output-dir", args.root / name, "--reference-root", args.reference_root
            )
            receipts[name] = result["report_sha256"]
        (args.root / "receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    receipts = json.loads((args.root / "receipts.json").read_text(encoding="utf-8"))
    for name in NAMES:
        result = command("replay", "--confidence", args.root / name, "--expected-sha256", receipts[name])
        print(name, check(name, result), flush=True)


if __name__ == "__main__":
    main()
