"""Publish a five-epoch ground forecast and its discovery history in a fresh directory."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

from sim.orbint.investigation import save_investigation
from sim.orbint.investigation_contract import SCHEMA


def request(*, visible=False):
    case = runpy.run_path(str(Path(__file__).with_name("portable_pass.py")))["generate"](visible=visible)
    history = case["history"]
    brief = dict(
        schema=SCHEMA,
        question="What is the geometric continuation over the next five minutes?",
        decision="Issue a conditional geometric forecast. Leave accuracy unresolved.",
        scope="Single synthetic reduced pass. Fixed trajectory, independent read noise and shared station bias.",
        author="OEL example",
        budget="One discovery fit and five scheduled epochs",
        open_questions=["How well does this approximation predict an independent pass?"],
        next_test="Test a separately acquired pass with independent timing.",
    )
    design = dict(
        hypotheses=["Passive two-body continuation"],
        assumptions=["Reduced geometric measurements", "One constant station bias per component"],
        bounds="Earth-centered EME2000 convention for this synthetic example only",
        split="Use 0 through 420 s for fitting. Reserve 480 through 720 s.",
        stopping="Stop at 720 s.",
        rejection="Reject missing timing or duplicated epochs.",
    )
    claim = dict(
        id="conditional",
        level="forecast",
        statement="Five scheduled epochs have conditional predictions.",
        evidence=[dict(product="models", pointer="/result/summary/predicted")],
        counterevidence=[
            dict(product="uncertainty", pointer="/result/forecast/covariance/2/5"),
            dict(product="models", pointer="/result/summary/below_horizon"),
        ],
        limitations="The shared range error couples the epochs. All five elevations are negative. No visible pass was tested.",
        disposition="Await independent verification",
        supersedes=[],
    )
    annotations = dict(
        design=design,
        claims=[claim],
        experiments=[
            dict(id="independent", state="planned", seed=0, cost="0 runs", reason="No independent pass supplied")
        ],
        calibration=dict(id="synthetic-station", scope="Assumed one-pass standard deviations", available_s=0),
        visualizations=[dict(id="range", selection=["/rows/2"], reason="Inspect first discovery range")],
    )
    analysis = dict(
        models=case["models"]["request"],
        uncertainty=case["uncertainty"]["request"],
        forecast=dict(
            cutoff_s=420,
            horizon_s=300,
            falsifier="A systematic residual on independent passes would challenge the assumed bias model.",
            limits="All five epochs are below the horizon. Conditional geometry excludes state and dynamics error.",
        ),
    )
    if visible:
        design.update(split="Use 0 through 120 s for fitting. Reserve 180 through 420 s.", stopping="Stop at 420 s.")
        claim["limitations"] = "The shared range error couples all five visible epochs on one synthetic pass."
        analysis["forecast"].update(cutoff_s=120, limits="Conditional geometry excludes state and dynamics error.")
    return dict(
        brief=brief,
        annotations=annotations,
        analysis=analysis,
        reconstruction=history,
        expected_sha256=history["sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--visible", action="store_true")
    args = parser.parse_args()
    print(json.dumps(save_investigation(args.root, **request(visible=args.visible))))
