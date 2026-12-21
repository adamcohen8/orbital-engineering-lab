"""Local JSON dispatch for ordinary OD. Only explicit trial actions import ORBINT."""

from __future__ import annotations

from .fusion_measurements import calibrated_direction, fit_pointing, freeze_rows, reference_audit
from .fusion_prediction import gauss_seeds
from .observation_fusion import issue_fusion, score_fusion, source_removal

ACTIONS = (
    "calibrate",
    "normalize",
    "freeze",
    "audit",
    "angles",
    "issue",
    "score",
    "remove",
    "trials",
    "select",
    "confirm",
    "evaluate",
    "samples",
)


def execute(action, data):
    if action == "calibrate":
        return fit_pointing(**data)
    if action == "normalize":
        return calibrated_direction(**data)
    if action == "freeze":
        rows, excluded = freeze_rows(**data)
        return dict(rows=rows, excluded=excluded)
    if action == "audit":
        return reference_audit(data["records"])
    if action == "angles":
        return gauss_seeds(data["rows"])
    if action == "issue":
        return issue_fusion(data)
    if action == "score":
        return score_fusion(**data)
    if action == "remove":
        return source_removal(data)
    if action == "evaluate":
        from sim.orbint.fusion_trials import evaluate_cases

        return evaluate_cases(data["cases"])
    if action == "samples":
        return review_samples(**data)
    if action in ("trials", "select", "confirm"):
        from sim.orbint.fusion_trials import confirm_trials, issue_trials, select_trials

        return {"trials": issue_trials, "select": select_trials, "confirm": confirm_trials}[action](**data)
    raise ValueError("Unknown fusion action")


def review_samples(problem, *, component, sensor):
    """Issue-time evidence for linked inspection and discrete playback."""
    from sim.review.visual_science import sample_packet

    from .augmented_dynamics import canonical_digest
    from .fusion_measurements import UNITS, joint_noise

    rows, excluded = freeze_rows(problem["measurements"], cutoff_s=problem["cutoff_s"])
    rows = [r for r in rows if r["sensor"] == sensor]
    if not rows or not 0 <= component < len(UNITS[sensor]):
        raise ValueError("Select a populated component")
    unit = UNITS[sensor][component]
    fields = {
        name: dict(role=role, unit=u, definition=name)
        for name, role, u in (
            ("time_s", "coordinate", "s"),
            ("available_s", "coordinate", "s"),
            ("station", "category", None),
            ("measurement_id", "identity", None),
            ("value", "measurement", unit),
            ("sigma", "estimate", unit),
            ("revision", "coordinate", "1"),
            ("delay", "measurement", "s"),
        )
    }
    samples = []
    for r in rows:
        samples.append(
            dict(
                time_s=r["time_s"],
                available_s=r["available_s"],
                station=r["station"],
                measurement_id=r["id"],
                value=r["values"][component],
                revision=r["revision"],
                delay=r["available_s"] - r["time_s"],
                sigma=float(joint_noise([r])[component, component] ** 0.5),
            )
        )
    return sample_packet(
        fields, samples, provenance=f"{sensor} component {component} {canonical_digest([rows, excluded])}"
    )


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    from sim.data_acquisition.contracts import strict_json
    from sim.data_acquisition.files import read_snapshot

    parser = argparse.ArgumentParser(prog="oel fusion", description="Offline OD and native forecast comparison")
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("input")
    args = parser.parse_args(argv)
    try:
        data = strict_json(read_snapshot(Path(args.input).absolute(), 64 * 1024**2))
        print(json.dumps(execute(args.action, data), allow_nan=False))
    except (ValueError, OSError, ArithmeticError, TypeError, KeyError, IndexError, RuntimeError, AttributeError):
        print(json.dumps(dict(error="INVALID_FUSION_INPUT", action=args.action)))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
