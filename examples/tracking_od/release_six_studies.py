"""Run and verify the six v1.6 orbit-determination demonstration studies.

The driver is intentionally small and uses only the installed examples and
Python's standard library.  It is useful for a clean-install smoke check and
for creating a portable evidence directory.  The study results retain their
own claim boundaries.  A successful run means that the example completed and
its internal evidence checks passed.  It does not turn a synthetic fixture
into a flight qualification.

From a source checkout::

    python examples/tracking_od/release_six_studies.py run outputs/v160-studies
    python examples/tracking_od/release_six_studies.py verify outputs/v160-studies

For an installed release, set ``--example-root`` to the installed
``share/oel/examples/tracking_od`` directory and use that installation's
Python interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "oel.release_six_studies.v1"
STUDY_NAMES = (
    "receiver_forecast",
    "tracking_network",
    "imaging_handoff",
    "mars_orbit",
    "cislunar_navigation",
    "earth_mars_continuity",
)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _command(study: str, python: str, examples: Path, output: Path, long_transfer: bool) -> list[list[str]]:
    def script(name: str) -> str:
        path = examples / name
        if not path.is_file():
            raise FileNotFoundError(f"missing installed example {path}")
        return str(path)

    if study == "receiver_forecast":
        return [[python, script("spaceborne_gnss.py"), str(output / "gnss.json")]]
    if study == "tracking_network":
        return [[python, script("tracking_network_design.py")]]
    if study == "imaging_handoff":
        return [[python, script("imaging_handoff.py"), "run", str(output / "imaging")]]
    if study == "mars_orbit":
        return [[python, script("mars_study4.py"), "--output", str(output / "mars.json")]]
    if study == "cislunar_navigation":
        return [
            [python, script("cislunar_joint_od.py")],
            [python, script("cislunar_model_comparison.py")],
        ]
    if study == "earth_mars_continuity":
        commands = []
        for mode in ("uninterrupted", "checkpointed", "revised"):
            command = [
                python,
                script("earth_mars_transfer.py"),
                "--mode",
                mode,
                "--output",
                str(output / f"transfer-{mode}.json"),
            ]
            if long_transfer:
                command.insert(2, "--long")
            commands.append(command)
        return commands
    raise ValueError(f"unknown study {study}")


def _run_command(command: list[str], cwd: Path, stdout_path: Path, stderr_path: Path) -> dict[str, Any]:
    started = time.monotonic()
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    elapsed = time.monotonic() - started
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    return {
        "command": command,
        "exit_code": result.returncode,
        "elapsed_s": elapsed,
        "stdout_sha256": _digest(stdout_path),
        "stderr_sha256": _digest(stderr_path),
        "stdout_bytes": stdout_path.stat().st_size,
        "stderr_bytes": stderr_path.stat().st_size,
    }


def _parse_stdout(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # A few examples print a human-readable line before their JSON.  The
        # final balanced object remains the authoritative summary.
        start = text.find("{")
        if start < 0:
            return text
        return json.JSONDecoder().raw_decode(text[start:])[0]


def _checks(study: str, root: Path) -> dict[str, Any]:
    if study == "receiver_forecast":
        result = _json(root / "gnss.json")
        checks = {
            "schema": result.get("kind") == "oel.sequential_orbit_determination_report",
            "observations_accepted": result.get("accepted_count", 0) > 0,
            "covariance_psd": result.get("covariance_checks", {}).get("all_symmetric_psd", False),
            "smoothing_preserved_or_improved": result.get("smoothing_improves_or_preserves_position_rms", False),
            "no_unexpected_rejections": result.get("rejected_count") == 0,
        }
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_control",
            "limitations": [
                "The public fixture uses generated GNSS geometry and fixed SP3-like transmitter states.",
                "It does not qualify a real receiver, antenna calibration, clock behavior or long-horizon covariance.",
            ],
            "metrics": {
                "observation_count": result.get("observation_count"),
                "accepted_count": result.get("accepted_count"),
                "rejected_count": result.get("rejected_count"),
                "innovation_nis_mean": result.get("innovation_statistics", {}).get("nis_mean"),
                "maneuver_confirmed_count": result.get("maneuver_recovery", {}).get("confirmed_count"),
            },
        }
    if study == "tracking_network":
        result = _parse_stdout(root / "stdout-0.txt")
        exact = result.get("exact", {})
        confirmation = result.get("confirmation", {})
        outage = result.get("outage_confirmation", {})
        replacement = result.get("replacement", {})
        checks = {
            "exhaustive_search_complete": exact.get("search_mode") == "exhaustive"
            and exact.get("status") == "complete",
            "selected_schedule_qualifies": exact.get("selected_schedule", {}).get("qualifies", False),
            "fresh_confirmation": confirmation.get("fresh_confirmation", False),
            "outage_confirmation": outage.get("fresh_confirmation", False),
            "replacement_qualifies": replacement.get("qualifies", False),
        }
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_confirmation",
            "limitations": [
                "The network and stress cases use declared synthetic geometry and noise.",
                "Real station availability, costs, outages and mission requirements remain to be supplied.",
            ],
            "metrics": {
                "feasible_schedules": exact.get("feasible_schedule_count"),
                "qualifying_schedules": exact.get("qualifying_schedule_count"),
                "selected_schedule": exact.get("selected_schedule", {}).get("schedule_ids"),
                "predicted_3sigma_km": exact.get("selected_schedule", {}).get("predicted_position_3sigma_km"),
                "lost_slot": result.get("lost_slot"),
                "replacement_schedule": replacement.get("schedule_ids"),
            },
        }
    if study == "imaging_handoff":
        result = _json(root / "imaging" / "imaging_handoff_report.json")
        verification = result.get("verification", {})
        checks = {
            "schema": result.get("schema") == "oel.imaging_continuity.v1",
            "continuous_vs_split": verification.get("continuous_vs_split_status") == "passed",
            "causal_commands": verification.get("future_observation_causality", {}).get("status") == "passed",
            "no_future_smoothing": verification.get("future_smoothed_state_used") is False,
            "failure_classes_separated": verification.get("knowledge_failure_separate_from_physical") is True,
        }
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_confirmation",
            "limitations": [
                "The spacecraft, maneuver, imaging target and observations are simulated.",
                "The handoff is an initialization from a filtered product, not a flight software certification.",
            ],
            "metrics": {
                "command_count": verification.get("future_observation_causality", {}).get("command_count"),
                "pre_command_max_delta": verification.get("future_observation_causality", {}).get(
                    "pre_command_max_delta"
                ),
                "estimated_knowledge_passed": next(
                    (x.get("passed") for x in result.get("decisions", []) if x.get("case_id") == "estimated_knowledge"),
                    None,
                ),
                "extra_pass_passed": next(
                    (
                        x.get("passed")
                        for x in result.get("decisions", [])
                        if x.get("case_id") == "estimated_knowledge_extra_pass"
                    ),
                    None,
                ),
            },
        }
    if study == "mars_orbit":
        result = _json(root / "mars.json")
        holdout = result.get("withheld_score", {})
        checks = {
            "schema": result.get("schema") == "oel.mars_study4_synthetic.v1",
            "fit_success": result.get("combined_fit", {}).get("success") is True,
            "data_full_rank": result.get("combined_fit", {}).get("observability", {}).get("data_full_rank") is True,
            "withheld_score": holdout.get("whitened_rms", float("inf")) < 3.0,
            "ekf_and_ukf_present": len(result.get("ekf_final_state", [])) == 6
            and len(result.get("ukf_final_state", [])) == 6,
        }
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_confirmation",
            "limitations": result.get("limits", []),
            "metrics": {
                "observation_count": result.get("observation_count"),
                "withheld_count": holdout.get("count"),
                "withheld_whitened_rms": holdout.get("whitened_rms"),
                "withheld_max_abs_sigma": holdout.get("max_abs_sigma"),
                "force_max_delta_acceleration_km_s2": result.get("force_sensitivity", {}).get(
                    "max_delta_acceleration_km_s2"
                ),
            },
        }
    if study == "cislunar_navigation":
        joint = _parse_stdout(root / "stdout-0.txt")
        comparison = _parse_stdout(root / "stdout-1.txt")
        batch = joint.get("batch", {})
        matched = comparison.get("cases", {}).get("matched_ephemeris", {})
        mismatched = comparison.get("cases", {}).get("mismatched_ephemeris", {})
        checks = {
            "joint_fit_success": batch.get("success") is True,
            "joint_data_rank": batch.get("data_rank", 0) >= 12,
            "ekf_records": joint.get("ekf", {}).get("records", 0) > 0,
            "model_mismatch_visible": mismatched.get("holdout_normalized_rms", 0)
            > matched.get("holdout_normalized_rms", float("inf")),
            "crosslink_ambiguity_retained": joint.get("crosslink_only_ambiguity", {}).get("ambiguous") is True,
        }
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_confirmation",
            "limitations": [
                "The joint fixture uses ideal rotating Earth-Moon CR3BP dynamics and synthetic observations.",
                "Crosslink-only absolute state remains ambiguous or prior dependent in the demonstrated geometry.",
                "No lunar tracking hardware, relay operations or absolute flight reference is qualified here.",
            ],
            "metrics": {
                "joint_weighted_rms": batch.get("weighted_rms"),
                "joint_data_rank": batch.get("data_rank"),
                "matched_holdout_normalized_rms": matched.get("holdout_normalized_rms"),
                "mismatched_holdout_normalized_rms": mismatched.get("holdout_normalized_rms"),
                "crosslink_state_separation_km": joint.get("crosslink_only_ambiguity", {}).get("state_separation_km"),
            },
        }
    if study == "earth_mars_continuity":
        packets = {mode: _json(root / f"transfer-{mode}.json") for mode in ("uninterrupted", "checkpointed", "revised")}
        validations = {mode: packet.get("validation", {}) for mode, packet in packets.items()}
        checks = {
            "six_phases": all(v.get("phase_count") == 6 for v in validations.values()),
            "handoffs_verified": all(v.get("handoff_verified") is True for v in validations.values()),
            "withheld_scoring": all(
                v.get("withheld_final_observation", {}).get("status") == "scored_without_assimilation"
                for v in validations.values()
            ),
            "checkpoint_and_revision": packets["checkpointed"].get("mode") == "checkpointed"
            and packets["revised"].get("mode") == "revised",
            "wrong_center_detected": all(
                v.get("controls", {}).get("wrong_center", {}).get("status") == "detected" for v in validations.values()
            ),
        }
        reference = validations["uninterrupted"]
        return {
            "checks": checks,
            "status": "passed" if all(checks.values()) else "failed",
            "disposition": "synthetic_continuity_control",
            "limitations": reference.get("limits", []),
            "metrics": {
                "duration_s": packets["uninterrupted"].get("spec", {}).get("duration_s"),
                "phase_count": reference.get("phase_count"),
                "withheld_residual_km": reference.get("withheld_final_observation", {}).get("residual_km"),
                "mars_center_distance_at_switch_km": reference.get("mars_center_distance_at_switch_km"),
                "modes": list(packets),
            },
        }
    raise ValueError(f"unknown study {study}")


def run(
    output_root: Path, *, python: str = sys.executable, example_root: Path | None = None, long_transfer: bool = False
) -> dict[str, Any]:
    output_root = output_root.expanduser().resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    examples = (example_root or Path(__file__).resolve().parent).expanduser().resolve()
    cwd = examples.parents[1]
    studies: dict[str, Any] = {}
    for name in STUDY_NAMES:
        study_root = output_root / name
        study_root.mkdir(parents=True, exist_ok=True)
        commands = _command(name, python, examples, study_root, long_transfer)
        records = []
        for index, command in enumerate(commands):
            records.append(
                _run_command(command, cwd, study_root / f"stdout-{index}.txt", study_root / f"stderr-{index}.txt")
            )
            if records[-1]["exit_code"] != 0:
                break
        if all(r["exit_code"] == 0 for r in records) and len(records) == len(commands):
            checked = _checks(name, study_root)
        else:
            checked = {
                "checks": {},
                "status": "failed",
                "disposition": "execution_failed",
                "limitations": [],
                "metrics": {},
            }
        studies[name] = {"commands": records, **checked}
        _write(study_root / "assessment.json", studies[name])
    summary = {
        "schema": SCHEMA,
        "python": str(Path(python).expanduser().resolve()),
        "example_root": str(examples),
        "long_transfer": long_transfer,
        "studies": studies,
        "completed": all(v["status"] == "passed" for v in studies.values()),
        "qualification": "synthetic_and_replay_controls_only",
    }
    _write(output_root / "summary.json", summary)
    return summary


def verify(output_root: Path) -> dict[str, Any]:
    output_root = output_root.expanduser().resolve()
    summary = _json(output_root / "summary.json")
    if summary.get("schema") != SCHEMA:
        raise ValueError("unsupported studies summary schema")
    for name in STUDY_NAMES:
        study = _json(output_root / name / "assessment.json")
        for index, record in enumerate(study.get("commands", [])):
            for key in ("stdout_sha256", "stderr_sha256"):
                path = (
                    output_root / name / (f"stdout-{index}.txt" if key.startswith("stdout") else f"stderr-{index}.txt")
                )
                if _digest(path) != record[key]:
                    raise ValueError(f"changed command artifact {path}")
        if study.get("status") != "passed":
            raise ValueError(f"study did not pass {name}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("output_root", type=Path)
    run_parser.add_argument("--python", default=sys.executable)
    run_parser.add_argument("--example-root", type=Path)
    run_parser.add_argument("--long-transfer", action="store_true")
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        summary = run(
            args.output_root, python=args.python, example_root=args.example_root, long_transfer=args.long_transfer
        )
        print(
            json.dumps(
                {"schema": summary["schema"], "completed": summary["completed"], "studies": list(summary["studies"])}
            )
        )
        return 0 if summary["completed"] else 2
    summary = verify(args.output_root)
    print(
        json.dumps(
            {"schema": summary["schema"], "completed": summary["completed"], "studies": list(summary["studies"])}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
