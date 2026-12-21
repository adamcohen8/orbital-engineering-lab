"""Small open synthetic controls for the v1.7 qualification ledger.

The example intentionally contains no evaluator answer key.  ``assessment``
is the output of a separate, visible toy reviewer so the accounting workflow
can be replayed without a private benchmark or a model provider.
"""

from __future__ import annotations

import json

from sim.orbint.qualification import (
    calibrate_selected_gain,
    calibrate_uncertainty,
    preregister_protocol,
    record_attempt,
    score_protocol,
)


def qualification_protocol():
    """Return a preregistered, balanced open control protocol."""

    return preregister_protocol(
        {
            "protocol_id": "oel-v17-open-controls",
            "version": "1",
            "question": "Can a visible ORBINT workflow make a scoped, evidence-backed disposition?",
            "modes": ["targeted", "brute_force"],
            "trials": 1,
            "budgets": {"max_tool_calls": 40, "max_wall_time_s": 1200, "max_retained_bytes": 250 * 1024 * 1024},
            "primary_metric": "correct_disposition",
            "secondary_metrics": ["tool_calls", "wall_time_s", "retained_bytes"],
            "unknown_rules": {
                "unknown_is_allowed": True,
                "unusable_inputs_block_claims": True,
                "decisive_claim": False,
            },
            "evaluator": {
                "implementation": "open-toy-reviewer",
                "version": "1",
                "independent": True,
                "truth_visibility": "external",
            },
            "randomization": {"identifiers": "randomized-before-attempts", "balanced": True},
            "controls": "open_synthetic",
            "cases": [
                {"case_id": "informative-rpo", "group": "informative", "input_family": "rpo"},
                {"case_id": "equivalent-rpo", "group": "ambiguity", "input_family": "rpo"},
                {"case_id": "withheld-mechanism", "group": "unknown", "input_family": "behavior"},
                {"case_id": "unusable-input", "group": "unusable", "input_family": "input"},
                {"case_id": "informative-cislunar", "group": "informative", "input_family": "cislunar"},
            ],
        }
    )


def _attempt(protocol, case_id, mode, status, correct, calls, reason=None):
    value = {
        "case_id": case_id,
        "mode": mode,
        "status": status,
        "run_id": f"open-{case_id}-{mode}",
        "cost": {"tool_calls": calls, "wall_time_s": calls * 0.25, "retained_bytes": 4096},
        "assessment": {"correct": correct, "reviewed": True},
    }
    if reason:
        value["failure_class"] = reason
    return record_attempt(protocol, value)


def run_open_qualification():
    """Run the deterministic accounting example and return sealed products."""

    protocol = qualification_protocol()
    attempts = [
        _attempt(protocol, "informative-rpo", "targeted", "complete", True, 7),
        _attempt(protocol, "informative-rpo", "brute_force", "complete", True, 19),
        _attempt(protocol, "equivalent-rpo", "targeted", "unknown", True, 8),
        _attempt(protocol, "equivalent-rpo", "brute_force", "complete", False, 22),
        _attempt(protocol, "withheld-mechanism", "targeted", "unknown", True, 9),
        _attempt(protocol, "withheld-mechanism", "brute_force", "failed", False, 41, "tool_cap"),
        _attempt(protocol, "unusable-input", "targeted", "blocked", True, 2, "unsupported_input"),
        _attempt(protocol, "unusable-input", "brute_force", "blocked", True, 3, "unsupported_input"),
        _attempt(protocol, "informative-cislunar", "targeted", "complete", True, 11),
        _attempt(protocol, "informative-cislunar", "brute_force", "complete", True, 29),
    ]
    calibration = calibrate_uncertainty(
        [
            {
                "case_id": "cal-1",
                "truth": 1.0,
                "intervals": {"0.95": [0.5, 1.5]},
                "independent": True,
            },
            {
                "case_id": "cal-2",
                "truth": 2.0,
                "intervals": {"0.95": [1.5, 2.5]},
                "independent": True,
            },
        ],
        protocol_sha256=protocol["sha256"],
        nominal_levels=[0.95],
    )
    gain_calibration = calibrate_selected_gain(
        [
            {"control_id": "null-1", "max_selected_gain_nats": 0.1, "independent": True},
            {"control_id": "null-2", "max_selected_gain_nats": 0.4, "independent": True},
            {"control_id": "null-3", "max_selected_gain_nats": 0.2, "independent": True},
        ],
        observed_gain_nats=0.5,
        protocol_sha256=protocol["sha256"],
    )
    scorecard = score_protocol(
        protocol,
        attempts,
        calibration=calibration,
        build_identity={"branch": "v1.7.0", "example": "open-synthetic"},
    )
    return {
        "protocol": protocol,
        "attempts": attempts,
        "calibration": calibration,
        "gain_calibration": gain_calibration,
        "scorecard": scorecard,
    }


if __name__ == "__main__":
    result = run_open_qualification()
    print(
        json.dumps(
            {
                key: ([item["sha256"] for item in value] if isinstance(value, list) else value["sha256"])
                for key, value in result.items()
            },
            indent=2,
            sort_keys=True,
        )
    )
