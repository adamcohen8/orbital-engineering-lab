"""Small synthetic U6 formation and multi-arc replay."""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.formation_arcs import inspect_joint_arcs


def request():
    chief = np.array([7000.0, 120.0, 40.0, -0.12, 7.48, 0.93])
    deputy = np.array([7001.4, 121.2, 42.0, -0.118, 7.481, 0.931])
    marginal = np.diag([0.01] * 3 + [1e-6] * 3)
    joint = np.block([[marginal, 0.65 * marginal], [0.65 * marginal, marginal]])
    transition = np.eye(12)
    transition[:6, 6:] = np.eye(6) * 0.01
    return {
        "schema": "oel.joint_arcs.v1",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "frame": "EME2000",
        "objects": ["chief", "deputy"],
        "roles": {"chief": "chief", "deputy": "deputy"},
        "cutoff_s": 120.0,
        "arcs": [
            {
                "id": "arc-0",
                "objects": ["chief", "deputy"],
                "time_s": 0.0,
                "available_s": 0.0,
                "chief": chief.tolist(),
                "deputy": deputy.tolist(),
                "joint_covariance": joint.tolist(),
                "sources": ["navigation-0", "tracking-0"],
                "source_roles": {"navigation-0": "state", "tracking-0": "clock"},
                "nuisance": {"clock_bias_s": 2e-4},
                "boundary": {"kind": "initial"},
            },
            {
                "id": "arc-1",
                "objects": ["chief", "deputy"],
                "time_s": 60.0,
                "available_s": 60.0,
                "chief": (chief + np.array([0.3, 0, 0, 0, 0, 0])).tolist(),
                "deputy": (deputy + np.array([0.3, 0, 0, 0, 0, 0])).tolist(),
                "sources": ["navigation-1"],
                "boundary": {
                    "kind": "continuous",
                    "parent": "arc-0",
                    "transition": transition.tolist(),
                    "noise": (np.eye(12) * 1e-5).tolist(),
                },
            },
        ],
    }


def run():
    return inspect_joint_arcs(request())


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "rows": len(result["rows"]), "schema": result["schema"]}, indent=2))
