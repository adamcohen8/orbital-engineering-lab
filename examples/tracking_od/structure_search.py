"""Plan targeted and finite orbital-structure searches without running a fit."""

from __future__ import annotations

import json

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.structure_search import compile_structure_search


def targeted():
    request = {
        "schema": "oel.orbint.structure_search_request.v1",
        "domain": "cislunar",
        "mode": "targeted",
        "candidates": [
            {"id": "free", "family": "free", "control": True},
            {"id": "north-l1", "branch": "L1_N"},
            {"id": "north-l1-alias", "branch": "L1_N"},
            {"id": "south-l2", "branch": "L2_S"},
        ],
        "grid": None,
        "control_ids": ["free"],
        "budget": {"max_candidates": 8, "max_fit_evaluations": 1, "reserve_confirmation": 1},
        "selection_times_s": [10.0, 20.0],
        "confirmation_times_s": [30.0, 40.0],
    }
    return compile_structure_search(request, canonical_digest(request))


def exhaustive():
    request = {
        "schema": "oel.orbint.structure_search_request.v1",
        "domain": "formation",
        "mode": "exhaustive",
        "candidates": None,
        "grid": {"families": ["free", "bounded", "circle_ic_positive"], "feedback_policy": None},
        "control_ids": ["free"],
        "budget": {"max_candidates": 16, "max_fit_evaluations": 1, "reserve_confirmation": 1},
        "selection_times_s": [10.0, 20.0],
        "confirmation_times_s": [30.0, 40.0],
    }
    return compile_structure_search(request, canonical_digest(request))


if __name__ == "__main__":
    for name, result in (("targeted", targeted()), ("exhaustive", exhaustive())):
        data = result["data"]
        print(
            json.dumps(
                {
                    "name": name,
                    "status": data["status"],
                    "mode": data["mode"],
                    "counts": data["counts"],
                    "aliases": data["aliases"],
                    "scope": data["scope"],
                },
                indent=2,
            )
        )
