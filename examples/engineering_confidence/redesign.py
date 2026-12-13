"""Public examples for recovery from a failed engineering assessment.

The builders below create content-bound recovery plans from the existing
computing and scheduled-imaging fixtures.  They do not replace either
simulation owner.  Pass a runner that validates and executes a candidate with
the corresponding owner, then use :func:`run_recovery` to retain the screen,
selection and fresh confirmation records.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from sim.analysis.confidence_recovery import make_plan
from sim.execution.confidence_recovery import run_recovery
from sim.execution.parameter_paths import set_parameter_path_value

ROOT = Path(__file__).resolve().parents[2]
COMPUTING_CONFIG = Path(__file__).with_name("computing.yaml")

COMPUTING_REQUIREMENTS = [
    dict(id="thermal", metric="thermal.peak_temperature_k", operator="less_than_or_equal", limit=335, units="K"),
    dict(id="battery", metric="battery.minimum_soc", operator="greater_than_or_equal", limit=0.2, units="fraction"),
    dict(
        id="service", metric="compute.served_fraction", operator="greater_than_or_equal", limit=0.95, units="fraction"
    ),
]

IMAGING_REQUIREMENTS = [
    dict(id="deliver", metric="delivered_bytes", operator="greater_than_or_equal", limit=90_000_000, units="bytes"),
    dict(id="storage", metric="residual_bytes", operator="equals", limit=0, units="bytes", tolerance=1e-6),
]


def _candidate_config(base: Mapping[str, Any], path: str, value: Any) -> dict[str, Any]:
    config = deepcopy(dict(base))
    set_parameter_path_value(config, path, value)
    return config


def computing_recovery_plan(
    *,
    capacities_wh: tuple[float, ...] = (14_000.0, 16_000.0, 18_000.0),
) -> dict[str, Any]:
    """Freeze a battery-sizing recovery study over the public computing fixture."""

    base = yaml.safe_load(COMPUTING_CONFIG.read_text(encoding="utf-8"))
    if not capacities_wh or any(float(value) <= 0 for value in capacities_wh):
        raise ValueError("capacities_wh must contain positive values")
    candidates = [
        {
            "id": f"battery-{int(value)}wh",
            "config": _candidate_config(base, "objects.spacecraft.specs.power.battery_capacity_wh", value),
            "cost": float(value) - 12_000.0 if value >= 12_000.0 else 0.0,
            "metadata": {"battery_capacity_wh": float(value)},
        }
        for value in capacities_wh
    ]
    return make_plan(
        question="Which battery capacity restores the joint computing requirements with least added capacity?",
        requirements=COMPUTING_REQUIREMENTS,
        baseline=base,
        candidates=candidates,
        objective={"metric": "capacity_wh", "sense": "minimize", "units": "Wh"},
        source={
            "fixture": str(COMPUTING_CONFIG.relative_to(ROOT)),
            "owner": "examples.engineering_confidence.computing",
            "parameter_path": "objects.spacecraft.specs.power.battery_capacity_wh",
        },
        confirmation={
            "method": "fresh_fixed_iid_trials",
            "independent_stream": True,
            "requires_screen_exclusion": True,
            "varying_paths": ["objects.spacecraft.specs.power.initial_soc"],
            "requirements": ["thermal", "battery", "service"],
        },
    )


def imaging_recovery_plan(
    baseline: Mapping[str, Any],
    candidates: list[Mapping[str, Any]],
    *,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze a delivery redesign from the scheduled-resource owner.

    ``baseline`` and each candidate are owner-specific schedule/resource
    records.  The adapter deliberately does not invent a YAML schema for
    imaging.  A scheduled-resource runner validates each record before use.
    """

    return make_plan(
        question="Which scheduled-resource design delivers the image while retaining no unaccounted storage?",
        requirements=IMAGING_REQUIREMENTS,
        baseline=baseline,
        candidates=candidates,
        objective={"metric": "delivered_bytes", "sense": "maximize", "units": "bytes"},
        source=source or {"owner": "examples.engineering_confidence.imaging", "fixture": "SAT-A"},
        confirmation={
            "method": "fresh_scheduled_resource_cases",
            "independent_stream": True,
            "requires_screen_exclusion": True,
        },
    )


def execute(
    plan: Mapping[str, Any],
    runner: Callable[[dict[str, Any]], Mapping[str, Any]],
    *,
    confirmation_cases: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a recovery plan through an existing validated study runner."""

    return run_recovery(plan, runner, confirmation_cases=confirmation_cases)


def run_computing_candidate(
    root: str | Path,
    *,
    capacity_wh: float,
    trials: int = 299,
    seed: int = 420001,
    workers: int = 4,
) -> dict[str, Any]:
    """Run and verify one real computing-owner redesign candidate.

    Campaign preparation, execution, extraction and replay remain owned by
    ``examples.engineering_confidence.computing``. The candidate YAML is
    retained beside the output directory as a provenance record.
    """

    from examples.engineering_confidence import study

    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty output root")
    root.mkdir(parents=True, exist_ok=True)
    candidate_path = root.parent / f"{root.name}.candidate.yaml"
    if candidate_path.exists():
        raise ValueError(f"Candidate configuration already exists: {candidate_path}")
    config = yaml.safe_load(COMPUTING_CONFIG.read_text(encoding="utf-8"))
    set_parameter_path_value(config, "objects.spacecraft.specs.power.battery_capacity_wh", float(capacity_wh))
    candidate_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    study.prepare(root, n=trials, seed=seed, workers=workers, config_path=candidate_path)
    result = study.run(root, config_path=candidate_path)
    verified = study.verify(root, config_path=candidate_path)
    if result["assessment_sha256"] != verified["assessment_sha256"]:
        raise ValueError("Computing candidate failed replay")
    return result


__all__ = [
    "COMPUTING_CONFIG",
    "COMPUTING_REQUIREMENTS",
    "IMAGING_REQUIREMENTS",
    "computing_recovery_plan",
    "imaging_recovery_plan",
    "execute",
    "run_computing_candidate",
]
