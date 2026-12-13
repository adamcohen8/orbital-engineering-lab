"""Plan and collect fixed Monte Carlo studies with the existing campaign owners."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from sim.analysis.confidence import IID, Record, assess, make_plan, record_case, validate_plan
from sim.analysis.confidence_statistics import minimum_trials
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.config import SimulationScenarioConfig
from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
from sim.execution.provenance import runtime_implementation_digest
from sim.execution.validation import raise_for_monte_carlo_preflight_errors, validate_prepared_monte_carlo_runs


def plan_campaign(
    cfg: SimulationScenarioConfig,
    *,
    question: str,
    requirements: list[Record],
    source: Record,
    target: float,
    confidence: float,
    checks: list[Record] | None = None,
) -> Record:
    """Use the legacy sampler and preflight, with a narrowly supported independent design."""
    if "audit" in source:
        from sim.analysis.confidence_audit import validate_policy

        ranking = validate_policy(source["audit"], requirements)["ranking"]
        if ranking and "axis" in ranking:
            raise ValueError("A fixed population has no design axis to rank.")
    mc = cfg.monte_carlo
    if (
        not mc.enabled
        or cfg.analysis.study_type != "monte_carlo"
        or mc.comparison is not None
        or mc.bundles
        or mc.constraints
        or mc.correlated_normals
        or not mc.variations
        or any(v.mode != "uniform" or v.parameter_path == "metadata.seed" for v in mc.variations)
    ):
        raise ValueError("Expected fixed Monte Carlo with independent uniform inputs and automatic seeds.")
    outdir = Path(cfg.outputs.output_dir).resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise ValueError("Confirmation requires a fresh campaign directory.")
    root = cfg.to_dict()
    variations = [dict(parameter_path=v.parameter_path, mode=v.mode, low=v.low, high=v.high) for v in mc.variations]
    prepared = prepare_monte_carlo_runs(cfg=cfg, root=root, outdir=outdir)
    report, configs = validate_prepared_monte_carlo_runs(prepared=prepared, strict_plugins=True, import_plugins=False)
    raise_for_monte_carlo_preflight_errors(report)
    trials = [{k: item[k] for k in ("iteration", "seed", "sampled_parameters", "config_hash")} for item in prepared]
    sampling = dict(
        method=IID,
        base_seed=mc.base_seed,
        variations=variations,
        independent_unit="trial",
        stopping_rule="fixed_n",
        iterations=mc.iterations,
    )
    identity = dict(
        study=source,
        implementation_sha256=runtime_implementation_digest(),
        scenario_sha256=_semantic_sha256(root),
        effective_sha256=[_semantic_sha256(c.to_dict()) for c in configs],
        minimum_all_success_trials=minimum_trials(target, confidence),
    )
    return make_plan(
        question=question,
        checks=checks,
        requirements=requirements,
        source=identity,
        trials=trials,
        sampling=sampling,
        target=target,
        confidence=confidence,
    )


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_campaign(
    plan: Record, runs: Path, *, extract: Callable[[Path], Record], artifacts: tuple[str, ...]
) -> Record:
    """Bind each completed iteration to its effective config and retained evidence.

    Only collect after the runner returns. A missing or invalid completed iteration
    is an error in the denominator. No replacement draw or reduced population.
    """
    validate_plan(plan)
    if plan["sampling"]["method"] != IID:
        raise ValueError("Expected a prospective campaign plan.")
    return collect_prepared(plan, runs, extract=extract, artifacts=artifacts)


def collect_prepared(
    plan: Record, runs: Path, *, extract: Callable[[Path], Record], artifacts: tuple[str, ...]
) -> Record:
    """Collect identity-bound evidence for fixed or paired prepared trials."""
    validate_plan(plan)
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in artifacts):
        raise ValueError("Artifact names must be relative to one iteration.")
    paths = ("effective_config.json", *artifacts)
    # Checkpoints carry the runner's actual fingerprint, including code and
    # external data. A matching sampled scalar alone cannot establish identity.
    cases = []
    for trial in plan["trials"]:
        i = trial["iteration"]
        run_dir = runs / f"mc_run_{i:04d}"
        try:
            checkpoint = runs / "mc_checkpoints" / f"iteration_{i:04d}.json"
            receipt = json.loads(checkpoint.read_text(encoding="utf-8"))
            if (
                not isinstance(receipt, dict)
                or receipt.get("config_hash") != trial["config_hash"]
                or receipt.get("iteration") != i
                or not isinstance(receipt.get("result"), dict)
                or receipt["result"].get("iteration") != i
            ):
                raise ValueError("Monte Carlo checkpoint does not match the planned trial.")
            cfg = json.loads((run_dir / paths[0]).read_text(encoding="utf-8"))
            if _semantic_sha256(cfg) != plan["source"]["effective_sha256"][i]:
                raise ValueError("Effective configuration differs from plan.")
            evidence = extract(run_dir)
            evidence["checkpoint_sha256"] = file_digest(checkpoint)
            evidence["artifact_sha256"] = {name: file_digest(run_dir / name) for name in paths}
            case = record_case(plan, i, config_hash=trial["config_hash"], evidence=evidence)
        except (ValueError, OSError) as exc:
            case = record_case(plan, i, config_hash=trial["config_hash"], error=str(exc))
        cases.append(case)
    return assess(plan, cases)
