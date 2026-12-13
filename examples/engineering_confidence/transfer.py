"""Freeze, execute and replay three public engineering-confidence studies."""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.analysis.confidence import assess, make_plan, record_case, verify_assessment
from sim.analysis.confidence_report import summarize
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.provenance import runtime_implementation_digest

from . import flight_transfer, od_transfer, rendezvous_transfer
from .reproduce import fuel_ranking
from .transfer_contracts import contract

STUDIES = {"flight": flight_transfer, "od": od_transfer, "rendezvous": rendezvous_transfer}


def plan_for(name, root):
    adapter = STUDIES[name]
    spec = contract()
    requirements = adapter.requirements()
    spec["claims"] = {r["id"]: "domain" for r in requirements}
    source = dict(
        study=name,
        implementation_sha256=runtime_implementation_digest(),
        adapter_sha256=file_digest(Path(adapter.__file__)),
    )
    checks = None
    if name == "rendezvous":
        trials, checks = adapter.prepare(root, source, spec)
    else:
        configs = adapter.design()
        source.update(labels=list(configs), configs=configs)
        trials = []
        for index, (key, c) in enumerate(configs.items()):
            digest = _semantic_sha256(c)
            trials.append(dict(iteration=index, config_hash=digest, seed=c.get("rng_seed"), sampled_parameters={}))
            models = adapter.models(digest, c)
            spec["by_config"][digest] = models
            if name == "od" and key == "baseline":
                adapter.baseline_links(spec, models["estimator"])
        if name == "od":
            source["splits"] = {k: adapter.split(c) for k, c in configs.items()}
        else:
            spec["dependencies"] = {
                "mission_feasible": ["recovery", "peak_temp_k", "exit_satisfied", "plane_error_deg"]
            }
            source["nominal_audit"] = adapter.audit_design()
            checks = [
                dict(
                    id=mode + "-full",
                    kind="robust",
                    requirement="mission_feasible",
                    domain="nominal and speed holdout",
                    iterations=[i for i, k in enumerate(configs) if k.endswith(mode + "-full")],
                )
                for mode in ("direct", "hybrid")
            ]
    return make_plan(
        question=f"Which declared {name} cases meet all study limits?",
        source=source,
        trials=trials,
        checks=checks,
        requirements=requirements,
        applicability=spec,
    )


def _save_case(name, root, key, config):
    adapter = STUDIES[name]
    raw = adapter.execute(config, root / key) if name == "od" else adapter.execute(config)
    with gzip.open(root / (key + ".json.gz"), "wt", compresslevel=2) as out:
        json.dump(raw, out, allow_nan=False)


def collect(name, root, plan, *, run=False):
    adapter = STUDIES[name]
    if name == "rendezvous":
        if run:
            adapter.execute(root)
        return adapter.collect(root, plan)
    labels = plan["source"]["labels"]
    if run and name == "flight":
        # Solve only independent cases concurrently. Retain plan order for
        # assessment and keep the adaptive audit behind the complete ledger.
        workers = min(5, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(_save_case, name, root, k, plan["source"]["configs"][k]) for k in labels]
            for task in tasks:
                task.result()
    cases = []
    for i, key in enumerate(labels):
        c = plan["source"]["configs"][key]
        path = root / (key + ".json.gz")
        if run and name == "od":
            _save_case(name, root, key, c)
        with gzip.open(path, "rt") as stream:
            raw = json.load(stream)
        digest = plan["trials"][i]["config_hash"]
        if _semantic_sha256(raw["config"]) != digest:
            raise ValueError("Unmatched retained inputs")
        evidence = adapter.extract(c, raw, plan["applicability"]["by_config"][digest])
        evidence["artifact_sha256"] = file_digest(path)
        cases.append(record_case(plan, i, config_hash=digest, evidence=evidence))
    return assess(plan, cases)


def study(name, root, *, run):
    root = root.resolve()
    if run:
        root.mkdir(parents=True, exist_ok=False)
    plan = plan_for(name, root)
    frozen = root / "plan.json"
    assessment = root / "assessment.json"
    if run:
        frozen.write_text(json.dumps(plan, indent=2, allow_nan=False))
        packet = collect(name, root, plan, run=True)
        assessment.write_text(json.dumps(packet, allow_nan=False))
    if _semantic_sha256(json.loads(frozen.read_text())) != _semantic_sha256(plan):
        raise ValueError("Design differs from frozen plan")
    packet = verify_assessment(json.loads(assessment.read_text()), expected_plan_sha256=plan["plan_sha256"])
    if packet["assessment_sha256"] != collect(name, root, plan)["assessment_sha256"]:
        raise ValueError("Evidence failed replay")
    if name == "flight":
        audit = flight_transfer.audit(root, packet, run)
        ranking = fuel_ranking(summarize(packet, audit, []))
        path = root / "fuel_ranking.json"
        if run:
            path.write_text(json.dumps(ranking, indent=2, allow_nan=False))
        if json.loads(path.read_text()) != ranking:
            raise ValueError("Fuel ranking differs from verified evidence")
        print("Nominal fuel ranking", ranking)
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    packet = study(args.study, args.root, run=args.action == "run")
    for key, finding in zip(packet["plan"]["source"]["labels"], packet["findings"], strict=True):
        print(key, finding["status"], {r["metric"]: r.get("observed", r["status"]) for r in finding["results"]})
    print(packet["counts"], packet["assessment_sha256"])
    if packet["counts"]["errored"]:
        raise SystemExit("Trial errors. Inspect the retained assessment.")


if __name__ == "__main__":
    main()
