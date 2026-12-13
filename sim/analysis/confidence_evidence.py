"""Read and reproduce confidence inputs using only bounded, retained evidence."""

from __future__ import annotations

import re
from pathlib import Path

from sim.analysis.confidence import assess, make_plan, record_case, verify_assessment
from sim.analysis.confidence_audit import verify_audit
from sim.analysis.confidence_boundary import SCHEMA as BOUNDARY
from sim.analysis.confidence_boundary import explore
from sim.analysis.study_lifecycle import MAX_STUDY_EVIDENCE_BYTES, _domain_digest, _semantic_sha256
from sim.data_io.common import strict_json
from sim.utils.io import read_regular_file_nofollow, sha256_regular_file_nofollow


def nominal_candidates(packet):
    """Reproduce the v1 full-fidelity subset, excluding screening and speed holdouts."""
    parent = packet["plan"]
    source = parent["source"]
    indices = [i for i, k in enumerate(source["labels"]) if k.startswith("nominal-") and k.endswith("-full")]
    trials = [dict(parent["trials"][i], iteration=j) for j, i in enumerate(indices)]
    spec = parent["applicability"]
    plan = make_plan(
        question="Which nominal full design uses least propellant?",
        requirements=parent["requirements"],
        trials=trials,
        source=dict(parent=parent["plan_sha256"], audit=source["nominal_audit"]),
        applicability=dict(spec, by_config={t["config_hash"]: spec["by_config"][t["config_hash"]] for t in trials}),
    )
    candidates = assess(
        plan,
        [
            record_case(plan, j, config_hash=trials[j]["config_hash"], evidence=packet["cases"][i]["evidence"])
            for j, i in enumerate(indices)
        ],
    )

    return candidates, indices


def read_object(path):
    value = strict_json(
        read_regular_file_nofollow(Path(path), min_bytes=1, max_bytes=MAX_STUDY_EVIDENCE_BYTES).decode("utf-8-sig")
    )
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def verify_records(plan, packet):
    """Only order-independent collections can be reordered. Time series keep their order."""
    if _semantic_sha256(plan) != _semantic_sha256(packet["plan"]):
        raise ValueError("Saved plan and ledger differ")
    if plan["schema_version"] == BOUNDARY:
        records = packet["cases"] + packet["holdouts"]
        table = {_semantic_sha256(row["point"]): row["observation"] for row in records}
        # Never look up an observation absent from the recorded design.
        rebuilt = explore(plan, lambda point: table[_semantic_sha256(point)])
        for field in ("cases", "holdouts", "cells"):
            if sorted(map(_semantic_sha256, packet[field])) != sorted(map(_semantic_sha256, rebuilt[field])):
                raise ValueError("Boundary witnesses changed")
        if _semantic_sha256(packet | {k: rebuilt[k] for k in ("cases", "holdouts", "cells")}) != _semantic_sha256(
            rebuilt
        ):
            raise ValueError("Boundary ledger failed replay")
        return rebuilt
    ordered = {k: sorted(packet[k], key=lambda row: row["iteration"]) for k in ("cases", "findings")}
    return verify_assessment(packet | ordered, expected_plan_sha256=plan["plan_sha256"])


def load_records(root, *, bundled):
    plan = read_object(root / "plan.json")
    filename = "boundary.json" if plan["schema_version"] == BOUNDARY else "assessment.json"
    packet = verify_records(plan, read_object(root / ("ledger.json" if bundled else filename)))
    origin = plan["source"]
    study = origin.get("study")
    audit = None
    if "nominal_audit" in origin or "audit" in origin or (isinstance(study, dict) and "audit" in study):
        population = nominal_candidates(packet)[0] if "nominal_audit" in origin else packet
        audit = verify_audit(
            population, read_object(root / "audit.json"), expected_plan_sha256=population["plan"]["plan_sha256"]
        )
    return packet, audit


def _component(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}", name):
        raise ValueError("Unsafe evidence path component")
    return name


def _files(prefix, files):
    for name, digest in files.items():
        if name != "review/run.sqlite":
            _component(name)
        yield str(prefix / name), digest


def _bindings(packet, audit):
    plan = packet["plan"]
    source = plan["source"]
    if plan["schema_version"] == BOUNDARY:
        for row in packet["cases"] + packet["holdouts"]:
            observation = row["observation"]
            if "files" in observation:
                yield from _files(Path("points") / _component(observation["config_hash"]), observation["files"])
    else:
        for case in packet["cases"]:
            evidence = case["evidence"] or {}
            i = case["iteration"]
            files = evidence.get("artifact_sha256", {})
            if isinstance(files, str):
                yield _component(source["labels"][i]) + ".json.gz", files
            elif "checkpoint_sha256" in evidence:
                runs = Path("campaign" if "scenario" in source else "runs")
                yield str(runs / "mc_checkpoints" / f"iteration_{i:04d}.json"), evidence["checkpoint_sha256"]
                yield from _files(runs / f"mc_run_{i:04d}", files)
            elif files:
                yield from _files(Path("."), files)
    if audit:
        for key, result in audit["results"].items():
            for row in result["evidence"]["records"]:
                if "files" in row["metadata"]:
                    yield from _files(
                        Path("refined") / _component(key) / _component(row["label"]), row["metadata"]["files"]
                    )


def verify_artifacts(root, packet, audit, *, destination=None, reference_root=None):
    """Copy declared files once on build. Replay reads the same relative names in the bundle."""
    limit = 64 * 1024 * 1024
    total = 0
    manifest = {}

    def bind(name, digest, location):
        nonlocal total
        _domain_digest(digest, "artifact")
        if name in manifest:
            if manifest[name]["sha256"] != digest:
                raise ValueError("Conflicting artifact identities")
            return
        if destination:
            import hashlib

            data = read_regular_file_nofollow(location, min_bytes=1, max_bytes=limit)
            actual, size = hashlib.sha256(data).hexdigest(), len(data)
        else:
            actual, size = sha256_regular_file_nofollow(location, min_bytes=1, max_bytes=limit)
        if actual != digest:
            raise ValueError(f"Artifact identity mismatch for {name}")
        total += size
        if total > 2 * 1024**3 or len(manifest) >= 20000:
            raise ValueError("Assessment artifact budget exceeded")
        manifest[name] = dict(sha256=actual, bytes=size)
        if destination:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)

    source = packet["plan"]["source"]
    study = source.get("study")
    if isinstance(study, dict) and "campaign_sha256" in study:
        import hashlib

        campaign = root / "campaign.yaml"
        content = read_regular_file_nofollow(campaign, min_bytes=1, max_bytes=MAX_STUDY_EVIDENCE_BYTES)
        if _semantic_sha256(content.decode("utf-8")) != study["campaign_sha256"]:
            raise ValueError("Retained campaign differs from the frozen plan")
        bind("campaign.yaml", hashlib.sha256(content).hexdigest(), campaign)
    for name, digest in _bindings(packet, audit):
        bind(name, digest, root / name)
    for ref in packet["plan"].get("applicability", {}).get("references", {}).values():
        name = "references/" + _domain_digest(ref["source_sha256"], "reference")
        location = root / name
        if destination and reference_root:
            parts = ref["source"].split("/")
            location = Path(reference_root).joinpath(*map(_component, parts))
        bind(name, ref["source_sha256"], location)
    return manifest
