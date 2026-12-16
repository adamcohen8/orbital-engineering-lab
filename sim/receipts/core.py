"""Versioned portable study identity and sealed reference metadata.

A checksum binds content, not authorship. No metadata from a receipt controls
the estimator or the tolerances used by the comparison implementation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from datetime import date
from enum import Enum
from pathlib import Path

SCHEMA = "oel.receipt.v1"
_FIELDS = {
    "schema",
    "status",
    "study_sha256",
    "input_manifest",
    "environment",
    "reference",
    "effective",
    "parent",
    "limitations",
    "sha256",
    "section_sha256",
}


def plain(value, depth=0):
    if depth > 80:
        raise ValueError("receipt exceeds nesting limit")
    if isinstance(value, Enum):
        return plain(value.value, depth + 1)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(k, float):
                if not math.isfinite(k):
                    raise ValueError("nonfinite receipt key")
                key = str(k)
            elif isinstance(k, (str, int)):
                key = str(k)
            else:
                raise ValueError("ambiguous receipt key")
            if key in out:
                raise ValueError("ambiguous receipt key")
            out[key] = plain(v, depth + 1)
        return out
    if isinstance(value, (tuple, list)):
        return [plain(v, depth + 1) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite value in receipt")
    if value is None or isinstance(value, (str, float, bool, int)):
        return value
    if type(value).__module__.startswith("numpy") and hasattr(value, "tolist"):
        return plain(value.tolist(), depth + 1)
    raise ValueError(f"unsupported receipt type {type(value).__name__}")


def digest(value):
    return hashlib.sha256(
        json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def body(study):
    return {k: v for k, v in study.items() if k != "receipt"}


def omit_scheduling(data):
    """Remove only parallel dispatch choices from a copied scientific identity."""
    analysis = data.get("analysis")
    if not isinstance(analysis, dict):
        return
    if analysis.get("study_type") in ("monte_carlo", "sensitivity"):
        execution = analysis.get("execution")
        if isinstance(execution, dict):
            for key in ("parallel_enabled", "parallel_workers", "parallel_backend"):
                execution.pop(key, None)
            if not execution:
                analysis.pop("execution")
    od = analysis.get("orbit_determination")
    if isinstance(od, dict) and od.get("method") in ("od_monte_carlo", "od_sensitivity", "od_comparison"):
        for section in (od, od.get("campaign"), od.get("comparison"), od.get("monte_carlo"), od.get("sensitivity")):
            if isinstance(section, dict):
                for key in ("resume", "workers", "worker_count"):
                    section.pop(key, None)


def _scientific(study, manifest=None):
    data = copy.deepcopy(body(study))
    omit_scheduling(data)
    outputs = data.get("outputs")
    if isinstance(outputs, dict):
        outputs.pop("output_dir", None)
        if not outputs:
            del data["outputs"]
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("source_config_path", None)
    for source in data.get("data_sources", {}).values():
        if isinstance(source, dict):
            source.pop("path", None)

    # Only ignore file locations that are independently bound to bytes.
    # Compare the exact location in the tree, including list indices.
    def bind(value, role):
        if isinstance(value, dict):
            return {k: bind(v, f"{role}.{k}") for k, v in value.items()}
        if isinstance(value, list):
            return [bind(v, f"{role}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, str) and manifest and role in manifest:
            return {"bound_resource": role}
        return value

    return bind(data, "study")


def sections(study, manifest=None):
    # Keep a bounded digest per section, never a second set of inputs.
    return {k: digest(v) for k, v in _scientific(study, manifest).items()}


def identity(study, manifest=None):
    data = _scientific(study, manifest)
    # Solver observation and object ordering may be consequential.
    order = list(data["objects"]) if isinstance(data.get("objects"), dict) else []
    return digest([data, order])


def issue(study, *, manifest, reference, environment, status="completed", reasons=(), effective=None, parent=None):
    data = plain(body(study))
    record = plain(
        dict(
            schema=SCHEMA,
            status=status,
            study_sha256=identity(data, manifest),
            input_manifest=manifest,
            environment=environment,
            reference=reference,
            section_sha256=sections(data, manifest),
            effective=effective or {},
            parent=parent,
            limitations=list(dict.fromkeys(reasons)),
        )
    )
    record["sha256"] = digest(record)
    data["receipt"] = record
    inspect(data)
    return data


def inspect(study):
    """Check metadata before opening resources or interpreting a study."""
    if "receipt" not in study:
        return None
    r = study["receipt"]
    if not isinstance(r, dict) or set(r) != _FIELDS or r.get("schema") != SCHEMA:
        raise ValueError("unsupported or incomplete receipt schema")
    if (
        r["status"] not in ("completed", "prepared", "partial", "failed")
        or not all(
            isinstance(r[k], dict)
            for k in ("input_manifest", "environment", "reference", "effective", "section_sha256")
        )
        or not isinstance(r["limitations"], list)
        or any(not isinstance(x, str) for x in r["limitations"])
        or not all(
            isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)
            for s in [r["study_sha256"], r["sha256"]] + ([] if r["parent"] is None else [r["parent"]])
        )
    ):
        raise ValueError("invalid receipt fields")
    if digest({k: v for k, v in r.items() if k != "sha256"}) != r["sha256"]:
        raise ValueError("receipt integrity check failed")
    return r


def check(study, manifest, environment):
    expected = inspect(study)
    if expected is None:
        return {"status": "new"}
    if expected["status"] not in ("prepared", "completed"):
        raise ValueError("incomplete run cannot serve as a receipt")
    if expected["limitations"]:
        raise ValueError("nonportable receipt: " + "; ".join(expected["limitations"]))
    if digest(manifest) != digest(expected["input_manifest"]):
        changed = sorted(
            k
            for k in set(manifest) | set(expected["input_manifest"])
            if manifest.get(k) != expected["input_manifest"].get(k)
        )
        raise ValueError(
            "receipt input content changed: " + ", ".join(changed) + ". Rebind the new inputs in a fresh study."
        )
    if identity(study, manifest) != expected["study_sha256"]:
        current = sections(study, manifest)
        prior = expected["section_sha256"]
        fields = sorted(k for k in set(current) | set(prior) if prior.get(k) != current.get(k))
        return {"status": "derived", "parent": expected["sha256"], "changed_sections": fields or ["object_order"]}
    from .environment import compatibility

    match = compatibility(expected["environment"], environment)
    if match not in ("exact", "compatible"):
        raise ValueError("incompatible receipt environment. Use the recorded build or create a new study.")
    return {"status": "replay" if expected["status"] == "completed" else "prepared", "environment": match}
