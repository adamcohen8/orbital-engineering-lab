"""Portable preparation and evidence helpers for seeded campaigns.

The campaign execution owners still own sampling, validation, checkpoints and
aggregation.  This module owns the small, serialisable identity contract that
binds those decisions together.  It deliberately does not write files or run
physics; callers can put the returned root/child records wherever their run
receipt policy requires.

``prepare`` is safe to call before the ordinary scenario loader.  The frozen
plan is stored below the open ``metadata`` extension point, so it is carried
through ``SimulationScenarioConfig.to_dict`` without adding an executable
scenario field.  Output locations and timestamps are never part of the
scientific campaign identity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

PREPARATION_KEY = "campaign_preparation"
PREPARATION_SCHEMA = "oel.campaign.preparation.v1"
EVIDENCE_SCHEMA = "oel.campaign.evidence.v1"
CHILD_SCHEMA = "oel.campaign.case.v1"
_MAX_EVIDENCE_BYTES = 512 * 1024 * 1024
_PREPARING_IDENTITY = ContextVar("oel_campaign_preparing_identity", default=False)

__all__ = [
    "CHILD_SCHEMA",
    "EVIDENCE_SCHEMA",
    "PREPARATION_KEY",
    "PREPARATION_SCHEMA",
    "case_id",
    "case_receipt",
    "case_seed",
    "child_receipts",
    "child_receipt",
    "digest",
    "evidence",
    "prepare",
    "regenerate_case",
]


def _plain(value: Any, *, depth: int = 0) -> Any:
    """Convert ordinary and numeric-container values to strict JSON values."""

    if depth > 80:
        raise ValueError("campaign receipt exceeds the maximum nesting depth")
    kind = type(value)
    if value is None or kind is str or kind is int or kind is bool:
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)):
                raise ValueError("campaign receipt keys must be scalar values")
            text = str(key)
            if text in result:
                raise ValueError(f"campaign receipt has ambiguous key {text!r}")
            result[text] = _plain(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_plain(item, depth=depth + 1) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("campaign receipt cannot contain non-finite values")
        return value
    # Keep the receipt helpers independent of NumPy at import time.  This is
    # useful to the authoring/inspection path, while still accepting scalar and
    # array values that arise from a typed campaign mapping.
    if type(value).__module__.startswith("numpy") and hasattr(value, "tolist"):
        return _plain(value.tolist(), depth=depth + 1)
    raise ValueError(f"unsupported campaign receipt value {type(value).__name__}")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        _plain(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest(value: Any) -> str:
    """Return the stable SHA-256 identity of a JSON-compatible value."""

    return hashlib.sha256(_canonical(value)).hexdigest()


def _validate_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return dict(value)


def _raw_study_body(study: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a study while removing receipt/preparation self-references."""

    body = copy.deepcopy(dict(study))
    # A completed root receipt and this preparation record are derived
    # metadata.  Including either would make a receipt self-referential.
    body.pop("receipt", None)
    metadata = body.get("metadata") or {}
    if isinstance(metadata, Mapping):
        metadata = dict(metadata)
        metadata.pop(PREPARATION_KEY, None)
        # The typed scenario allocates 123 when the author omits a seed.
        metadata.setdefault("seed", 123)
        metadata.pop("source_config_path", None)
        body["metadata"] = metadata
        if not metadata:
            body.pop("metadata", None)
    return body


def _resolved_study_body(study: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve authored/defaulted forms to one identity input.

    Preparation accepts a raw mapping before the ordinary loader, whereas a
    transferred resolved study already contains typed defaults.  Use the
    existing loader/resolver in an inspection-only pass so both forms bind to
    one effective configuration.  A guarded nested call falls back to the
    supplied mapping, avoiding recursion if a caller invokes preparation from
    inside the loader itself.
    """

    body = _raw_study_body(study)
    metadata = body.get("metadata")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, Mapping):
        return body
    metadata = dict(metadata)
    body["metadata"] = metadata
    if _PREPARING_IDENTITY.get():
        return body

    token = _PREPARING_IDENTITY.set(True)
    try:
        from sim.config.scenario.loader import scenario_config_from_dict
        from sim.receipts.scenario import resolve

        # A few legacy defaults are conditional on fields that the first
        # artifact pass itself adds (for example a default flight-software
        # block).  Iterate to a small fixed point so authored and already
        # resolved mappings have the same canonical form.
        resolved: Mapping[str, Any] = body
        for _ in range(3):
            cfg = scenario_config_from_dict(copy.deepcopy(dict(resolved)))
            candidate, _effective, _limitations = resolve(dict(resolved), cfg, Path.cwd())
            if not isinstance(candidate, Mapping):
                break
            candidate_dict = dict(candidate)
            if candidate_dict == dict(resolved):
                resolved = candidate_dict
                break
            resolved = candidate_dict
        if isinstance(resolved, Mapping):
            return dict(resolved)
    except Exception:
        # The ordinary loader remains the validation authority.  Preparation
        # still records the campaign design when normalization is unavailable.
        pass
    finally:
        _PREPARING_IDENTITY.reset(token)
    return body


def _path_field(path: tuple[str, ...], key: Any) -> bool:
    """Identify relocatable file/output locations in a nested mapping."""

    key_text = str(key)
    # Parameter/metric bindings are scientific campaign fields, not files.
    if key_text in {"parameter_path", "metric_path"}:
        return False
    candidate = key_text if "." in key_text else ".".join((*path, key_text))
    try:
        from sim.config.campaign_file_paths import is_file_location_path

        return bool(is_file_location_path(candidate))
    except Exception:
        return key_text.endswith(("_path", "_file")) or key_text in {
            "output_dir",
            "output_path",
            "summary_json",
            "prompt_file",
            "spice_kernels",
        }


def _identity_without_paths(value: Any, *, path: tuple[str, ...] = ()) -> Any:
    """Remove relocatable file paths while preserving campaign bindings."""
    kind = type(value)
    if value is None or kind is str or kind is int or kind is bool or kind is float:
        return value

    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if _path_field(path, key):
                continue
            key_text = str(key)
            result[key_text] = _identity_without_paths(item, path=(*path, key_text))
        return result
    if isinstance(value, list):
        return [_identity_without_paths(item, path=(*path, f"[{index}]")) for index, item in enumerate(value)]
    return copy.deepcopy(value)


def _study_body(study: Mapping[str, Any]) -> dict[str, Any]:
    """Return resolved scientific study content used for campaign identity."""

    from .core import omit_scheduling

    body = _resolved_study_body(study)
    omit_scheduling(body)
    body = _raw_study_body(body)
    outputs = body.get("outputs")
    if isinstance(outputs, Mapping):
        outputs = dict(outputs)
        # Relocation and a fresh run directory are not science changes.
        outputs.pop("output_dir", None)
        body["outputs"] = outputs
        if not outputs:
            body.pop("outputs", None)
    return _identity_without_paths(body)


def _study_sha256(study: Mapping[str, Any]) -> str:
    return digest(_study_body(study))


def _integer(value: Any, *, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return result


def _analysis_kind(study: Mapping[str, Any]) -> str | None:
    analysis = study.get("analysis")
    if not isinstance(analysis, Mapping):
        return None
    if not bool(analysis.get("enabled", False)):
        return None
    kind = str(analysis.get("study_type", "monte_carlo") or "monte_carlo").strip().lower()
    if kind not in {"monte_carlo", "sensitivity"}:
        return None
    return kind


def _bundle_definition(section: Mapping[str, Any], comparison: Mapping[str, Any] | None) -> tuple[int, list[str]]:
    if not comparison or not bool(comparison.get("paired", True)):
        return 1, []
    bundle_name = str(comparison.get("bundle", "") or "")
    for bundle in list(section.get("bundles", []) or []):
        if not isinstance(bundle, Mapping) or str(bundle.get("name", "")) != bundle_name:
            continue
        labels = [
            str(option.get("label", ""))
            for option in list(bundle.get("options", []) or [])
            if isinstance(option, Mapping)
        ]
        labels = [label for label in labels if label]
        return max(len(labels), 1), labels
    return 1, []


def _campaign_definition(study: Mapping[str, Any], kind: str) -> dict[str, Any]:
    analysis = _validate_mapping(study.get("analysis", {}), "study.analysis")
    section_key = "monte_carlo" if kind == "monte_carlo" else "sensitivity"
    section = _validate_mapping(analysis.get(section_key, {}), f"study.analysis.{section_key}")
    if kind == "monte_carlo":
        iterations = _integer(section.get("iterations", 1), label="analysis.monte_carlo.iterations", minimum=0)
        base_seed = _integer(section.get("base_seed", 0), label="analysis.monte_carlo.base_seed")
        max_attempts = _integer(section.get("max_attempts", 1000), label="analysis.monte_carlo.max_attempts", minimum=1)
        comparison = section.get("comparison")
        comparison_mapping = dict(comparison) if isinstance(comparison, Mapping) else None
        options_per_replicate, labels = _bundle_definition(section, comparison_mapping)
        if comparison_mapping and bool(comparison_mapping.get("paired", True)):
            runs_per_option = _integer(
                comparison_mapping.get("runs_per_option", 0),
                label="analysis.monte_carlo.comparison.runs_per_option",
                minimum=1,
            )
            case_count = runs_per_option * options_per_replicate
            seed_rule = "base_seed + logical_index // option_count"
        else:
            case_count = iterations
            seed_rule = "base_seed + logical_index"
            if (
                any(item.get("parameter_path") == "metadata.seed" for item in section.get("variations") or [])
                or any(
                    "metadata.seed" in (option.get("values") or {})
                    for bundle in section.get("bundles") or [] for option in bundle.get("options") or []
                )
                or any("metadata.seed" in group.get("parameter_paths", []) for group in section.get("correlated_normals") or [])
            ):
                seed_rule = "sampled metadata.seed"
        return {
            "kind": kind,
            "iterations": iterations,
            "master_seed": base_seed,
            "max_attempts": max_attempts,
            "comparison": copy.deepcopy(comparison_mapping),
            "comparison_options": labels,
            "option_count": int(options_per_replicate),
            "case_count": int(case_count),
            "seed_rule": seed_rule,
            "generator": "numpy.random.default_rng:PCG64",
            "definition": copy.deepcopy(section),
        }
    method = str(section.get("method", "one_at_a_time") or "one_at_a_time").strip().lower()
    seed = _integer(section.get("seed", 0), label="analysis.sensitivity.seed")
    parameters = list(section.get("parameters", []) or [])
    if method == "lhs":
        case_count = _integer(section.get("samples", 0), label="analysis.sensitivity.samples", minimum=0)
        seed_rule = "ordered numpy.random.default_rng(seed) design stream"
    elif method == "two_parameter_grid":
        if len(parameters) == 2 and all(isinstance(item, Mapping) for item in parameters):
            case_count = len(list(parameters[0].get("values", []) or [])) * len(
                list(parameters[1].get("values", []) or [])
            )
        else:
            case_count = 0
        seed_rule = "no stochastic case seed; explicit grid coordinates"
    else:
        case_count = sum(len(list(item.get("values", []) or [])) for item in parameters if isinstance(item, Mapping))
        seed_rule = "no stochastic case seed; explicit parameter value"
    return {
        "kind": kind,
        "method": method,
        "master_seed": seed,
        "case_count": int(case_count),
        "seed_rule": seed_rule,
        "generator": "numpy.random.default_rng:PCG64" if method == "lhs" else None,
        "definition": copy.deepcopy(section),
    }


def _plan_from(value: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    if value.get("schema") == PREPARATION_SCHEMA:
        return dict(value)
    metadata = value.get("metadata")
    if isinstance(metadata, Mapping):
        plan = metadata.get(PREPARATION_KEY)
        if isinstance(plan, Mapping) and plan.get("schema") == PREPARATION_SCHEMA:
            return dict(plan)
    return None


def _case_context(plan: Mapping[str, Any], index: int) -> dict[str, Any]:
    idx = _integer(index, label="case index", minimum=0)
    count = _integer(plan.get("case_count", 0), label="campaign case_count", minimum=0)
    if idx >= count:
        raise IndexError(f"case index {idx} is outside campaign range [0, {count})")
    kind = str(plan.get("study_type", plan.get("kind", "campaign")) or "campaign")
    seed_rule = str(plan.get("seed_rule", "") or "")
    option_count = max(_integer(plan.get("option_count", 1), label="campaign option_count", minimum=1), 1)
    master_seed = _integer(plan.get("master_seed", 0), label="campaign master_seed")
    if seed_rule == "sampled metadata.seed":
        seed = None
    elif "logical_index // option_count" in seed_rule:
        seed = master_seed + idx // option_count
    elif "base_seed + logical_index" in seed_rule:
        seed = master_seed + idx
    elif kind == "monte_carlo":
        seed = master_seed + idx
    else:
        seed = None
    raw_id = digest(
        {
            "schema": PREPARATION_SCHEMA,
            "campaign_sha256": str(plan.get("campaign_sha256", "")),
            "study_type": kind,
            "logical_index": idx,
        }
    )
    return {
        "case_index": idx,
        "case_id": f"{kind}-{idx:06d}-{raw_id[:20]}",
        "seed": seed,
        "attempt_seed_rule": "sha256(campaign_sha256, case_index, attempt_index)[:63 bits]",
    }


def case_id(study_or_plan: Mapping[str, Any], index: int) -> str:
    """Return the deterministic logical case identifier for ``index``."""

    plan = _plan_from(study_or_plan)
    if plan is None:
        raise ValueError("study has no prepared campaign plan; call campaign.prepare first")
    return str(_case_context(plan, index)["case_id"])


def case_seed(study_or_plan: Mapping[str, Any], index: int, *, attempt: int = 0) -> int | None:
    """Return the stable case seed or retry stream seed.

    A sampled metadata.seed cannot be inferred from the index alone.
    For these designs the primary seed is None until the case is prepared.
    Read the generated case's seed or use regenerate_case with the full study.
    Retry seeds are derived separately,
    so a selected case can be regenerated without depending on worker order.
    """

    plan = _plan_from(study_or_plan)
    if plan is None:
        raise ValueError("study has no prepared campaign plan; call campaign.prepare first")
    context = _case_context(plan, index)
    attempt_index = _integer(attempt, label="attempt index", minimum=0)
    if attempt_index == 0:
        return context["seed"]
    raw = digest(
        {
            "campaign_sha256": str(plan.get("campaign_sha256", "")),
            "case_index": int(context["case_index"]),
            "attempt_index": attempt_index,
        }
    )
    # Stay within the range accepted by NumPy and preserve a positive integer.
    return int(int(raw[:16], 16) & ((1 << 63) - 1))


def prepare(study: dict[str, Any]) -> dict[str, Any]:
    """Freeze a campaign design in a loader-compatible raw study mapping.

    The input is never mutated.  Non-campaign studies are returned as a deep
    copy unchanged.  For Monte Carlo and sensitivity studies, the returned
    mapping gains ``metadata.campaign_preparation`` containing the canonical
    design, seed/generator rules, retry policy, and campaign identity.  The
    execution owners continue to perform their normal schema validation.
    """

    if not isinstance(study, dict):
        raise TypeError("study must be a dict")
    out = copy.deepcopy(study)
    # Derive the design from the same resolved/defaulted mapping used for the
    # study identity.  Otherwise an authored sensitivity section that omits
    # ``seed``/distribution defaults produces a different campaign hash from
    # its transferred resolved study even when the case design is identical.
    canonical = _resolved_study_body(out)
    kind = _analysis_kind(canonical)
    if kind is None:
        return out
    campaign = _campaign_definition(canonical, kind)
    study_sha256 = _study_sha256(out)
    campaign_sha256 = digest(
        {
            "schema": PREPARATION_SCHEMA,
            "study_sha256": study_sha256,
            "study_type": kind,
            "campaign": campaign,
        }
    )
    plan = {
        "schema": PREPARATION_SCHEMA,
        "study_type": kind,
        "study_sha256": study_sha256,
        "campaign_sha256": campaign_sha256,
        "case_count": int(campaign["case_count"]),
        "master_seed": int(campaign["master_seed"]),
        "seed_rule": str(campaign["seed_rule"]),
        "generator": campaign.get("generator"),
        "option_count": int(campaign.get("option_count", 1) or 1),
        "retry_policy": {
            "max_attempts": int(campaign.get("max_attempts", 1) or 1),
            "attempt_seed_rule": "sha256(campaign_sha256, case_index, attempt_index)[:63 bits]",
            "reuse": "matching config hash and case identity only",
        },
        "case_id_rule": "{study_type}-{index:06d}-{sha256(campaign_sha256,index)[:20]}",
        "campaign": campaign,
    }
    metadata = out.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise TypeError("study.metadata must be a mapping when a campaign is prepared")
    metadata[PREPARATION_KEY] = plan
    out["metadata"] = metadata
    return out


def execution_plan(root: dict[str, Any]) -> dict[str, Any] | None:
    """Validate a frozen campaign against the effective design before assigning case IDs."""
    frozen = _plan_from(root)
    current = _plan_from(prepare(root))
    if frozen is not None and frozen != current:
        raise ValueError("Stale campaign_preparation metadata. Refresh the design with campaign.prepare.")
    return current


def _config_digest(config: Mapping[str, Any]) -> str:
    value = copy.deepcopy(dict(config))
    outputs = value.get("outputs")
    if isinstance(outputs, Mapping):
        outputs = dict(outputs)
        outputs.pop("output_dir", None)
        value["outputs"] = outputs
    return digest(value)


def child_receipt(
    study_or_plan: Mapping[str, Any],
    case: Mapping[str, Any],
    *,
    retained: bool = True,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a compact child receipt for one retained campaign iteration.

    ``case`` may be a prepared case, an execution result, or a compact dataset
    row.  The function intentionally does not write the receipt.  A caller can
    write it as ``<campaign-output>/receipts/cases/<case_id>.json`` (or bind it
    into its own root receipt) after its retention policy has committed the
    selected evidence.
    """

    plan = _plan_from(study_or_plan)
    if plan is None:
        raise ValueError("study has no prepared campaign plan; call campaign.prepare first")
    raw_case = dict(case)
    index = raw_case.get("case_index", raw_case.get("iteration", raw_case.get("index")))
    if index is None:
        raise ValueError("campaign child receipt requires case_index or iteration")
    context = _case_context(plan, index)
    config = raw_case.get("config_dict")
    config_hash = raw_case.get("config_hash")
    if not config_hash and isinstance(config, Mapping):
        config_hash = _config_digest(config)
    sampled = raw_case.get("sampled_parameters") or {}
    seed = raw_case.get("seed", sampled.get("metadata.seed", context.get("seed")))
    if seed is not None:
        seed = _integer(seed, label="campaign case seed")
    status = raw_case.get("status")
    if status is None:
        status = "completed" if raw_case.get("pass", raw_case.get("passed", True)) is not False else "failed"
    record: dict[str, Any] = {
        "schema": CHILD_SCHEMA,
        "campaign_sha256": str(plan["campaign_sha256"]),
        "study_sha256": str(plan["study_sha256"]),
        "study_type": str(plan.get("study_type", "campaign")),
        "case_index": int(context["case_index"]),
        "case_id": str(context["case_id"]),
        "seed": seed,
        "status": str(status),
        "retained": bool(retained),
        "config_sha256": str(config_hash) if config_hash else None,
        "sampled_parameters": copy.deepcopy(raw_case.get("sampled_parameters", {}) or {}),
        "bundle_options": copy.deepcopy(raw_case.get("bundle_options", {}) or {}),
        "comparison": copy.deepcopy(raw_case.get("comparison")),
        "sampling_attempts": raw_case.get("sampling_attempts"),
    }
    if "passed" in raw_case:
        record["passed"] = bool(raw_case["passed"])
    elif "pass" in raw_case:
        record["passed"] = bool(raw_case["pass"])
    if raw_case.get("error") is not None:
        record["error"] = str(raw_case["error"])
    if raw_case.get("failure_reasons") is not None:
        record["failure_reasons"] = [str(item) for item in list(raw_case.get("failure_reasons") or [])]
    if raw_case.get("retained_evidence") is not None:
        record["retained_evidence"] = copy.deepcopy(raw_case.get("retained_evidence"))
    if raw_case.get("full_review") is not None:
        record["full_review"] = str(raw_case["full_review"])
    # ``output_dir`` is accepted so callers can pass the same root used for
    # writing the receipt, but the root itself is operational metadata and is
    # intentionally not copied into the portable child identity.  Any review
    # pointer supplied by the caller is already relative to that root.
    record["sha256"] = digest(record)
    return record


# A descriptive alias makes the intended child/root relationship obvious to
# callers that already use the phrase “case receipt”.
case_receipt = child_receipt


def child_receipts(
    study_or_plan: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    retained_indices: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build child receipts for the retained subset in logical order."""

    selected = None if retained_indices is None else {int(index) for index in retained_indices}
    records: list[dict[str, Any]] = []
    for case in sorted(
        (dict(item) for item in cases),
        key=lambda item: int(item.get("case_index", item.get("iteration", item.get("index", 0)))),
    ):
        index = int(case.get("case_index", case.get("iteration", case.get("index", 0))))
        if selected is not None and index not in selected:
            continue
        records.append(child_receipt(study_or_plan, case, retained=True, output_dir=output_dir))
    return records


def regenerate_case(
    study: dict[str, Any],
    index: int,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild one prepared case definition without executing it.

    This delegates to the existing Monte Carlo/sensitivity preparation owners,
    so parameter-path validation, constraints, paired comparison semantics,
    and the established generators remain authoritative.  It is intentionally
    a preparation-only operation and never creates a review store.
    """

    frozen = prepare(study)
    plan = _plan_from(frozen)
    if plan is None:
        raise ValueError("study is not an enabled Monte Carlo or sensitivity campaign")
    idx = _integer(index, label="case index", minimum=0)
    _case_context(plan, idx)  # range-check before importing execution owners
    output_value = output_dir
    if output_value is None:
        outputs = frozen.get("outputs")
        output_value = outputs.get("output_dir", "outputs") if isinstance(outputs, Mapping) else "outputs"
    outdir = Path(output_value).expanduser()
    from sim.config import scenario_config_from_dict

    cfg = scenario_config_from_dict(_raw_study_body(frozen))
    root = cfg.to_dict()
    kind = str(plan.get("study_type", ""))
    if kind == "monte_carlo":
        from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs

        prepared = prepare_monte_carlo_runs(cfg=cfg, root=root, outdir=outdir)
    else:
        from sim.execution.sensitivity import prepare_sensitivity_runs

        method = str(cfg.analysis.sensitivity.method or "one_at_a_time")
        prepared = prepare_sensitivity_runs(cfg=cfg, root=root, outdir=outdir, sensitivity_method=method)
    if idx >= len(prepared):
        raise IndexError(f"prepared campaign contains {len(prepared)} cases, not index {idx}")
    selected = copy.deepcopy(prepared[idx])
    selected["case_index"] = idx
    selected["case_id"] = case_id(frozen, idx)
    selected["campaign_sha256"] = str(plan["campaign_sha256"])
    selected["study_sha256"] = str(plan["study_sha256"])
    if kind == "monte_carlo":
        selected.setdefault("seed", case_seed(frozen, idx))
    return selected


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > _MAX_EVIDENCE_BYTES:
        raise ValueError(f"campaign evidence file is too large to inspect: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read campaign evidence {path}: {exc}") from exc
    return value if isinstance(value, dict) else None


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return path.name


def _summary_candidate(root: Path) -> tuple[str, Path, dict[str, Any]] | None:
    candidates = (
        ("monte_carlo", root / "master_monte_carlo_summary.json"),
        ("monte_carlo", root / "master_monte_carlo_run_details.json"),
        ("sensitivity", root / "master_analysis_sensitivity_summary.json"),
        ("config", root / "campaign_summary.json"),
    )
    for kind, path in candidates:
        if not path.is_file():
            continue
        payload = _read_json(path)
        if payload is not None:
            if kind == "config":
                # Config-queue campaigns are not analysis studies, but their
                # summary has the same compact run/status shape.
                return kind, path, payload
            return kind, path, payload
    review_path = root / "review" / "run.sqlite"
    if review_path.is_file() and not review_path.is_symlink():
        payload = _read_workflow_review(review_path)
        if payload is not None:
            return str(payload.pop("_campaign_type")), review_path, payload
    return None


def _read_workflow_review(path: Path) -> dict[str, Any] | None:
    """Read only the compact campaign tables when aggregate JSON is disabled."""

    try:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            if "campaign_runs" in tables:
                kind = "monte_carlo"
                table = "campaign_runs"
            elif "sensitivity_runs" in tables:
                kind = "sensitivity"
                table = "sensitivity_runs"
            else:
                return None
            columns = [str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()]
            rows = [dict(zip(columns, row, strict=True)) for row in connection.execute(f'SELECT * FROM "{table}"')]
            summary_rows: dict[str, Any] = {}
            if "workflow_summary" in tables:
                for metric_name, metric_value in connection.execute(
                    "SELECT metric_name, metric_value FROM workflow_summary"
                ).fetchall():
                    summary_rows[str(metric_name)] = metric_value
            return {"_campaign_type": kind, "runs": rows, "summary": summary_rows}
    except (OSError, sqlite3.Error) as exc:
        raise ValueError(f"unable to inspect campaign review store {path}: {exc}") from exc


def _dataset_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "campaign_dataset.jsonl"
    if not path.is_file():
        return []
    if path.stat().st_size > _MAX_EVIDENCE_BYTES:
        raise ValueError(f"campaign dataset is too large to inspect: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid campaign dataset row {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"campaign dataset row {line_number} must be a mapping")
            rows.append(value)
    return rows


def _case_rows(kind: str, payload: Mapping[str, Any], dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(item) for item in list(payload.get("runs", []) or []) if isinstance(item, Mapping)]
    if not rows:
        rows = [dict(item) for item in list(payload.get("run_details", []) or []) if isinstance(item, Mapping)]
    if kind == "monte_carlo" and rows:
        # The summary carries assessments on runs, with seed and retry
        # information on analyst details. Join by logical iteration.
        analyst = payload.get("analyst_pack")
        run_details = analyst.get("run_details") if isinstance(analyst, Mapping) else []
        details = {
            item["iteration"]: item
            for item in run_details or []
            if isinstance(item, Mapping) and "iteration" in item
        }
        for row in rows:
            detail = details.get(row.get("iteration"), {})
            assessment = row.get("assessment") or {}
            if "pass" not in row and "passed" not in row:
                if "pass" in assessment:
                    row["pass"] = assessment["pass"]
                elif "pass" in detail:
                    row["pass"] = detail["pass"]
            for field in ("seed", "sampling_attempts"):
                if field in detail:
                    row.setdefault(field, detail[field])
            if "metadata.seed" in (row.get("sampled_parameters") or {}):
                row.setdefault("seed", row["sampled_parameters"]["metadata.seed"])
    return rows or dataset


def _row_status(kind: str, row: Mapping[str, Any]) -> str:
    status = row.get("status")
    if status is not None and str(status):
        return str(status)
    # MC run entries are execution-complete even when an acceptance gate fails;
    # retain that distinction rather than turning a failed gate into an error.
    if kind == "monte_carlo":
        return "completed"
    if row.get("error"):
        return "failed"
    return "completed"


def _compact_stats(kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if kind == "monte_carlo":
        stats = payload.get("aggregate_stats")
        if isinstance(stats, Mapping):
            keep = {
                key: copy.deepcopy(stats[key])
                for key in (
                    "runs",
                    "runs_requested",
                    "runs_executed",
                    "pass_rate",
                    "fail_rate",
                    "failure_mode_counts",
                    "termination_reason_counts",
                    "study_metric_summary",
                )
                if key in stats
            }
            return keep
        return {}
    analysis = payload.get("analysis")
    if isinstance(analysis, Mapping):
        return {
            key: copy.deepcopy(analysis[key])
            for key in (
                "method",
                "run_count",
                "successful_run_count",
                "failed_run_count",
                "parameter_count",
                "metric_paths",
            )
            if key in analysis
        }
    summary = payload.get("summary")
    return dict(summary) if isinstance(summary, Mapping) else {}


def retained_cases(output_dir: Path, plan: Mapping[str, Any], publish) -> dict[str, Any]:
    """Bind retained case stores and the complete design after retention decisions."""
    from .evidence import reference

    selected = _summary_candidate(output_dir)
    dataset = _dataset_rows(output_dir)
    kind, _, payload = selected or (plan["study_type"], None, {})
    rows = dataset or _case_rows(kind, payload, dataset)
    prefix = "mc_run" if kind == "monte_carlo" else "sensitivity_run"
    if kind == "sensitivity":
        method = (plan.get("campaign") or {}).get("method") or (payload.get("analysis") or {}).get("method")
        prefix = {"lhs": "sensitivity_lhs_run", "two_parameter_grid": "sensitivity_grid_run"}.get(method, prefix)
    design = hashlib.sha256()
    retained = 0
    missing = 0
    seen = set()
    for row in sorted(rows, key=lambda row: int(row.get("iteration", row.get("case_index", 0)))):
        index = row.get("iteration", row.get("case_index"))
        if index is None:
            missing += 1
            continue
        index = int(index)
        if index in seen:
            raise ValueError("duplicate campaign iteration")
        seen.add(index)
        case_dir = Path(f"{prefix}_{index:04d}")
        folder = output_dir / case_dir
        if folder.is_symlink():
            raise ValueError("refusing a linked campaign case")
        child = child_receipt(plan, {**row, "status": _row_status(kind, row)}, retained=folder.is_dir())
        if row.get("case_id") and row["case_id"] != child["case_id"]:
            raise ValueError("campaign case differs from its resolved design")
        if (folder / "review/run.sqlite").is_file():
            ref = reference(folder)
            child["semantic_sha256"] = ref.get("semantic_sha256")
            if not child["semantic_sha256"]:
                missing += 1
        design.update(
            _canonical(
                {
                    key: child.get(key)
                    for key in (
                        "case_id",
                        "seed",
                        "status",
                        "sampled_parameters",
                        "bundle_options",
                        "passed",
                        "semantic_sha256",
                    )
                }
            )
        )
        if folder.is_dir():
            child.pop("sha256", None)
            child["sha256"] = digest(child)
            publish(Path("receipts/cases") / (child["case_id"] + ".json"), _canonical(child))
            retained += 1
    return {"case_design_sha256": design.hexdigest(), "retained_count": retained, "unverified_count": missing}


def evidence(output_dir: Path) -> dict[str, Any]:
    """Inspect a completed campaign output directory without rerunning it.

    The output root is the configured ``outputs.output_dir`` used by the
    existing Monte Carlo/sensitivity writers.  The compact result points to
    the selected summary/dataset artifacts by relative path and includes their
    content hashes, case/status counts, seed coverage, retry/resume counts and
    aggregate scientific statistics.  It never interprets full child review
    stores or requires them to be present.
    """

    root = Path(output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"campaign output directory does not exist: {root}")
    selected = _summary_candidate(root)
    dataset = _dataset_rows(root)
    if selected is None:
        if not dataset:
            raise FileNotFoundError(f"no campaign summary or retained dataset found under {root}")
        kind, summary_path, payload = "dataset", root / "campaign_dataset.jsonl", {"runs": dataset}
    else:
        kind, summary_path, payload = selected
    rows = _case_rows(kind, payload, dataset)
    status_counts = Counter(_row_status(kind, row) for row in rows)
    passed_count = sum(1 for row in rows if bool(row.get("pass", row.get("passed", False))))
    seeds = [
        int(row["seed"]) for row in rows if row.get("seed") is not None and not isinstance(row.get("seed"), bool)
    ]
    master_seed = None
    section_key = "monte_carlo" if kind == "monte_carlo" else "analysis"
    section = payload.get(section_key)
    if isinstance(section, Mapping):
        candidate = section.get("base_seed" if kind == "monte_carlo" else "seed")
        if candidate is not None and not isinstance(candidate, bool):
            try:
                master_seed = int(candidate)
            except (TypeError, ValueError):
                master_seed = None
    checkpoint_dirs = [root / "mc_checkpoints", root / "sensitivity_checkpoints"]
    checkpoint_count = sum(
        1
        for directory in checkpoint_dirs
        if directory.is_dir()
        for _path in directory.glob("iteration_*.json")
        if _path.is_file()
    )
    checkpoint_meta = payload.get("checkpoint")
    checkpoint_meta = checkpoint_meta if isinstance(checkpoint_meta, Mapping) else {}
    resumed_count = max(
        sum(1 for row in rows if bool(row.get("resumed_from_checkpoint"))),
        int(checkpoint_meta.get("resumed_count", 0) or 0),
    )
    attempts = [
        int(row["sampling_attempts"])
        for row in rows
        if row.get("sampling_attempts") is not None and not isinstance(row.get("sampling_attempts"), bool)
    ]
    artifacts: dict[str, Any] = {
        "summary": {
            "path": _relative(summary_path, root),
            "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        },
    }
    dataset_path = root / "campaign_dataset.jsonl"
    if dataset_path.is_file():
        artifacts["dataset"] = {
            "path": dataset_path.name,
            "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "row_count": len(dataset),
        }
    manifest_path = root / "campaign_dataset_manifest.json"
    if manifest_path.is_file():
        artifacts["dataset_manifest"] = {
            "path": manifest_path.name,
            "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
    child_dir = root / "receipts" / "cases"
    child_paths = sorted(path for path in child_dir.glob("*.json") if path.is_file()) if child_dir.is_dir() else []
    if child_paths:
        artifacts["child_receipts"] = {
            "directory": str(child_dir.relative_to(root)),
            "count": len(child_paths),
            "files": [path.name for path in child_paths[:256]],
            "sha256": digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in child_paths}),
        }
    root_plan = payload.get("campaign_preparation")
    if not isinstance(root_plan, Mapping):
        root_plan = payload.get("campaign")
    campaign_sha256 = None
    study_sha256 = None
    if isinstance(root_plan, Mapping):
        campaign_sha256 = root_plan.get("campaign_sha256")
        study_sha256 = root_plan.get("study_sha256")
    if campaign_sha256 is None and isinstance(payload.get("reproducibility"), Mapping):
        campaign_sha256 = payload["reproducibility"].get("campaign_sha256")
    if campaign_sha256 is None:
        campaign_sha256 = next(
            (row.get("campaign_sha256") for row in rows if row.get("campaign_sha256")),
            None,
        )
    if study_sha256 is None:
        study_sha256 = next(
            (row.get("study_sha256") for row in rows if row.get("study_sha256")),
            None,
        )
    case_ids = [str(row["case_id"]) for row in rows if row.get("case_id")]
    record: dict[str, Any] = {
        "schema": EVIDENCE_SCHEMA,
        "campaign_type": kind,
        "campaign_sha256": str(campaign_sha256) if campaign_sha256 else None,
        "study_sha256": str(study_sha256) if study_sha256 else None,
        "case_count_requested": _requested_count(kind, payload, rows),
        "case_count_observed": int(len(rows)),
        "case_ids": {
            "count": int(len(case_ids)),
            "values": case_ids[:256],
        },
        "status_counts": dict(sorted(status_counts.items())),
        "passed_count": int(passed_count),
        "failed_acceptance_count": int(sum(1 for row in rows if row.get("pass", row.get("passed", True)) in (False, 0))),
        "seeds": {
            "count": int(len(seeds)),
            "unique_count": int(len(set(seeds))),
            "values": sorted(set(seeds))[:256],
            "master_seed": master_seed,
        },
        "retry_resume": {
            "checkpoint_count": int(checkpoint_count),
            "resumed_count": int(resumed_count),
            "sampling_attempt_count": int(len(attempts)),
            "max_sampling_attempts": int(max(attempts)) if attempts else 0,
        },
        "aggregate": _compact_stats(kind, payload),
        "artifacts": artifacts,
    }
    record["sha256"] = digest(record)
    return record


def _requested_count(kind: str, payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> int:
    if kind == "monte_carlo":
        section = payload.get("monte_carlo")
        if isinstance(section, Mapping):
            value = section.get("iterations", section.get("runs_requested"))
            if value is not None:
                try:
                    return max(0, int(value))
                except (TypeError, ValueError):
                    pass
    if kind == "sensitivity":
        section = payload.get("analysis")
        if isinstance(section, Mapping):
            value = section.get("run_count", section.get("requested_run_count"))
            if value is not None:
                try:
                    return max(0, int(value))
                except (TypeError, ValueError):
                    pass
    summary = payload.get("summary")
    if isinstance(summary, Mapping):
        for key in ("run_count", "iterations", "requested_count"):
            if summary.get(key) is not None:
                try:
                    return max(0, int(summary[key]))
                except (TypeError, ValueError):
                    pass
    return len(rows)
