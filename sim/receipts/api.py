"""Author, validate and execute the same study mapping from YAML or Python."""

from __future__ import annotations

import copy
from pathlib import Path

from sim.config.scenario.loader import _read_scenario_mapping, scenario_config_from_dict
from sim.security import ConfigPathPolicy
from sim.security.sealed_mode import sealed_mode_enabled

from . import core, od
from .inputs import _reject_symlink_components
from .runtime import FILENAME, Transaction, begin, preflight, receipt_policy, serialized


def load(path):
    """Parse with the ordinary scenario size, duplicate key and path guards."""
    _, data = _read_scenario_mapping(path, ConfigPathPolicy.default(config_path=path))
    core.inspect(data)
    return data


def create(name, *, method=None, settings=None, data_sources=None, **sections):
    """Construct an editable study. Use prepare to resolve and validate defaults."""
    data = dict(scenario_name=name, **sections)
    if method is not None:
        if "analysis" in data or "method" in (settings or {}):
            raise ValueError("specify exactly one OD method")
        data["analysis"] = {
            "enabled": True,
            "study_type": "orbit_determination",
            "orbit_determination": {"method": method, **(settings or {})},
        }
        data["data_sources"] = data_sources or {}
    elif settings is not None or data_sources is not None:
        raise ValueError("OD settings and data sources require a method")
    return core.plain(data)


def save(study, path):
    """Save a new document. This never runs a solver or overwrites a receipt."""
    target = Path(path)
    _reject_symlink_components(target.absolute(), role="study output")
    core.inspect(study)
    raw = serialized(study)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    return target


def _read(study, source_path, input_root=None):
    if isinstance(study, (Path, str)):
        if source_path:
            raise ValueError("source_path is only for mappings")
        source_path = Path(study)
        study = load(source_path)
    if not isinstance(study, dict):
        raise ValueError("expected a study mapping or YAML path")
    source = Path(source_path or "study.yaml").expanduser().resolve()
    roots = () if input_root is None else (Path(input_root).expanduser().resolve(strict=True),)
    return copy.deepcopy(study), source, ConfigPathPolicy.default(config_path=source, read_roots=roots)


def _od_transaction(study, source, policy):
    if sealed_mode_enabled():
        raise ValueError("standalone OD does not have a sealed execution contract")
    if "receipt" in study:
        preflight(study, source.parent, policy)
    resolved, spec = od.resolve(study, source, policy)
    if "receipt" in study:
        resolved["receipt"] = study["receipt"]
    transaction = Transaction(resolved, source, policy=policy)
    return transaction, spec


def _config(study, source, policy, *, safe=False):
    cfg = scenario_config_from_dict(copy.deepcopy(study), source_path=source, path_policy=policy)
    if not safe:
        from sim.execution.service import SimulationExecutionService

        errors = SimulationExecutionService().validate_config(cfg)
        if errors:
            raise ValueError("Plugin validation failed: " + "; ".join(errors))
    return cfg


def validate(study, *, source_path=None, safe=False, input_root=None):
    if not safe:
        resolved = prepare(study, source_path=source_path, input_root=input_root)
        return {"valid": True, "safe": False, "study_sha256": resolved["receipt"]["study_sha256"]}
    data, source, policy = _read(study, source_path, input_root)
    if od.is_od(data):
        od.parse(data, source, safe=True, policy=policy)
        if "receipt" in data:
            preflight(data, source.parent, policy)
    else:
        _config(data, source, policy, safe=True)
    # Inspection does not run trusted default resolution or plugin validation.
    return {"valid": True, "safe": True, "document_sha256": core.digest(data)}


def prepare(study, *, source_path=None, destination=None, input_root=None):
    data, source, policy = _read(study, source_path, input_root)
    tx = _od_transaction(data, source, policy)[0] if od.is_od(data) else begin(_config(data, source, policy))
    if destination is None:
        destination = source.parent
    if tx.check["status"] == "replay":
        # Resolving a completed reference must never discard its comparison.
        return tx.document({}, destination=destination)
    return tx.document({}, status="prepared", destination=destination)


def export(study, destination, *, source_path=None, input_root=None):
    """Create an input-only handoff, retaining the original scientific reference."""
    from . import inputs

    data, source, policy = _read(study, source_path, input_root)
    validate(data, source_path=source, safe=True, input_root=input_root)
    if "receipt" not in data:
        data = prepare(data, source_path=source, destination=source.parent, input_root=input_root)
    record = core.inspect(data)
    if record["limitations"]:
        raise ValueError("cannot export nonportable receipt")
    _reject_symlink_components(Path(destination).absolute(), role="study export")
    out = Path(destination).resolve().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("input-only export requires a new or empty directory")
    portable = core.body(data)
    # Exported preparations must never retain the original output destination.
    portable.setdefault("outputs", {})["output_dir"] = "outputs/study_rerun"
    if od.is_od(data):
        moved = inputs.export_inputs({"data_sources": data.get("data_sources", {})}, source.parent, out, policy=policy)
        portable["data_sources"] = moved["data_sources"]
    else:
        portable = inputs.export_inputs(portable, source.parent, out, policy=receipt_policy(policy))
    portable["receipt"] = record
    # Rebind locators only. The copied input bytes must still match.
    rebound = preflight(portable, out, ConfigPathPolicy.default(config_path=out / FILENAME))
    if rebound["status"] == "derived":
        raise ValueError("input export changed the study identity")
    return save(portable, out / FILENAME)


def run(study, *, source_path=None, output_dir=None, input_root=None):
    from sim.execution.service import SimulationExecutionService

    data, source, policy = _read(study, source_path, input_root)
    if output_dir is not None:
        data.setdefault("outputs", {})["output_dir"] = str(Path(output_dir).expanduser().resolve())
    if od.is_od(data):
        tx, spec = _od_transaction(data, source, policy)
        target = spec[-1]
        od.check_output(spec)
        try:
            result = od.execute(spec, tx.review_enabled, workflow=tx.study.get("workflow"))
            return tx.finish(target, result)
        except BaseException as exc:
            tx.failed(target, exc)
            raise
    cfg = _config(data, source, policy)
    service = SimulationExecutionService()
    if service.is_batch_analysis(cfg):
        return service.run_batch_from_config(cfg, source_path=source, path_policy=policy)
    return service.run_config(cfg, source_path=source, path_policy=policy)
