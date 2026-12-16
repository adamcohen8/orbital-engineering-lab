"""Typed, standalone OD dispatch. Only built-in solver adapters are callable."""

from __future__ import annotations

import copy
import hashlib
import re
from importlib import import_module
from pathlib import Path

from sim.security import ConfigPathPolicy

from . import core

# Safe inspection uses a closed inventory and never imports a solver. A
# parity test enforces agreement with each adapter's own dispatch table.
_METHODS = {
    "od_batch": ("onp_batch", "ogp_batch", "tdm_batch", "optical_batch"),
    "od_sequential": (
        "sequential_ekf",
        "sequential_ukf",
        "sequential_smoother",
        "relative_od",
        "gnss_code",
        "gnss_positions",
        "gnss_phase",
    ),
    "od_extended": (
        "earth_batch",
        "earth_ogp",
        "earth_sequential",
        "earth_joint",
        "mars_batch",
        "mars_sequential",
        "heliocentric_batch",
        "heliocentric_forecast",
        "cislunar_joint",
        "cislunar_sequential",
    ),
    "od_laser": ("slr", "slr_precision", "slr_pooled", "radiometric", "specialized_tracking"),
    "od_geodetic": ("slr_geodetic",),
    "od_laser_calibration": ("slr_forecast_calibration",),
    "od_receiver_calibration": ("receiver_calibration",),
    "od_covariance": ("diagnostics", "process_noise_learn", "process_noise_apply", "propagate"),
    "od_campaign": ("od_monte_carlo", "od_sensitivity", "od_comparison"),
}
_ADAPTERS = {method: module for module, names in _METHODS.items() for method in names}

_WORKFLOW_FIELDS = {
    "version",
    "objective",
    "object",
    "tracking",
    "dynamics",
    "estimation",
    "forecast",
    "quality",
    "products",
    "review",
}
_WORKFLOW_OBJECT_FIELDS = {"id", "name", "central_body", "frame", "epoch", "state_units"}
_WORKFLOW_TRACKING_FIELDS = {"source_ids", "measurement_types", "fit", "validation", "holdout"}
_WORKFLOW_DYNAMICS_FIELDS = {
    "propagator",
    "force_model",
    "gravity",
    "atmosphere",
    "ephemeris",
    "integrator",
    "step_s",
    "frame",
}
_WORKFLOW_ESTIMATION_FIELDS = {"method", "estimated_parameters", "initialization", "process_noise", "measurement_noise"}
_WORKFLOW_FORECAST_FIELDS = {"horizons_s", "cadence_s", "reference_source", "state_products"}
_WORKFLOW_QUALITY_FIELDS = {"requirements", "minimum_fit_count", "minimum_holdout_count"}
_WORKFLOW_PRODUCT_FIELDS = {"formats", "state", "covariance", "residuals", "review"}
_WORKFLOW_REVIEW_FIELDS = {"queries", "detail"}
_WORKFLOW_REQUIREMENT_FIELDS = {"id", "metric", "threshold", "unit", "comparison"}


def _workflow_mapping(value, allowed, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {field} field(s): {', '.join(unknown)}")
    return value


def _workflow_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _workflow_sources(value, source_names, field):
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must be a non-empty list of source IDs")
    unknown = sorted(set(value) - set(source_names))
    if unknown:
        raise ValueError(f"{field} references undeclared source(s): {', '.join(unknown)}")


def _workflow_setting_source_ids(settings, source_names):
    """Collect logical source IDs actually named by one method setting."""

    found = set()

    def visit(value):
        if isinstance(value, str) and value in source_names:
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(settings)
    return found


def _workflow_positive_list(value, field):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0 for item in value):
        raise ValueError(f"{field} must contain positive numbers")


_WORKFLOW_SETTING_ALIASES = {
    "propagator": ("propagator", "propagator_name"),
    "force_model": ("force_model", "dynamics_model"),
    "gravity": ("gravity", "gravity_model"),
    "atmosphere": ("atmosphere", "atmosphere_model"),
    "ephemeris": ("ephemeris", "ephemeris_mode"),
    "integrator": ("integrator",),
    "step_s": ("step_s", "integration_step_s", "propagation_step_s"),
    "frame": ("frame", "inertial_frame", "frame_model"),
    "horizons_s": ("horizons_s", "forecast_horizons_s", "forecast_leads_s"),
    "cadence_s": ("cadence_s", "forecast_cadence_s"),
    "reference_source": ("reference_source", "forecast_reference_source"),
    "state_products": ("state_products", "forecast_state_products"),
}


def _require_workflow_setting(settings, field, value):
    aliases = _WORKFLOW_SETTING_ALIASES.get(field, (field,))
    for alias in aliases:
        if alias in settings:
            actual = settings[alias]
            if actual != value:
                raise ValueError(f"workflow.{field} must match analysis.orbit_determination.{alias}")
            return
    raise ValueError(
        f"workflow.{field} is unsupported for this method; no matching analysis.orbit_determination setting is declared"
    )


def validate_workflow(workflow, source_names, method, settings=None):
    """Validate the analyst-facing OD intent carried beside solver settings.

    The workflow carries analyst intent with strict identity and source
    binding. Consequential dynamics and forecast declarations must match
    settings under ``analysis.orbit_determination``; that section remains
    authoritative for execution.
    """

    if workflow is None:
        return
    root = _workflow_mapping(workflow, _WORKFLOW_FIELDS, "workflow")
    if "version" in root and root["version"] != "oel.od_workflow.v1":
        raise ValueError("workflow.version must be oel.od_workflow.v1")
    if "objective" in root:
        _workflow_text(root["objective"], "workflow.objective")
    if "object" in root:
        obj = _workflow_mapping(root["object"], _WORKFLOW_OBJECT_FIELDS, "workflow.object")
        for field in ("id", "name", "central_body", "frame", "epoch", "state_units"):
            if field in obj:
                _workflow_text(obj[field], f"workflow.object.{field}")
    if "tracking" in root:
        tracking = _workflow_mapping(root["tracking"], _WORKFLOW_TRACKING_FIELDS, "workflow.tracking")
        if "source_ids" in tracking:
            _workflow_sources(tracking["source_ids"], source_names, "workflow.tracking.source_ids")
            referenced = _workflow_setting_source_ids(settings, source_names)
            if referenced and not set(tracking["source_ids"]).issubset(referenced):
                unknown = sorted(set(tracking["source_ids"]) - referenced)
                raise ValueError(
                    "workflow.tracking.source_ids must name sources referenced by analysis.orbit_determination: "
                    + ", ".join(unknown)
                )
        if "measurement_types" in tracking:
            measurement_types = tracking["measurement_types"]
            if (
                not isinstance(measurement_types, list)
                or not measurement_types
                or any(not isinstance(item, str) or not item.strip() for item in measurement_types)
            ):
                raise ValueError("workflow.tracking.measurement_types must contain strings")
        for section in ("fit", "validation", "holdout"):
            if section in tracking:
                block = _workflow_mapping(
                    tracking[section], {"source_ids", "start", "end", "count"}, f"workflow.tracking.{section}"
                )
                if "source_ids" in block:
                    _workflow_sources(block["source_ids"], source_names, f"workflow.tracking.{section}.source_ids")
                    referenced = _workflow_setting_source_ids(settings, source_names)
                    if referenced and not set(block["source_ids"]).issubset(referenced):
                        unknown = sorted(set(block["source_ids"]) - referenced)
                        raise ValueError(
                            f"workflow.tracking.{section}.source_ids must name sources referenced by analysis.orbit_determination: "
                            + ", ".join(unknown)
                        )
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ValueError("analysis.orbit_determination settings must be a mapping")
    if "dynamics" in root:
        dynamics = _workflow_mapping(root["dynamics"], _WORKFLOW_DYNAMICS_FIELDS, "workflow.dynamics")
        for field, value in dynamics.items():
            if field == "step_s":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                    raise ValueError("workflow.dynamics.step_s must be positive")
            elif isinstance(value, (dict, list)):
                raise ValueError(f"workflow.dynamics.{field} must be scalar metadata")
            else:
                _workflow_text(value, f"workflow.dynamics.{field}")
            _require_workflow_setting(settings, field, value)
    if "estimation" in root:
        estimation = _workflow_mapping(root["estimation"], _WORKFLOW_ESTIMATION_FIELDS, "workflow.estimation")
        if "method" in estimation and estimation["method"] != method:
            raise ValueError("workflow.estimation.method must match analysis.orbit_determination.method")
        if "estimated_parameters" in estimation:
            if not isinstance(estimation["estimated_parameters"], list) or any(
                not isinstance(item, str) or not item.strip() for item in estimation["estimated_parameters"]
            ):
                raise ValueError("workflow.estimation.estimated_parameters must contain strings")
        for field in ("initialization", "process_noise", "measurement_noise"):
            if field in estimation:
                _require_workflow_setting(settings, field, estimation[field])
    if "forecast" in root:
        forecast = _workflow_mapping(root["forecast"], _WORKFLOW_FORECAST_FIELDS, "workflow.forecast")
        if "horizons_s" in forecast:
            _workflow_positive_list(forecast["horizons_s"], "workflow.forecast.horizons_s")
        if "cadence_s" in forecast:
            if (
                isinstance(forecast["cadence_s"], bool)
                or not isinstance(forecast["cadence_s"], (int, float))
                or forecast["cadence_s"] <= 0
            ):
                raise ValueError("workflow.forecast.cadence_s must be positive")
        if "reference_source" in forecast:
            _workflow_sources([forecast["reference_source"]], source_names, "workflow.forecast.reference_source")
        if "state_products" in forecast:
            if not isinstance(forecast["state_products"], list) or any(
                not isinstance(item, str) for item in forecast["state_products"]
            ):
                raise ValueError("workflow.forecast.state_products must contain strings")
        for field, value in forecast.items():
            if field in _WORKFLOW_SETTING_ALIASES:
                _require_workflow_setting(settings, field, value)
    if "quality" in root:
        quality = _workflow_mapping(root["quality"], _WORKFLOW_QUALITY_FIELDS, "workflow.quality")
        for field in ("minimum_fit_count", "minimum_holdout_count"):
            if field in quality and (
                isinstance(quality[field], bool) or not isinstance(quality[field], int) or quality[field] < 0
            ):
                raise ValueError(f"workflow.quality.{field} must be a non-negative integer")
        if "requirements" in quality:
            if not isinstance(quality["requirements"], list) or not quality["requirements"]:
                raise ValueError("workflow.quality.requirements must be a non-empty list")
            for index, item in enumerate(quality["requirements"]):
                req = _workflow_mapping(item, _WORKFLOW_REQUIREMENT_FIELDS, f"workflow.quality.requirements[{index}]")
                for field in ("id", "metric", "unit", "comparison"):
                    if field in req:
                        _workflow_text(req[field], f"workflow.quality.requirements[{index}].{field}")
                if (
                    "threshold" not in req
                    or isinstance(req["threshold"], bool)
                    or not isinstance(req["threshold"], (int, float))
                ):
                    raise ValueError(f"workflow.quality.requirements[{index}].threshold must be numeric")
                if req.get("metric") not in {"fit_count", "holdout_count"}:
                    raise ValueError(
                        f"unsupported workflow quality metric {req.get('metric')!r}; supported metrics are fit_count and holdout_count"
                    )
                if req.get("comparison") not in {"greater_equal", "less_equal", "equal"}:
                    raise ValueError(f"unsupported workflow quality comparison {req.get('comparison')!r}")
    if "products" in root:
        products = _workflow_mapping(root["products"], _WORKFLOW_PRODUCT_FIELDS, "workflow.products")
        if "formats" in products and (
            not isinstance(products["formats"], list) or any(not isinstance(item, str) for item in products["formats"])
        ):
            raise ValueError("workflow.products.formats must contain strings")
        for field in ("state", "covariance", "residuals", "review"):
            if field in products:
                _workflow_text(products[field], f"workflow.products.{field}")
    if "review" in root:
        review = _workflow_mapping(root["review"], _WORKFLOW_REVIEW_FIELDS, "workflow.review")
        if "detail" in review and review["detail"] not in ("standard", "full"):
            raise ValueError("workflow.review.detail must be standard or full")
        if "queries" in review and (
            not isinstance(review["queries"], list) or any(not isinstance(item, str) for item in review["queries"])
        ):
            raise ValueError("workflow.review.queries must contain strings")


def _workflow_quality_value(result, metric):
    """Extract only metrics that all receipt adapters can expose consistently."""

    if not isinstance(result, dict):
        return None
    candidates = [result]
    for key in ("solver_result", "scientific_evidence"):
        value = result.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    for candidate in candidates:
        direct = candidate.get(metric)
        if direct is None:
            direct = candidate.get(f"{metric[:-6]}_observation_count") if metric.endswith("_count") else None
        if isinstance(direct, int) and not isinstance(direct, bool):
            return direct
        section_name = "fit" if metric == "fit_count" else "holdout" if metric == "holdout_count" else None
        section = candidate.get(section_name) if section_name else None
        if isinstance(section, dict) and isinstance(section.get("count"), int):
            return section["count"]
        metrics = section.get("metrics") if isinstance(section, dict) else None
        if isinstance(metrics, dict) and isinstance(metrics.get(metric), int):
            return metrics[metric]
    observations = result.get("observations")
    if metric in {"fit_count", "holdout_count"} and isinstance(observations, list):
        partition = "fit" if metric == "fit_count" else "holdout"
        return sum(1 for row in observations if isinstance(row, dict) and row.get("partition") == partition)
    for section_name in ("fit", "holdout"):
        section = result.get(section_name) if isinstance(result, dict) else None
        if isinstance(section, dict):
            if metric == f"{section_name}_count" and isinstance(section.get("count"), int):
                return section["count"]
            metrics = section.get("metrics")
            if isinstance(metrics, dict) and metric in metrics:
                return metrics[metric]
    return None


def apply_workflow_quality(workflow, result):
    """Evaluate declared quality gates against the returned scientific result."""

    if workflow is None:
        return []
    quality = workflow.get("quality", {})
    if not isinstance(quality, dict):
        return []
    checks = []
    requirements = list(quality.get("requirements", []))
    minimums = {
        "fit_count": quality.get("minimum_fit_count"),
        "holdout_count": quality.get("minimum_holdout_count"),
    }
    requirements.extend(
        {
            "id": f"minimum_{metric}",
            "metric": metric,
            "threshold": threshold,
            "unit": "observations",
            "comparison": "greater_equal",
        }
        for metric, threshold in minimums.items()
        if threshold is not None
    )
    for index, requirement in enumerate(requirements):
        metric = requirement["metric"]
        value = _workflow_quality_value(result, metric)
        if value is None:
            raise ValueError(
                f"workflow quality metric {metric!r} is unavailable from the {result.get('method', 'OD')} result"
            )
        threshold = requirement["threshold"]
        comparison = requirement["comparison"]
        passed = {
            "greater_equal": value >= threshold,
            "less_equal": value <= threshold,
            "equal": value == threshold,
        }.get(comparison)
        if passed is None:
            raise ValueError(f"unsupported workflow quality comparison {comparison!r}")
        checks.append(
            {
                "id": requirement.get("id", f"requirement_{index}"),
                "metric": metric,
                "value": value,
                "threshold": threshold,
                "unit": requirement.get("unit"),
                "comparison": comparison,
                "passed": bool(passed),
            }
        )
    if any(not check["passed"] for check in checks):
        failed = ", ".join(check["id"] for check in checks if not check["passed"])
        raise ValueError(f"workflow quality gate failed: {failed}")
    return checks


def is_od(study):
    a = study.get("analysis")
    return isinstance(a, dict) and a.get("study_type") == "orbit_determination"


def _owner(method):
    if method not in _ADAPTERS:
        raise ValueError(f"unsupported analysis.orbit_determination.method {method!r}")
    return import_module("." + _ADAPTERS[method], __package__)


def methods():
    return tuple(_ADAPTERS)


def validate_method(method, settings, sources):
    _owner(method).validate(method, copy.deepcopy(settings), dict(sources))


def run_method(method, settings, sources, output_dir):
    validate_method(method, settings, sources)
    return _owner(method).run(method, copy.deepcopy(settings), dict(sources), Path(output_dir))


def _mapping(value, allowed, field):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"invalid or unknown fields in {field}, expected {', '.join(allowed)}")
    return value


def parse(study, source_path, *, safe=False, policy=None):
    core.inspect(study)
    _mapping(
        study,
        (
            "schema_version",
            "scenario_name",
            "scenario_description",
            "analysis",
            "data_sources",
            "outputs",
            "metadata",
            "workflow",
            "receipt",
        ),
        "OD study",
    )
    if study.get("schema_version", "oel.od_study.v1") != "oel.od_study.v1":
        raise ValueError("unknown OD study schema_version")
    if not isinstance(study.get("scenario_name"), str) or not study["scenario_name"].strip():
        raise ValueError("OD study requires scenario_name")
    a = _mapping(study.get("analysis"), ("enabled", "study_type", "orbit_determination"), "analysis")
    if not is_od(study) or a.get("enabled", True) is not True:
        raise ValueError("expected enabled orbit_determination analysis")
    if not isinstance(a.get("orbit_determination"), dict):
        raise ValueError("analysis.orbit_determination must be a mapping")
    settings = dict(a["orbit_determination"])
    method = settings.pop("method", None)
    if not isinstance(method, str) or not method:
        raise ValueError("missing analysis.orbit_determination.method")
    if method not in _ADAPTERS:
        raise ValueError(f"unsupported analysis.orbit_determination.method {method!r}")
    policy = policy or ConfigPathPolicy.default(config_path=source_path)
    sources = {}
    if not isinstance(study.get("data_sources", {}), dict):
        raise ValueError("data_sources must be a mapping")
    for name, item in study.get("data_sources", {}).items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("invalid data source identifier")
        item = _mapping(item, ("format", "path"), "data_sources." + name)
        if not isinstance(item.get("path"), str) or not item["path"].strip():
            raise ValueError(f"data_sources.{name}.path is required")
        if "format" in item and not isinstance(item["format"], str):
            raise ValueError("data source format must be text")
        sources[name] = policy.resolve_input_file(item["path"], purpose="data_sources." + name + ".path")
    validate_workflow(study.get("workflow"), tuple(sources), method, settings)
    output = _mapping(study.get("outputs", {}), ("output_dir", "review"), "outputs")
    review = _mapping(output.get("review", {}), ("enabled", "detail"), "outputs.review")
    if type(review.get("enabled", True)) is not bool or review.get("detail", "standard") != "standard":
        raise ValueError("OD review supports boolean enabled and standard detail")
    directory = output.get("output_dir", "outputs/od_study")
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("expected outputs.output_dir")
    target = policy.resolve_output_dir(directory)
    if not safe:
        validate_method(method, settings, sources)
    return method, settings, sources, target


def resolve(study, source_path, policy=None):
    method, settings, sources, target = parse(study, source_path, policy=policy)
    owner = _owner(method)
    if hasattr(owner, "resolve_settings"):
        settings = owner.resolve_settings(method, settings, sources)
        validate_method(method, settings, sources)
    normalized = copy.deepcopy(core.body(study))
    normalized.setdefault("schema_version", "oel.od_study.v1")
    normalized["analysis"]["enabled"] = True
    normalized["analysis"]["orbit_determination"] = {"method": method, **settings}
    output = normalized.setdefault("outputs", {})
    review = output.setdefault("review", {})
    review.setdefault("enabled", True)
    review.setdefault("detail", "standard")
    return normalized, (method, settings, sources, target)


def _logical_sources(sources, settings):
    # The review store has no authority to follow receipt locators.
    records = {}
    for name, path in sources.items():
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            checksum = digest.hexdigest()
        records[name] = {"sha256": checksum, "size_bytes": path.stat().st_size}
    if not records:
        records["inline"] = {"sha256": core.digest(settings)}
    return {"sources": records}


def _scientific(result, target, sources):
    """Retain scientific values while detaching volatile solver artifact identities."""
    names = {str(path): f"input/{key}" for key, path in sources.items()}
    volatile = {
        "elapsed_s",
        "wall_time_s",
        "execution_time_s",
        "generated_at",
        "created_at",
        "created_utc",
        "timings",
        "evidence_sha256",
        "receipt_path",
        "output_file",
        "output_dir",
        "artifacts",
        "artifact",
    }

    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items() if k not in volatile}
        if isinstance(value, list):
            return [portable(v) for v in value]
        if isinstance(value, str):
            if value in names:
                return names[value]
            return value.replace(str(target), "output")
        return value

    scientific = portable(core.plain(result))
    if result.get("method") == "earth_ogp" and scientific.get("handoff", {}).get("product_semantic_sha256"):
        # Keep the instance ID in the issued solver artifact. The review
        # compares the product content independent of its local issue time.
        scientific["handoff"].pop("product_id", None)
    return scientific


def check_output(spec):
    method, settings, _, target = spec
    if not target.exists() or (target.is_dir() and not any(target.iterdir())):
        return
    if method in {"od_monte_carlo", "od_sensitivity", "od_comparison"} and target.is_dir():
        from .od_campaign import _campaign_controls, _resume

        if _resume(_campaign_controls(settings, method)):
            solution = target / "solution"
            if (
                not solution.is_symlink()
                and (solution / "campaign_identity.json").is_file()
                and all(path.name in ("solution", "receipt_verification.json") for path in target.iterdir())
            ):
                return
    raise ValueError("OD output directory must be new or empty, or a matching interrupted campaign")


def execute(spec, review, *, workflow=None):
    from .od_review import write_review

    method, settings, sources, target = spec
    check_output(spec)
    target.mkdir(parents=True, exist_ok=True)
    # Some existing solvers insist on exclusive creation of their own directory.
    logical = _logical_sources(sources, settings)
    result = run_method(method, settings, sources, target / "solution")
    if not isinstance(result, dict):
        raise ValueError("OD adapter must return a scientific result mapping")
    quality_checks = apply_workflow_quality(workflow, result)
    if review:
        write_review(
            target, method, _scientific(result, target, sources), logical, workflow=workflow,
            engineer=workflow is not None or "precision_earth" in settings or method in {"slr_geodetic", "slr_precision"},
        )
    payload = dict(
        analysis={"study_type": "orbit_determination", "method": method},
        output_dir=str(target),
        result=result,
    )
    if workflow is not None:
        payload["workflow"] = core.plain(workflow)
        payload["workflow_quality"] = quality_checks
    return payload
