"""Side-effect-free validation for imaging constellation optimization inputs.

The optimizer has two input families.  A fixed family points at completed
imaging or quality products.  A generated family supplies a scenario template,
sensor requests, and a bounded orbit design grid.  This module validates the
shape and resource envelope of both families before the native propagation
boundary is entered.  It deliberately delegates scenario and imaging model
semantics to their established OEL validators.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "oel.imaging_constellation_optimization.v1"
MAX_GENERATION_COMBINATIONS = 1_000_000
MAX_GENERATED_CANDIDATES = 100_000
MAX_SELECTED_EVALUATIONS = 64
MAX_MEMBERS = 256


class OptimizationPreflightError(ValueError):
    """Raised when an optimizer request is malformed or unbounded."""


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationPreflightError(f"{field} must be an object.")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise OptimizationPreflightError(f"{field} must be an array.")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OptimizationPreflightError(f"{field} must be a non-empty string.")
    return value.strip()


def _finite(value: Any, field: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise OptimizationPreflightError(f"{field} must be finite numeric data.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationPreflightError(f"{field} must be finite numeric data.") from exc
    if not math.isfinite(number):
        raise OptimizationPreflightError(f"{field} must be finite numeric data.")
    if positive and number <= 0.0:
        raise OptimizationPreflightError(f"{field} must be positive.")
    if nonnegative and number < 0.0:
        raise OptimizationPreflightError(f"{field} must be nonnegative.")
    return number


def _integer(value: Any, field: str, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool):
        raise OptimizationPreflightError(f"{field} must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationPreflightError(f"{field} must be an integer.") from exc
    if parsed != value:
        raise OptimizationPreflightError(f"{field} must be an integer.")
    if positive and parsed <= 0:
        raise OptimizationPreflightError(f"{field} must be positive.")
    if nonnegative and parsed < 0:
        raise OptimizationPreflightError(f"{field} must be nonnegative.")
    return parsed


def _unknown(value: Mapping[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise OptimizationPreflightError(f"Unknown {field} field(s): {unknown}")


def _trusted_path(value: Any, *, base_dir: Path, field: str, kind: str) -> Path:
    text = _text(value, field)
    raw = Path(text).expanduser()
    path = raw if raw.is_absolute() else base_dir / raw
    path = path.absolute()
    # Check every existing component before resolving.  This avoids allowing a
    # symlinked request or product to move the input boundary after validation.
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise OptimizationPreflightError(f"{field} contains a symbolic link: {current}")
    if not path.exists():
        raise OptimizationPreflightError(f"{field} does not exist: {path}")
    if kind == "file" and not path.is_file():
        raise OptimizationPreflightError(f"{field} must reference a regular file: {path}")
    if kind == "directory" and not path.is_dir():
        raise OptimizationPreflightError(f"{field} must reference a directory: {path}")
    if not path.is_file() and not path.is_dir():
        raise OptimizationPreflightError(f"{field} must reference a regular file or directory: {path}")
    return path


def _load_document(value: Any, *, base_dir: Path, field: str) -> tuple[Mapping[str, Any], Path | None]:
    if isinstance(value, Mapping):
        return _mapping(value, field), None
    path = _trusted_path(value, base_dir=base_dir, field=field, kind="file")
    try:
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise OptimizationPreflightError(f"Unable to read {field}: {path}") from exc
    except Exception as exc:
        if exc.__class__.__module__.startswith("yaml"):
            raise OptimizationPreflightError(f"Unable to read {field}: {path}") from exc
        raise
    return _mapping(raw, field), path


def _validate_scenario(
    value: Any, *, base_dir: Path, field: str, generated: bool = False, template_id: str | None = None,
) -> dict[str, Any]:
    raw, path = _load_document(value, base_dir=base_dir, field=field)
    try:
        from sim.config import scenario_config_from_dict

        config = scenario_config_from_dict(dict(raw), source_path=path or base_dir / "<inline-scenario>")
    except Exception as exc:  # OEL's validator supplies the actionable detail.
        raise OptimizationPreflightError(f"Invalid {field}: {exc}") from exc
    simulator = _mapping(raw.get("simulator", {}), f"{field}.simulator")
    duration = _finite(simulator.get("duration_s"), f"{field}.simulator.duration_s", positive=True)
    dt = _finite(simulator.get("dt_s"), f"{field}.simulator.dt_s", positive=True)
    if dt > duration:
        raise OptimizationPreflightError(f"{field}.simulator.dt_s must not exceed duration_s.")
    objects = _mapping(raw.get("objects"), f"{field}.objects")
    if not objects:
        raise OptimizationPreflightError(f"{field}.objects must contain at least one object.")
    if generated or template_id is not None:
        satellites = [
            key for key, obj in objects.items()
            if isinstance(obj, Mapping) and str(obj.get("kind", "satellite")).lower() == "satellite"
        ]
        if template_id is not None and template_id not in satellites:
            raise OptimizationPreflightError("propagation.template_object_id must identify a satellite in scenario_template.")
        if template_id is None and len(satellites) > 1:
            raise OptimizationPreflightError("A multi-satellite scenario_template requires propagation.template_object_id.")
    return {
        "path": str(path) if path is not None else None,
        "duration_s": duration,
        "dt_s": dt,
        "initial_jd_utc": config.simulator.initial_jd_utc,
    }


def _validate_imaging_request(value: Any, *, base_dir: Path, field: str) -> dict[str, Any]:
    raw, _ = _load_document(value, base_dir=base_dir, field=field)
    try:
        from sim.imaging.api import validate_imaging_request

        normalized = validate_imaging_request(dict(raw))
    except Exception as exc:
        raise OptimizationPreflightError(f"Invalid {field}: {exc}") from exc
    return dict(normalized)


QUALITY_FIELDS = {
    "thresholds", "resolution_criterion", "ground_resolution_convention", "start_s", "end_s",
    "start_utc", "end_utc", "include_end_gaps", "cadence_s", "tolerance_s", "max_evaluations",
    "points", "imaging_request", "analysis_id",
}


def _validate_quality_request(value: Any, *, base_dir: Path, field: str) -> dict[str, Any]:
    raw, _ = _load_document(value, base_dir=base_dir, field=field)
    _unknown(raw, QUALITY_FIELDS, field)
    thresholds = _mapping(raw.get("thresholds"), f"{field}.thresholds")
    if not thresholds:
        raise OptimizationPreflightError(f"{field}.thresholds must not be empty.")
    for name, threshold in thresholds.items():
        _finite(threshold, f"{field}.thresholds.{name}")
    for bound in ("start_s", "end_s"):
        if bound in raw:
            _finite(raw[bound], f"{field}.{bound}")
    if "start_s" in raw and "end_s" in raw and float(raw["end_s"]) <= float(raw["start_s"]):
        raise OptimizationPreflightError(f"{field}.end_s must be greater than start_s.")
    if "start_utc" in raw or "end_utc" in raw:
        for bound in ("start_utc", "end_utc"):
            if bound in raw:
                _text(raw[bound], f"{field}.{bound}")
    if "include_end_gaps" in raw and not isinstance(raw["include_end_gaps"], bool):
        raise OptimizationPreflightError(f"{field}.include_end_gaps must be boolean.")
    if "cadence_s" in raw:
        _finite(raw["cadence_s"], f"{field}.cadence_s", positive=True)
    if "tolerance_s" in raw:
        _finite(raw["tolerance_s"], f"{field}.tolerance_s", positive=True)
    if "cadence_s" in raw and "tolerance_s" in raw and float(raw["tolerance_s"]) > float(raw["cadence_s"]):
        raise OptimizationPreflightError(f"{field}.tolerance_s must not exceed cadence_s.")
    if "max_evaluations" in raw:
        _integer(raw["max_evaluations"], f"{field}.max_evaluations", nonnegative=True)
    if "analysis_id" in raw:
        _text(raw["analysis_id"], f"{field}.analysis_id")
    if "points" in raw:
        points = _sequence(raw["points"], f"{field}.points")
        for index, point in enumerate(points):
            point_map = _mapping(point, f"{field}.points[{index}]")
            _finite(point_map.get("latitude_deg"), f"{field}.points[{index}].latitude_deg")
            _finite(point_map.get("longitude_deg"), f"{field}.points[{index}].longitude_deg")
    if "imaging_request" in raw:
        _validate_imaging_request(raw["imaging_request"], base_dir=base_dir, field=f"{field}.imaging_request")
    return dict(raw)


def _validate_service(problem: Mapping[str, Any]) -> float:
    service = _mapping(problem.get("service"), "service")
    _unknown(service, {"window_s", "required_fraction", "selector", "semantics"}, "service")
    window = _finite(service.get("window_s"), "service.window_s", positive=True)
    fraction = _finite(service.get("required_fraction"), "service.required_fraction")
    if not 0.0 <= fraction <= 1.0:
        raise OptimizationPreflightError("service.required_fraction must lie between zero and one.")
    selector = service.get("selector", "same_cells")
    if selector not in {"same_cells", "every_window"}:
        raise OptimizationPreflightError("service.selector must be same_cells or every_window.")
    if service.get("semantics") is not None and service["semantics"] not in {"recorded", "independent_opportunity"}:
        raise OptimizationPreflightError("service.semantics is invalid.")
    return window


def _validate_search(problem: Mapping[str, Any]) -> dict[str, int | str]:
    search = _mapping(problem.get("search", {}), "search")
    _unknown(search, {"method", "seed", "max_generated_candidates", "max_candidates", "max_evaluations", "max_selected_candidates"}, "search")
    method = str(search.get("method", "exhaustive")).strip().lower()
    if method not in {"exhaustive", "seeded_sample", "seeded", "sample"}:
        raise OptimizationPreflightError("search.method must be exhaustive or seeded_sample.")
    seed = _integer(search.get("seed", 0), "search.seed", nonnegative=True)
    generated = _integer(search.get("max_generated_candidates", search.get("max_candidates", MAX_GENERATED_CANDIDATES)),
                         "search.max_generated_candidates", positive=True)
    selected = _integer(search.get("max_evaluations", search.get("max_selected_candidates", generated)),
                        "search.max_evaluations", positive=True)
    if generated > MAX_GENERATED_CANDIDATES:
        raise OptimizationPreflightError(f"search.max_generated_candidates exceeds {MAX_GENERATED_CANDIDATES}.")
    if selected > MAX_SELECTED_EVALUATIONS:
        raise OptimizationPreflightError(f"search.max_evaluations exceeds {MAX_SELECTED_EVALUATIONS}.")
    if selected > generated:
        raise OptimizationPreflightError("search.max_evaluations must not exceed max_generated_candidates.")
    return {"method": method, "seed": seed, "max_generated_candidates": generated, "max_evaluations": selected}


def _validate_cost_model(problem: Mapping[str, Any]) -> dict[str, Any]:
    model = _mapping(problem.get("cost_model", {}), "cost_model")
    _unknown(model, {"fixed_cost", "satellite_unit_cost", "member_unit_cost", "pattern_costs"}, "cost_model")
    if "satellite_unit_cost" in model and "member_unit_cost" in model:
        if _finite(model["satellite_unit_cost"], "cost_model.satellite_unit_cost", nonnegative=True) != _finite(model["member_unit_cost"], "cost_model.member_unit_cost", nonnegative=True):
            raise OptimizationPreflightError("cost_model.satellite_unit_cost and member_unit_cost disagree.")
    for name in ("fixed_cost", "satellite_unit_cost", "member_unit_cost"):
        if name in model:
            _finite(model[name], f"cost_model.{name}", nonnegative=True)
    patterns = model.get("pattern_costs", {})
    patterns = _mapping(patterns, "cost_model.pattern_costs")
    for pattern, value in patterns.items():
        _text(pattern, "cost_model.pattern_costs key")
        _finite(value, f"cost_model.pattern_costs.{pattern}", nonnegative=True)
    return dict(model)


def _validated_values(space: Mapping[str, Any], names: tuple[str, ...], default: tuple[Any, ...], field: str) -> list[Any]:
    value = next((space[name] for name in names if name in space), default)
    values = _sequence(value, field)
    if not values:
        raise OptimizationPreflightError(f"{field} must not be empty.")
    return list(values)


def _validate_design_space(problem: Mapping[str, Any], search: Mapping[str, Any], *, base_dir: Path) -> dict[str, Any]:
    space = _mapping(problem.get("design_space"), "design_space")
    allowed = {
        "patterns", "satellite_counts", "satellite_count_values", "plane_counts", "plane_count_values",
        "phasing_values", "phases", "altitude_km_values", "altitudes_km", "inclination_deg_values",
        "inclinations_deg", "raan_start_deg_values", "raan_deg_values", "initial_phase_deg_values",
        "phase_deg_values", "shell_raan_span_deg_values", "raan_span_deg_values", "subset_sizes",
        "designs", "subsets", "catalog", "members",
    }
    _unknown(space, allowed, "design_space")
    if "designs" in space and "subsets" in space:
        raise OptimizationPreflightError("design_space may specify designs or subsets, not both.")
    if "designs" in space:
        designs = _sequence(space["designs"], "design_space.designs")
        if not designs:
            raise OptimizationPreflightError("design_space.designs must not be empty.")
        if len(designs) > search["max_generated_candidates"]:
            raise OptimizationPreflightError("design_space.designs exceeds max_generated_candidates.")
    generated = not (problem.get("members") is not None or space.get("catalog") is not None or space.get("members") is not None)
    if generated:
        patterns = [str(item).strip().lower() for item in _validated_values(space, ("patterns",), ("walker_delta",), "design_space.patterns")]
        if not set(patterns) <= {"walker_delta", "walker_star", "shell"}:
            raise OptimizationPreflightError("design_space.patterns contains an unsupported pattern.")
        counts = _validated_values(space, ("satellite_counts", "satellite_count_values"), (2,), "design_space.satellite_counts")
        planes = _validated_values(space, ("plane_counts", "plane_count_values"), (1,), "design_space.plane_counts")
        for index, value in enumerate(counts):
            _integer(value, f"design_space.satellite_counts[{index}]", positive=True)
            if int(value) > MAX_MEMBERS:
                raise OptimizationPreflightError(f"design_space.satellite_counts[{index}] exceeds {MAX_MEMBERS}.")
        for index, value in enumerate(planes):
            _integer(value, f"design_space.plane_counts[{index}]", positive=True)
            if int(value) > MAX_MEMBERS:
                raise OptimizationPreflightError(f"design_space.plane_counts[{index}] exceeds {MAX_MEMBERS}.")
        fields = [
            patterns, counts, planes,
            _validated_values(space, ("phasing_values", "phases"), (0,), "design_space.phasing_values"),
            _validated_values(space, ("altitude_km_values", "altitudes_km"), (550.0,), "design_space.altitude_km_values"),
            _validated_values(space, ("inclination_deg_values", "inclinations_deg"), (53.0,), "design_space.inclination_deg_values"),
            _validated_values(space, ("raan_start_deg_values", "raan_deg_values"), (0.0,), "design_space.raan_start_deg_values"),
            _validated_values(space, ("initial_phase_deg_values", "phase_deg_values"), (0.0,), "design_space.initial_phase_deg_values"),
        ]
        if "shell" in patterns:
            fields.append(_validated_values(space, ("shell_raan_span_deg_values", "raan_span_deg_values"), (180.0,), "design_space.shell_raan_span_deg_values"))
        for field_name, values in (
            ("phasing_values", fields[3]),
            ("altitude_km_values", fields[4]),
            ("inclination_deg_values", fields[5]),
            ("raan_start_deg_values", fields[6]),
            ("initial_phase_deg_values", fields[7]),
        ):
            for index, value in enumerate(values):
                if field_name == "phasing_values":
                    _integer(value, f"design_space.{field_name}[{index}]", nonnegative=True)
                else:
                    _finite(value, f"design_space.{field_name}[{index}]")
        raw_count = math.prod(len(values) for values in fields)
        if raw_count > MAX_GENERATION_COMBINATIONS:
            raise OptimizationPreflightError("Raw generated design-space product exceeds the resource bound.")
        if raw_count > search["max_generated_candidates"]:
            raise OptimizationPreflightError("Generated design-space product exceeds max_generated_candidates.")
    else:
        raw_members = problem.get("members", space.get("members", space.get("catalog")))
        if isinstance(raw_members, Mapping):
            if not raw_members:
                raise OptimizationPreflightError("Fixed member catalog must not be empty.")
            if len(raw_members) > MAX_MEMBERS:
                raise OptimizationPreflightError(f"Fixed member catalog exceeds {MAX_MEMBERS} members.")
            for member_id, member in raw_members.items():
                _text(member_id, "members key")
                if isinstance(member, str):
                    _trusted_path(member, base_dir=base_dir, field=f"members[{member_id}]", kind="any")
                else:
                    _validate_member_descriptor(_mapping(member, f"members[{member_id}]"), str(member_id), base_dir=base_dir)
        elif isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
            if not raw_members or len(raw_members) > MAX_MEMBERS:
                raise OptimizationPreflightError(f"Fixed member catalog must contain 1-{MAX_MEMBERS} members.")
            # The mapping form below has always gone through the descriptor
            # validator, but the sequence form used to be checked only for
            # length.  That allowed malformed orbit descriptors (and
            # untrusted product paths) to cross preflight and fail much later
            # in design expansion.  Keep both catalog spellings on the same
            # validation boundary.
            seen_ids: set[str] = set()
            for index, raw_member in enumerate(raw_members):
                descriptor = _mapping(raw_member, f"members[{index}]")
                # The sequence form is passed to the design expander without
                # a catalog key, so ``member_id`` is required there.  The
                # ``id`` alias remains accepted for keyed mappings where the
                # key itself is the canonical identifier.
                member_id = descriptor.get("member_id")
                member_id = _text(member_id, f"members[{index}].member_id")
                if member_id in seen_ids:
                    raise OptimizationPreflightError(f"Duplicate fixed member ID {member_id!r}.")
                seen_ids.add(member_id)
                _validate_member_descriptor(descriptor, member_id, base_dir=base_dir)
        else:
            raise OptimizationPreflightError("Fixed design space requires a member catalog.")
        sizes = _validated_values(space, ("subset_sizes", "satellite_counts", "satellite_count_values"), (len(raw_members),), "design_space.subset_sizes")
        count = len(raw_members)
        subset_count = 0
        for index, size in enumerate(sizes):
            parsed_size = _integer(size, f"design_space.subset_sizes[{index}]", positive=True)
            if parsed_size > count:
                raise OptimizationPreflightError("design_space.subset_sizes cannot exceed the catalog size.")
            subset_count += math.comb(count, parsed_size)
        if subset_count > MAX_GENERATION_COMBINATIONS or subset_count > search["max_generated_candidates"]:
            raise OptimizationPreflightError("Fixed subset family exceeds its resource bound.")
    return dict(space)


def _validate_member_descriptor(member: Mapping[str, Any], member_id: str, *, base_dir: Path) -> None:
    allowed = {"member_id", "id", "initial_state", "position_eci_km", "velocity_eci_km_s", "ogp_mean_elements", "mean_elements", "tle", "product", "plane_index", "slot_index", "raan_deg", "argument_of_latitude_deg", "inclination_deg", "altitude_km"}
    _unknown(member, allowed, f"members[{member_id}]")
    declared_id = member.get("member_id", member.get("id"))
    if declared_id is not None and _text(declared_id, f"members[{member_id}].member_id") != member_id:
        raise OptimizationPreflightError(f"members[{member_id}] member_id disagrees with its catalog key.")

    # A fixed member must select exactly one source of orbital truth.  This is
    # the same invariant enforced by the scenario contract and by the design
    # expander; enforcing it here prevents a later branch from silently
    # preferring Cartesian state over a TLE/mean-element/product field.
    has_cartesian = "position_eci_km" in member or "velocity_eci_km_s" in member
    has_initial_state = "initial_state" in member
    has_mean = "ogp_mean_elements" in member or "mean_elements" in member
    has_tle = "tle" in member
    has_product = "product" in member
    forms = [
        name for name, present in (
            ("initial_state", has_initial_state),
            ("cartesian_state", has_cartesian),
            ("ogp_mean_elements", has_mean),
            ("tle", has_tle),
            ("product", has_product),
        ) if present
    ]
    if len(forms) != 1:
        raise OptimizationPreflightError(
            f"members[{member_id}] must select exactly one orbital source; found {forms or ['none']}."
        )
    if "product" in member:
        _trusted_path(member["product"], base_dir=base_dir, field=f"members[{member_id}].product", kind="any")
    if has_cartesian:
        _validate_cartesian_state(member, f"members[{member_id}]")
    if "initial_state" in member:
        state = _mapping(member["initial_state"], f"members[{member_id}].initial_state")
        _unknown(state, {"position_eci_km", "velocity_eci_km_s"}, f"members[{member_id}].initial_state")
        _validate_cartesian_state(state, f"members[{member_id}].initial_state")
    if "ogp_mean_elements" in member or "mean_elements" in member:
        elements = member.get("ogp_mean_elements", member.get("mean_elements"))
        elements = _mapping(elements, f"members[{member_id}].ogp_mean_elements")
        _unknown(elements, {"epoch_jd_utc", "inclination_deg", "raan_deg", "eccentricity", "argp_deg", "mean_anomaly_deg", "mean_motion_rev_per_day", "mean_motion_derivative_rev_per_day2", "mean_motion_second_derivative_rev_per_day3", "bstar", "norad_number", "classification", "international_designator", "epoch_text", "ephemeris_type", "element_number", "revolution_number", "source"}, f"members[{member_id}].ogp_mean_elements")
        required = ("epoch_jd_utc", "inclination_deg", "raan_deg", "eccentricity", "argp_deg", "mean_anomaly_deg", "mean_motion_rev_per_day")
        for name in required:
            _finite(elements.get(name), f"members[{member_id}].ogp_mean_elements.{name}")
        if not 0.0 <= float(elements["inclination_deg"]) <= 180.0:
            raise OptimizationPreflightError(f"members[{member_id}].ogp_mean_elements.inclination_deg must lie in [0, 180].")
        if not 0.0 <= float(elements["eccentricity"]) < 1.0:
            raise OptimizationPreflightError(f"members[{member_id}].ogp_mean_elements.eccentricity must lie in [0, 1).")
        if float(elements["mean_motion_rev_per_day"]) <= 0.0:
            raise OptimizationPreflightError(f"members[{member_id}].ogp_mean_elements.mean_motion_rev_per_day must be positive.")
    if "tle" in member:
        tle = member["tle"]
        if isinstance(tle, Mapping):
            _unknown(tle, {"line1", "line2", "require_checksum"}, f"members[{member_id}].tle")
            line1 = _text(tle.get("line1"), f"members[{member_id}].tle.line1")
            line2 = _text(tle.get("line2"), f"members[{member_id}].tle.line2")
            require_checksum = tle.get("require_checksum", True)
            if not isinstance(require_checksum, bool):
                raise OptimizationPreflightError(f"members[{member_id}].tle.require_checksum must be boolean.")
        else:
            lines = _sequence(tle, f"members[{member_id}].tle")
            if len(lines) != 2:
                raise OptimizationPreflightError(f"members[{member_id}].tle must contain line1 and line2.")
            line1 = _text(lines[0], f"members[{member_id}].tle.line1")
            line2 = _text(lines[1], f"members[{member_id}].tle.line2")
            require_checksum = True
        try:
            from sim.dynamics.orbit.tle import parse_tle_lines

            parse_tle_lines(line1, line2, require_checksum=require_checksum)
        except Exception as exc:
            raise OptimizationPreflightError(f"members[{member_id}].tle is invalid: {exc}") from exc


def _validate_cartesian_state(state: Mapping[str, Any], field: str) -> None:
    """Validate the complete Cartesian state required by ONP."""

    if "position_eci_km" not in state or "velocity_eci_km_s" not in state:
        raise OptimizationPreflightError(f"{field} must provide both position_eci_km and velocity_eci_km_s.")
    for name in ("position_eci_km", "velocity_eci_km_s"):
        values = _sequence(state.get(name), f"{field}.{name}")
        if len(values) != 3:
            raise OptimizationPreflightError(f"{field}.{name} must have length 3.")
        for index, value in enumerate(values):
            _finite(value, f"{field}.{name}[{index}]")


def _validate_propagation(problem: Mapping[str, Any], *, base_dir: Path) -> dict[str, Any]:
    propagation = problem.get("propagation", {})
    propagation = _mapping(propagation, "propagation")
    allowed = {"mode", "family", "engine", "initial_jd_utc", "model", "orbit_model", "duration_s", "simulation_duration_s", "dt_s", "sample_step_s", "integration_step_s", "output_frame", "numeric_backend", "scenario_template", "template_object_id", "imaging_request", "quality_request", "execution"}
    _unknown(propagation, allowed, "propagation")
    mode = str(propagation.get("mode", propagation.get("family", propagation.get("engine", "onp")))).lower()
    if mode in {"general", "catalog", "sgp4", "sdp4"}:
        mode = "ogp"
    if mode not in {"onp", "ogp"}:
        raise OptimizationPreflightError("propagation.mode must be onp or ogp.")
    if "initial_jd_utc" in propagation:
        _finite(propagation["initial_jd_utc"], "propagation.initial_jd_utc")
    for name in ("duration_s", "simulation_duration_s", "dt_s", "sample_step_s", "integration_step_s"):
        if name in propagation:
            _finite(propagation[name], f"propagation.{name}", positive=True)
    if "output_frame" in propagation and str(propagation["output_frame"]).lower() not in {"eci", "teme"}:
        raise OptimizationPreflightError("propagation.output_frame must be eci or teme.")
    if "numeric_backend" in propagation and str(propagation["numeric_backend"]).lower() not in {"rust", "python"}:
        raise OptimizationPreflightError("propagation.numeric_backend must be rust or python.")
    if "template_object_id" in propagation:
        propagation = dict(propagation, template_object_id=_text(propagation["template_object_id"], "propagation.template_object_id"))
    if "scenario_template" in propagation:
        _validate_scenario(propagation["scenario_template"], base_dir=base_dir, field="propagation.scenario_template")
    if "imaging_request" in propagation:
        _validate_imaging_request(propagation["imaging_request"], base_dir=base_dir, field="propagation.imaging_request")
    if "quality_request" in propagation:
        _validate_quality_request(propagation["quality_request"], base_dir=base_dir, field="propagation.quality_request")
    if "execution" in propagation:
        _validate_execution(propagation["execution"], "propagation.execution")
    duration = propagation.get("duration_s", propagation.get("simulation_duration_s", 3600.0))
    if "duration_s" in propagation or "simulation_duration_s" in propagation:
        duration = _finite(duration, "propagation.duration_s", positive=True)
    return {**dict(propagation), "mode": mode, "duration_s": float(duration)}


def _validate_execution(value: Any, field: str) -> None:
    execution = _mapping(value, field)
    allowed = {"coupled", "onp_coupled", "onp_backend", "campaign_mode", "campaign_backend", "campaign_workers", "ogp_workers"}
    _unknown(execution, allowed, field)
    for name in ("coupled", "onp_coupled"):
        if name in execution and not isinstance(execution[name], bool):
            raise OptimizationPreflightError(f"{field}.{name} must be boolean.")
    for name in ("campaign_workers", "ogp_workers"):
        if name in execution:
            _integer(execution[name], f"{field}.{name}", nonnegative=True)
    if "campaign_mode" in execution and execution["campaign_mode"] not in {"serial", "parallel"}:
        raise OptimizationPreflightError(f"{field}.campaign_mode must be serial or parallel.")
    if "campaign_backend" in execution and execution["campaign_backend"] not in {"process_pool", "thread_pool"}:
        raise OptimizationPreflightError(f"{field}.campaign_backend must be process_pool or thread_pool.")
    if "onp_backend" in execution and execution["onp_backend"] not in {"members", "campaign"}:
        raise OptimizationPreflightError(f"{field}.onp_backend must be members or campaign.")


def validate_controls(problem: Mapping[str, Any], base_dir: str | os.PathLike[str] = ".") -> dict[str, Any]:
    """Validate optimizer controls without executing propagation or scoring."""
    raw = _mapping(problem, "imaging constellation problem")
    if raw.get("schema_version") != SCHEMA:
        raise OptimizationPreflightError(f"schema_version must be {SCHEMA!r}.")
    base = Path(base_dir).expanduser().absolute()
    if base.is_symlink() or not base.is_dir():
        raise OptimizationPreflightError(f"base_dir must be a real directory: {base}")
    window = _validate_service(raw)
    search = _validate_search(raw)
    cost_model = _validate_cost_model(raw)
    _validate_design_space(raw, search, base_dir=base)
    propagation = _validate_propagation(raw, base_dir=base)
    if "execution" in raw:
        _validate_execution(raw["execution"], "execution")
    scenario_info = None
    template = raw.get("scenario_template", propagation.get("scenario_template"))
    space = _mapping(raw["design_space"], "design_space")
    generated = raw.get("members") is None and space.get("catalog") is None and space.get("members") is None
    selector = propagation.get("template_object_id")
    if template is not None:
        scenario_info = _validate_scenario(
            template, base_dir=base, field="scenario_template", generated=generated, template_id=selector,
        )
    elif selector is not None:
        raise OptimizationPreflightError("propagation.template_object_id requires a scenario_template.")
    imaging = raw.get("imaging_request", propagation.get("imaging_request"))
    quality = raw.get("quality_request", propagation.get("quality_request"))
    imaging_info = _validate_imaging_request(imaging, base_dir=base, field="imaging_request") if imaging is not None else None
    quality_info = _validate_quality_request(quality, base_dir=base, field="quality_request") if quality is not None else None
    # ``_validate_propagation`` supplies the same 3600 s default used by the
    # native preparation fallback.  That default is not evidence that a
    # completed-product replay has a 3600 s horizon: fixed products carry
    # their authoritative horizon in the product itself and are checked by
    # ``_prepare`` after loading them.  Only compare the service window with
    # a declared scenario or an explicitly supplied propagation duration.
    raw_propagation = raw.get("propagation", {})
    explicit_propagation_duration = (
        isinstance(raw_propagation, Mapping)
        and any(name in raw_propagation for name in ("duration_s", "simulation_duration_s"))
    )
    effective_duration = propagation["duration_s"] if explicit_propagation_duration else (
        scenario_info["duration_s"] if scenario_info is not None else None
    )
    if effective_duration is not None and effective_duration < window:
        raise OptimizationPreflightError("Scenario duration is shorter than service.window_s.")
    if quality_info is not None and "start_s" in quality_info and "end_s" in quality_info and float(quality_info["end_s"]) - float(quality_info["start_s"]) < window:
        raise OptimizationPreflightError("quality_request interval is shorter than service.window_s.")
    if imaging is None:
        # A fixed completed-product family is allowed without a request.  A
        # generated/native family needs one request for the post-processor.
        if generated:
            raise OptimizationPreflightError("Generated designs require imaging_request.")
    return {
        "schema_version": SCHEMA,
        "base_dir": str(base),
        "service_window_s": window,
        "search": search,
        "cost_model": cost_model,
        "propagation": propagation,
        "scenario": scenario_info,
        "imaging_request": imaging_info,
        "quality_request": quality_info,
    }


__all__ = ["OptimizationPreflightError", "validate_controls"]
