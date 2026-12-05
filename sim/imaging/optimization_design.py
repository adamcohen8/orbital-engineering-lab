"""Deterministic constellation design-space expansion for imaging trades.

The imaging optimizer evaluates a *design* before it evaluates an imaging
history.  This module owns the small, deterministic part of that operation:
expanding a bounded Walker/shell grid or a fixed catalog into immutable member
descriptors.  It deliberately does not propagate a member or derive a quality
product.  Propagation backends consume the ``members`` and
``propagation_inputs`` fields returned by :func:`expand_designs`.

The public constellation-design implementation has a similar Walker generator
for its network workflow.  This module uses that generator for the circular
state construction so that the two workflows retain the same orbital-element
convention.  OGP mean elements are emitted as native floating-point
mean-element products, never as fabricated checksum TLE text.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from copy import deepcopy
from typing import Any, Mapping, Sequence

from sim.analysis.constellation_design import generate_constellation_members
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.tle import parse_tle_lines

DESIGN_SPACE_SCHEMA = "oel.imaging_constellation_design_space.v1"
MAX_GENERATION_COMBINATIONS = 1_000_000
MAX_GENERATED_CANDIDATES = 100_000
MAX_MEMBER_COUNT = 256


class ImagingDesignSpaceError(ValueError):
    """Raised when an imaging design space cannot be expanded safely."""


def _map(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ImagingDesignSpaceError(f"{field} must be an object.")
    return value


def _seq(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ImagingDesignSpaceError(f"{field} must be an array.")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ImagingDesignSpaceError(f"{field} must be a non-empty string.")
    return value.strip()


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ImagingDesignSpaceError(f"{field} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ImagingDesignSpaceError(f"{field} must be finite.") from exc
    if not math.isfinite(result):
        raise ImagingDesignSpaceError(f"{field} must be finite.")
    return result


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ImagingDesignSpaceError(f"{field} must be an integer.")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ImagingDesignSpaceError(f"{field} must be an integer.") from exc
    if result != value:
        raise ImagingDesignSpaceError(f"{field} must be an integer.")
    return result


def _values(
    source: Mapping[str, Any],
    names: Sequence[str],
    default: Sequence[int | float],
    field: str,
    *,
    integer: bool = False,
) -> tuple[int | float, ...]:
    raw: Any = None
    for name in names:
        if name in source:
            raw = source[name]
            break
    if raw is None:
        raw = default
    values = _seq(raw, field)
    if not values:
        raise ImagingDesignSpaceError(f"{field} must contain at least one value.")
    normalized: list[int | float] = []
    for index, item in enumerate(values):
        parsed: int | float = _integer(item, f"{field}[{index}]") if integer else _finite(item, f"{field}[{index}]")
        normalized.append(parsed)
    return tuple(sorted(set(normalized)))


def _digest(value: Any) -> str:
    import json

    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ImagingDesignSpaceError(f"Design identity contains non-finite values: {exc}") from exc
    return hashlib.sha256(raw).hexdigest()


def _identity_value(value: Any) -> Any:
    """Normalize structure without reducing native numeric precision.

    Signed zero is the only numeric normalization. Generated circular designs
    use their declared orbital elements as the identity payload, avoiding
    tolerance-based rounding of ECI states.
    """

    if isinstance(value, float):
        return 0.0 if value == 0.0 else value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        return {str(key): _identity_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_identity_value(item) for item in value]
    return value


def _problem_space(problem: Mapping[str, Any]) -> Mapping[str, Any]:
    space = problem.get("design_space", problem)
    return _map(space, "design_space")


def _propagation_mapping(problem: Mapping[str, Any]) -> dict[str, Any]:
    value = problem.get("propagation")
    if value is None:
        evaluation = problem.get("public_evaluation", {})
        value = _map(evaluation, "public_evaluation").get("propagation", {})
    return dict(_map(value or {}, "propagation"))


def _normalized_mode(problem: Mapping[str, Any]) -> str:
    propagation = _propagation_mapping(problem)
    mode = propagation.get("mode", propagation.get("family", propagation.get("engine")))
    if mode is None:
        mode = "onp"
    mode_text = _text(mode, "propagation.mode").lower()
    aliases = {"numerical": "onp", "special": "onp", "general": "ogp", "catalog": "ogp"}
    mode_text = aliases.get(mode_text, mode_text)
    if mode_text not in {"onp", "ogp"}:
        raise ImagingDesignSpaceError("propagation.mode must be onp or ogp.")
    return mode_text


def _member_from_mapping(value: Mapping[str, Any], member_id: str | None = None) -> dict[str, Any]:
    raw = dict(_map(value, "member"))
    identifier = _text(raw.get("member_id", member_id), "member.member_id")
    if "member_id" in raw and member_id is not None and identifier != member_id:
        raise ImagingDesignSpaceError(f"Member key {member_id!r} disagrees with member_id {identifier!r}.")
    initial_state = raw.get("initial_state")
    if isinstance(initial_state, Mapping):
        # Accept the scenario spelling for fixed ONP members while retaining
        # one canonical descriptor in the optimizer packet.
        raw = {**raw, **dict(initial_state)}
    if "position_eci_km" in raw or "velocity_eci_km_s" in raw:
        if "position_eci_km" not in raw or "velocity_eci_km_s" not in raw:
            raise ImagingDesignSpaceError(f"Member {identifier!r} must provide both ECI position and velocity.")
        position = [_finite(item, f"member[{identifier}].position_eci_km") for item in _seq(raw["position_eci_km"], "position_eci_km")]
        velocity = [_finite(item, f"member[{identifier}].velocity_eci_km_s") for item in _seq(raw["velocity_eci_km_s"], "velocity_eci_km_s")]
        if len(position) != 3 or len(velocity) != 3:
            raise ImagingDesignSpaceError(f"Member {identifier!r} ECI state vectors must have length 3.")
        normalized = {"member_id": identifier, "position_eci_km": position, "velocity_eci_km_s": velocity,
                      "identity_kind": "catalog"}
    elif "ogp_mean_elements" in raw or "mean_elements" in raw:
        block = raw.get("ogp_mean_elements", raw.get("mean_elements"))
        elements = dict(_map(block, f"member[{identifier}].ogp_mean_elements"))
        required = {
            "epoch_jd_utc",
            "inclination_deg",
            "raan_deg",
            "eccentricity",
            "argp_deg",
            "mean_anomaly_deg",
            "mean_motion_rev_per_day",
        }
        missing = sorted(required - set(elements))
        if missing:
            raise ImagingDesignSpaceError(f"Member {identifier!r} mean elements miss: {', '.join(missing)}.")
        for name in required:
            elements[name] = _finite(elements[name], f"member[{identifier}].{name}")
        if not 0.0 <= elements["inclination_deg"] <= 180.0:
            raise ImagingDesignSpaceError(f"Member {identifier!r} inclination must be in [0, 180].")
        if not 0.0 <= elements["eccentricity"] < 1.0 or elements["mean_motion_rev_per_day"] <= 0.0:
            raise ImagingDesignSpaceError(f"Member {identifier!r} has invalid mean elements.")
        normalized = {"member_id": identifier, "ogp_mean_elements": elements, "identity_kind": "catalog"}
    elif "tle" in raw:
        tle = raw["tle"]
        if isinstance(tle, Mapping):
            line1 = _text(tle.get("line1"), f"member[{identifier}].tle.line1")
            line2 = _text(tle.get("line2"), f"member[{identifier}].tle.line2")
            require_checksum = bool(tle.get("require_checksum", True))
        elif isinstance(tle, (list, tuple)) and len(tle) == 2:
            line1, line2 = _text(tle[0], f"member[{identifier}].tle.line1"), _text(tle[1], f"member[{identifier}].tle.line2")
            require_checksum = True
        else:
            raise ImagingDesignSpaceError(f"Member {identifier!r} tle must contain line1 and line2.")
        try:
            parse_tle_lines(line1, line2, require_checksum=require_checksum)
        except Exception as exc:
            raise ImagingDesignSpaceError(f"Member {identifier!r} contains an invalid OGP TLE: {exc}") from exc
        normalized = {"member_id": identifier, "tle": {"line1": line1, "line2": line2, "require_checksum": require_checksum},
                      "identity_kind": "catalog"}
    elif "product" in raw:
        # A product reference is intentionally opaque here.  The trajectory
        # producer validates and loads it at the propagation boundary.  Keeping
        # the reference in the design packet lets fixed-catalog optimization
        # reuse an existing quality product without manufacturing state.
        normalized = {"member_id": identifier, "product": _text(raw["product"], f"member[{identifier}].product"),
                      "identity_kind": "catalog"}
    else:
        raise ImagingDesignSpaceError(
            f"Member {identifier!r} must contain ONP state, ogp_mean_elements, tle, or product."
        )
    for name in ("plane_index", "slot_index", "raan_deg", "argument_of_latitude_deg"):
        if name in raw:
            normalized[name] = _finite(raw[name], f"member[{identifier}].{name}")
    if "product" in raw:
        normalized["product"] = _text(raw["product"], f"member[{identifier}].product")
    return normalized


def _ogp_elements(member: Mapping[str, Any], *, epoch_jd_utc: float) -> dict[str, Any]:
    if "ogp_mean_elements" in member:
        return deepcopy(dict(_map(member["ogp_mean_elements"], "ogp_mean_elements")))
    position = [float(item) for item in member["position_eci_km"]]
    velocity = [float(item) for item in member["velocity_eci_km_s"]]
    radius = math.sqrt(sum(item * item for item in position))
    if radius <= 0.0:
        raise ImagingDesignSpaceError(f"Member {member['member_id']!r} has a zero-radius state.")
    altitude = radius - EARTH_RADIUS_KM
    # Circular generated members carry their classical angles explicitly.  A
    # fixed ECI state may not, so recover the orientation from h = r x v and
    # use a true/mean anomaly of zero when the input is not circular.  This is
    # an explicit seed for OGP, not a claim that an arbitrary state was fit to
    # a catalog element set.
    h = (
        position[1] * velocity[2] - position[2] * velocity[1],
        position[2] * velocity[0] - position[0] * velocity[2],
        position[0] * velocity[1] - position[1] * velocity[0],
    )
    h_norm = math.sqrt(sum(item * item for item in h))
    inclination = math.degrees(math.acos(max(-1.0, min(1.0, h[2] / h_norm)))) if h_norm > 0.0 else 0.0
    raan = float(member.get("raan_deg", 0.0)) % 360.0
    if "raan_deg" not in member and h_norm > 0.0:
        node_norm = math.hypot(h[0], h[1])
        if node_norm > 0.0:
            raan = math.degrees(math.atan2(h[0], -h[1])) % 360.0
    mean_motion = math.sqrt(EARTH_MU_KM3_S2 / radius**3) * 86400.0 / (2.0 * math.pi)
    return {
        "epoch_jd_utc": epoch_jd_utc,
        "inclination_deg": float(member.get("inclination_deg", inclination)),
        "raan_deg": raan,
        "eccentricity": 0.0,
        "argp_deg": 0.0,
        "mean_anomaly_deg": float(member.get("argument_of_latitude_deg", 0.0)) % 360.0,
        "mean_motion_rev_per_day": mean_motion,
        "mean_motion_derivative_rev_per_day2": 0.0,
        "mean_motion_second_derivative_rev_per_day3": 0.0,
        "bstar": 0.0,
        "source": "circular_design_mean_elements.v1",
        "altitude_km": altitude,
    }


def _direct_design_ogp_elements(member: Mapping[str, Any], *, epoch_jd_utc: float) -> dict[str, Any]:
    """Build OGP mean elements directly from the declared circular design.

    Generated Walker/shell members are circular by construction.  Keeping the
    declared altitude, angles, and epoch as the source of this payload avoids
    treating an ECI realization as a fitted TLE or as an osculating-to-mean
    conversion.  The ECI state remains available independently for ONP.
    """

    if "ogp_mean_elements" in member:
        return deepcopy(dict(_map(member["ogp_mean_elements"], "ogp_mean_elements")))
    if "altitude_km" not in member:
        return _ogp_elements(member, epoch_jd_utc=epoch_jd_utc)
    radius = EARTH_RADIUS_KM + _finite(member["altitude_km"], "member.altitude_km")
    if radius <= 0.0:
        raise ImagingDesignSpaceError(f"Member {member['member_id']!r} has invalid design altitude.")
    return {
        "epoch_jd_utc": epoch_jd_utc,
        "inclination_deg": _finite(member.get("inclination_deg", 0.0), "member.inclination_deg"),
        "raan_deg": _finite(member.get("raan_deg", 0.0), "member.raan_deg") % 360.0,
        "eccentricity": 0.0,
        "argp_deg": 0.0,
        "mean_anomaly_deg": _finite(member.get("argument_of_latitude_deg", 0.0), "member.argument_of_latitude_deg") % 360.0,
        "mean_motion_rev_per_day": math.sqrt(EARTH_MU_KM3_S2 / radius**3) * 86400.0 / (2.0 * math.pi),
        "mean_motion_derivative_rev_per_day2": 0.0,
        "mean_motion_second_derivative_rev_per_day3": 0.0,
        "bstar": 0.0,
        "source": "declared_circular_design_mean_elements.v1",
    }


def _propagation_inputs(members: Sequence[Mapping[str, Any]], problem: Mapping[str, Any]) -> dict[str, Any]:
    mode = _normalized_mode(problem)
    propagation = _propagation_mapping(problem)
    epoch = propagation.get("initial_jd_utc", problem.get("initial_jd_utc"))
    if epoch is None:
        evaluation = problem.get("public_evaluation", {})
        epoch = _map(evaluation, "public_evaluation").get("initial_jd_utc", 2451545.0)
    epoch_jd_utc = _finite(epoch, "propagation.initial_jd_utc")
    if mode == "onp":
        payload = []
        for member in members:
            if "product" in member or "tle" in member:
                payload.append({"member_id": member["member_id"], **({"product": member["product"]} if "product" in member else {"tle": deepcopy(member["tle"])} )})
                continue
            payload.append(
                {
                    "member_id": member["member_id"],
                    "initial_state": {
                        "position_eci_km": list(member["position_eci_km"]),
                        "velocity_eci_km_s": list(member["velocity_eci_km_s"]),
                    },
                }
            )
        return {"mode": "onp", "epoch_jd_utc": epoch_jd_utc, "members": payload, "settings": deepcopy(propagation)}
    payload = []
    for member in members:
        if "product" in member or "tle" in member:
            payload.append({"member_id": member["member_id"], **({"product": member["product"]} if "product" in member else {"tle": deepcopy(member["tle"])} )})
            continue
        payload.append({"member_id": member["member_id"], "ogp_mean_elements": _direct_design_ogp_elements(member, epoch_jd_utc=epoch_jd_utc)})
    return {"mode": "ogp", "epoch_jd_utc": epoch_jd_utc, "members": payload, "settings": deepcopy(propagation)}


def _cost_for(design: Mapping[str, Any], problem: Mapping[str, Any], member_count: int) -> float:
    model = dict(_map(problem.get("cost_model", {}), "cost_model"))
    fixed = _finite(model.get("fixed_cost", 0.0), "cost_model.fixed_cost")
    unit = _finite(model.get("satellite_unit_cost", model.get("member_unit_cost", 0.0)), "cost_model.satellite_unit_cost")
    pattern_costs = _map(model.get("pattern_costs", {}), "cost_model.pattern_costs")
    pattern = str(design.get("pattern", "fixed_catalog"))
    pattern_extra = _finite(pattern_costs.get(pattern, 0.0), f"cost_model.pattern_costs[{pattern}]")
    if fixed < 0.0 or unit < 0.0 or pattern_extra < 0.0:
        raise ImagingDesignSpaceError("Design costs must be nonnegative.")
    return math.fsum((fixed, unit * member_count, pattern_extra))


def _propagation_epoch(problem: Mapping[str, Any]) -> float:
    propagation = _propagation_mapping(problem)
    epoch = propagation.get("initial_jd_utc", problem.get("initial_jd_utc"))
    if epoch is None:
        evaluation = problem.get("public_evaluation", {})
        epoch = _map(evaluation, "public_evaluation").get("initial_jd_utc", 2451545.0)
    return _finite(epoch, "propagation.initial_jd_utc")


def _physical_orbit_key(member: Mapping[str, Any], problem: Mapping[str, Any]) -> dict[str, Any]:
    """Return payload fields that define one independently reusable orbit.

    The member's candidate-local label is deliberately excluded.  Generated
    Walker members therefore share a cache identity when they encode the same
    physical orbit in two candidate designs.  A role remains part of the key
    because the same trajectory used as a different imaging endpoint is a
    distinct backend product.
    """

    mode = _normalized_mode(problem)
    epoch = _propagation_epoch(problem)
    role = str(member.get("role", _propagation_mapping(problem).get("role", "imaging_source")) or "imaging_source")
    if member.get("identity_kind") == "generated" and "altitude_km" in member:
        payload = {
            "circular_elements": {
                "altitude_km": _finite(member["altitude_km"], "member.altitude_km"),
                "inclination_deg": _finite(member.get("inclination_deg", 0.0), "member.inclination_deg"),
                "raan_deg": _finite(member.get("raan_deg", 0.0), "member.raan_deg") % 360.0,
                "argument_of_latitude_deg": _finite(
                    member.get("argument_of_latitude_deg", 0.0), "member.argument_of_latitude_deg"
                ) % 360.0,
            }
        }
    elif "ogp_mean_elements" in member:
        payload = {"ogp_mean_elements": deepcopy(dict(_map(member["ogp_mean_elements"], "ogp_mean_elements")))}
    elif "tle" in member:
        payload = {"tle": deepcopy(dict(_map(member["tle"], "tle")))}
    elif "position_eci_km" in member and "velocity_eci_km_s" in member:
        payload = {"position_eci_km": list(member["position_eci_km"]), "velocity_eci_km_s": list(member["velocity_eci_km_s"])}
    elif "product" in member:
        payload = {"product": str(member["product"])}
    else:
        raise ImagingDesignSpaceError(f"Member {member.get('member_id', '<unknown>')!r} has no orbit payload.")
    return _identity_value({"mode": mode, "epoch_jd_utc": epoch, "role": role, "payload": payload})


def _canonicalize_generated_members(members: Sequence[Mapping[str, Any]], problem: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Canonicalize generated IDs while retaining occurrence multiplicity."""

    rows = [deepcopy(dict(item)) for item in members]
    generated = [item for item in rows if str(item.get("identity_kind", "generated")) == "generated"]
    explicit = [item for item in rows if item not in generated]
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for item in generated:
        physical = _physical_orbit_key(item, problem)
        grouped.setdefault(_digest(physical), []).append((item, physical))
    for digest, values in grouped.items():
        values.sort(key=lambda pair: (
            int(float(pair[0].get("plane_index", 0))),
            int(float(pair[0].get("slot_index", 0))),
            str(pair[0].get("member_id", "")),
        ))
        for occurrence, (item, physical) in enumerate(values, start=1):
            item["member_id"] = f"orbit-{digest[:16]}-o{occurrence:02d}"
            item["orbit_key"] = physical
            item["occurrence_ordinal"] = occurrence
    for item in explicit:
        item.pop("identity_kind", None)
    return sorted(explicit + generated, key=lambda item: str(item["member_id"]))


def _candidate(identity: Mapping[str, Any], members: Sequence[Mapping[str, Any]], problem: Mapping[str, Any], *, proof: Mapping[str, Any]) -> dict[str, Any]:
    design = dict(identity)
    normalized_members = _canonicalize_generated_members(members, problem)
    design_id = str(design["design_id"])
    design["members"] = [str(item["member_id"]) for item in normalized_members]
    design["member_count"] = len(normalized_members)
    design["cost"] = _cost_for(design, problem, len(normalized_members))
    design["propagation_inputs"] = _propagation_inputs(normalized_members, problem)
    for member in normalized_members:
        physical = _physical_orbit_key(member, problem)
        member["orbit_identity_sha256"] = _digest(
            {
                "physical": physical,
            }
        )
    identities = {str(member["member_id"]): member["orbit_identity_sha256"] for member in normalized_members}
    for input_member in design["propagation_inputs"]["members"]:
        identity = identities.get(str(input_member.get("member_id")))
        if identity is not None:
            input_member["orbit_identity_sha256"] = identity
    design["proof"] = dict(proof)
    design["identity_sha256"] = _digest({key: value for key, value in design.items() if key not in {"proof", "cost", "propagation_inputs"}})
    design["design_id"] = design_id
    # ``members`` is intentionally also available as full descriptors.  The
    # string list remains in ``member_ids`` for callers that need only IDs.
    design["member_ids"] = list(design["members"])
    design["members"] = normalized_members
    return design


def _generated_candidates(problem: Mapping[str, Any], space: Mapping[str, Any]) -> list[dict[str, Any]]:
    patterns = tuple(sorted({str(item).strip().lower() for item in _seq(space.get("patterns", ["walker_delta"]), "design_space.patterns")}))
    allowed = {"walker_delta", "walker_star", "shell"}
    if not patterns or set(patterns) - allowed:
        raise ImagingDesignSpaceError("design_space.patterns must use walker_delta, walker_star, or shell.")
    satellite_counts = _values(space, ("satellite_counts", "satellite_count_values"), (2,), "satellite_counts", integer=True)
    plane_counts = _values(space, ("plane_counts", "plane_count_values"), (1,), "plane_counts", integer=True)
    phasing_values = _values(space, ("phasing_values", "phases"), (0,), "phasing_values", integer=True)
    altitudes = _values(space, ("altitude_km_values", "altitudes_km"), (550.0,), "altitude_km_values")
    inclinations = _values(space, ("inclination_deg_values", "inclinations_deg"), (53.0,), "inclination_deg_values")
    raan_values = _values(space, ("raan_start_deg_values", "raan_deg_values"), (0.0,), "raan_start_deg_values")
    phase_values = _values(space, ("initial_phase_deg_values", "phase_deg_values"), (0.0,), "initial_phase_deg_values")
    # Angles are periodic design inputs. Normalize before enumeration so 0 and
    # 360 degrees describe one candidate rather than colliding identities.
    raan_values = tuple(sorted({float(value) % 360.0 for value in raan_values}))
    phase_values = tuple(sorted({float(value) % 360.0 for value in phase_values}))
    spans = _values(space, ("shell_raan_span_deg_values", "raan_span_deg_values"), (180.0,), "shell_raan_span_deg_values")
    raw_count = 1
    for field_count in (
        len(patterns),
        len(satellite_counts),
        len(plane_counts),
        len(phasing_values),
        len(altitudes),
        len(inclinations),
        len(raan_values),
        len(phase_values),
        len(spans) if "shell" in patterns else 1,
    ):
        # Check before multiplying so an adversarially large input cannot
        # overflow a native conversion or force a giant itertools product.
        if field_count and raw_count > MAX_GENERATION_COMBINATIONS // field_count:
            raise ImagingDesignSpaceError(
                f"Raw generated design-space product exceeds {MAX_GENERATION_COMBINATIONS:,} combinations."
            )
        raw_count *= field_count
    if not math.isfinite(float(raw_count)) or raw_count > MAX_GENERATION_COMBINATIONS:
        raise ImagingDesignSpaceError(
            f"Raw generated design-space product exceeds {MAX_GENERATION_COMBINATIONS:,} combinations."
        )
    for name, values in (("satellite_counts", satellite_counts), ("plane_counts", plane_counts)):
        if any(int(value) < 1 or int(value) > MAX_MEMBER_COUNT for value in values):
            raise ImagingDesignSpaceError(f"{name} entries must be within [1, {MAX_MEMBER_COUNT}].")
    if any(float(value) < 100.0 for value in altitudes):
        raise ImagingDesignSpaceError("altitude_km_values entries must be at least 100 km.")
    generated: list[dict[str, Any]] = []
    combinations = itertools.product(patterns, satellite_counts, plane_counts, phasing_values, altitudes, inclinations, raan_values, phase_values)
    for pattern, count, planes, phasing, altitude, inclination, raan, initial_phase in combinations:
        count, planes, phasing = int(count), int(planes), int(phasing)
        if count < 1 or count % planes or not 0 <= phasing < planes:
            continue
        span_values: Sequence[int | float | None] = spans if pattern == "shell" else (None,)
        for span in span_values:
            if pattern != "shell":
                span_value = None
            else:
                span_value = float(span)
                if not 0.0 < span_value <= 360.0:
                    raise ImagingDesignSpaceError("shell_raan_span_deg_values must be within (0, 360].")
            identity = {
                "pattern": pattern,
                "satellite_count": count,
                "plane_count": planes,
                "phasing": phasing,
                "altitude_km": float(altitude),
                "inclination_deg": float(inclination),
                "raan_start_deg": float(raan) % 360.0,
                "initial_phase_deg": float(initial_phase) % 360.0,
                "raan_span_deg": span_value,
            }
            # Reuse the authoritative circular conversion and annotate its source.
            synthetic = {
                "design_id": "generated",
                "pattern": pattern,
                "satellite_count": count,
                "plane_count": planes,
                "phasing": phasing,
                "altitude_km": float(altitude),
                "inclination_deg": float(inclination),
                "raan_start_deg": float(raan) % 360.0,
                "initial_phase_deg": float(initial_phase) % 360.0,
                "raan_span_deg": span_value,
                "ground_site_ids": ["imaging"],
            }
            try:
                members = generate_constellation_members(_SyntheticCandidate(synthetic))
            except Exception as exc:
                raise ImagingDesignSpaceError(f"Could not generate {pattern} design: {exc}") from exc
            for member in members:
                member["inclination_deg"] = float(inclination)
                member["altitude_km"] = float(altitude)
                member["identity_kind"] = "generated"
            design_id = f"design-{_digest(identity)[:16]}"
            # The authoritative generator receives a temporary ID above.  Scope
            # member IDs by the design so trajectory caches cannot alias two
            # otherwise identical slots from different designs.
            for member in members:
                member["member_id"] = f"{design_id}.p{int(member['plane_index']) + 1:02d}.s{int(member['slot_index']) + 1:02d}"
            identity["design_id"] = design_id
            generated.append(
                _candidate(
                    identity,
                    members,
                    problem,
                    proof={"kind": "generated_grid", "complete_over_declared_grid": True, "source": DESIGN_SPACE_SCHEMA},
                )
            )
    if not generated:
        # Invalid count/plane/phasing combinations are filtered above because
        # the public circular generator cannot represent them.  An empty
        # family is still an invalid design space, however: letting it pass
        # would make the downstream optimizer report a vacuous
        # ``no_passing_design`` result instead of explaining that there was no
        # design to evaluate.
        raise ImagingDesignSpaceError("The generated design space produced no valid candidates.")
    return generated


class _SyntheticCandidate:
    """Minimal adapter for the public circular-member generator."""

    def __init__(self, value: Mapping[str, Any]):
        self.design_id = str(value["design_id"])
        self.pattern = str(value["pattern"])
        self.satellite_count = int(value["satellite_count"])
        self.plane_count = int(value["plane_count"])
        self.phasing = int(value["phasing"])
        self.altitude_km = float(value["altitude_km"])
        self.inclination_deg = float(value["inclination_deg"])
        self.raan_start_deg = float(value["raan_start_deg"])
        self.initial_phase_deg = float(value["initial_phase_deg"])
        self.raan_span_deg = value["raan_span_deg"]

    @property
    def effective_raan_span_deg(self) -> float:
        if self.pattern == "walker_delta":
            return 360.0
        if self.pattern == "walker_star":
            return 180.0
        return float(self.raan_span_deg)


def _fixed_candidates(problem: Mapping[str, Any], space: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_catalog: Any = problem.get("members", space.get("members", space.get("catalog")))
    if raw_catalog is None:
        raise ImagingDesignSpaceError("A fixed design space requires top-level members or design_space.catalog.")
    catalog: dict[str, dict[str, Any]] = {}
    if isinstance(raw_catalog, Mapping):
        for identifier, value in raw_catalog.items():
            key = _text(identifier, "members key")
            if isinstance(value, str):
                catalog[key] = _member_from_mapping({"member_id": key, "product": value}, key)
            else:
                catalog[key] = _member_from_mapping(_map(value, f"members[{identifier}]"), key)
    else:
        for value in _seq(raw_catalog, "members"):
            member = _member_from_mapping(_map(value, "member"))
            identifier = str(member["member_id"])
            if identifier in catalog:
                raise ImagingDesignSpaceError(f"Duplicate fixed member ID {identifier!r}.")
            catalog[identifier] = member
    if not catalog:
        raise ImagingDesignSpaceError("The fixed member catalog must not be empty.")
    raw_designs = space.get("designs", space.get("subsets"))
    if raw_designs is not None:
        subset_specs = list(_seq(raw_designs, "design_space.designs"))
    else:
        sizes = _values(space, ("subset_sizes", "satellite_counts", "satellite_count_values"), (len(catalog),), "subset_sizes", integer=True)
        subset_count = 0
        for raw_size in sizes:
            size = int(raw_size)
            if not 1 <= size <= len(catalog):
                raise ImagingDesignSpaceError("subset size must be within the fixed catalog size.")
            subset_count += math.comb(len(catalog), size)
            if subset_count > MAX_GENERATION_COMBINATIONS:
                raise ImagingDesignSpaceError(
                    f"Fixed-catalog subset product exceeds {MAX_GENERATION_COMBINATIONS:,} combinations."
                )
        subset_specs = []
        for size in sizes:
            size = int(size)
            if not 1 <= size <= len(catalog):
                raise ImagingDesignSpaceError("subset size must be within the fixed catalog size.")
            subset_specs.extend({"member_ids": list(combo)} for combo in itertools.combinations(sorted(catalog), size))
    candidates: list[dict[str, Any]] = []
    for index, raw in enumerate(subset_specs):
        if isinstance(raw, Mapping):
            design_raw = dict(raw)
            identifiers_raw = design_raw.get("member_ids", design_raw.get("members"))
            design_label = design_raw.get("design_id")
        else:
            identifiers_raw, design_label = raw, None
            design_raw = {}
        identifiers = [_text(item.get("member_id") if isinstance(item, Mapping) else item, "design member ID") for item in _seq(identifiers_raw, "design member_ids")]
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ImagingDesignSpaceError("A fixed design must contain unique member IDs.")
        if any(identifier not in catalog for identifier in identifiers):
            unknown = sorted(set(identifiers) - set(catalog))
            raise ImagingDesignSpaceError(f"Fixed design references unknown member(s): {', '.join(unknown)}.")
        members = [catalog[identifier] for identifier in sorted(identifiers)]
        identity = {"pattern": "fixed_catalog", "member_ids": sorted(identifiers)}
        design_id = _text(design_label, "design_id") if design_label is not None else f"design-{_digest(identity)[:16]}"
        identity["design_id"] = design_id
        candidates.append(
            _candidate(
                identity,
                members,
                problem,
                proof={"kind": "fixed_catalog_subset", "complete_over_declared_subsets": raw_designs is not None, "source": DESIGN_SPACE_SCHEMA, "subset_index": index},
            )
        )
    if not candidates:
        raise ImagingDesignSpaceError("The fixed design space produced no candidates.")
    return candidates


def _select(candidates: list[dict[str, Any]], problem: Mapping[str, Any], space: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    search = dict(_map(problem.get("search", {}), "search"))
    method = str(search.get("method", "exhaustive")).strip().lower()
    if method not in {"exhaustive", "seeded_sample", "seeded", "sample"}:
        raise ImagingDesignSpaceError("search.method must be exhaustive or seeded_sample.")
    max_generated = _integer(search.get("max_generated_candidates", search.get("max_candidates", MAX_GENERATED_CANDIDATES)), "search.max_generated_candidates")
    max_selected = _integer(search.get("max_evaluations", search.get("max_selected_candidates", len(candidates))), "search.max_evaluations")
    if not 1 <= max_generated <= MAX_GENERATED_CANDIDATES:
        raise ImagingDesignSpaceError(f"search.max_generated_candidates must be within [1, {MAX_GENERATED_CANDIDATES}].")
    if max_selected < 1:
        raise ImagingDesignSpaceError("search.max_evaluations must be positive.")
    if len(candidates) > max_generated:
        raise ImagingDesignSpaceError("Expanded design space exceeds search.max_generated_candidates.")
    seed = _integer(search.get("seed", 0), "search.seed")
    exhaustive = method == "exhaustive"
    if exhaustive and len(candidates) > max_selected:
        raise ImagingDesignSpaceError("Exhaustive search requires max_evaluations to cover every candidate.")
    if exhaustive or len(candidates) <= max_selected:
        selected = candidates
    else:
        rng = random.Random(seed)
        selected = rng.sample(candidates, max_selected)
        selected.sort(key=lambda item: item["design_id"])
    return selected, {
        "method": "exhaustive" if exhaustive else "seeded_sample",
        "seed": seed,
        "generated_candidate_count": len(candidates),
        "selected_candidate_count": len(selected),
        "generated_by_count": {
            str(size): sum(int(item["member_count"]) == size for item in candidates)
            for size in sorted({int(item["member_count"]) for item in candidates})
        },
        "selected_by_count": {
            str(size): sum(int(item["member_count"]) == size for item in selected)
            for size in sorted({int(item["member_count"]) for item in selected})
        },
        "exhaustive_over_generated_space": exhaustive,
        # Candidate enumeration alone cannot prove a minimum satellite count.
        # The score/replay stage must establish feasibility for every smaller
        # count and resolve unknown evidence before promoting that claim.
        "minimum_count_proven": False,
        "minimum_count_status": "pending_scoring",
    }


def expand_designs(problem: Mapping[str, Any]) -> dict[str, Any]:
    """Expand a bounded imaging design space into deterministic candidates.

    The returned packet contains ``candidates`` and ``search`` metadata.  A
    candidate's full member descriptors are under ``members`` and stable IDs
    under ``member_ids``.  Callers should persist the complete packet alongside
    scores so that a replay can verify the design identity before using any
    cached trajectory or quality product.
    """

    raw = _map(problem, "problem")
    space = _problem_space(raw)
    if raw.get("members") is not None or space.get("catalog") is not None or space.get("members") is not None:
        candidates = _fixed_candidates(raw, space)
    else:
        candidates = _generated_candidates(raw, space)
    ids = [str(item["design_id"]) for item in candidates]
    if len(ids) != len(set(ids)):
        raise ImagingDesignSpaceError("Design identity collision detected.")
    selected, search = _select(candidates, raw, space)
    return {
        "schema_version": DESIGN_SPACE_SCHEMA,
        "candidates": selected,
        "all_candidates": candidates if search["exhaustive_over_generated_space"] else None,
        "search": search,
        "design_space_sha256": _digest({"space": deepcopy(dict(space)), "members": deepcopy(raw.get("members"))}),
    }


def preparation_config(problem: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a backend-neutral batch preparation packet for selected designs.

    ONP consumers can use each candidate's ``propagation_inputs.members`` as
    independent initial states.  OGP consumers can group all mean-element rows
    with the same epoch and settings into one native batch.  The function only
    groups immutable inputs.  It never executes or approximates propagation.
    """

    selected = [dict(item) for item in candidates]
    groups: dict[str, dict[str, Any]] = {}
    member_fingerprints: dict[str, dict[str, str]] = {}
    for candidate in selected:
        inputs = _map(candidate.get("propagation_inputs", {}), "candidate.propagation_inputs")
        mode = _text(inputs.get("mode", "onp"), "candidate.propagation_inputs.mode").lower()
        epoch = _finite(inputs.get("epoch_jd_utc", 2451545.0), "candidate.propagation_inputs.epoch_jd_utc")
        settings = deepcopy(dict(_map(inputs.get("settings", {}), "candidate.propagation_inputs.settings")))
        execution = _map(problem.get("execution", {}), "execution")
        propagation = _propagation_mapping(problem)
        coupled = bool(
            candidate.get("coupled")
            or settings.get("coupled")
            or settings.get("onp_coupled")
            or execution.get("coupled")
            or execution.get("onp_coupled")
            or propagation.get("coupled")
            or propagation.get("onp_coupled")
        )
        candidate_id = str(candidate.get("design_id", ""))
        group_identity = {"mode": mode, "epoch_jd_utc": epoch, "settings": settings, "coupled": coupled}
        if coupled:
            # A coupled ONP trajectory is one candidate-level physical run.
            # Never merge its objects with another candidate merely because
            # they share an orbit or backend settings.
            group_identity["candidate_id"] = candidate_id
        key = _digest(group_identity)[:24]
        group = groups.setdefault(
            key,
            {
                "batch_id": key,
                "mode": mode,
                "epoch_jd_utc": epoch,
                "generated_design": True,
                "settings": settings,
                "design_ids": [],
                "members": [],
                "coupled": coupled,
                **({"candidate_id": candidate_id} if coupled else {}),
            },
        )
        if candidate_id not in group["design_ids"]:
            group["design_ids"].append(candidate_id)
        fingerprints = member_fingerprints.setdefault(key, {})
        for raw_member in _seq(inputs.get("members", []), "candidate.propagation_inputs.members"):
            member = deepcopy(dict(_map(raw_member, "candidate.propagation_inputs.member")))
            member_id = _text(member.get("member_id"), "candidate.propagation_inputs.member.member_id")
            fingerprint = _digest(member)
            prior = fingerprints.get(member_id)
            if prior is not None and prior != fingerprint:
                raise ImagingDesignSpaceError(
                    f"Shared member ID {member_id!r} has incompatible propagation descriptors across candidates."
                )
            if prior is None:
                fingerprints[member_id] = fingerprint
                group["members"].append(member)
    for group in groups.values():
        group["design_ids"].sort()
        group["members"].sort(key=lambda item: str(item.get("member_id", "")))
        # Carry the immutable scenario and payload contracts through to the
        # native preparation backend. They are deliberately references or
        # JSON objects from the normalized problem, never synthesized by the
        # optimizer. This makes generated ONP/OGP examples executable through
        # the same propagation path as explicit member campaigns.
        for name in ("scenario_template", "imaging_request", "quality_request", "execution"):
            if name in problem:
                group[name] = deepcopy(problem[name])
        propagation = problem.get("propagation")
        if isinstance(propagation, Mapping):
            if "scenario_template" in propagation and "scenario_template" not in group:
                group["scenario_template"] = deepcopy(propagation["scenario_template"])
            for name in ("imaging_request", "quality_request", "execution", "template_object_id"):
                if name in propagation and name not in group:
                    group[name] = deepcopy(propagation[name])
    return {"schema_version": "oel.imaging_constellation_preparation.v1", "groups": [groups[key] for key in sorted(groups)]}


def validate_design_space(problem: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a design-space problem without propagation."""

    packet = expand_designs(problem)
    return {key: value for key, value in packet.items() if key != "all_candidates"}


# Names used by early private callers.  Keep these aliases small and explicit.
generate_designs = expand_designs
enumerate_designs = expand_designs

__all__ = [
    "DESIGN_SPACE_SCHEMA",
    "MAX_GENERATION_COMBINATIONS",
    "MAX_GENERATED_CANDIDATES",
    "MAX_MEMBER_COUNT",
    "ImagingDesignSpaceError",
    "expand_designs",
    "validate_design_space",
    "generate_designs",
    "enumerate_designs",
    "preparation_config",
]
