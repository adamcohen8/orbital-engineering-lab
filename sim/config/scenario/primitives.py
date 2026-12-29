from __future__ import annotations

import math
import sys
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from numbers import Integral
from typing import Any

from sim.config.scenario.models import (
    SimulatorSection,
    _plain_config_data,
)

__all__ = [
    '_plain_config_data',
    '_as_dict',
    '_UnsupportedAliasMap',
    '_reject_unsupported_aliases',
    '_reject_unknown_fields',
    '_ROOT_UNSUPPORTED_ALIASES',
    '_SIMULATOR_UNSUPPORTED_ALIASES',
    '_OUTPUTS_UNSUPPORTED_ALIASES',
    '_OUTPUT_PLOTS_UNSUPPORTED_ALIASES',
    '_OUTPUT_ANIMATIONS_UNSUPPORTED_ALIASES',
    '_parse_bool',
    '_is_bool_like_key',
    '_enforce_strict_booleans',
    '_parse_float',
    '_parse_int',
    '_parse_optional_float',
    '_validate_integer_multiple',
    '_validate_sim_timing',
    '_REENTRY_TERMINATION_LIMIT_FIELDS',
]

def _as_dict(value: Any, section_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Section '{section_name}' must be a mapping/object.")
    return dict(value)


def _load_unique_yaml(text: str) -> Any:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError(
            "PyYAML is required to load simulation YAML configs. Install with `pip install pyyaml`."
        ) from exc

    merge_tag = "tag:yaml.org,2002:merge"
    value_tag = "tag:yaml.org,2002:value"
    merge_key = object()

    # PyYAML's pure-Python SafeLoader spends most of its time in the scanner
    # and parser for the many small mappings in a scenario.  The C-backed
    # loader implements the same SafeConstructor and resolver contracts, so
    # retain our duplicate/merge guard while using the native parser when the
    # optional extension is available.  The pure-Python loader remains the
    # portable fallback for minimal installations and for preserving the
    # established exception type and message on malformed input.
    class _UniqueKeyLoaderMixin:
        def __init__(self, stream: str) -> None:
            super().__init__(stream)
            self.checked_mappings: set[Any] = set()

        def flatten_mapping(self, node: Any) -> None:
            # Check each authored mapping before PyYAML expands merges, including
            # inline sources and anchors already visited in another mapping.
            if node not in self.checked_mappings:
                self.checked_mappings.add(node)
                authored_keys: set[Any] = set()
                for key_node, _ in node.value:
                    if key_node.tag == merge_tag:
                        key = merge_key
                    elif key_node.tag == value_tag:
                        key = key_node.value
                    else:
                        key = self.construct_object(key_node)
                    try:
                        duplicate = key in authored_keys
                    except TypeError as exc:
                        raise ValueError("YAML mapping keys must be hashable.") from exc
                    if duplicate:
                        label = key_node.value if key is merge_key else key
                        mark = key_node.start_mark
                        location = "" if mark is None else f" at line {mark.line + 1}, column {mark.column + 1}"
                        raise ValueError(f"Duplicate YAML mapping key {label!r}{location}.")
                    authored_keys.add(key)
            super().flatten_mapping(node)

    class _UniqueKeySafeLoader(_UniqueKeyLoaderMixin, yaml.SafeLoader):
        pass

    c_loader = getattr(yaml, "CSafeLoader", None)
    if c_loader is None:
        return yaml.load(text, Loader=_UniqueKeySafeLoader)

    class _UniqueKeyCSafeLoader(_UniqueKeyLoaderMixin, c_loader):
        pass

    try:
        return yaml.load(text, Loader=_UniqueKeyCSafeLoader)
    except (yaml.YAMLError, ValueError, TypeError):
        # C and Python loaders share the public SafeConstructor contract, but
        # parser/composer failures can differ across PyYAML builds.  Re-run
        # through the historical loader so invalid configurations keep the
        # exact exception class and message that callers already receive.
        return yaml.load(text, Loader=_UniqueKeySafeLoader)


_UnsupportedAliasMap = dict[str, tuple[str, str]]


def _reject_unsupported_aliases(
    d: dict[str, Any],
    section_path: str,
    aliases: _UnsupportedAliasMap,
) -> None:
    for unsupported_key, (canonical_key, guidance) in aliases.items():
        if unsupported_key not in d:
            continue
        unsupported_path = f"{section_path}.{unsupported_key}" if section_path else unsupported_key
        canonical_path = f"{section_path}.{canonical_key}" if section_path else canonical_key
        raise ValueError(f"{unsupported_path} is unsupported. Use {canonical_path}{guidance}.")


def _reject_unknown_fields(d: dict[str, Any], section_path: str, allowed: set[str]) -> None:
    """Reject misspelled or otherwise unconsumed configuration fields.

    Extension-bearing mappings such as ``specs``, plugin ``params``, and
    ``metadata`` deliberately remain open. Public structural sections are
    closed so a successful validation means the requested fields were
    actually consumed.
    """

    unknown = sorted(str(key) for key in d if str(key) not in allowed)
    if not unknown:
        return
    label = section_path or "root"
    raise ValueError(f"{label} has unsupported field(s): {', '.join(unknown)}.")


_ROOT_UNSUPPORTED_ALIASES: _UnsupportedAliasMap = {
    "ground_station": ("ground_stations", " as a list or mapping"),
    "rocket": ("objects.rocket", " under the canonical objects map"),
    "chaser": ("objects.chaser", " under the canonical objects map"),
    "target": ("objects.target", " under the canonical objects map"),
    "monte_carlo": ("analysis", " with analysis.enabled: true and analysis.study_type: monte_carlo"),
}

_SIMULATOR_UNSUPPORTED_ALIASES: _UnsupportedAliasMap = {
    "scenario_type": (
        "objects / simulator.dynamics / analysis",
        "; scenario behavior is inferred from object kind, dynamics, bridges, and analysis settings",
    ),
}

_OUTPUTS_UNSUPPORTED_ALIASES: _UnsupportedAliasMap = {
    "plot": ("plots", " for plot configuration"),
    "animation": ("animations", " for animation configuration"),
}

_OUTPUT_PLOTS_UNSUPPORTED_ALIASES: _UnsupportedAliasMap = {
    "figure_id": ("figure_ids", " as a list"),
}

_OUTPUT_ANIMATIONS_UNSUPPORTED_ALIASES: _UnsupportedAliasMap = {
    "type": ("types", " as a list"),
}




def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a boolean true/false value, not {value!r}.")


@lru_cache(maxsize=256)
def _is_bool_like_key(key: str) -> bool:
    normalized = key.strip().lower()
    if normalized in {
        "enabled",
        "strict",
        "j2",
        "j3",
        "j4",
        "drag",
        "srp",
        "third_body_moon",
        "third_body_sun",
        "parallel_enabled",
        "gravity_gradient",
        "magnetic",
        "magnetic_dipole",
        "aerodynamic_drag",
        "solar_radiation_pressure",
    }:
        return True
    return normalized.startswith(
        (
            "allow_",
            "draw_",
            "fail_on_",
            "include_",
            "use_",
            "save_",
            "display_",
            "print_",
            "require_",
            "show_",
            "strict_",
        )
    ) or normalized.endswith("_enabled") or normalized in {"controller_debug", "dry_run"}


def _enforce_strict_booleans(value: Any, path: str = "root") -> None:
    # Metadata is an application-owned extension surface.  Individual
    # consumers normalize their own values, so scenario-schema heuristics must
    # not reinterpret or reject arbitrary metadata keys such as UI flags.
    if path == "root.metadata" or path.startswith("root.metadata."):
        return
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            # These maps are keyed by user IDs, which can themselves be
            # names such as "drag" or "J2". Still check the fields below.
            if path in {
                "root.objects",
                "root.ground_stations",
                "root.analysis.covariance.objects",
                "root.simulator.collisions.radii_m",
                "root.simulator.termination.by_object",
                "root.simulator.dynamics.reentry.termination.by_object",
            }:
                _enforce_strict_booleans(child, child_path)
                continue
            if (
                child_path == "root.simulator.execution.object_parallelism.enabled"
                and isinstance(child, str)
                and child.strip().lower() == "auto"
            ):
                continue
            planetary_force_block = child_path in {
                "root.simulator.planetary.drag", "root.simulator.planetary.srp"
            } and isinstance(child, dict)
            if _is_bool_like_key(str(key)) and not isinstance(child, bool) and not planetary_force_block:
                raise ValueError(f"{child_path} must be a boolean true/false value, not {child!r}.")
            _enforce_strict_booleans(child, child_path)
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            _enforce_strict_booleans(child, f"{path}[{idx}]")


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, not {value!r}.")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be a finite number.")
    return out


def _parse_int(value: Any, field_name: str) -> int:
    """Parse an integer-valued scalar without silently truncating fractions."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not {value!r}.")
    if isinstance(value, Integral):
        return int(value)
    numeric = _parse_float(value, field_name)
    if isinstance(value, str):
        try:
            exact = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} must be an integer, not {value!r}.") from exc
        if exact == exact.to_integral_value():
            return int(exact)
    elif numeric.is_integer():
        return int(numeric)
    raise ValueError(f"{field_name} must be an integer, not {value!r}.")


def _parse_optional_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    return _parse_float(value, field_name)


def _rocket_guidance_stride(period_s: float, dt_s: float) -> int:
    for name, value in (("period_s", period_s), ("dt_s", dt_s)):
        if not isinstance(value, (int, float)) or _parse_float(value, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    _validate_integer_multiple(
        numerator=period_s, denominator=dt_s, numerator_name="period_s", denominator_name="simulator.dt_s"
    )
    return round(period_s / dt_s)


def _validate_integer_multiple(
    *,
    numerator: float,
    denominator: float,
    numerator_name: str,
    denominator_name: str,
    hint: str = "",
) -> None:
    ratio = numerator / denominator
    if not math.isfinite(ratio):
        raise ValueError(
            f"{numerator_name}/{denominator_name} ratio is not representable for "
            "simulation timing; reduce the numerator or increase the denominator."
        )
    if ratio > sys.maxsize - 1:
        raise ValueError(
            f"{numerator_name}/{denominator_name} ratio exceeds the platform's "
            "representable timing range; reduce the numerator or increase the denominator."
        )
    nearest = round(ratio)
    # Scale the acceptance window with representational error, rather than
    # with the magnitude of the quotient.  A relative tolerance can accept a
    # genuine half-step once sample counts become large.
    tol = min(0.25, max(1.0e-12, 8.0 * math.ulp(max(1.0, abs(ratio)))))
    if nearest < 1 or abs(ratio - nearest) > tol:
        raise ValueError(
            f"{numerator_name} must be an integer multiple of {denominator_name}; "
            f"got {numerator_name}={numerator:g}, {denominator_name}={denominator:g}.{hint}"
        )


def _validate_sim_timing(out: SimulatorSection) -> None:
    if out.dt_s <= 0.0:
        raise ValueError("simulator.dt_s must be positive.")
    if out.duration_s <= 0.0:
        raise ValueError("simulator.duration_s must be positive.")
    if out.end_jd_utc is None:
        _validate_integer_multiple(
            numerator=out.duration_s,
            denominator=out.dt_s,
            numerator_name="simulator.duration_s",
            denominator_name="simulator.dt_s",
            hint=" For a fixed UTC stop, use simulator.initial_jd_utc and simulator.end_jd_utc instead of duration_s.",
        )

    dynamics = dict(out.dynamics or {})
    timing_fields = (
        ("simulator.dynamics.orbit.orbit_substep_s", dict(dynamics.get("orbit", {}) or {}).get("orbit_substep_s")),
        (
            "simulator.dynamics.attitude.attitude_substep_s",
            dict(dynamics.get("attitude", {}) or {}).get("attitude_substep_s"),
        ),
    )
    for field_name, raw in timing_fields:
        substep = _parse_optional_float(raw, field_name)
        if substep is None:
            continue
        if substep <= 0.0:
            raise ValueError(f"{field_name} must be positive when provided.")
        if substep > out.dt_s:
            raise ValueError(f"{field_name} must be less than or equal to simulator.dt_s.")
        _validate_integer_multiple(
            numerator=out.dt_s,
            denominator=substep,
            numerator_name="simulator.dt_s",
            denominator_name=field_name,
        )
    orbit = dict(dynamics.get("orbit", {}) or {})
    attitude = dict(dynamics.get("attitude", {}) or {})
    if bool(attitude.get("enabled", True)):
        orbit_substep = float(orbit.get("orbit_substep_s", out.dt_s) or out.dt_s)
        attitude_substep = float(attitude.get("attitude_substep_s", out.dt_s) or out.dt_s)
        if attitude_substep > orbit_substep:
            raise ValueError(
                "simulator.dynamics.attitude.attitude_substep_s must be less than or equal to "
                "simulator.dynamics.orbit.orbit_substep_s."
            )


_REENTRY_TERMINATION_LIMIT_FIELDS = (
    "min_altitude_km",
    "max_dynamic_pressure_pa",
    "max_drag_decel_m_s2",
    "max_g_load",
    "max_heat_rate_w_m2",
    "max_heat_load_j_m2",
)
