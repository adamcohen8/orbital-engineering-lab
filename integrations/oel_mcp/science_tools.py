"""Bounded public MCP adapters for small deterministic science operations.

The adapters in this module do not add a second implementation of any OEL
model.  They validate bounded inputs, apply the MCP path policy, and delegate
to the public OEL APIs for planetary force sampling, Lambert solutions,
observation-treatment comparison, and SGP4-derived observation packets.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from integrations.oel_mcp.contracts import (
    MAX_MANIFEST_BYTES,
    ToolContract,
    handling_properties,
    object_schema,
)
from integrations.oel_mcp.execution import bounded_config_path_policy, cancellation_callback
from sim.review.observation_comparison import compare_observations, iter_residual_observations

SCIENCE_TOOL_IDS = (
    "oel.inspect_planetary_models.v1",
    "oel.sample_planetary_forces.v1",
    "oel.compare_observation_treatments.v1",
    "oel.solve_lambert.v1",
    "oel.inspect_planetary_config.v1",
    "oel.sample_planetary_apsis.v1",
    "oel.sample_sgp4_observation_treatments.v1",
)

_VECTOR3 = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}
_VECTOR6 = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 6,
    "maxItems": 6,
}
_VECTOR2 = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": 2,
}
_PATH = {"type": "string", "minLength": 1, "maxLength": 2048}
_PLANETARY_RESOURCE_PATH_KEYS = frozenset({"coeff_path", "data_path", "eop_path", "label_path"})
_MAX_PLANETARY_RESOURCE_BYTES = 32 * 1024 * 1024
_MAX_PLANETARY_RESOURCE_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_PLANETARY_RESOURCE_FILES = 64
_MAX_TREATMENT_ROWS = 100_000
_MAX_APSIS_SUBSTEPS = 100_000
_MAX_SGP4_TLE_LINE_LENGTH = 256
_MAX_SGP4_OBSERVATION_DURATION_S = 7 * 24 * 60 * 60.0
_MAX_SGP4_OBSERVATION_SAMPLES = 512

PLANETARY_CATALOG_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "catalog": {"type": "object"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("status", "catalog", "hidden_truth_visible", "non_claims"),
)
FORCE_SAMPLE_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "sample": {"type": "object"},
        "source_config_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("status", "sample", "source_config_sha256", "hidden_truth_visible", "non_claims"),
)
OBSERVATION_COMPARISON_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "comparison": {"type": "object"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("status", "comparison", "hidden_truth_visible", "non_claims"),
)
LAMBERT_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "solution": {"type": "object"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("status", "solution", "hidden_truth_visible", "non_claims"),
)
PLANETARY_CONFIG_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "config": {"type": "object"},
        "source_config_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("status", "config", "source_config_sha256", "hidden_truth_visible", "non_claims"),
)
PLANETARY_APSIS_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "event_found": {"type": "boolean"},
        "sample": {"type": ["object", "null"]},
        "source_config_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "event_found", "sample", "source_config_sha256",
        "hidden_truth_visible", "non_claims",
    ),
)
SGP4_OBSERVATION_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "packet": {"type": "object"},
        "sample_count": {
            "type": "integer",
            "minimum": 2,
            "maximum": _MAX_SGP4_OBSERVATION_SAMPLES,
        },
        "summary": {"type": "object"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "packet", "sample_count", "summary",
        "hidden_truth_visible", "non_claims",
    ),
)


SCIENCE_TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[0],
        title="Inspect bundled planetary model profiles",
        description=(
            "List bundled planetary gravity, rotation, force-model, and native-support profiles "
            "without authoring or executing a scenario."
        ),
        risk_class="R0_read",
        oel_api="sim.dynamics.planetary.preparation.planetary_model_catalog",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("planetary_model_metadata",),
        writes=False,
        input_schema=object_schema(handling_properties({}), required=("handling",)),
        result_schema=PLANETARY_CATALOG_RESULT_SCHEMA,
        limits={"read_only": True, "bundled_profiles_only": True},
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[1],
        title="Sample planetary force components",
        description=(
            "Evaluate one validated planetary ONP object's total and named force components at a bounded "
            "epoch and state in J2000 or RTN coordinates."
        ),
        risk_class="R0_read",
        oel_api="sim.api.sample_planetary_forces",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("scenario_config", "planetary_force_sample"),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "config_path": _PATH,
                    "object_id": {"type": "string", "minLength": 1, "maxLength": 160},
                    "frame": {"type": "string", "enum": ["J2000", "RTN"], "default": "J2000"},
                    "t_s": {"type": "number", "minimum": 0.0, "maximum": 31_536_000.0, "default": 0.0},
                    "state_j2000": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 6, "maxItems": 6, "default": None},
                }
            ),
            required=("config_path", "object_id", "handling"),
        ),
        result_schema=FORCE_SAMPLE_RESULT_SCHEMA,
        limits={
            "max_config_bytes": 2_000_000,
            "max_planetary_resource_bytes": _MAX_PLANETARY_RESOURCE_TOTAL_BYTES,
            "max_planetary_resource_files": _MAX_PLANETARY_RESOURCE_FILES,
            "read_only": True,
            "plugin_imports": False,
        },
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[2],
        title="Compare observation treatments",
        description=(
            "Compare two bounded OEL observation-treatment manifests by stable observation identity, "
            "partition, uncertainty, weights, and catalog corrections."
        ),
        risk_class="R0_read",
        oel_api="sim.review.observation_comparison.compare_observations",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("observation_treatment", "comparison_evidence"),
        writes=False,
        input_schema=object_schema(
            handling_properties({"left_path": _PATH, "right_path": _PATH}),
            required=("left_path", "right_path", "handling"),
        ),
        result_schema=OBSERVATION_COMPARISON_RESULT_SCHEMA,
        limits={"max_manifest_bytes": MAX_MANIFEST_BYTES, "max_observations": _MAX_TREATMENT_ROWS, "read_only": True},
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[3],
        title="Solve a bounded Lambert transfer",
        description=(
            "Compute zero- or positive-revolution two-body Lambert branches with the deterministic OEL "
            "solver. Positive revolutions enumerate both elliptic branches when feasible."
        ),
        risk_class="R0_read",
        oel_api="sim.dynamics.orbit.solve_lambert_universal_variable/solve_multi_revolution_lambert",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("lambert_problem", "lambert_solution"),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "r1_km": _VECTOR3,
                    "r2_km": _VECTOR3,
                    "time_of_flight_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 31_536_000.0},
                    "mu_km3_s2": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0e12},
                    "short_way": {"type": "boolean", "default": True},
                    "revolutions": {"type": "integer", "minimum": 0, "maximum": 20, "default": 0},
                    "max_iterations": {"type": "integer", "minimum": 1, "maximum": 512, "default": 100},
                    "tolerance_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 10.0},
                    "backend": {"type": "string", "enum": ["python", "rust"], "default": "rust"},
                }
            ),
            required=("r1_km", "r2_km", "time_of_flight_s", "handling"),
        ),
        result_schema=LAMBERT_RESULT_SCHEMA,
        limits={"max_revolutions": 20, "max_iterations": 512, "read_only": True},
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[4],
        title="Inspect a validated planetary configuration",
        description=(
            "Read and validate one bounded planetary scenario, then return its public model, frame, "
            "epoch, and force-selection summary without running a trajectory."
        ),
        risk_class="R0_read",
        oel_api="sim.config.scenario.loader.load_simulation_yaml_bytes",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("scenario_config", "planetary_frame_metadata"),
        writes=False,
        input_schema=object_schema(
            handling_properties({"config_path": _PATH}),
            required=("config_path", "handling"),
        ),
        result_schema=PLANETARY_CONFIG_RESULT_SCHEMA,
        limits={
            "max_config_bytes": 2_000_000,
            "max_planetary_resource_bytes": _MAX_PLANETARY_RESOURCE_TOTAL_BYTES,
            "max_planetary_resource_files": _MAX_PLANETARY_RESOURCE_FILES,
            "read_only": True,
            "plugin_imports": False,
        },
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[5],
        title="Sample a planetary periapse or apoapse",
        description=(
            "Refine one isolated radial-speed crossing on a validated passive planetary trajectory "
            "within a bounded elapsed-time bracket."
        ),
        risk_class="R0_read",
        oel_api="sim.dynamics.planetary.runtime.PlanetaryDynamics.sample_apsis",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("scenario_config", "planetary_apsis_sample"),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "config_path": _PATH,
                    "object_id": {"type": "string", "minLength": 1, "maxLength": 160},
                    "bracket_s": _VECTOR2,
                    "kind": {"type": "string", "enum": ["periapse", "apoapse"]},
                    "nominal_time_s": {"type": ["number", "null"], "default": None},
                    "time_tolerance_s": {
                        "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0,
                        "default": 1.0e-6,
                    },
                    "radial_noise_floor_km_s": {
                        "type": "number", "minimum": 0.0, "maximum": 1.0,
                        "default": 1.0e-12,
                    },
                }
            ),
            required=("config_path", "object_id", "bracket_s", "kind", "handling"),
        ),
        result_schema=PLANETARY_APSIS_RESULT_SCHEMA,
        limits={
            "max_config_bytes": 2_000_000,
            "max_planetary_resource_bytes": _MAX_PLANETARY_RESOURCE_TOTAL_BYTES,
            "max_planetary_resource_files": _MAX_PLANETARY_RESOURCE_FILES,
            "max_bracket_width_s": 86_400.0,
            "max_bisection_iterations": 64,
            "read_only": True,
            "plugin_imports": False,
        },
    ),
    ToolContract(
        tool_id=SCIENCE_TOOL_IDS[6],
        title="Sample SGP4 TLE observation treatments",
        description=(
            "Sample a caller-supplied TLE with OEL's public SGP4 provider and return a bounded, "
            "normalized ECI observation packet for offline screening or estimation preparation."
        ),
        risk_class="R0_read",
        oel_api="sim.sample_sgp4_observations_from_tle",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("observation_packet", "measurement_screening"),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "object_id": {"type": "string", "minLength": 1, "maxLength": 160},
                    "line1": {"type": "string", "minLength": 1, "maxLength": _MAX_SGP4_TLE_LINE_LENGTH},
                    "line2": {"type": "string", "minLength": 1, "maxLength": _MAX_SGP4_TLE_LINE_LENGTH},
                    "duration_s": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": _MAX_SGP4_OBSERVATION_DURATION_S,
                    },
                    "dt_s": {"type": "number", "exclusiveMinimum": 0.0},
                    "mass_kg": {
                        "type": "number", "exclusiveMinimum": 0.0,
                        "maximum": 1.0e6, "default": 1.0,
                    },
                    "start_jd_utc": {"type": ["number", "null"], "default": None},
                    "source_label": {"type": "string", "minLength": 1, "maxLength": 200, "default": "sgp4_tle"},
                    "position_sigma_km": {
                        "type": ["number", "null"], "exclusiveMinimum": 0.0,
                        "maximum": 1.0e6, "default": None,
                    },
                    "velocity_sigma_km_s": {
                        "type": ["number", "null"], "exclusiveMinimum": 0.0,
                        "maximum": 1.0e6, "default": None,
                    },
                    "include_velocity": {"type": "boolean", "default": True},
                    "require_checksum": {"type": "boolean", "default": False},
                    "output_frame": {"type": "string", "enum": ["eci"], "default": "eci"},
                    "frame_transform": {
                        "type": ["string", "null"],
                        "enum": [None, "teme_as_eci", "teme_to_eci_iau80"],
                        "default": None,
                    },
                }
            ),
            required=(
                "object_id", "line1", "line2", "duration_s", "dt_s", "handling",
            ),
        ),
        result_schema=SGP4_OBSERVATION_RESULT_SCHEMA,
        limits={
            "max_tle_line_length": _MAX_SGP4_TLE_LINE_LENGTH,
            "max_duration_s": _MAX_SGP4_OBSERVATION_DURATION_S,
            "max_samples": _MAX_SGP4_OBSERVATION_SAMPLES,
            "output_frame": "eci",
            "read_only": True,
            "network": False,
            "plugin_imports": False,
        },
    ),
)


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _finite_vector(value: Any, name: str, size: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must contain exactly {size} finite values.")
    result = [_finite(item, name) for item in value]
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain exactly {size} finite values.")
    return result


def _load_treatment(handler: Any, path_value: str) -> dict[str, Any]:
    source, payload = handler.path_policy.read_authorized_bytes(
        path_value, maximum=MAX_MANIFEST_BYTES
    )
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Observation treatment manifest is not valid UTF-8 JSON: {source}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Observation treatment manifest must be a JSON object.")
    # The public comparator supports residual CSV references.  Resolve every
    # referenced file through the same MCP read policy before handing the
    # normalized inline observations to the deterministic comparator.
    residual_files = manifest.get("residual_csv")
    if residual_files is not None:
        if "observations" in manifest or not isinstance(residual_files, list) or not residual_files:
            raise ValueError("Select observations or a non-empty residual_csv list once.")
        rows: list[dict[str, Any]] = []
        for item in residual_files:
            if not isinstance(item, str) or not item.strip() or Path(item).is_absolute():
                raise ValueError("residual_csv entries must be relative workspace paths.")
            candidate = source.parent / item
            _, csv_payload = handler.path_policy.read_authorized_bytes(
                candidate, maximum=MAX_MANIFEST_BYTES
            )
            try:
                stream = io.StringIO(csv_payload.decode("utf-8"), newline="")
                for row in iter_residual_observations(stream):
                    if len(rows) >= _MAX_TREATMENT_ROWS:
                        raise ValueError(f"Observation treatment comparison is limited to {_MAX_TREATMENT_ROWS:,} rows.")
                    rows.append(row)
            except UnicodeDecodeError as exc:
                raise ValueError(f"Residual CSV is not valid UTF-8: {candidate}") from exc
        manifest = dict(manifest)
        manifest.pop("residual_csv", None)
        manifest["observations"] = rows
        manifest.setdefault("complete_partitions", sorted({row["partition"] for row in rows}))
    return manifest


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@contextmanager
def _snapshot_planetary_config(
    payload: bytes,
    *,
    policy: Any,
    source_path: Path,
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Bind config-referenced planetary resources to the authorized bytes.

    The public planetary preparation API still consumes resource pathnames and
    its lower-level readers reopen those pathnames, including during scenario
    validation.  An MCP path grant is descriptor-bound, so authorizing a config
    and then passing its original resource path would reintroduce a
    time-of-check/time-of-use window.  Parse the YAML mapping, read every
    supported planetary resource through the bounded policy, copy the exact
    bytes into a private temporary directory, and let validation and the engine
    consume only those stable snapshots.

    This is deliberately limited to resource paths owned by planetary and
    additional-gravity configuration.  It does not make arbitrary config paths
    executable or broaden the MCP read roots.
    """

    from sim.config.scenario.loader import _parse_yaml_mapping

    raw = _parse_yaml_mapping(payload, source_path)
    simulator = raw.get("simulator")
    if not isinstance(simulator, Mapping):
        raise ValueError("Simulation YAML simulator section must be a mapping.")
    planetary = deepcopy(simulator.get("planetary") or {})
    additional_gravity = deepcopy(simulator.get("additional_gravity"))
    if not isinstance(planetary, Mapping):
        raise ValueError("Simulation YAML simulator.planetary section must be a mapping.")

    with tempfile.TemporaryDirectory(prefix="oel-mcp-planetary-") as directory:
        snapshot_root = Path(directory).resolve()
        resource_root = snapshot_root / "resources"
        resource_root.mkdir()
        snapshots: dict[str, Path] = {}
        snapshot_index = 0
        snapshot_bytes = 0

        def snapshot_mapping(node: Any, owner: str) -> None:
            nonlocal snapshot_bytes, snapshot_index
            if isinstance(node, Mapping):
                for key, value in list(node.items()):
                    key_text = str(key)
                    if key_text in _PLANETARY_RESOURCE_PATH_KEYS and value not in (None, ""):
                        if not isinstance(value, (str, Path)):
                            raise ValueError(f"{owner}.{key_text} must be a path string.")
                        logical, payload = policy.read_input_bytes(
                            value,
                            purpose=f"{owner}.{key_text}",
                            base_dir=source_path.parent,
                            max_bytes=_MAX_PLANETARY_RESOURCE_BYTES,
                        )
                        cache_key = str(logical)
                        snapshot = snapshots.get(cache_key)
                        if snapshot is None:
                            if snapshot_index >= _MAX_PLANETARY_RESOURCE_FILES:
                                raise ValueError("Planetary resource count exceeds the bounded MCP limit.")
                            if snapshot_bytes + len(payload) > _MAX_PLANETARY_RESOURCE_TOTAL_BYTES:
                                raise ValueError("Planetary resource bytes exceed the bounded MCP limit.")
                            name = Path(logical).name or "resource"
                            snapshot = resource_root / f"{snapshot_index:04d}-{name}"
                            snapshot_index += 1
                            snapshot_bytes += len(payload)
                            snapshot.write_bytes(payload)
                            snapshots[cache_key] = snapshot
                        node[key] = str(snapshot)
                        continue
                    snapshot_mapping(value, f"{owner}.{key_text}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    snapshot_mapping(value, f"{owner}[{index}]")

        snapshot_mapping(planetary, "simulator.planetary")
        snapshot_mapping(additional_gravity, "simulator.additional_gravity")
        snapshot_simulator = dict(simulator)
        snapshot_simulator["planetary"] = planetary
        snapshot_simulator["additional_gravity"] = additional_gravity
        snapshot_raw = dict(raw)
        snapshot_raw["simulator"] = snapshot_simulator
        # The parser performs a second descriptor-bound check on normalized
        # absolute resource paths.  Grant it only this private snapshot root;
        # the caller's original MCP roots remain unchanged.
        snapshot_policy = replace(
            policy,
            read_roots=(*policy.read_roots, snapshot_root),
        )
        yield snapshot_raw, snapshot_policy


def _public_config_value(value: Any, *, key: str | None = None) -> Any:
    """Return validated config metadata without disclosing local pathnames."""

    if key in _PLANETARY_RESOURCE_PATH_KEYS:
        return {"configured": value not in (None, "")}
    if isinstance(value, Mapping):
        return {
            str(name): _public_config_value(item, key=str(name))
            for name, item in value.items()
            if str(name) not in {"source_path", "output_dir"}
        }
    if isinstance(value, list):
        return [_public_config_value(item) for item in value]
    return _json_safe(value)


def _planetary_config_summary(config: Any) -> dict[str, Any]:
    simulator = config.simulator
    planetary = simulator.planetary or {}
    body_id = str(simulator.central_body).upper()
    frame_ids: dict[str, str | None] = {}
    for role in ("gravity_frame", "atmosphere_frame"):
        selection = planetary.get(role, {})
        model = str(selection.get("model", "")) if isinstance(selection, Mapping) else ""
        if model == "resource":
            from sim.dynamics.planetary.resources import read_json

            _, definition = read_json(selection["data_path"], selection.get("sha256"))
            frame_ids[role] = str(definition.get("frame_id"))
        elif model:
            frame_ids[role] = f"{model.upper()}_{body_id}"
        else:
            frame_ids[role] = None
    return {
        "schema_version": str(config.schema_version),
        "scenario_name": str(config.scenario_name),
        "central_body": str(simulator.central_body),
        "initial_jd_utc": _json_safe(simulator.initial_jd_utc),
        "duration_s": float(simulator.duration_s),
        "state_frame": "J2000",
        "force_sampling_frames": ["J2000", "RTN"],
        "frame_ids": frame_ids,
        "objects": sorted(
            str(object_id)
            for object_id, section in dict(config.objects or {}).items()
            if bool(section.enabled)
        ),
        "planetary": _public_config_value(planetary),
        "additional_gravity": _public_config_value(simulator.additional_gravity),
    }


def _check_apsis_sampling_budget(
    simulator: Any, object_id: str, start_s: float, end_s: float, tolerance_s: float
) -> None:
    """Bound configured substeps, separately from adaptive solver internals."""
    ratio = (end_s - start_s) / tolerance_s
    if ratio > 2**64:
        raise ValueError("apsis bracket exceeds the bisection iteration budget")
    iterations = math.ceil(math.log2(max(1.0, ratio)))
    orbit = simulator.dynamics.get("orbit", {})
    attitude = simulator.dynamics.get("attitude", {})
    burns = simulator.planetary.get("propulsion", {}).get(object_id, {}).get("burns", [])
    boundaries = {burn[key] for burn in burns for key in ("start_s", "end_s")}

    def steps(duration: float, substep: float | str | None) -> int:
        if substep is None:
            return 1
        count = duration / float(substep)
        if count > _MAX_APSIS_SUBSTEPS:
            raise ValueError("Configured substeps and bracket_s exceed the bounded sampling budget")
        return max(1, math.ceil(count))

    def trial_cost(t: float) -> int:
        if t == 0.0:
            return 0  # The checkpoint itself is returned without propagation.
        orbit_steps = steps(t, orbit.get("orbit_substep_s"))
        # Each interior burn edge can add a partial orbit step.
        orbit_steps += sum(0.0 < edge < t for edge in boundaries)
        if not attitude.get("enabled", False):
            return orbit_steps
        attitude_steps = steps(t, attitude.get("attitude_substep_s"))
        if any(attitude.get("disturbance_torques", {}).values()):
            # Validated attitude steps never exceed the orbit substep.
            # Each coupled step propagates the orbit in two halves.
            orbit_steps = 2 * attitude_steps
        return attitude_steps + orbit_steps

    # Every trial restarts at t=0. Charge both endpoints and bound each
    # refinement and final sample (including right-end replay) by the end.
    # Allow one extra halving for floating-point midpoint rounding.
    trials_after_start = 2 + iterations + int(iterations > 0)
    if trial_cost(start_s) + trials_after_start * trial_cost(end_s) > _MAX_APSIS_SUBSTEPS:
        raise ValueError("Configured substeps and bracket_s exceed the bounded sampling budget")


def _serialize_apsis_sample(event: Any) -> dict[str, Any] | None:
    if event is None:
        return None
    state = event.state
    return {
        "kind": str(event.kind),
        "event_time_s": float(event.event_time_s),
        "nominal_time_s": None if event.nominal_time_s is None else float(event.nominal_time_s),
        "timing_residual_s": (
            None if event.timing_residual_s is None else float(event.timing_residual_s)
        ),
        "root_bracket_s": [float(value) for value in event.root_bracket_s],
        "frame": "J2000",
        "state": {
            "t_s": float(state.t_s),
            "position_j2000_km": _json_safe(state.position_eci_km),
            "velocity_j2000_km_s": _json_safe(state.velocity_eci_km_s),
            "attitude_quat_bn": _json_safe(state.attitude_quat_bn),
            "angular_rate_body_rad_s": _json_safe(state.angular_rate_body_rad_s),
            "mass_kg": float(state.mass_kg),
            "resource_state": _json_safe(state.resource_state),
        },
    }


class ScienceMCPHandlers:
    """Mixin-style dispatch for the small public science operations."""

    def _call_science_tool(
        self,
        contract: ToolContract,
        arguments: dict[str, Any],
        *,
        cancel_event: Any = None,
        progress: Any = None,
    ) -> dict[str, Any] | None:
        check_cancelled = cancellation_callback(cancel_event)
        check_cancelled()
        operation = {
            SCIENCE_TOOL_IDS[0]: ScienceMCPHandlers._inspect_planetary_models,
            SCIENCE_TOOL_IDS[1]: ScienceMCPHandlers._sample_planetary_forces,
            SCIENCE_TOOL_IDS[2]: ScienceMCPHandlers._compare_observation_treatments,
            SCIENCE_TOOL_IDS[3]: ScienceMCPHandlers._solve_lambert,
            SCIENCE_TOOL_IDS[4]: ScienceMCPHandlers._inspect_planetary_config,
            SCIENCE_TOOL_IDS[5]: ScienceMCPHandlers._sample_planetary_apsis,
            SCIENCE_TOOL_IDS[6]: ScienceMCPHandlers._sample_sgp4_observation_treatments,
        }.get(contract.tool_id)
        if operation is None:
            return None
        result = operation(self, contract, arguments)
        check_cancelled()
        return result

    def _inspect_planetary_models(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.dynamics.planetary.preparation import planetary_model_catalog

            return {
                "status": "completed",
                "catalog": _json_safe(planetary_model_catalog()),
                "hidden_truth_visible": False,
                "non_claims": [
                    "The catalog describes bundled profiles and native support; it does not validate a custom scenario.",
                    "Native support metadata is not current qualification evidence.",
                ],
            }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
        )

    def _sample_planetary_forces(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.config.scenario.loader import scenario_config_from_dict
            from sim.dynamics.planetary.sampling import sample_planetary_forces
            from sim.security.sealed_mode import validate_sealed_mode

            source, payload = self.path_policy.read_authorized_bytes(
                arguments["config_path"], maximum=2_000_000
            )
            policy = bounded_config_path_policy(config_path=source, path_policy=self.path_policy)
            with _snapshot_planetary_config(
                payload,
                policy=policy,
                source_path=source,
            ) as (snapshot_raw, snapshot_policy):
                config = scenario_config_from_dict(
                    snapshot_raw, source_path=source, path_policy=snapshot_policy
                )
                sealed_errors = validate_sealed_mode(config)
                if sealed_errors:
                    raise ValueError("MCP sealed policy rejected the scenario: " + "; ".join(sealed_errors))
                sample = sample_planetary_forces(
                    config,
                    str(arguments["object_id"]),
                    t_s=float(arguments.get("t_s", 0.0)),
                    state_j2000=arguments.get("state_j2000"),
                    frame=str(arguments.get("frame", "J2000")),
                )
            return {
                "status": "completed",
                "sample": _json_safe(sample),
                "source_config_sha256": hashlib.sha256(payload).hexdigest(),
                "hidden_truth_visible": False,
                "non_claims": [
                    "This is a single-stage force sample from the validated scenario model.",
                    "It does not propagate the state or establish material or flight qualification.",
                ],
            }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
        )

    def _inspect_planetary_config(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.config.scenario.loader import scenario_config_from_dict
            from sim.security.sealed_mode import validate_sealed_mode

            source, payload = self.path_policy.read_authorized_bytes(
                arguments["config_path"], maximum=2_000_000
            )
            policy = bounded_config_path_policy(config_path=source, path_policy=self.path_policy)
            with _snapshot_planetary_config(
                payload,
                policy=policy,
                source_path=source,
            ) as (snapshot_raw, snapshot_policy):
                config = scenario_config_from_dict(
                    snapshot_raw, source_path=source, path_policy=snapshot_policy
                )
                sealed_errors = validate_sealed_mode(config)
                if sealed_errors:
                    raise ValueError("MCP sealed policy rejected the scenario: " + "; ".join(sealed_errors))
                if str(config.simulator.central_body).lower() == "earth":
                    raise ValueError("inspect_planetary_config requires a non-Earth planetary scenario")
                return {
                    "status": "completed",
                    "config": _planetary_config_summary(config),
                    "source_config_sha256": hashlib.sha256(payload).hexdigest(),
                    "hidden_truth_visible": False,
                    "non_claims": [
                        "The summary reports validated declarations and does not propagate or execute a trajectory.",
                        "Custom resource paths are represented only by presence; their contents are not included.",
                    ],
                }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
        )

    def _sample_planetary_apsis(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.config.scenario.loader import scenario_config_from_dict
            from sim.dynamics.planetary.runtime import create_runtime
            from sim.dynamics.planetary.sampling import enabled_planetary_object
            from sim.security.sealed_mode import validate_sealed_mode

            source, payload = self.path_policy.read_authorized_bytes(
                arguments["config_path"], maximum=2_000_000
            )
            policy = bounded_config_path_policy(config_path=source, path_policy=self.path_policy)
            with _snapshot_planetary_config(
                payload,
                policy=policy,
                source_path=source,
            ) as (snapshot_raw, snapshot_policy):
                config = scenario_config_from_dict(
                    snapshot_raw, source_path=source, path_policy=snapshot_policy
                )
                sealed_errors = validate_sealed_mode(config)
                if sealed_errors:
                    raise ValueError("MCP sealed policy rejected the scenario: " + "; ".join(sealed_errors))
                if str(config.simulator.central_body).lower() == "earth":
                    raise ValueError("sample_planetary_apsis requires a non-Earth planetary scenario")
                object_id = str(arguments["object_id"])
                obj = enabled_planetary_object(config, object_id)

                bracket = _finite_vector(arguments["bracket_s"], "bracket_s", 2)
                start_s, end_s = bracket
                duration_s = float(config.simulator.duration_s)
                if not 0.0 <= start_s < end_s <= duration_s:
                    raise ValueError("bracket_s must be increasing and lie within the configured duration")
                width_s = end_s - start_s
                if width_s > 86_400.0:
                    raise ValueError("bracket_s may span at most one day")
                time_tolerance_s = _finite(
                    arguments.get("time_tolerance_s", 1.0e-6), "time_tolerance_s"
                )
                if not 0.0 < time_tolerance_s <= 1.0:
                    raise ValueError("time_tolerance_s must be in (0, 1] seconds")
                _check_apsis_sampling_budget(config.simulator, object_id, start_s, end_s, time_tolerance_s)
                nominal_time_s = arguments.get("nominal_time_s")
                if nominal_time_s is not None:
                    nominal_time_s = _finite(nominal_time_s, "nominal_time_s")
                    if not start_s <= nominal_time_s <= end_s:
                        raise ValueError("nominal_time_s must lie inside bracket_s")
                radial_noise_floor = _finite(
                    arguments.get("radial_noise_floor_km_s", 1.0e-12),
                    "radial_noise_floor_km_s",
                )
                if not 0.0 <= radial_noise_floor <= 1.0:
                    raise ValueError("radial_noise_floor_km_s must be in [0, 1] km/s")

                runtime = create_runtime(
                    object_id,
                    obj,
                    config,
                )
                event = runtime.dynamics.sample_apsis(
                    runtime.truth,
                    (start_s, end_s),
                    kind=str(arguments["kind"]),
                    nominal_time_s=nominal_time_s,
                    time_tolerance_s=time_tolerance_s,
                    radial_noise_floor_km_s=radial_noise_floor,
                )
                sample = _serialize_apsis_sample(event)
                return {
                    "status": "completed",
                    "event_found": event is not None,
                    "sample": sample,
                    "source_config_sha256": hashlib.sha256(payload).hexdigest(),
                    "hidden_truth_visible": False,
                    "non_claims": [
                        "The event is a numerical crossing on the configured passive trajectory, not a unique physical apsis guarantee.",
                        "The result does not establish force-model accuracy, mission feasibility, or flight qualification.",
                    ],
                }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda result: {
                "complete": True,
                "empty": not bool(result.get("event_found")),
                "truncated": False,
            },
        )

    def _compare_observation_treatments(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            left = _load_treatment(self, str(arguments["left_path"]))
            right = _load_treatment(self, str(arguments["right_path"]))
            comparison = compare_observations(left, right)
            return {
                "status": "completed",
                "comparison": _json_safe(comparison),
                "hidden_truth_visible": False,
                "non_claims": [
                    "The comparison reports declared treatment and identity differences only.",
                    "It does not refit an orbit or establish which treatment is physically correct.",
                ],
            }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
        )

    def _sample_sgp4_observation_treatments(
        self,
        contract: ToolContract,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            # Keep the TLE inline.  This surface deliberately does not accept
            # a filename or importable provider, so the public read policy is
            # not broadened by a measurement-sampling request.
            def text_argument(name: str, *, maximum: int) -> str:
                value = arguments.get(name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} must be a non-empty string.")
                if len(value) > maximum:
                    raise ValueError(f"{name} exceeds the bounded length limit.")
                return value

            object_id = text_argument("object_id", maximum=160)
            line1 = text_argument("line1", maximum=_MAX_SGP4_TLE_LINE_LENGTH)
            line2 = text_argument("line2", maximum=_MAX_SGP4_TLE_LINE_LENGTH)
            duration_s = _finite(arguments["duration_s"], "duration_s")
            dt_s = _finite(arguments["dt_s"], "dt_s")
            if duration_s <= 0.0 or duration_s > _MAX_SGP4_OBSERVATION_DURATION_S:
                raise ValueError("duration_s must be in (0, 604800] seconds.")
            if dt_s <= 0.0:
                raise ValueError("dt_s must be positive.")
            sample_intervals = duration_s / dt_s
            if (
                not math.isfinite(sample_intervals)
                or sample_intervals > _MAX_SGP4_OBSERVATION_SAMPLES - 1
            ):
                raise ValueError(
                    "duration_s and dt_s exceed the bounded SGP4 observation sample limit."
                )

            mass_kg = _finite(arguments.get("mass_kg", 1.0), "mass_kg")
            if mass_kg <= 0.0 or mass_kg > 1.0e6:
                raise ValueError("mass_kg must be in (0, 1e6] kg.")
            start_jd_utc = arguments.get("start_jd_utc")
            if start_jd_utc is not None:
                start_jd_utc = _finite(start_jd_utc, "start_jd_utc")
            source_label = text_argument("source_label", maximum=200) if "source_label" in arguments else "sgp4_tle"

            def optional_positive(name: str) -> float | None:
                value = arguments.get(name)
                if value is None:
                    return None
                result = _finite(value, name)
                if result <= 0.0 or result > 1.0e6:
                    raise ValueError(f"{name} must be in (0, 1e6].")
                return result

            position_sigma_km = optional_positive("position_sigma_km")
            velocity_sigma_km_s = optional_positive("velocity_sigma_km_s")
            include_velocity = arguments.get("include_velocity", True)
            require_checksum = arguments.get("require_checksum", False)
            if not isinstance(include_velocity, bool):
                raise ValueError("include_velocity must be a boolean.")
            if not isinstance(require_checksum, bool):
                raise ValueError("require_checksum must be a boolean.")
            output_frame = str(arguments.get("output_frame", "eci")).strip().lower()
            if output_frame != "eci":
                raise ValueError("output_frame must be 'eci'.")
            frame_transform = arguments.get("frame_transform")
            if frame_transform is not None:
                if not isinstance(frame_transform, str):
                    raise ValueError("frame_transform must be a supported string or null.")
                frame_transform = frame_transform.strip().lower()
                if frame_transform not in {"teme_as_eci", "teme_to_eci_iau80"}:
                    raise ValueError(
                        "frame_transform must be 'teme_as_eci' or 'teme_to_eci_iau80'."
                    )

            from sim import sample_sgp4_observations_from_tle

            packet = sample_sgp4_observations_from_tle(
                object_id=object_id,
                line1=line1,
                line2=line2,
                duration_s=duration_s,
                dt_s=dt_s,
                mass_kg=mass_kg,
                start_jd_utc=start_jd_utc,
                source_label=source_label,
                position_sigma_km=position_sigma_km,
                velocity_sigma_km_s=velocity_sigma_km_s,
                include_velocity=include_velocity,
                require_checksum=require_checksum,
                output_frame=output_frame,
                frame_transform=frame_transform,
            )
            packet_data = _json_safe(packet.to_dict())
            sample_count = len(packet.observations)
            return {
                "status": "completed",
                "packet": packet_data,
                "sample_count": sample_count,
                "summary": _json_safe(packet_data.get("summary", {})),
                "hidden_truth_visible": False,
                "non_claims": [
                    "The packet is an SGP4/TLE catalog-ephemeris screening input, not simulation truth.",
                    "It does not perform orbit determination, association, or maneuver attribution.",
                    "It does not establish operational readiness, safety, or flight qualification.",
                ],
            }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda result: {
                "complete": True,
                "empty": int(result.get("sample_count", 0)) == 0,
                "truncated": False,
            },
        )

    def _solve_lambert(self, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.dynamics.orbit import solve_lambert_universal_variable, solve_multi_revolution_lambert
            from sim.earth_reference import EARTH_MU_KM3_S2

            r1 = np.asarray(_finite_vector(arguments["r1_km"], "r1_km", 3), dtype=float)
            r2 = np.asarray(_finite_vector(arguments["r2_km"], "r2_km", 3), dtype=float)
            tof = _finite(arguments["time_of_flight_s"], "time_of_flight_s")
            mu = _finite(arguments.get("mu_km3_s2", EARTH_MU_KM3_S2), "mu_km3_s2")
            short_way = arguments.get("short_way", True)
            revolutions = int(arguments.get("revolutions", 0))
            if not 0 <= revolutions <= 20:
                raise ValueError("revolutions must be between 0 and 20.")
            max_iterations = int(arguments.get("max_iterations", 100))
            if not 1 <= max_iterations <= 512:
                raise ValueError("max_iterations must be between 1 and 512.")
            if tof > 31_536_000.0:
                raise ValueError("time_of_flight_s is limited to one year.")
            if mu > 1.0e12:
                raise ValueError("mu_km3_s2 exceeds the bounded science limit.")
            if not isinstance(short_way, (bool, np.bool_)):
                raise ValueError("short_way must be a boolean.")
            tolerance = _finite(arguments.get("tolerance_s", 1.0e-7), "tolerance_s")
            if tolerance > 10.0:
                raise ValueError("tolerance_s must not exceed 10 seconds.")
            if revolutions == 0:
                result = solve_lambert_universal_variable(
                    r1,
                    r2,
                    tof,
                    mu_km3_s2=mu,
                    short_way=short_way,
                    revolutions=0,
                    max_iterations=max_iterations,
                    tolerance_s=tolerance,
                    backend=str(arguments.get("backend", "rust")),
                )
                solution = {
                    "minimum_time_s": None,
                    "branches": [_json_safe(result.__dict__)],
                }
            else:
                result = solve_multi_revolution_lambert(
                    r1,
                    r2,
                    tof,
                    revolutions=revolutions,
                    mu_km3_s2=mu,
                    short_way=short_way,
                    tolerance_s=tolerance,
                    backend=str(arguments.get("backend", "rust")),
                )
                solution = {
                    "minimum_time_s": float(result.minimum_time_s),
                    "branches": [_json_safe(branch.__dict__) for branch in result.branches],
                }
            return {
                "status": "completed",
                "solution": solution,
                "hidden_truth_visible": False,
                "non_claims": [
                    "Lambert is a two-body boundary-value solution and does not model perturbations or finite burns.",
                    "A converged branch is a mathematical transfer candidate, not a mission feasibility or safety determination.",
                ],
            }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            outcome_status=lambda _result: "completed",
            evidence=lambda result: {
                "complete": True,
                "empty": not bool(dict(result.get("solution", {}) or {}).get("branches")),
                "truncated": False,
            },
        )


CONTRACTS = SCIENCE_TOOL_CONTRACTS


def dispatch(self, contract, arguments, *, cancel_event=None, progress=None):
    """Dispatch one registered science contract through the host handler."""

    return ScienceMCPHandlers._call_science_tool(
        self,
        contract,
        arguments,
        cancel_event=cancel_event,
        progress=progress,
    )


__all__ = [
    "SCIENCE_TOOL_IDS",
    "SCIENCE_TOOL_CONTRACTS",
    "CONTRACTS",
    "ScienceMCPHandlers",
    "dispatch",
]
