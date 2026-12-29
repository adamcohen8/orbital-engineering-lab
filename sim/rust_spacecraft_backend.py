"""Rust kernels for spacecraft mesh geometry and resources.

The adapter deliberately keeps Python responsible for file intake, scenario
validation, environment resolution, geometry-profile lookup and serialized
resource dictionaries.  Rust is selected explicitly and receives only finite,
already-normalized numerical arrays.
"""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from sim.dynamics.orbit.environment import EARTH_RADIUS_KM


def _extension():
    try:
        return import_module("oel_rust_orbit")
    except ImportError as exc:  # pragma: no cover - exercised without wheel
        raise RuntimeError(
            "Rust spacecraft backend requested but oel_rust_orbit is unavailable; "
            "install the compatible Rust orbit wheel first"
        ) from exc


def _pack_f64(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes(order="C")


def _unpack_f64(values: bytes) -> np.ndarray:
    return np.frombuffer(values, dtype="<f8").copy()


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def facet_projected_geometry(
    triangles_body_m: Any,
    directions_body: Any,
    normals_body: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return projected area and center of pressure for every direction."""

    triangles = np.asarray(triangles_body_m, dtype=np.float64)
    directions = np.asarray(directions_body, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("triangles_body_m must be a nonempty Nx3x3 array")
    if len(triangles) > 100_000:
        raise ValueError("triangles_body_m must contain at most 100000 triangles")
    if directions.ndim != 2 or directions.shape[1] != 3 or len(directions) == 0:
        raise ValueError("directions_body must be a nonempty Nx3 array")
    if not np.all(np.isfinite(triangles)) or not np.all(np.isfinite(directions)):
        raise ValueError("triangles_body_m and directions_body must be finite")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("directions_body must contain nonzero vectors")
    if normals_body is None:
        normals = np.empty(0, dtype=np.float64)
    else:
        normals = np.asarray(normals_body, dtype=np.float64)
        if normals.shape != (len(triangles), 3) or not np.all(np.isfinite(normals)):
            raise ValueError("normals_body must be finite with shape (triangle_count, 3)")
    extension = _extension()
    function = getattr(extension, "spacecraft_facet_projected_batch", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide spacecraft facet kernels")
    byte_function = getattr(extension, "spacecraft_facet_projected_batch_bytes", None)
    if byte_function is not None:
        values = _unpack_f64(byte_function(_pack_f64(triangles), _pack_f64(normals), _pack_f64(directions)))
    else:
        flat = function(triangles.reshape(-1).tolist(), normals.reshape(-1).tolist(), directions.reshape(-1).tolist())
        values = np.asarray(flat, dtype=np.float64)
    if values.shape != (len(directions) * 4,) or not np.all(np.isfinite(values)):
        raise RuntimeError("Rust spacecraft facet kernel returned an invalid result")
    return values[::4].copy(), values.reshape(len(directions), 4)[:, 1:].copy()


def silhouette_batch(triangles_body_m: Any, directions_body: Any, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate occlusion-aware raster silhouettes for a direction batch."""

    triangles = np.asarray(triangles_body_m, dtype=np.float64)
    directions = np.asarray(directions_body, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("triangles_body_m must be a nonempty Nx3x3 array")
    if len(triangles) > 100_000:
        raise ValueError("triangles_body_m must contain at most 100000 triangles")
    if directions.ndim != 2 or directions.shape[1] != 3 or len(directions) == 0:
        raise ValueError("directions_body must be a nonempty Nx3 array")
    if not 16 <= int(resolution) <= 1024:
        raise ValueError("raster resolution must be 16..1024")
    if not np.all(np.isfinite(triangles)) or not np.all(np.isfinite(directions)):
        raise ValueError("triangles_body_m and directions_body must be finite")
    extension = _extension()
    function = getattr(extension, "spacecraft_silhouette_batch", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide spacecraft silhouette kernels")
    byte_function = getattr(extension, "spacecraft_silhouette_batch_bytes", None)
    if byte_function is not None:
        values = _unpack_f64(byte_function(_pack_f64(triangles), _pack_f64(directions), int(resolution)))
    else:
        flat = function(triangles.reshape(-1).tolist(), directions.reshape(-1).tolist(), int(resolution))
        values = np.asarray(flat, dtype=np.float64)
    if values.shape != (len(directions) * 4,) or not np.all(np.isfinite(values)):
        raise RuntimeError("Rust spacecraft silhouette kernel returned an invalid result")
    return values[::4].copy(), values.reshape(len(directions), 4)[:, 1:].copy()


def earth_radiation(position: Any, sun_position: Any, order: int):
    """Run the Rust apparent-disk Earth-radiation quadrature."""

    position_array = _finite_array(position, (3,), "position")
    sun_array = _finite_array(sun_position, (3,), "sun_position")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or not 4 <= order <= 64:
        raise ValueError("Earth-radiation quadrature order must be an integer in [4, 64]")
    if float(np.linalg.norm(position_array)) <= EARTH_RADIUS_KM:
        raise ValueError("spacecraft resources require position above the Earth surface")
    extension = _extension()
    function = getattr(extension, "resource_earth_radiation", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide resource kernels")
    byte_function = getattr(extension, "resource_earth_radiation_bytes", None)
    if byte_function is not None:
        raw = byte_function(position_array.tolist(), sun_array.tolist(), int(order))
        rays, weights, illumination = (_unpack_f64(value) for value in raw)
        rays = rays.reshape(-1, 3)
    else:
        rays, weights, illumination = function(position_array.tolist(), sun_array.tolist(), int(order))
        rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        weights = np.asarray(weights, dtype=np.float64)
        illumination = np.asarray(illumination, dtype=np.float64)
    if len(rays) != len(weights) or len(rays) != len(illumination):
        raise RuntimeError("Rust Earth-radiation kernel returned inconsistent lengths")
    if not np.all(np.isfinite(rays)) or not np.all(np.isfinite(weights)) or not np.all(np.isfinite(illumination)):
        raise RuntimeError("Rust Earth-radiation kernel returned non-finite values")
    return rays, weights, illumination


def thermal_network_step(
    previous: Any,
    incoming: Any,
    capacity: Any,
    laplacian: Any,
    emission: Any,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Advance a fixed-property thermal network through the native solver."""
    previous = np.asarray(previous, dtype=np.float64).reshape(-1)
    incoming = np.asarray(incoming, dtype=np.float64).reshape(-1)
    capacity = np.asarray(capacity, dtype=np.float64).reshape(-1)
    emission = np.asarray(emission, dtype=np.float64).reshape(-1)
    laplacian = np.asarray(laplacian, dtype=np.float64)
    n = len(previous)
    if n == 0 or incoming.size != n or capacity.size != n or emission.size != n:
        raise ValueError("thermal network vectors must have one value per node")
    # Batch the short vectors for one reduction. Keep the large matrix separate.
    if (
        laplacian.shape != (n, n)
        or not np.isfinite(np.concatenate((previous, incoming, capacity, emission))).all()
        or not np.isfinite(laplacian).all()
    ):
        raise ValueError("thermal network inputs must be finite with matching dimensions")
    extension = _extension()
    function = getattr(extension, "resource_thermal_network_bytes", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide thermal network kernels")
    # Arrays are already native float64. tobytes emits C order even for
    # strided matrices; only big-endian hosts need another conversion.
    pack = np.ndarray.tobytes if np.little_endian else _pack_f64
    raw = function(pack(previous), pack(incoming), pack(capacity), pack(laplacian), pack(emission), float(dt_s))
    values = _unpack_f64(raw)
    if values.shape != (4 * n + 1,) or not np.isfinite(values).all():
        raise RuntimeError("Rust thermal network kernel returned an invalid result")
    residual = float(values[-1])
    values = values[:-1].reshape(n, 4)
    return values[:, 0], values[:, 1], values[:, 2], values[:, 3], residual


def thermal_material_balance(
    previous: Any,
    temperature: Any,
    incoming: Any,
    capacity: Any,
    laplacian: Any,
    emission: Any,
    initial_capacity: Any,
    initial_laplacian: Any,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate a temperature-dependent thermal balance in Rust.

    Material interpolation and range checks stay with ``MaterialResponse``.
    This adapter sends the resulting per-probe capacity and conductance
    values to the native arithmetic owner. The returned tuple contains the
    root residual, conducted heat, radiated heat, stored heat, the initial
    Newton scaling slope, and the scalar balance used in resource evidence.
    """

    previous = np.asarray(previous, dtype=np.float64).reshape(-1)
    temperature = np.asarray(temperature, dtype=np.float64).reshape(-1)
    incoming = np.asarray(incoming, dtype=np.float64).reshape(-1)
    capacity = np.asarray(capacity, dtype=np.float64).reshape(-1)
    emission = np.asarray(emission, dtype=np.float64).reshape(-1)
    initial_capacity = np.asarray(initial_capacity, dtype=np.float64).reshape(-1)
    laplacian = np.asarray(laplacian, dtype=np.float64)
    initial_laplacian = np.asarray(initial_laplacian, dtype=np.float64)
    n = len(previous)
    vectors = (temperature, incoming, capacity, emission, initial_capacity)
    if n == 0 or any(array.shape != (n,) for array in vectors):
        raise ValueError("thermal material balance vectors must have one value per node")
    if laplacian.shape != (n, n) or initial_laplacian.shape != (n, n):
        raise ValueError("thermal material balance Laplacians must have shape (nodes, nodes)")
    if not all(np.isfinite(array).all() for array in (previous, *vectors, laplacian, initial_laplacian)):
        raise ValueError("thermal material balance inputs must be finite")
    if capacity.min() <= 0.0 or initial_capacity.min() <= 0.0 or emission.min() < 0.0:
        raise ValueError("thermal material balance capacities must be positive and emission nonnegative")
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("thermal material balance interval must be finite and positive")
    function = _material_balance_kernel()
    raw = function(
        _pack_f64(previous),
        _pack_f64(temperature),
        _pack_f64(incoming),
        _pack_f64(capacity),
        _pack_f64(laplacian.reshape(-1)),
        _pack_f64(emission),
        _pack_f64(initial_capacity),
        _pack_f64(initial_laplacian.reshape(-1)),
        float(dt_s),
    )
    return _material_balance_terms(raw, n)


def _material_balance_kernel():
    function = getattr(_extension(), "resource_thermal_balance_bytes", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide variable thermal balance kernels")
    return function


def _material_balance_terms(raw, n):
    values = _unpack_f64(raw)
    if values.shape != (5 * n + 1,) or not np.isfinite(values).all():
        raise RuntimeError("Rust variable thermal balance kernel returned an invalid result")
    vectors = values[:-1].reshape(5, n)
    return (*[row.copy() for row in vectors], float(values[-1]))


_MATERIAL_BALANCE = thermal_material_balance
_MATERIAL_PACK = _pack_f64


def _thermal_material_probes(previous, incoming, emission, initial_capacity, initial_laplacian, dt_s, *, private_matrix):
    """Evaluate the full initial balance and prepare repeat probes for this solve only."""
    balance = thermal_material_balance

    def full(temperature, capacity, laplacian, current_emission):
        return balance(
            previous, temperature, incoming, capacity, laplacian, current_emission,
            initial_capacity, initial_laplacian, dt_s,
        )

    if (
        not private_matrix
        or balance is not _MATERIAL_BALANCE
        or _pack_f64 is not _MATERIAL_PACK
        or not np.little_endian
        or type(dt_s) is not float
        or any(
            type(a) is not np.ndarray or a.dtype != np.float64
            for a in (previous, incoming, emission, initial_capacity, initial_laplacian)
        )
        or any(a.size != previous.size for a in (incoming, emission, initial_capacity))
        or initial_laplacian.shape != (previous.size, previous.size)
    ):
        return full(previous, initial_capacity, initial_laplacian, emission), full

    # Only the default private matrix can be retained without comparison.
    # Its only consumer before convergence is this adapter, which passes
    # immutable bytes to Rust. Recheck every caller-visible vector by value.
    n = previous.size
    shape = (n, n)
    matrix = initial_laplacian.tobytes()
    start = previous.tobytes()
    load = incoming.tobytes()
    radiative = emission.tobytes()
    heat = initial_capacity.tobytes()
    initial = full(previous, initial_capacity, initial_laplacian, emission)

    def matches(vector, packed):
        return (
            type(vector) is np.ndarray and vector.dtype == np.float64
            and vector.size == n and vector.tobytes() == packed
        )

    def evaluate(temperature, capacity, laplacian, current_emission):
        if (
            _pack_f64 is not _MATERIAL_PACK
            or type(temperature) is not np.ndarray or temperature.dtype != np.float64 or temperature.size != n
            or type(laplacian) is not np.ndarray or laplacian.dtype != np.float64 or laplacian.shape != shape
            or type(capacity) is not np.ndarray or capacity.dtype != np.float64 or capacity.size != n
            or not matches(current_emission, radiative)
            or not matches(previous, start)
            or not matches(incoming, load)
            or not matches(initial_capacity, heat)
            or not np.isfinite(temperature).all()
            or not np.isfinite(laplacian).all()
        ):
            return full(temperature, capacity, laplacian, current_emission)
        # Temperature-dependent heat capacities vary between probes. Only
        # the initial capacity (used for slope scaling) is fixed for a solve.
        current = capacity.tobytes()
        if current == heat:
            current = heat
        elif not np.isfinite(capacity).all() or capacity.min() <= 0.0:
            return full(temperature, capacity, laplacian, current_emission)
        function = _material_balance_kernel()
        raw = function(
            start, temperature.tobytes(), load, current, laplacian.tobytes(), radiative, heat, matrix, dt_s,
        )
        return _material_balance_terms(raw, n)

    return initial, evaluate


CONTROL_CONFIG_FIELDS = 10
CONTROL_STATE_FIELDS = 13
CONTROL_REQUEST_FIELDS = 3
CONTROL_EVENT_FIELDS = 5


# At most one snapshot per live control set, outside serialized model state.
# Never hash load values or their full schedules. Tuple identity also preserves
# signed zeros when replacing a set of otherwise equal loads.
_control_snapshots = WeakKeyDictionary()


def _control_config(model) -> np.ndarray:
    """Serialize the validated controlled-load contract for the Rust port."""
    from sim.spacecraft_resources.controls import ControlledLoad, ResourceControlSet, ThermalControl

    controls = model.control_set
    loads = controls.loads
    cacheable = type(controls) is ResourceControlSet and type(loads) is tuple
    if cacheable:
        snapshot = _control_snapshots.get(controls)
        if snapshot is not None and snapshot[0] is loads:
            # Retain a fresh writable view with independent backing storage.
            return snapshot[1].copy().reshape(-1)
    response_codes = {"monitor": 0.0, "throttle": 1.0, "suspend": 2.0}
    # Only ordering is significant. Encode equal priorities as equal ranks
    # before the f64 transport and native i64 cast can lose integer precision.
    # The native allocator inserts the baseline separately at priority zero.
    priorities = sorted({load.priority for load in loads} | {0})
    ranks = {value: index for index, value in enumerate(priorities)}
    rows = []
    for load in loads:
        priority = float(ranks[load.priority] - ranks[0])
        control = load.thermal_control
        if control is None:
            rows.append([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, -1.0, priority, float(load.heat_fraction), 0.0])
        else:
            rows.append([
                float(control.maximum_temperature_k),
                float(control.restart_temperature_k),
                response_codes[control.response],
                float(control.throttle_fraction),
                float(control.tick_s),
                float(control.heater_load_w),
                -1.0 if control.heater_on_below_k is None else float(control.heater_on_below_k),
                priority,
                float(load.heat_fraction),
                1.0,
            ])
    config = np.asarray(rows, dtype=np.float64)
    if cacheable and all(
        type(load) is ControlledLoad
        and (load.thermal_control is None or type(load.thermal_control) is ThermalControl)
        for load in loads
    ):
        # The parser builds frozen values. Keep the private snapshot isolated
        # from callers of this adapter and all evolving controller state.
        _control_snapshots[controls] = (loads, config.copy())
    return config.reshape(-1)


def _control_state(model, state: dict[str, Any]) -> np.ndarray:
    values = []
    for load in model.control_set.loads:
        prefix = f"resource_control.{load.identifier}."
        values.extend(float(state.get(prefix + field, default)) for field, default in (
            ("active_fraction", 1.0), ("tripped", 0.0), ("last_event_code", 0.0),
            ("last_event_time_s", 0.0), ("trip_count", 0.0), ("restart_count", 0.0),
            ("peak_temperature_k", 0.0), ("peak_time_s", 0.0),
            ("controller_initialized", 0.0), ("next_tick_s", 0.0),
            ("pending_trip", 0.0), ("pending_restart", 0.0),
            ("pending_event_time_s", 0.0),
        ))
    return np.asarray(values, dtype=np.float64)


def _control_temperatures(model, state: dict[str, Any]) -> np.ndarray:
    values = []
    for load in model.control_set.loads:
        control = load.thermal_control
        if control is None:
            values.append(0.0)
        elif control.node_id == "__scalar__":
            values.append(float(state.get("temperature_k", 0.0)))
        else:
            values.append(float(state.get(f"thermal_node.{control.node_id}.temperature_k", 0.0)))
    return np.asarray(values, dtype=np.float64)


def _control_native_function(name: str):
    function = getattr(_extension(), name, None)
    if function is None:
        raise RuntimeError(f"installed Rust wheel does not provide {name}")
    return function


def _control_prepare(model, state: dict[str, Any], nominal: np.ndarray, time_s: float):
    config = _control_config(model)
    state_values = _control_state(model, state)
    temperatures = _control_temperatures(model, state)
    raw = _control_native_function("resource_control_prepare_bytes")(
        _pack_f64(config), _pack_f64(state_values), _pack_f64(temperatures),
        _pack_f64(np.asarray(nominal, dtype=np.float64)), float(time_s),
    )
    values = _unpack_f64(raw)
    count = len(model.control_set.loads)
    expected = count * (CONTROL_STATE_FIELDS + CONTROL_REQUEST_FIELDS + CONTROL_EVENT_FIELDS)
    if values.shape != (expected,) or not np.all(np.isfinite(values)):
        raise RuntimeError("Rust controlled-load prepare returned an invalid result")
    state_values = values[: count * CONTROL_STATE_FIELDS]
    rows = values[count * CONTROL_STATE_FIELDS: count * (CONTROL_STATE_FIELDS + CONTROL_REQUEST_FIELDS)].reshape(count, CONTROL_REQUEST_FIELDS)
    events = values[count * (CONTROL_STATE_FIELDS + CONTROL_REQUEST_FIELDS):].reshape(count, CONTROL_EVENT_FIELDS)
    return config, state_values, rows, events


def _control_allocate(config: np.ndarray, requests: np.ndarray, heaters: np.ndarray, baseline: float, available: float):
    raw = _control_native_function("resource_control_allocate_bytes")(
        _pack_f64(config), _pack_f64(requests), _pack_f64(heaters), float(baseline), float(available),
    )
    values = _unpack_f64(raw)
    count = len(requests)
    if values.shape != (count * 2 + 1,) or not np.all(np.isfinite(values)):
        raise RuntimeError("Rust controlled-load allocation returned an invalid result")
    return values[:count], values[count: 2 * count], float(values[-1])


def _control_observe(model, config: np.ndarray, state_values: np.ndarray, previous: np.ndarray, current: np.ndarray, start_s: float, end_s: float):
    raw = _control_native_function("resource_control_observe_bytes")(
        _pack_f64(config), _pack_f64(state_values), _pack_f64(previous), _pack_f64(current),
        float(start_s), float(end_s),
    )
    values = _unpack_f64(raw)
    count = len(model.control_set.loads)
    expected = count * (CONTROL_STATE_FIELDS + CONTROL_EVENT_FIELDS + 2)
    if values.shape != (expected,) or not np.all(np.isfinite(values)):
        raise RuntimeError("Rust controlled-load observe returned an invalid result")
    state_values = values[: count * CONTROL_STATE_FIELDS]
    events_start = count * CONTROL_STATE_FIELDS
    events = values[events_start: events_start + count * CONTROL_EVENT_FIELDS].reshape(count, CONTROL_EVENT_FIELDS)
    crossings = values[events_start + count * CONTROL_EVENT_FIELDS:].reshape(count, 2)
    return state_values, events, crossings


def _update_control_state(model, result: dict[str, Any], state_values: np.ndarray) -> None:
    fields = (
        "active_fraction", "tripped", "last_event_code", "last_event_time_s", "trip_count",
        "restart_count", "peak_temperature_k", "peak_time_s", "controller_initialized",
        "next_tick_s", "pending_trip", "pending_restart", "pending_event_time_s",
    )
    for index, load in enumerate(model.control_set.loads):
        prefix = f"resource_control.{load.identifier}."
        result.update({prefix + field: float(state_values[index * CONTROL_STATE_FIELDS + offset]) for offset, field in enumerate(fields)})


def _append_control_events(model, result: dict[str, Any], events: np.ndarray, *, phase: str) -> None:
    event_rows = list(result.get("resource_events", ()))
    for index, load in enumerate(model.control_set.loads):
        code, event_time, threshold_time, value, reason_code = events[index]
        if code == 0.0:
            continue
        control = load.thermal_control
        if control is None:
            continue
        if code == 1.0:
            # A controller action upgrades the matching observed excursion,
            # exactly as ResourceControlSet._apply_trip does.
            replacement = None
            for position in reversed(range(len(event_rows))):
                event = event_rows[position]
                if (
                    event.get("load_id") == load.identifier
                    and event.get("kind") == "thermal_excursion"
                    and math.isclose(float(event.get("time_s", -np.inf)), float(threshold_time), rel_tol=0.0, abs_tol=1e-12)
                ):
                    # Past states retain their observed excursions. The
                    # interval recorder compares event IDs before and after
                    # this promotion to emit the limit exactly once.
                    replacement = dict(event)
                    event_rows[position] = replacement
                    break
            status = "monitored" if control.response == "monitor" else control.response
            if replacement is not None:
                candidate_id = f"{load.identifier}-trip-{float(event_time):g}"
                if any(item is not replacement and item.get("event_id") == candidate_id for item in event_rows):
                    candidate_id = f"{load.identifier}-trip-{float(event_time):.17g}-{len(event_rows)}"
                replacement.update(
                    time_s=float(event_time), event_id=candidate_id, kind="thermal_limit", status=status,
                    detail_json={
                        "reason": "initial_temperature" if reason_code == 1.0 else "controller_tick",
                        "threshold_time_s": float(threshold_time), "action_time_s": float(event_time),
                    },
                )
            else:
                event_rows.append({
                    "time_s": float(event_time), "event_id": f"{load.identifier}-thermal_limit-{len(event_rows)}",
                    "kind": "thermal_limit", "status": status, "reason": "thermal_operating_limit",
                    "component_id": control.node_id, "load_id": load.identifier, "value": float(value),
                    "units": "K", "detail_json": {
                        "reason": "initial_temperature" if reason_code == 1.0 else "controller_tick",
                        "threshold_time_s": float(threshold_time), "action_time_s": float(event_time),
                    },
                })
        elif code == 2.0:
            event_rows.append({
                "time_s": float(event_time), "event_id": f"{load.identifier}-thermal_restart-{len(event_rows)}",
                "kind": "thermal_restart", "status": "restarted", "reason": "thermal_operating_limit",
                "component_id": control.node_id, "load_id": load.identifier, "value": float(value),
                "units": "K", "detail_json": {"threshold_time_s": float(threshold_time)},
            })
        elif code == 3.0:
            event_rows.append({
                "time_s": float(event_time), "event_id": f"{load.identifier}-thermal_excursion-{len(event_rows)}",
                "kind": "thermal_excursion", "status": "observed", "reason": "thermal_operating_limit",
                "component_id": control.node_id, "load_id": load.identifier, "value": float(value),
                "units": "K", "detail_json": {"action_time_s": float(threshold_time)},
            })
    result["resource_events"] = event_rows


def atmospheric_transfer(model, start, end, environment, h, old, heat_flux, flow, c_bn):
    """Map the trajectory owner's midpoint flux to receiver watts and areal load."""
    extension = _extension()
    transfer = getattr(extension, "resource_atmospheric_transfer", None)
    if not callable(transfer) or getattr(extension, "RESOURCE_HEAT_PORT_VERSION", None) != 1:
        raise RuntimeError("Rust resources require the version 1 atmospheric heat port")
    config = model.thermal["atmospheric_heating"]
    regimes = ("subsonic", "transonic", "supersonic", "hypersonic")
    if model.network is None:
        receivers = []
        patches = [[config["area_m2"], 1., 1., 0., 0., 0.]]
        velocity, sound, factors = [0.] * 3, 1., [1.] * 4
        reference, exponent = None, None
    else:
        receivers, patches, velocity, sound = model._heating_inputs(start, end, environment, flow, c_bn)
        factors = [float(config.get("regime_factors", {}).get(name, 1.)) for name in regimes]
        reference = config.get("reference_area_m2")
        exponent = config.get("angle_exponent", 1.) if config.get("distribution_model") == "normal_incidence" else None
    powers, total, load, fraction, regime = transfer(
        heat_flux, h, old.get("atmospheric_heat_load_j_m2", 0.), config.get("absorption_fraction", 1.),
        np.asarray(patches, dtype=float).ravel().tolist(), list(velocity), sound, factors, reference, exponent,
    )
    result = dict(heat_rate_w_m2=heat_flux, heat_load_j_m2=load, heat_w=total, capture_fraction=fraction,
                  regime=regimes[regime] if receivers else "unknown")
    if receivers:
        result["face_heat_w"], result["node_heat_w"] = model._receiver_totals(receivers, powers)
    return result


def advance(model, start, end, environment: dict, dt_s: float, *, heat_flux=0., flow=None) -> dict[str, float]:
    """Advance one validated resource interval through native arithmetic."""

    from sim.utils.quaternion import quaternion_to_dcm_bn

    h = float(dt_s)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("resource timestep must be finite and positive")
    old = start.resource_state if start.resource_state is not None else model.initial_state(start.t_s)
    control_context = None
    prepared_old = dict(old)
    if model.control_set.enabled:
        nominal = np.asarray(
            [load.nominal_load_w(float(start.t_s)) for load in model.control_set.loads],
            dtype=np.float64,
        )
        control_config, prepared_state, prepared_requests, prepared_events = _control_prepare(
            model, old, nominal, float(start.t_s),
        )
        _update_control_state(model, prepared_old, prepared_state)
        prepared_old["resource_events"] = list(old.get("resource_events", ()))
        _append_control_events(model, prepared_old, prepared_events, phase="prepare")
        control_context = {
            "config": control_config,
            "state": prepared_state,
            "nominal": nominal,
            "requests": prepared_requests[:, 0].copy(),
            "withheld": prepared_requests[:, 1].copy(),
            "heaters": prepared_requests[:, 2].copy(),
        }
    position = (np.asarray(start.position_eci_km, dtype=float) + np.asarray(end.position_eci_km, dtype=float)) / 2.0
    # Validate the public adapter inputs before eclipse geometry resolution.
    # The fused native path must preserve the same direct API errors as the
    # general Earth-radiation path for invalid finite vectors.
    position = _finite_array(position, (3,), "position")
    if "sun_pos_eci_km" in environment:
        _finite_array(environment["sun_pos_eci_km"], (3,), "sun_position")
    q0 = np.asarray(start.attitude_quat_bn, dtype=float)
    q1 = np.asarray(end.attitude_quat_bn, dtype=float)
    q = q0 + (q1 if float(np.dot(q0, q1)) >= 0.0 else -q1)
    q = q / np.linalg.norm(q)
    c_bn = quaternion_to_dcm_bn(q)
    t = (float(start.t_s) + float(end.t_s)) / 2.0
    position, geometry, shadow = model.radiation_geometry(position, t, environment)
    sun_body = c_bn @ np.asarray(geometry["sun_dir_sc_eci"], dtype=float)
    settings = model.thermal if model.thermal.get("enabled") else model.power
    solar_irradiance = float(settings["solar_irradiance_w_m2"])
    atmospheric = None
    if model.atmospheric_heating_enabled:
        atmospheric = atmospheric_transfer(model, start, end, environment, h, old, heat_flux, flow, c_bn)
    scalar_thermal = model.thermal.get("enabled", False) and model.network is None
    direct_area = float(model._area(np.asarray([sun_body], dtype=float))[0]) if scalar_thermal else 0.0

    extension = _extension()
    isotropic_function = getattr(extension, "resource_advance_isotropic", None)
    isotropic = isotropic_function is not None and model.thermal.get("area_mode") != "geometry"
    ray_data = np.empty(0, dtype=np.float64)
    if scalar_thermal and isotropic:
        # Preserve the general Earth-radiation adapter's validation errors
        # and ordering before fusing its numerical work into native advance.
        _finite_array(position, (3,), "position")
        _finite_array(geometry["sun_pos_eci_km"], (3,), "sun_position")
    if scalar_thermal and not isotropic:
        rays, weights, surface_sun = earth_radiation(
            position,
            np.asarray(geometry["sun_pos_eci_km"], dtype=float),
            int(model.thermal["earth_quadrature_order"]),
        )
        directions_body = rays @ c_bn.T
        areas = np.asarray(model._area(directions_body), dtype=np.float64)
        ray_data = np.column_stack((areas, weights, surface_sun, np.zeros(len(areas)))).reshape(-1)

    thermal_values = []
    if scalar_thermal:
        thermal_values = [
            float(model.thermal["solar_absorptivity"]),
            float(model.thermal["infrared_emissivity"]),
            float(model.thermal.get("projected_area_m2", 0.0)),
            float(model.thermal["radiating_area_m2"]),
            float(model.thermal["internal_heat_w"]),
            float(model.thermal["earth_albedo"]),
            float(model.thermal["earth_ir_w_m2"]),
            solar_irradiance,
            float(model.thermal["heat_capacity_j_k"]),
        ]
        if atmospheric is not None:
            thermal_values.append(atmospheric["heat_w"])
    power_values = []
    panel_values = []
    if model.power.get("enabled"):
        if control_context is not None:
            base_demand = model.base_demand_at(start.t_s)
            aggregate_demand = (
                base_demand
                + float(model.power.get("housekeeping_load_w", 0.0))
                + float(np.sum(control_context["requests"]))
                + float(np.sum(control_context["heaters"]))
            )
        else:
            aggregate_demand = model.demand_at(start.t_s)
        power_values = [
            aggregate_demand,
            float(model.power["battery_capacity_wh"]),
            float(model.power["charge_efficiency"]),
            float(model.power["discharge_efficiency"]),
            float(model.power["conversion_efficiency"]),
            float(model.power["max_charge_w"]),
            float(model.power["max_discharge_w"]),
            float(model.power["load_heat_fraction"]),
            solar_irradiance,
        ]
        for panel in model.power["panels"]:
            panel_values.extend(
                [
                    float(panel["area_m2"]),
                    *np.asarray(panel["normal_body"], dtype=float).tolist(),
                    float(panel["efficiency"]),
                ]
            )
    function = getattr(extension, "resource_advance", None)
    if function is None:
        raise RuntimeError("installed Rust wheel does not provide resource kernels")
    arguments = (
        float(old.get("temperature_k", 0.0)),
        float(old.get("battery_energy_wh", 0.0)),
        bool(scalar_thermal),
        bool(model.power.get("enabled")),
        thermal_values, power_values, panel_values, sun_body.tolist(),
        float(geometry["distance_scale"]), float(shadow), h, direct_area,
    )
    if isotropic:
        kernel = isotropic_function
        extra = (
            position.tolist(),
            np.asarray(geometry["sun_pos_eci_km"], dtype=float).tolist(),
            int(model.thermal["earth_quadrature_order"]) if scalar_thermal else 4,
        )
    else:
        kernel = function
        extra = (ray_data.tolist(),)

    def dispatch():
        values = np.asarray(kernel(*arguments, *extra), dtype=np.float64)
        if values.shape != (22,) or not np.all(np.isfinite(values)):
            raise RuntimeError("Rust resource kernel returned an invalid result")
        return values

    values = dispatch()
    if model.power.get("enabled") and model.power.get("housekeeping_reserve_wh"):
        # Use the native generation and discharge results. Re-evaluate this same
        # interval from its original state only when the protected reserve binds.
        generation, discharge = values[0], values[6]
        limit = model.discharge_limit(old["battery_energy_wh"], generation, h)
        if discharge > limit:
            power_values[6] = limit
            values = dispatch()
    (
        generation,
        demand,
        served,
        unmet,
        curtailed,
        charge,
        discharge,
        battery_energy,
        battery_soc,
        battery_loss,
        conversion_loss,
        electrical_heat,
        power_residual,
        direct_heat,
        albedo_heat,
        earth_ir_heat,
        internal_heat,
        _incoming,
        temperature,
        radiated,
        stored,
        thermal_residual,
    ) = values.tolist()
    result = dict(old)
    # The owner rebuilds these sparse rows for each accepted interval.
    # Only resource_events is a cumulative controller ledger.
    for field in ("resource_loads", "resource_limits", "resource_activities", "resource_link_flows"):
        result.pop(field, None)
    result.update(
        time_s=float(end.t_s),
        interval_start_s=float(start.t_s),
        sunlit_fraction=float(shadow),
        solar_irradiance_w_m2=float(solar_irradiance * float(geometry["distance_scale"]) * float(shadow)),
    )
    if control_context is not None:
        _update_control_state(model, result, control_context["state"])
        result["resource_events"] = list(prepared_old.get("resource_events", ()))
    if model.power.get("enabled"):
        result.update(
            solar_generation_w=generation,
            load_demand_w=demand,
            load_served_w=served,
            unmet_load_w=unmet,
            curtailed_power_w=curtailed,
            battery_charge_w=charge,
            battery_discharge_w=discharge,
            battery_energy_wh=battery_energy,
            battery_soc=battery_soc,
            battery_loss_w=battery_loss,
            conversion_loss_w=conversion_loss,
            electrical_heat_w=electrical_heat,
            power_balance_residual_w=power_residual,
        )
        model.record_housekeeping(result, prepared_old, h)
        if control_context is not None:
            base_demand = model.base_demand_at(start.t_s)
            housekeeping_served = float(result.get("housekeeping_served_w", 0.0))
            available = max(0.0, served - housekeeping_served)
            served_controls, served_heaters, served_baseline = _control_allocate(
                control_context["config"], control_context["requests"], control_context["heaters"],
                float(base_demand), available,
            )
            control_rows = []
            for index, load in enumerate(model.control_set.loads):
                control = load.thermal_control
                row = {
                    "id": load.identifier,
                    "nominal_w": float(control_context["nominal"][index]),
                    "requested_w": float(control_context["requests"][index]),
                    "withheld_w": float(control_context["withheld"][index]),
                    "priority": load.priority,
                    "heat_fraction": load.heat_fraction,
                    "heat_node_id": load.heat_node_id,
                    "thermal_control": control,
                    "served_w": float(served_controls[index]),
                }
                control_rows.append(row)
            heater_rows = []
            for index, load in enumerate(model.control_set.loads):
                requested_heater = float(control_context["heaters"][index])
                prefix = f"resource_control.heater.{load.identifier}."
                if requested_heater <= 0.0 and prefix + "heat_w" not in prepared_old:
                    continue
                control = load.thermal_control
                if control is None:
                    continue
                heater_rows.append({
                    "id": load.identifier,
                    "requested_w": requested_heater,
                    "priority": load.priority,
                    "node_id": control.heater_node_id,
                    "heat_fraction": 1.0,
                    "served_w": float(served_heaters[index]),
                })
            model.control_set.record_loads(result, prepared_old, h, control_rows)
            electrical_heat = (
                housekeeping_served * float(model.power["load_heat_fraction"])
                + float(served_baseline) * float(model.power["load_heat_fraction"])
                + sum(float(row["served_w"]) * float(row["heat_fraction"]) for row in control_rows)
                + sum(float(row["served_w"]) for row in heater_rows)
                + float(battery_loss) + float(conversion_loss)
            )
            if scalar_thermal:
                # The fused scalar kernel accepts one heat fraction.  Resolve
                # the priority allocation first, then replay the same native
                # interval with the exact served-load weighted fraction so its
                # thermal state includes controller withholding without a
                # Python thermal calculation.
                load_heat = (
                    housekeeping_served * float(model.power["load_heat_fraction"])
                    + float(served_baseline) * float(model.power["load_heat_fraction"])
                    + sum(float(row["served_w"]) * float(row["heat_fraction"]) for row in control_rows)
                    + sum(float(row["served_w"]) for row in heater_rows)
                )
                effective_fraction = load_heat / served if served > 0.0 else 0.0
                if not np.isclose(float(power_values[7]), effective_fraction, rtol=0.0, atol=1.0e-15):
                    power_values[7] = effective_fraction
                    values = dispatch()
                    (
                        generation,
                        demand,
                        served,
                        unmet,
                        curtailed,
                        charge,
                        discharge,
                        battery_energy,
                        battery_soc,
                        battery_loss,
                        conversion_loss,
                        electrical_heat,
                        power_residual,
                        direct_heat,
                        albedo_heat,
                        earth_ir_heat,
                        internal_heat,
                        _incoming,
                        temperature,
                        radiated,
                        stored,
                        thermal_residual,
                    ) = values.tolist()
            result["electrical_heat_w"] = electrical_heat
            result["resource_load_heat_w"] = float(served_baseline) * float(model.power["load_heat_fraction"])
            for row in heater_rows:
                heater_id = str(row["id"])
                served_w = float(row["served_w"])
                prefix = f"resource_control.heater.{heater_id}."
                result[prefix + "requested_w"] = float(row["requested_w"])
                result[prefix + "served_w"] = served_w
                result[prefix + "served_energy_j"] = float(prepared_old.get(prefix + "served_energy_j", 0.0)) + h * served_w
                result[prefix + "requested_energy_j"] = float(prepared_old.get(prefix + "requested_energy_j", 0.0)) + h * float(row["requested_w"])
                result[prefix + "heat_w"] = served_w
                load_prefix = f"resource_load.{heater_id}."
                result[load_prefix + "heater_requested_energy_j"] = float(
                    prepared_old.get(load_prefix + "heater_requested_energy_j", 0.0)
                ) + h * float(row["requested_w"])
                result[load_prefix + "heater_served_energy_j"] = float(
                    prepared_old.get(load_prefix + "heater_served_energy_j", 0.0)
                ) + h * served_w
    if model.network is not None:
        model.advance_network(result, prepared_old, position, geometry, c_bn, sun_body, h, atmospheric=atmospheric)
    elif scalar_thermal:
        result.update(
            temperature_k=temperature,
            solar_heat_w=direct_heat,
            albedo_heat_w=albedo_heat,
            earth_ir_heat_w=earth_ir_heat,
            internal_heat_w=internal_heat,
            radiated_heat_w=radiated,
            stored_heat_w=stored,
            thermal_balance_residual_w=thermal_residual,
        )
    if atmospheric is not None:
        model._record_heating(result, old, h, atmospheric)
    if control_context is not None:
        previous_temperatures = _control_temperatures(model, prepared_old)
        current_temperatures = _control_temperatures(model, result)
        observed_state, observed_events, crossings = _control_observe(
            model, control_context["config"], control_context["state"],
            previous_temperatures, current_temperatures, float(start.t_s), float(end.t_s),
        )
        _update_control_state(model, result, observed_state)
        _append_control_events(model, result, observed_events, phase="observe")
        for index, load in enumerate(model.control_set.loads):
            if crossings[index, 0] != 0.0:
                result[f"resource_control.{load.identifier}.crossing_time_s"] = float(crossings[index, 1])
    from sim.spacecraft_resources.model import ENERGY_RATES

    for key, rate in ENERGY_RATES.items():
        if rate in result:
            result[key + "_energy_j"] = old.get(key + "_energy_j", 0.0) + h * result[rate]
    return result
