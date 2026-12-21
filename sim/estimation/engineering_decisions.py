"""Direct engineering-client entry points for ORBINT integration.

This module intentionally depends only on estimation/physics owners.  It does
not import :mod:`sim.orbint`; ORBINT-specific sealed-product composition lives
in ``sim.orbint.engineering_decisions``.  The split keeps the numerical owners
usable from a clean public installation and prevents a reverse dependency on
the agent interface.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from .forecast_tools import predict as _predict_measurements
from .forecast_tools import propagate as _propagate_uncertainty
from .formation_arcs import inspect_joint_arcs as _inspect_joint_arcs
from .physical_observability import analyze_physical_observability


def _guard(value: Any, path: str = "inputs") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).lower()
            if key in {
                "module",
                "modules",
                "import",
                "imports",
                "callable",
                "factory",
                "plugin",
                "plugins",
                "python",
                "code",
                "eval",
                "exec",
                "class",
            } or key.startswith("__"):
                raise ValueError(f"{path}.{raw_key} cannot contain executable input")
            _guard(item, f"{path}.{raw_key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _guard(item, f"{path}[{index}]")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain finite JSON numbers")
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    raise ValueError(f"{path} must contain JSON values only")


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _guard(value, name)
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be strict JSON") from exc
    return dict(value)


def sensor_performance(request: Mapping[str, Any]) -> dict[str, Any]:
    """Predict a supported measurement pass from a supplied trajectory."""

    return _predict_measurements(_object(request, "request"))


def mission_design(
    prediction: Mapping[str, Any],
    uncertainty_request: Mapping[str, Any],
    observability_request: Mapping[str, Any],
) -> dict[str, Any]:
    """Run U2 propagation and U3 physical observability as direct clients."""

    prediction = _object(prediction, "prediction")
    uncertainty_request = _object(uncertainty_request, "uncertainty_request")
    observability_request = _object(observability_request, "observability_request")
    return {
        "uncertainty": _propagate_uncertainty(prediction, uncertainty_request),
        "parameter_observability": analyze_physical_observability(observability_request),
    }


def formation_flight(request: Mapping[str, Any]) -> dict[str, Any]:
    """Project a supplied joint arc directly through the U6 owner."""

    return _inspect_joint_arcs(_object(request, "request"))


def engineering_client(client: str, request: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch one direct estimation client without importing ORBINT."""

    if not isinstance(client, str) or not client.strip():
        raise ValueError("client must be a non-empty string")
    name = client.strip().lower()
    if name == "sensor_performance":
        return sensor_performance(request)
    if name == "mission_design":
        if not isinstance(request, Mapping):
            raise ValueError("mission_design request must be an object")
        required = {"prediction", "uncertainty_request", "observability_request"}
        if not required <= set(request):
            raise ValueError(f"mission_design requires {sorted(required)}")
        return mission_design(request["prediction"], request["uncertainty_request"], request["observability_request"])
    if name == "formation_flight":
        if isinstance(request, Mapping) and set(request) == {"request"}:
            request = request["request"]
        return formation_flight(request)
    raise ValueError("Direct estimation clients are sensor_performance, mission_design, and formation_flight")


__all__ = ["engineering_client", "formation_flight", "mission_design", "sensor_performance"]
