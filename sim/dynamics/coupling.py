"""Small, explicit contracts for coupling OEL physical models.

The simulation engine remains the owner of time and state commits.  This
module describes the values exchanged between model owners and validates the
dependency graph before a coupled run starts.  It intentionally contains no
simulation loop and can therefore be used by configuration, review, and
runtime code without importing a spacecraft implementation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

CouplingMode = Literal["one_way", "sequential", "strong"]


@dataclass(frozen=True, slots=True)
class CouplingPort:
    """One typed value exposed by a physical model."""

    model_id: str
    port_id: str
    direction: Literal["input", "output"]
    units: str
    description: str = ""

    def __post_init__(self) -> None:
        for name in ("model_id", "port_id", "units"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"Coupling port {name} must be non-empty.")
            object.__setattr__(self, name, value)
        if self.direction not in {"input", "output"}:
            raise ValueError("Coupling port direction must be input or output.")


@dataclass(frozen=True, slots=True)
class CouplingModel:
    """A model owner and its declared ports."""

    model_id: str
    owner: str
    ports: tuple[CouplingPort, ...] = ()
    max_step_s: float | None = None
    solver_owner: str | None = None

    def __post_init__(self) -> None:
        model_id = str(self.model_id).strip()
        owner = str(self.owner).strip()
        if not model_id or not owner:
            raise ValueError("Coupling model_id and owner must be non-empty.")
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "owner", owner)
        if self.max_step_s is not None and (
            not math.isfinite(float(self.max_step_s)) or float(self.max_step_s) <= 0.0
        ):
            raise ValueError("Coupling max_step_s must be finite and positive when provided.")
        if self.solver_owner is not None and not str(self.solver_owner).strip():
            raise ValueError("Coupling solver_owner must be non-empty when provided.")
        ports = tuple(self.ports)
        if len({(item.port_id, item.direction) for item in ports}) != len(ports):
            raise ValueError(f"Coupling model {model_id!r} declares duplicate ports.")
        if any(item.model_id != model_id for item in ports):
            raise ValueError("Every coupling port must belong to its declaring model.")
        object.__setattr__(self, "ports", ports)


@dataclass(frozen=True, slots=True)
class CouplingConnection:
    """One output-to-input edge in a coupling graph."""

    source: CouplingPort
    target: CouplingPort
    mode: CouplingMode = "one_way"
    solver_owner: str | None = None

    def __post_init__(self) -> None:
        if self.source.direction != "output" or self.target.direction != "input":
            raise ValueError("Coupling connections require an output source and input target.")
        if self.mode not in {"one_way", "sequential", "strong"}:
            raise ValueError("Coupling mode must be one_way, sequential, or strong.")
        if self.source.units != self.target.units:
            raise ValueError(
                f"Coupling units differ for {self.source.port_id!r} and {self.target.port_id!r}: "
                f"{self.source.units!r} != {self.target.units!r}."
            )
        if self.mode == "strong" and not (self.solver_owner or "").strip():
            raise ValueError("Strong coupling requires an explicit solver_owner.")


class CouplingGraphError(ValueError):
    """Raised when a declared physical coupling graph is invalid."""


@dataclass
class CouplingGraph:
    """Validated model graph used by scenario and runtime owners.

    Strongly connected models advance together under their named solver.
    Sequential edges between groups must have an unambiguous ordering.
    """

    models: dict[str, CouplingModel] = field(default_factory=dict)
    connections: list[CouplingConnection] = field(default_factory=list)

    def __post_init__(self) -> None:
        if any(key != model.model_id for key, model in self.models.items()):
            raise CouplingGraphError("Model keys must agree with declared model IDs.")
        self.models = dict(self.models)
        connections, self.connections = self.connections, []
        for connection in connections:
            self.connect(connection)

    def add_model(self, model: CouplingModel) -> None:
        if model.model_id in self.models:
            raise CouplingGraphError(f"Coupling model {model.model_id!r} is already declared.")
        self.models[model.model_id] = model

    def connect(self, connection: CouplingConnection) -> None:
        if connection.source.model_id not in self.models or connection.target.model_id not in self.models:
            raise CouplingGraphError("Coupling endpoints must be declared models.")
        source_model = self.models[connection.source.model_id]
        target_model = self.models[connection.target.model_id]
        source_port = next(
            (item for item in source_model.ports
             if item.port_id == connection.source.port_id and item.direction == "output"), None
        )
        target_port = next(
            (item for item in target_model.ports
             if item.port_id == connection.target.port_id and item.direction == "input"), None
        )
        if source_port != connection.source or target_port != connection.target:
            raise CouplingGraphError("Coupling endpoints must reference declared ports with matching directions.")
        if any(
            item.target.model_id == connection.target.model_id
            and item.target.port_id == connection.target.port_id
            for item in self.connections
        ):
            raise CouplingGraphError("Each coupling input port may have only one source.")
        if connection.source.model_id == connection.target.model_id:
            raise CouplingGraphError("A coupling connection cannot connect a model to itself.")
        self.connections.append(connection)

    def groups(self) -> tuple[tuple[str | None, tuple[str, ...]], ...]:
        """Contract strong edges before sorting ordinary dependencies."""
        owners: dict[str, str] = {}
        for edge in self.connections:
            if edge.mode != "strong":
                continue
            for name in (edge.source.model_id, edge.target.model_id):
                owner = edge.solver_owner
                declared = self.models[name].solver_owner
                if owners.setdefault(name, owner) != owner or (declared and declared != owner):
                    raise CouplingGraphError(f"Conflicting solver owners for {name!r}.")
        # A solver and a single model may share a name. Keep keys distinct.
        keys = {key: (key in owners, owners.get(key, key)) for key in self.models}
        remaining = {group: set() for group in keys.values()}
        for edge in self.connections:
            if edge.mode != "strong":
                remaining[keys[edge.target.model_id]].add(keys[edge.source.model_id])
        result = []
        while remaining:
            ready = sorted(key for key, deps in remaining.items() if not deps)
            if not ready:
                raise CouplingGraphError("Coupling graph contains a cycle outside a single strong solver.")
            for key in ready:
                members = tuple(sorted(name for name, group in keys.items() if group == key))
                result.append((key[1] if key[0] else None, members))
                remaining.pop(key)
            for deps in remaining.values():
                deps.difference_update(ready)
        return tuple(result)

    def validate(self) -> tuple[str, ...]:
        return self.execution_order()

    def execution_order(self) -> tuple[str, ...]:
        return tuple(name for _, members in self.groups() for name in members)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "models": [
                {
                    "model_id": model.model_id,
                    "owner": model.owner,
                    "max_step_s": model.max_step_s,
                    "solver_owner": model.solver_owner,
                    "ports": [
                        {
                            "port_id": port.port_id,
                            "direction": port.direction,
                            "units": port.units,
                            "description": port.description,
                        }
                        for port in model.ports
                    ],
                }
                for model in sorted(self.models.values(), key=lambda item: item.model_id)
            ],
            "connections": [
                {
                    "source": f"{item.source.model_id}.{item.source.port_id}",
                    "target": f"{item.target.model_id}.{item.target.port_id}",
                    "units": item.source.units,
                    "mode": item.mode,
                    "solver_owner": item.solver_owner,
                }
                for item in self.connections
            ],
            "execution_order": list(self.execution_order()),
        }


PortValues = Mapping[str, float]
ModelUpdate = Callable[[float, float, PortValues], PortValues]
GroupUpdate = Callable[[float, float, Mapping[str, PortValues]], Mapping[str, PortValues]]


class CouplingCoordinator:
    """Evaluate a frozen wiring plan. Callers commit state only after success.

    Model callbacks receive the interval and their incoming scalar ports.
    A strong solver receives the external inputs for the whole group and owns
    all internal iterations. No generic convergence criterion is assumed.
    """

    def __init__(self, graph: CouplingGraph):
        snapshot = CouplingGraph(graph.models, graph.connections)
        self._groups = snapshot.groups()
        self._order = snapshot.execution_order()
        self._outputs = {
            name: {port.port_id for port in model.ports if port.direction == "output"}
            for name, model in snapshot.models.items()
        }
        self._required = {name: set() for name in snapshot.models}
        for edge in snapshot.connections:
            self._required[edge.source.model_id].add(edge.source.port_id)
        self._inputs = {
            name: tuple(edge for edge in snapshot.connections
                        if edge.target.model_id == name and edge.mode != "strong")
            for name in snapshot.models
        }
        self.max_step_s = min(
            (float(m.max_step_s) for m in snapshot.models.values() if m.max_step_s is not None),
            default=math.inf,
        )

    def prepare_interval(self, start_s: float, end_s: float) -> tuple[str, ...]:
        start, end = float(start_s), float(end_s)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise CouplingGraphError("Coupling interval must have finite increasing timestamps.")
        # A subdivision endpoint is formed as origin + span * (i / count).
        # Allow two ULPs at each endpoint for those rounded operations, but
        # never let a coarse clock mask an entire extra step.
        span = end - start
        tolerance = 2 * (math.ulp(start) + math.ulp(end))
        if span > self.max_step_s and (tolerance >= self.max_step_s or span - self.max_step_s > tolerance):
            raise CouplingGraphError("Coupling interval exceeds max_step_s. Split the interval before advancing.")
        return self._order

    def advance(
        self, start_s: float, end_s: float, models: Mapping[str, ModelUpdate], *,
        solvers: Mapping[str, GroupUpdate] | None = None,
    ) -> dict[str, dict[str, float]]:
        self.prepare_interval(start_s, end_s)
        solvers = solvers or {}
        for owner, members in self._groups:
            callback = solvers.get(owner) if owner else models.get(members[0])
            if not callable(callback):
                raise CouplingGraphError(f"Missing model or solver callback for {owner or members[0]!r}.")
        outputs: dict[str, dict[str, float]] = {}
        for owner, members in self._groups:
            inputs = {
                name: {e.target.port_id: outputs[e.source.model_id][e.source.port_id] for e in self._inputs[name]}
                for name in members
            }
            if owner:
                result = solvers[owner](start_s, end_s, inputs)
            else:
                name = members[0]
                result = {name: models[name](start_s, end_s, inputs[name])}
            if set(result) != set(members):
                raise CouplingGraphError("Solver must return exactly its declared models.")
            for name, values in result.items():
                if not set(values) <= self._outputs[name]:
                    raise CouplingGraphError(f"Undeclared output from {name!r}.")
                outputs[name] = {port: float(value) for port, value in values.items()}
                if not all(math.isfinite(value) for value in outputs[name].values()):
                    raise CouplingGraphError(f"Non-finite output from {name!r}.")
                if not self._required[name] <= set(values):
                    raise CouplingGraphError(f"Missing connected output from {name!r}.")
        return outputs


__all__ = [
    "CouplingConnection",
    "CouplingCoordinator",
    "CouplingGraph",
    "CouplingGraphError",
    "CouplingMode",
    "CouplingModel",
    "CouplingPort",
]
