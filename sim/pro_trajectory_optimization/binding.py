"""Content-bound wrappers for path-oriented planetary engineering owners.

The planetary propagators intentionally accept paths because they are also used
from ordinary local Python and CLI workflows.  The MCP boundary must seal
those paths before handing them to an owner.  This module owns the small amount
of identity plumbing needed to keep the sealed bytes and the caller's logical
input identity together.  It deliberately does not know about MCP, approval
policies, or transport envelopes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sim.dynamics.planetary.resources import semantic_digest


def restore_snapshot_paths(value: Any, path_map: Mapping[str, str]) -> Any:
    """Restore logical path spellings in an owner-produced value."""

    if isinstance(value, str):
        return path_map.get(value, value)
    if isinstance(value, dict):
        return {key: restore_snapshot_paths(item, path_map) for key, item in value.items()}
    if isinstance(value, list):
        return [restore_snapshot_paths(item, path_map) for item in value]
    if isinstance(value, tuple):
        return tuple(restore_snapshot_paths(item, path_map) for item in value)
    return value


def canonical_environment_digest(environment: Any, path_map: Mapping[str, str]) -> str:
    """Return an environment digest independent of sealed snapshot path names.

    Resource bytes and model metadata are authoritative owner outputs.  Only
    temporary snapshot path spellings are restored before hashing, so separate
    authorized calls over the same inputs produce the same identity.
    """

    raw = {
        "constants_manifest_sha256": environment.constants_receipts[0].sha256,
        "body": _asdict(environment.body),
        "gravity": environment.gravity.metadata(),
        "gravity_frame": environment.gravity_frame.metadata(),
        "atmosphere": environment.atmosphere.metadata(),
        "atmosphere_frame": environment.atmosphere_frame.metadata(),
        "selections": environment.selections,
        "ephemeris": (
            None if environment.ephemeris is None else environment.ephemeris.receipt.sha256
        ),
        "initial_jd_utc": environment.initial_jd_utc,
        "duration_s": environment.duration_s,
    }
    if environment.additional_gravity is not None:
        raw["additional_gravity"] = environment.additional_gravity.metadata()
    return semantic_digest(restore_snapshot_paths(raw, path_map))


def _asdict(value: Any) -> dict[str, Any]:
    """Small local dataclass conversion with a useful owner error."""

    try:
        from dataclasses import asdict

        return asdict(value)
    except TypeError as exc:
        raise TypeError("Planetary environment body must be a dataclass-like definition.") from exc


def canonicalize_encounter_result(
    value: Mapping[str, Any], environment_sha256: str, problem_sha256: str | None = None
) -> dict[str, Any]:
    """Bind an encounter result and every retained handoff to one environment."""

    result = copy.deepcopy(dict(value))
    result["environment_sha256"] = environment_sha256
    if problem_sha256 is not None:
        result["problem_sha256"] = problem_sha256
    for event in result.get("encounters", []) or []:
        if not isinstance(event, dict):
            continue
        for packet in (event.get("handoffs", {}) or {}).values():
            if not isinstance(packet, dict):
                continue
            packet["environment_sha256"] = environment_sha256
            packet.pop("sha256", None)
            packet["sha256"] = semantic_digest(packet)
    return result


@dataclass(frozen=True)
class SnapshotMetadata:
    """Identity and lifetime of a sealed owner input snapshot."""

    source_path: Path
    snapshot_path: Path
    source_digest: str
    source_bytes: int
    path_map: Mapping[str, str]
    snapshot_bytes: int
    snapshot_files: int
    lifetime: Any


class BoundPlanetaryEncounter:
    """Owner problem with explicit sealed-input and result identity.

    The underlying :class:`PlanetaryEncounterProblem` remains unchanged and
    can still be used directly.  This wrapper keeps identity behavior outside
    the MCP adapter and avoids replacing methods on a live owner instance.
    """

    def __init__(self, owner: Any, snapshot: SnapshotMetadata, environment_sha256: str) -> None:
        self._owner = owner
        self.snapshot = snapshot
        self.environment_sha256 = str(environment_sha256)

    @property
    def source_digest(self) -> str:
        return self.snapshot.source_digest

    @property
    def snapshot_lifetime(self) -> Any:
        return self.snapshot.lifetime

    @property
    def snapshot_path_map(self) -> Mapping[str, str]:
        return self.snapshot.path_map

    @property
    def snapshot_bytes(self) -> int:
        return int(self.snapshot.snapshot_bytes)

    @property
    def snapshot_files(self) -> int:
        return int(self.snapshot.snapshot_files)

    def _canonicalize(self, result: Mapping[str, Any]) -> dict[str, Any]:
        digest = self.environment_sha256
        # A burn decision changes the force plan and therefore its identity.
        # Rebuild from the sealed inputs only for a changed schedule.
        if result.get("propulsion"):
            scenario = self._owner.data["scenario"]
            if result["propulsion"] != scenario["simulator"]["planetary"]["propulsion"]:
                from sim.dynamics.planetary.preparation import prepare_environment

                scenario = copy.deepcopy(scenario)
                scenario["simulator"]["planetary"]["propulsion"] = result["propulsion"]
                environment = prepare_environment(self._owner._config(scenario))
                if environment.digest != result["environment_sha256"]:
                    raise ValueError("Corrected encounter environment changed after propagation.")
                digest = canonical_environment_digest(environment, self.snapshot_path_map)
        return canonicalize_encounter_result(result, digest, self.source_digest)

    def evaluate(self, values: Any) -> dict[str, Any]:
        return self._canonicalize(self._owner.evaluate(values))

    def solve(self) -> dict[str, Any]:
        return self._canonicalize(self._owner.solve())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._owner, name)


class BoundMarsAscent:
    """Mars-ascent owner bound to a logical input receipt and sealed snapshot."""

    def __init__(self, owner: Any, snapshot: SnapshotMetadata, logical_receipt: Any) -> None:
        self._owner = owner
        self.snapshot = snapshot
        self.receipt = logical_receipt

    @property
    def snapshot_lifetime(self) -> Any:
        return self.snapshot.lifetime

    @property
    def snapshot_path_map(self) -> Mapping[str, str]:
        return self.snapshot.path_map

    @property
    def snapshot_bytes(self) -> int:
        return int(self.snapshot.snapshot_bytes)

    @property
    def snapshot_files(self) -> int:
        return int(self.snapshot.snapshot_files)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._owner, name)


__all__ = [
    "BoundMarsAscent",
    "BoundPlanetaryEncounter",
    "SnapshotMetadata",
    "canonical_environment_digest",
    "canonicalize_encounter_result",
    "restore_snapshot_paths",
]
