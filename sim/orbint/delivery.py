"""Select available measurements before estimation. No scenario execution here."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from sim.data_io.common import decode_text, read_bytes, strict_json
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.measurement_evidence import verify_observation
from sim.pro_tracking_od.continuous import SCHEMA, normalize_rows

from .intake import seconds, tracking_metadata

ARCHIVE = "oel.orbint.deliveries.v1"
SNAPSHOT = "oel.orbint.tracking_snapshot.v1"


def _seal(data):
    return dict(data=data, sha256=canonical_digest(data))


def _open(packet, schema, expected_sha256):
    if not isinstance(packet, dict) or set(packet) != {"data", "sha256"} or not isinstance(packet["data"], dict):
        raise ValueError("Expected a sealed delivery document")
    data = packet["data"]
    if (
        data.get("schema") != schema
        or canonical_digest(data) != packet["sha256"]
        or (expected_sha256 is not None and packet["sha256"] != expected_sha256)
    ):
        raise ValueError("Delivery schema or digest mismatch")
    return data


def read_document(path):
    return strict_json(decode_text(read_bytes(Path(path))))


def _check(problem, arrivals, model_available_s, independent_epochs):
    """A complete static prior plus independent simultaneous tracking records."""
    seconds(model_available_s)
    if type(independent_epochs) is not bool:
        raise ValueError("Declare whether measurement errors are independent across epochs")
    if (
        problem.get("schema") != SCHEMA
        or problem.get("analysis_mode") != "continuous"
        or problem["fit_through_s"] != problem["closed_through_s"]
    ):
        raise ValueError("Use continuous tracking without reserved holdout rows")
    if (
        problem["independent_measurements"] is not True
        or any(
            problem.get(k)
            for k in (
                "epoch_covariances",
                "events",
                "editing",
                "slr_acquisition",
                "sources",
                "gnss_product",
                "eop_path",
                "batch_policy",
            )
        )
        or problem.get("maneuver_control", {}).get("commands")
    ):
        raise ValueError(
            "Delivery replay requires independent rows and a fixed model without commands or external products"
        )
    sim = problem["scenario"]["simulator"]
    environment = sim.get("environment", {})
    if (
        sim.get("frames")
        or set(environment) - {"density_kg_m3", "drag_frame_model", "ephemeris_mode", "atmosphere_env"}
        or environment.get("atmosphere_env", {}) != {}
        or environment.get("ephemeris_mode", "analytic_simple") != "analytic_simple"
    ):
        raise ValueError("External frame, weather and ephemeris histories need separate availability evidence")
    obj, _, raw = tracking_metadata(problem)
    rows, duplicates = normalize_rows(raw)
    if duplicates or not isinstance(arrivals, dict) or set(arrivals) != {r["measurement_id"] for r in rows}:
        raise ValueError("Require one availability time per unique measurement ID")
    if rows[0]["time_s"] != 0 or rows[-1]["time_s"] > seconds(problem["closed_through_s"]):
        raise ValueError("Observation outside the continuous tracking arc")
    for row in rows:
        if row["kind"] not in ("pv", "ground") or row.get("source_sha256"):
            raise ValueError("Only embedded Cartesian and reduced ground observations are supported")
        if row.get("object_id", obj) != obj:
            raise ValueError("Row object identity changed")
        verify_observation(row, problem["inertial_frame"])
        if seconds(arrivals[row["measurement_id"]]) < row["time_s"]:
            raise ValueError("Delivery precedes measurement")
    return rows


def delivery_packet(problem, *, available_s, model_available_s, independent_epochs):
    """Bind the complete evaluator input. Availability is declared, never inferred."""
    rows = _check(problem, available_s, model_available_s, independent_epochs)
    return _seal(
        deepcopy(
            dict(
                schema=ARCHIVE,
                problem=dict(problem, measurements=rows),
                available_s=available_s,
                model_available_s=model_available_s,
                independent_epochs=independent_epochs,
            )
        )
    )


def _validated_rows(data):
    if set(data) != {"schema", "problem", "available_s", "model_available_s", "independent_epochs"}:
        raise ValueError("Unexpected delivery archive fields")
    problem = data["problem"]
    arrivals = data["available_s"]
    rows = _check(problem, arrivals, data["model_available_s"], data["independent_epochs"])
    return rows


def verify_archive(packet, *, expected_sha256=None):
    data = _open(packet, ARCHIVE, expected_sha256)
    _validated_rows(data)
    return data


def select_snapshot(archive, *, cutoff_s, expected_sha256=None):
    """Release only the visible problem and its clocks, without a future-dependent hash."""
    cutoff_s = seconds(cutoff_s)
    data = _open(archive, ARCHIVE, expected_sha256)
    rows = _validated_rows(data)
    problem = data["problem"]
    arrivals = data["available_s"]
    if data["model_available_s"] > cutoff_s:
        raise ValueError("Prior and model unavailable at cutoff")
    visible = [r for r in rows if arrivals[r["measurement_id"]] <= cutoff_s]
    if not visible or visible[0]["time_s"] != 0 or len({r["time_s"] for r in visible}) < 3:
        raise ValueError("Need the initial epoch and at least three delivered epochs")
    last = visible[-1]["time_s"]
    projected = dict(problem, measurements=visible, fit_through_s=last, closed_through_s=last)
    return _seal(
        deepcopy(
            dict(
                schema=SNAPSHOT,
                cutoff_s=cutoff_s,
                problem=projected,
                available_s={r["measurement_id"]: arrivals[r["measurement_id"]] for r in visible},
                model_available_s=data["model_available_s"],
                independent_epochs=data["independent_epochs"],
            )
        )
    )


def verify_snapshot(packet, *, expected_sha256=None):
    data = _open(packet, SNAPSHOT, expected_sha256)
    archive = _seal(dict({k: v for k, v in data.items() if k != "cutoff_s"}, schema=ARCHIVE))
    if select_snapshot(archive, cutoff_s=data["cutoff_s"])["sha256"] != packet["sha256"]:
        raise ValueError("Snapshot contains unavailable rows or an inconsistent cutoff")
    return data


def bind_snapshot(packet, problem_sha256, rows, samples, expected_sha256):
    """Bind the normalized issued problem and recover delivery clocks by observation ID."""
    data = verify_snapshot(packet, expected_sha256=expected_sha256)
    if canonical_digest(data["problem"]) != problem_sha256:
        raise ValueError("Snapshot does not match the complete issued problem")
    latest = data["model_available_s"]
    by_epoch = {}
    for row in rows:
        raw = row["raw"]
        arrival = data["available_s"][raw["measurement_id"]]
        row["available_s"] = arrival
        latest = max(latest, arrival)
        by_epoch[raw["time_s"]] = latest
    for sample in samples:
        sample["inputs_available_s"] = by_epoch[sample["conditioned_through_s"]]
    return dict(
        snapshot_sha256=packet["sha256"],
        cutoff_s=data["cutoff_s"],
        model_available_s=data["model_available_s"],
        independent_epochs=data["independent_epochs"],
    )


def screen_limit(data):
    """Return the first unsupported property of an otherwise verified snapshot."""
    p = data["problem"]
    if not data["independent_epochs"]:
        return "Unknown dependence between observation epochs"
    rows = p["measurements"]
    if (
        p.get("parameters")
        or len({r["time_s"] for r in rows}) != len(rows)
        or any(r["kind"] != "pv" or len(r["vector"]) != 6 for r in rows)
    ):
        return "Use one six-component Cartesian observation per epoch and no augmented parameters"
    return None
