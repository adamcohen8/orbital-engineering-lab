"""Versioned full-force tracking-to-forecast workflow, with an append-only ledger.

The shared sequential owner performs estimation. This module owns contracts,
source identity, simultaneous-epoch assembly, revision transactions and replay.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import platform
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from sim.estimation.augmented_dynamics import AugmentedONPDynamics, AugmentedParameter, canonical_digest
from sim.estimation.covariance import validate_covariance
from sim.estimation.maneuver_detection import chi_square_threshold
from sim.estimation.measurement_evidence import slr_visibility, verify_observation
from sim.estimation.partitioning import validate_selected_observations
from sim.estimation.sequential_od import SequentialODConfig, run_sequential_orbit_od
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.observations import ObservationPacket
from sim.pro_tracking_od.batch import acquire_slr, validate_slr_acquisition
from sim.rust_orbit_backend import native_extension_path
from sim.slr_tracking import _require_single_slr_target
from sim.utils.io import sha256_regular_file_nofollow

SCHEMA = "oel.tracking_od_continuous.v1"
ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def file_sha(path):
    return sha256_regular_file_nofollow(Path(path).resolve(), max_bytes=1024**3)[0]


def source_identity():
    files = [
        Path(__file__),
        ROOT / "slr_tracking.py",
        ROOT / "observation_contracts.py",
        ROOT / "tracking_data.py",
        ROOT / "interchange/ccsds_tdm.py",
        ROOT / "pro_slr_od/media.py",
        ROOT / "pro_slr_od/measurement_noise.py",
        ROOT / "data_io/time.py",
        ROOT / "pro_tracking_od/core.py",
        ROOT / "pro_tracking_od/batch.py",
        ROOT / "pro_tracking_od/revisions.py",
        ROOT / "pro_tracking_od/radio_inputs.py",
        ROOT / "data_io/tracking.py",
        ROOT / "pro_tracking_od/slr_inputs.py",
        ROOT / "pro_tracking_od/station_coordinates.py",
        ROOT / "pro_tracking_od/__main__.py",
        ROOT / "rust_orbit_backend.py",
        ROOT / "rust_estimation_backend.py",
        ROOT / "utils/io.py",
    ]
    files += sorted((ROOT / "estimation").glob("*.py"))
    # Bind the maintained numerical owners as well as the orchestration layer.
    files += sorted((ROOT / "dynamics/orbit").glob("*.py"))
    files += sorted((ROOT / "pro_perturbations").glob("*.py"))
    files += [ROOT / "runtime/satellite_factory.py"]
    result = {str(p.relative_to(ROOT.parent)): file_sha(p) for p in files}
    try:
        package = importlib.import_module("oel_rust_orbit")
    except ImportError:
        pass
    else:
        # Package wheels expose a Python shim at __file__. Verify the loaded
        # binary as well, since different builds can share that same shim.
        native = native_extension_path()
        result["native"] = file_sha(native)
        if Path(package.__file__).resolve() != native:
            result["native_package"] = file_sha(package.__file__)
    return {"files": result, "python": sys.version, "numpy": np.__version__, "platform": platform.platform()}


def verify_sources(receipts):
    for receipt in receipts:
        if set(receipt) != {"path", "sha256", "bytes", "role"}:
            raise ValueError("source receipts require path, sha256, bytes and role")
        digest, size = sha256_regular_file_nofollow(Path(receipt["path"]), max_bytes=1024**3)
        if size != receipt["bytes"] or digest != receipt["sha256"]:
            raise ValueError("tracking input source receipt mismatch")


def dynamics_from_scenario(raw, object_id, *, parameters=(), step_s=20.0, spectral_density=(0.0, 0.0, 0.0), events=(), maneuver_control=None):
    from sim.api import SimulationSession
    from sim.dynamics.model import OrbitalAttitudeDynamics
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.scenarios import ScenarioArtifact

    artifact = ScenarioArtifact.from_dict(copy.deepcopy(raw))
    session = SimulationSession.from_config(artifact, history_mode="dynamic")
    if session.reset() is None:
        raise ValueError("continuous OD requires a single-run validated passive scenario")
    engine = session._engine
    if (
        set(engine.agents) != {object_id}
        or engine.collision_stepper is not None
        or engine.system_force_stepper is not None
    ):
        raise ValueError("continuous OD requires one uncoupled object")
    agent = engine.agents[object_id]
    dynamics = agent.dynamics
    if (
        agent.bridge is not None
        or type(dynamics) is not OrbitalAttitudeDynamics
        or dynamics.resource_model is not None
        or dynamics.propagate_attitude
        and engine.attitude_enabled
        or dynamics.geometry_area_profile is not None
        or dynamics.use_rectangular_prism_for_aero_srp
    ):
        raise ValueError("continuous OD requires standard passive ONP without resource/attitude-dependent forces")
    if raw["objects"][object_id].get("flight_software", {}).get("stack") != "fsw.passive":
        raise ValueError("continuous OD requires the explicit fsw.passive stack")
    allowed_modules = {
        "sim.dynamics.orbit.propagator",
        "sim.pro_perturbations.schwarzschild",
        "sim.pro_perturbations.solid_earth_tides",
        "sim.pro_perturbations.ocean_tides",
        "sim.pro_perturbations.earth_radiation",
    }
    if any(plugin.__module__ not in allowed_modules for plugin in dynamics.orbit_propagator.plugins):
        raise ValueError("continuous OD supports only maintained built-in/precision force owners")
    context = OrbitContext(dynamics.mu_km3_s2, agent.truth.mass_kg, dynamics.area_m2, dynamics.cd, dynamics.cr)
    env = engine.satellite_stepper.passive_history._environment(agent)
    assets = {}

    def bind_paths(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                bind_paths(v, k)
        elif isinstance(value, list):
            for v in value:
                bind_paths(v, key)
        elif isinstance(value, str) and ("path" in key or key.endswith("_file")):
            candidate = Path(value)
            if candidate.is_file():
                assets[str(candidate.resolve())] = file_sha(candidate)

    bind_paths(raw)
    return AugmentedONPDynamics(
        propagator=dynamics.orbit_propagator,
        context=context,
        environment=env,
        parameters=parameters,
        step_s=step_s,
        acceleration_spectral_density=spectral_density,
        events=events,
        maneuver_control=maneuver_control,
        model_identity={"scenario_sha256": canonical_digest(raw), "assets": assets, "sources": source_identity()},
    )


def normalize_rows(rows):
    by_id = {}
    duplicates = 0
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError("each tracking row must be a JSON object")
        row = copy.deepcopy(dict(raw))
        if not isinstance(row.get("measurement_id"), str) or not row["measurement_id"]:
            raise ValueError("each tracking row requires an explicit measurement_id")
        if isinstance(row.get("time_s"), (bool, np.bool_)):
            raise ValueError("tracking epochs must be finite and nonnegative")
        try:
            time_s = float(row["time_s"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("tracking epochs must be finite and nonnegative") from exc
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("tracking epochs must be finite and nonnegative")
        row["time_s"] = time_s
        key = row["measurement_id"]
        if key in by_id:
            if canonical_digest(row) != canonical_digest(by_id[key]):
                raise ValueError("conflicting duplicate measurement_id")
            duplicates += 1
        by_id[key] = row
    _require_single_slr_target([row for row in by_id.values() if row.get("kind") == "slr"])
    return sorted(by_id.values(), key=lambda r: (r["time_s"], r["measurement_id"])), duplicates


def _covariances_by_epoch(raw):
    if not isinstance(raw, Mapping):
        raise ValueError("epoch_covariances must be a mapping keyed by epoch seconds")
    result = {}
    for key, value in raw.items():
        try:
            epoch = float(key)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("epoch covariance key must be a finite epoch in seconds") from exc
        if not np.isfinite(epoch) or epoch < 0 or isinstance(key, bool) or value is None:
            raise ValueError("epoch covariance requires a finite nonnegative epoch and a matrix")
        name = str(epoch if epoch else 0.0)
        if name in result:
            raise ValueError("duplicate epoch covariance keys for the same measurement time")
        result[name] = value
    return result


def epoch_rows(rows, *, independent, epoch_covariances):
    covariances = _covariances_by_epoch(epoch_covariances)
    groups = []
    previous_time = None
    previous_id = None
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each tracking row must be a JSON object")
        raw_time = row.get("time_s")
        if isinstance(raw_time, (bool, np.bool_)):
            raise ValueError("tracking epochs must be finite and nonnegative")
        try:
            time_s = float(raw_time)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("tracking epochs must be finite and nonnegative") from exc
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("tracking epochs must be finite and nonnegative")
        measurement_id = row.get("measurement_id")
        if previous_time is not None:
            if time_s < previous_time:
                raise ValueError("tracking rows must be ordered by epoch and measurement_id")
            if (
                time_s == previous_time
                and isinstance(previous_id, str)
                and isinstance(measurement_id, str)
                and measurement_id < previous_id
            ):
                raise ValueError("tracking rows must be ordered by epoch and measurement_id")
        if not groups or groups[-1]["time_s"] != time_s:
            groups.append({"time_s": time_s, "epoch_rows": [], "independent_measurements": independent})
        groups[-1]["epoch_rows"].append(row)
        previous_time, previous_id = time_s, measurement_id
    for group in groups:
        key = str(float(group["time_s"]) or 0.0)
        if key in covariances:
            group["epoch_covariance"] = covariances.pop(key)
    if covariances:
        raise ValueError("epoch covariance does not match a supplied measurement time")
    return groups


def validate_problem(problem):
    allowed = {
        "schema",
        "object_id",
        "scenario",
        "initial_state",
        "initial_covariance",
        "parameters",
        "events",
        "maneuver_control",
        "step_s",
        "acceleration_spectral_density",
        "gate_probability",
        "measurements",
        "closed_through_s",
        "fit_through_s",
        "independent_measurements",
        "epoch_covariances",
        "sources",
        "frame_model",
        "eop_path",
        "inertial_frame",
        "epoch_jd_utc",
        "analysis_mode",
        "slr_acquisition",
        "slr_min_elevation_deg",
        "gnss_product",
        "editing",
        "batch_policy",
    }
    if set(problem) - allowed or problem.get("schema") != SCHEMA:
        raise ValueError("unsupported continuous OD schema or unknown fields")
    if problem.get("inertial_frame") not in {"GCRF", "EME2000"}:
        raise ValueError("declare the exact GCRF or EME2000 inertial frame")
    if isinstance(problem["epoch_jd_utc"], (bool, np.bool_)) or not np.isfinite(problem["epoch_jd_utc"]):
        raise ValueError("declare an absolute UTC state epoch")
    if not isinstance(problem.get("independent_measurements"), bool):
        raise ValueError("declare simultaneous measurement independence explicitly")
    if problem.get("analysis_mode", "frozen_holdout") not in {"frozen_holdout", "continuous"}:
        raise ValueError("analysis mode must be frozen_holdout or continuous")
    if problem.get("analysis_mode") == "continuous" and problem["fit_through_s"] != problem["closed_through_s"]:
        raise ValueError("continuous analysis assimilates every closed epoch; use frozen_holdout for qualification")
    if len(problem["measurements"]) > 20000 or len(problem.get("parameters", [])) > 32:
        raise ValueError("continuous OD exceeds the bounded observation/parameter envelope")
    if (
        isinstance(problem["closed_through_s"], (bool, np.bool_))
        or not np.isfinite(problem["closed_through_s"])
        or problem["closed_through_s"] < 0
        or problem["closed_through_s"] > 30 * 86400
    ):
        raise ValueError("continuous OD arc must be bounded to 30 days")
    duration_s = problem["scenario"]["simulator"]["duration_s"]
    if (
        isinstance(duration_s, (bool, np.bool_))
        or not np.isfinite(duration_s)
        or duration_s <= 0
        or problem["closed_through_s"] > duration_s
    ):
        raise ValueError("continuous OD arc must be inside the declared scenario duration")
    rows, duplicates = normalize_rows(problem["measurements"])
    if (
        not rows
        or rows[0]["time_s"] != 0
        or not np.isfinite(problem["closed_through_s"])
        or problem["closed_through_s"] < rows[-1]["time_s"]
    ):
        raise ValueError("ledger must begin at zero and close every supplied epoch")
    if (
        isinstance(problem["fit_through_s"], (bool, np.bool_))
        or not np.isfinite(problem["fit_through_s"])
        or not 0 < problem["fit_through_s"] <= duration_s
    ):
        raise ValueError("fit boundary must be positive and inside the declared scenario arc")
    if not 0 < problem.get("gate_probability", 0.999) < 1:
        raise ValueError("invalid fixed innovation gate probability")
    verify_sources(problem.get("sources", []))
    parameters = [AugmentedParameter(**p) for p in problem.get("parameters", [])]
    model = dynamics_from_scenario(
        problem["scenario"],
        problem["object_id"],
        parameters=parameters,
        step_s=problem["step_s"],
        spectral_density=problem["acceleration_spectral_density"],
        events=problem.get("events", []),
        maneuver_control=problem.get("maneuver_control"),
    )
    if "maneuver_control" in problem:
        if model.schedule is None or "slr_acquisition" in problem:
            raise ValueError("Maneuver mode requires explicit control and an independent initial state")
        if any(t > problem["scenario"]["simulator"]["duration_s"] for t in model.boundaries):
            raise ValueError("Command or state boundary exceeds the declared scenario")
    state = np.asarray(problem["initial_state"], dtype=float)
    if state.shape != (len(model.state_names),) or not np.all(np.isfinite(state)):
        raise ValueError("initial state must match declared augmented slots")
    validate_covariance(problem["initial_covariance"], len(state))
    scenario_epoch = problem["scenario"]["simulator"].get("initial_jd_utc")
    if scenario_epoch != problem["epoch_jd_utc"]:
        raise ValueError("scenario and estimation state epochs must agree exactly")
    from sim.dynamics.orbit.frames import frame_context_from_mapping

    frame_context = frame_context_from_mapping(
        problem["scenario"]["simulator"].get("frames", {}), jd_utc_start=problem["epoch_jd_utc"], source="continuous_od"
    )
    measurement = TrackingMeasurementModel(
        model,
        frame_context=frame_context,
        frame_model=problem.get("frame_model", "simple"),
        eop_path=problem.get("eop_path"),
        inertial_frame=problem["inertial_frame"],
        target=problem["object_id"],
        slr_min_elevation_deg=problem.get("slr_min_elevation_deg"),
    )
    source_digests = {r["sha256"] for r in problem.get("sources", [])}
    for row in rows:
        verify_observation(row, problem["inertial_frame"])
        if row["kind"] == "radio":
            from sim.estimation.radiometric import validate_radio

            validate_radio(row, problem["object_id"])
            if (
                row["observable"] == "doppler"
                and row["time_s"] > problem["fit_through_s"]
                and row["time_s"] - row["integration_interval_s"] < problem["fit_through_s"] - 1e-10
            ):
                raise ValueError("Withheld count straddles the fit boundary")
        if "source_sha256" in row and row["source_sha256"] not in source_digests:
            raise ValueError("Observation source digest must bind a retained input receipt")
        if row.get("source_format") == "ccsds_tdm_2_0_kvn" and row.get("participants") != [
            problem["object_id"],
            row["station_id"],
        ]:
            raise ValueError("TDM participants differ from the estimation problem")
        validate_selected_observations((row,), fitting=row["time_s"] <= problem["fit_through_s"])
        station_source = row.get("station_metadata", {}).get("source_sha256")
        if station_source and station_source not in source_digests:
            raise ValueError("Station coordinates must bind a retained input receipt")
        for entry in row.get("corrections", {}).values():
            if entry.get("status") in {"applied", "model"} and entry.get("source_sha256") not in source_digests:
                raise ValueError("correction provenance must bind a retained source file")
        if "time_jd_utc" in row and abs((row["time_jd_utc"] - problem["epoch_jd_utc"]) * 86400 - row["time_s"]) > 5e-5:
            raise ValueError("tracking UTC and relative epochs disagree")
        if row.get("inertial_frame", problem["inertial_frame"]) != problem["inertial_frame"]:
            raise ValueError("tracking row inertial frame differs from the declared contract")
    from sim.estimation.mixed_gnss import bind_gnss
    from sim.estimation.weighting import prepare_tracking_groups
    from sim.pro_tracking_od.batch import batch_policy

    batch_policy(problem)
    prepared = copy.deepcopy(rows)
    bind_gnss(prepared, problem, measurement)
    groups = epoch_rows(
        prepared, independent=problem["independent_measurements"], epoch_covariances=problem.get("epoch_covariances", {})
    )
    groups, measurement.side, measurement.decisions = prepare_tracking_groups(
        groups, problem.get("editing", {}), problem["fit_through_s"]
    )
    fit = [g for g in groups if g["time_s"] <= problem["fit_through_s"]]
    if "slr_acquisition" in problem:
        if problem.get("editing") or problem.get("batch_policy"):
            raise ValueError("SLR acquisition requires an unedited data-only prefix")
        validate_slr_acquisition(problem, fit, model)
    if len(fit) < 3:
        raise ValueError("continuous OD requires at least three distinct fit epochs")
    return rows, groups, model, measurement, duplicates


def run_continuous_tracking_od(problem, output_dir, *, append=False):
    return _publish(problem, output_dir, append=append)


def revise_continuous_tracking_od(problem, output_dir, *, parent_sha256, reason):
    """Issue a complete corrected snapshot against a specific published parent."""
    return _publish(problem, output_dir, append=False, change=dict(parent_sha256=parent_sha256, reason=reason))


def _publish(problem, output_dir, *, append, change=None):
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Exclusive writer lock; a stale lock requires explicit inspection, never automatic stealing.
    lock = root / ".writer.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, str(os.getpid()).encode())
        return _run_locked(copy.deepcopy(problem), root, append=append, change=change)
    finally:
        os.close(fd)
        lock.unlink()


def _verified_revision(directory, *, pointer=None):
    """Validate retained receipts before consuming or publishing a revision."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError("invalid tracking manifest receipt")
    if pointer is not None and canonical_digest(pointer) != canonical_digest(manifest):
        raise ValueError("tracking manifest receipt does not match current.json")
    index = manifest.get("index")
    if (
        manifest.get("schema") != SCHEMA
        or type(index) is not int
        or index < 0
        or directory.name != f"revision-{index:06d}"
        or manifest.get("revision") != directory.name
    ):
        raise ValueError("tracking revision identity mismatch")
    parent = manifest.get("parent")
    if index == 0:
        if parent is not None:
            raise ValueError("tracking revision zero cannot declare a parent")
    elif (
        not isinstance(parent, str)
        or len(parent) != 64
        or any(character not in "0123456789abcdef" for character in parent)
    ):
        raise ValueError("tracking revision parent digest is invalid")
    problem = json.loads((directory / "problem.json").read_text())
    if canonical_digest(problem) != manifest.get("problem_sha256"):
        raise ValueError("prior tracking problem receipt mismatch")
    if file_sha(directory / "filter_checkpoint.json") != manifest.get("checkpoint_sha256"):
        raise ValueError("checkpoint source receipt mismatch")
    if file_sha(directory / "result.json") != manifest.get("result_sha256"):
        raise ValueError("replay result receipt mismatch")
    if file_sha(directory / "filter/review/run.sqlite") != manifest.get("review_sha256"):
        raise ValueError("review-store receipt mismatch")
    return manifest, problem


def _published_revision(root):
    pointer = json.loads((root / "current.json").read_text())
    index = pointer.get("index") if isinstance(pointer, dict) else None
    if type(index) is not int or index < 0:
        raise ValueError("invalid tracking revision index")
    current_directory = root / f"revision-{index:06d}"
    if not current_directory.is_dir():
        raise ValueError("Missing published tracking revision")
    manifest, problem = _verified_revision(current_directory, pointer=pointer)
    child = manifest
    for parent_index in range(index - 1, -1, -1):
        parent_directory = root / f"revision-{parent_index:06d}"
        if not parent_directory.is_dir():
            raise ValueError("Missing tracking revision parent")
        parent, _ = _verified_revision(parent_directory)
        if canonical_digest(parent) != child["parent"]:
            raise ValueError("Broken tracking revision ancestry")
        child = parent
    return manifest, problem


def _run_locked(problem, root, *, append, change=None):
    current = root / "current.json"
    previous = None
    if change is not None:
        if not current.exists():
            raise ValueError("Missing revision parent")
        previous, old = _published_revision(root)
        if source_identity() != previous["sources"]:
            raise ValueError("Revision source/runtime drift")
    elif current.exists():
        if not append:
            raise ValueError("existing tracking ledger requires explicit append")
        previous, old = _published_revision(root)
        if source_identity() != previous["sources"]:
            raise ValueError("estimation source/runtime drift; freeze a new candidate")
        mutable = {"measurements", "closed_through_s", "events", "epoch_covariances", "sources"}
        immutable = (set(old) | set(problem)) - mutable
        defaults = {"analysis_mode": "frozen_holdout", "gate_probability": 0.999,
                    "frame_model": "simple", "parameters": []}
        if old.get("analysis_mode") == "continuous":
            immutable.discard("fit_through_s")
            if problem["fit_through_s"] < old["fit_through_s"]:
                raise ValueError("continuous fit boundary cannot move backwards")
        if any(canonical_digest(problem.get(k, defaults.get(k))) != canonical_digest(old.get(k, defaults.get(k)))
               for k in immutable):
            raise ValueError("append cannot change initial conditions, physics, parameters, fit boundary or gates")
        old_events = [e for e in old.get("events", []) if e["time_s"] <= old["closed_through_s"]]
        new_events = [e for e in problem.get("events", []) if e["time_s"] <= old["closed_through_s"]]
        if canonical_digest(old_events) != canonical_digest(new_events):
            raise ValueError("append cannot change the event digest for closed epochs")
        old_rows, _ = normalize_rows(old["measurements"])
        new_rows, _ = normalize_rows(problem["measurements"])
        known = {r["measurement_id"]: r for r in old_rows}
        for row in new_rows:
            if row["measurement_id"] not in known and row["time_s"] <= old["closed_through_s"]:
                raise ValueError("cannot append a measurement to an already closed epoch")
        if problem["closed_through_s"] < old["closed_through_s"]:
            raise ValueError("closed watermark cannot move backwards")
        problem["measurements"] = old_rows + new_rows
        problem["sources"] = list(
            {canonical_digest(r): r for r in old.get("sources", []) + problem.get("sources", [])}.values()
        )
        # Epoch covariance for closed epochs cannot be rewritten or omitted.
        merged = _covariances_by_epoch(old.get("epoch_covariances", {}))
        for k, v in _covariances_by_epoch(problem.get("epoch_covariances", {})).items():
            if float(k) <= old["closed_through_s"] and (k not in merged or canonical_digest(v) != canonical_digest(merged[k])):
                raise ValueError("cannot change processed epoch covariance")
            merged[k] = v
        problem["epoch_covariances"] = merged
    rows, groups, dynamics, measurement, duplicates = validate_problem(problem)
    problem["measurements"] = rows
    plan, prefix = None, None
    if change is not None:
        from sim.pro_tracking_od.revisions import revision_plan

        plan, prefix = revision_plan(root, previous, old, problem, groups, measurement, change)
    revision = f"revision-{0 if previous is None else previous['index'] + 1:06d}"
    stage = root / (revision + ".building")
    build_identity = {"problem_sha256": canonical_digest(problem), "dynamics": dynamics.identity()}
    if plan:
        build_identity["revision_plan"] = plan
    if (root / revision).exists():
        # Recover a completed revision whose atomic pointer was not yet published.
        completed = root / revision
        manifest, _ = _verified_revision(completed)
        if (
            manifest["problem_sha256"] != canonical_digest(problem)
            or manifest.get("revision_plan") != plan
            or manifest["sources"] != source_identity()
            or manifest["parent"] != (None if previous is None else canonical_digest(previous))
        ):
            raise ValueError("unpublished revision identity mismatch; retain for inspection")
        write(root / "current.next.json", manifest)
        os.replace(root / "current.next.json", current)
        return json.loads((completed / "result.json").read_text())
    recovering = stage.exists()
    if recovering:
        if (json.loads((stage / "build_identity.json").read_text()) != build_identity
                or canonical_digest(json.loads((stage / "problem.json").read_text())) != build_identity["problem_sha256"]):
            raise ValueError("incomplete revision request/source drift; preserve and use a new output")
    else:
        stage.mkdir(exist_ok=False)
        write(stage / "build_identity.json", build_identity)
        write(stage / "problem.json", problem)
    checkpoint = stage / "filter_checkpoint.json"
    if previous and not recovering and change is None:
        prior_checkpoint = root / previous["revision"] / "filter_checkpoint.json"
        shutil.copyfile(prior_checkpoint, checkpoint)
    fit = [g for g in groups if g["time_s"] <= problem["fit_through_s"]]
    acquisition = None
    initial, covariance = problem["initial_state"], problem["initial_covariance"]
    if "slr_acquisition" in problem:
        acquisition = acquire_slr(problem, fit, dynamics, measurement)
        initial, covariance = acquisition["first_filter_state"], acquisition["first_filter_covariance"]
        fit = fit[acquisition["policy"]["epochs"] :]
    first_transition = np.eye(len(initial))
    if acquisition is None and fit[0]["time_s"] > 0:
        initial, first_transition, q = dynamics.predict(np.asarray(initial, float), 0., fit[0]["time_s"])
        covariance = dynamics.stabilize(first_transition @ covariance @ first_transition.T + q)
    config = SequentialODConfig(
        numeric_backend=dynamics.propagator.numeric_backend,
        reinitialize_after_maneuver=False,
        **({"checkpoint_interval": 8} if dynamics.schedule else {}),
        integration_substep_s=problem["step_s"],
        innovation_gate_probability=problem.get("gate_probability", 0.999),
    )
    report = run_sequential_orbit_od(
        ObservationPacket({"object_id": problem["object_id"], "frame": "ECI", "observations": fit}),
        initial_state_eci_km_s=initial,
        initial_covariance=covariance,
        config=config,
        propagator=dynamics.propagator,
        orbit_context=dynamics.context,
        measurement_model=measurement,
        measurement_model_id=SCHEMA,
        dynamics_model=dynamics,
        checkpoint_path=checkpoint,
        resume=checkpoint.exists(),
        allow_append=True,
        _verified_prefix=None if checkpoint.exists() else prefix,
    )
    terminal = report["records"][-1]
    x, p, t = np.asarray(terminal["filtered_state"]), np.asarray(terminal["filtered_covariance"]), terminal["time_s"]
    forecasts = []
    holdout_evidence = []
    for row in groups:
        if row["time_s"] <= problem["fit_through_s"]:
            continue
        x, phi, q = dynamics.predict(x, t, row["time_s"] - t)
        p = dynamics.stabilize(phi @ p @ phi.T + q)
        t = row["time_s"]
        v = measurement.evaluate(row, x)
        holdout_evidence.append(dict(v, decision="withheld"))
        h, r, y = (np.asarray(v[k]) for k in ("jacobian", "covariance", "innovation"))
        s = h @ p @ h.T + r
        np.linalg.cholesky(s)
        forecasts.append(
            {
                "time_s": t,
                "state": x.tolist(),
                "covariance": p.tolist(),
                "innovation": y.tolist(),
                "innovation_covariance": s.tolist(),
                "nis": float(y @ np.linalg.solve(s, y)),
                "nis_threshold": chi_square_threshold(len(y), problem.get("gate_probability", 0.999)),
                "assimilated": False,
            }
        )
    # Data-only observability, scaled by declared prior sigmas. Priors and
    # covariance inflation cannot manufacture force-parameter information.
    cumulative = first_transition
    design = []
    fit_evidence = []
    for group, record in zip(fit, report["records"], strict=True):
        cumulative = np.asarray(record["transition_from_previous"]) @ cumulative
        value = measurement.evaluate(group, np.asarray(record["predicted_state"]))
        decision = "accepted" if record["measurement_accepted"] else "rejected"
        fit_evidence.append(dict(value, decision=decision))
        if record["measurement_accepted"]:
            design.append(np.linalg.solve(np.linalg.cholesky(value["covariance"]), value["jacobian"] @ cumulative))
    scales = np.sqrt(np.diag(covariance if acquisition else problem["initial_covariance"]))
    scaled = np.vstack(design) * scales if design else np.empty((0, len(scales)))
    _u, singular, vt = np.linalg.svd(scaled, full_matrices=scaled.shape[0] < scaled.shape[1])
    threshold = max(float(singular.max(initial=0.)) * 1e-8, 1e-3)
    rank = int(np.count_nonzero(singular > threshold))
    null = vt[rank:]
    weak = [
        name
        for i, name in enumerate(dynamics.state_names[6:], 6)
        if dynamics.parameters[i - 6].estimate
        and (
            np.linalg.norm(null[:, i]) > 0.01
            or terminal["filtered_covariance"][i][i] > 0.9 * problem["initial_covariance"][i][i]
        )
    ]
    final_p = np.array(terminal["filtered_covariance"])
    sigmas = np.sqrt(np.diag(final_p))
    denom = np.outer(sigmas, sigmas)
    report["identifiability"] = {
        "parameter_order": list(dynamics.state_names),
        "terminal_correlation": np.divide(final_p, denom, out=np.zeros_like(final_p), where=denom > 0).tolist(),
        "initial_sigma": scales.tolist(),
        "terminal_sigma": sigmas.tolist(),
        "accepted_epochs": report["accepted_count"],
        "data_rank": rank,
        "dimension": len(dynamics.state_names),
        "scaled_singular_values": singular.tolist(),
        "rank_threshold": threshold,
        "weak_estimated_parameters": weak,
        "parameter_claim_gate_passed": not weak and rank == len(scales),
    }
    if acquisition is not None:
        report["slr_acquisition"] = acquisition
        report["identifiability"]["scope"] = "post_acquisition_filter_only"
    report.update(
        workflow_schema=SCHEMA,
        holdout=forecasts,
        measurement_evidence={"prior": fit_evidence, "holdout": holdout_evidence},
        duplicate_rows_ignored=duplicates,
        qualification={"empirically_calibrated": False, "operationally_qualified": False},
        uncertainty_policy="full joint state/parameter covariance; inactive slots retained as consider states",
    )
    all_evidence = dict(report["measurement_evidence"])
    if acquisition is not None:
        all_evidence["acquisition"] = acquisition["batch"]["measurement_evidence"]["fit"]
    from sim.estimation.residual_audit import tracking_audit

    states = {0.: (np.asarray(problem["initial_state"], float), np.asarray(problem["initial_covariance"]))}
    audit = [(v, None, "acquisition") for v in all_evidence.get("acquisition", [])]
    for v, record in zip(fit_evidence, report["records"], strict=True):
        audit.append((v, np.asarray(record["predicted_covariance"]), v["decision"]))
        states[record["time_s"]] = (np.asarray(record["filtered_state"]), np.asarray(record["filtered_covariance"]))
    for v, forecast in zip(holdout_evidence, forecasts, strict=True):
        audit.append((v, np.asarray(forecast["covariance"]), "withheld"))
    priors = {r["time_s"]: (np.asarray(r["predicted_state"]), np.asarray(r["predicted_covariance"]))
              for r in report["records"]}
    report["tracking_audit"] = tracking_audit(measurement, audit, states, sequential=True, priors=priors)
    visibility = slr_visibility(all_evidence)
    if visibility:
        report["slr_visibility"] = visibility
        gates = report["quality_gates"]
        gates["slr_above_horizon"] = visibility["below_horizon"] == 0
        # Require the same minimum number of update epochs after editing
        # that continuous OD requires when admitting the filter arc.
        gates["minimum_filter_epochs_accepted"] = report["accepted_count"] >= 3
        if not gates["slr_above_horizon"] or not gates["minimum_filter_epochs_accepted"]:
            gates["evidence_status"] = "review_required"
    from sim.estimation.sequential_od import _write_artifacts

    # Resolve from filter/review/run.sqlite so the pointer survives atomic
    # publication and copying a complete vintage into another workspace.
    _write_artifacts(stage / "filter", report, report["records"], review_report_ref="../../result.json")
    report["review_store"] = "filter/review/run.sqlite"
    write(stage / "result.json", report)
    sources = source_identity()
    verify_sources(problem.get("sources", []))
    if sources != dynamics.model_identity["sources"] or any(
        file_sha(path) != digest for path, digest in dynamics.model_identity["assets"].items()
    ):
        raise ValueError("source drift during estimation; retain the incomplete revision")
    manifest = {
        "schema": SCHEMA,
        "index": int(revision.split("-")[-1]),
        "revision": revision,
        "problem_sha256": canonical_digest(problem),
        "sources": sources,
        "checkpoint_sha256": file_sha(checkpoint),
        "result_sha256": file_sha(stage / "result.json"),
        "review_sha256": file_sha(stage / "filter/review/run.sqlite"),
        "parent": None if previous is None else canonical_digest(previous),
    }
    if plan:
        manifest["revision_plan"] = plan
    write(stage / "manifest.json", manifest)
    stage.rename(root / revision)
    write(root / "current.next.json", manifest)
    os.replace(root / "current.next.json", current)
    return report


def replay_continuous_tracking_od(output_dir, replay_dir):
    root = Path(output_dir).resolve()
    current, problem = _published_revision(root)
    if source_identity() != current["sources"]:
        raise ValueError("replay problem or source identity mismatch")
    result = root / current["revision"] / "result.json"
    fresh = run_continuous_tracking_od(problem, replay_dir)
    old = json.loads(result.read_text())
    # Duplicate delivery counts are ingestion evidence, not numerical semantics.
    fresh.pop("duplicate_rows_ignored", None)
    old.pop("duplicate_rows_ignored", None)
    if canonical_digest(fresh) != canonical_digest(old):
        raise ValueError("authoritative continuous tracking replay differs")
    return {"status": "replay_verified", "result_sha256": current["result_sha256"]}
