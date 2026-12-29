"""Owner-only deterministic docking replay and export of the original review."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .archive import Recording, pack
from .contracts import Error


def source_identity():
    from sim.receipts.environment import capture

    value = capture()["oel"]["source_identity"]
    if not value:
        raise Error("unknown_engine")
    return value


def check_profile(config):
    from sim.config.object_refs import configured_objects

    cfg = config.scenario
    objects = configured_objects(cfg)
    pair = cfg.simulator.docking
    review = cfg.outputs.review
    if (not pair or not pair.get("commanded") or len(objects) != 2 or not review.get("enabled")
            or review.get("detail") != "full"):
        raise Error("docking_review_required")
    for role, module, name in (("probe", "manual_docking", "ManualDockingStack"),
                               ("receiver", "docking_example", "CooperativeDockingStack")):
        stack = objects[pair[role]["object_id"]].flight_software
        if (not stack or stack.module != "sim.flight_software." + module or stack.class_name != name
                or stack.hardware_profile != "hardware.ideal_wrench.v1"):
            raise Error("unsupported_reproduction_stack")


def _evidence(payload, vehicle):
    """Digest the actual stack boundary, retaining every simulated clock field."""
    evidence = payload["flight_software_evidence_by_object"]
    h = hashlib.sha256()
    pilot = []
    for key, tables in sorted(evidence.items()):
        for table, rows in sorted(tables.items()):
            h.update(pack([key, table, len(rows)]))
            for row in rows:
                if table == "input_events":
                    packet = row["packet_id"]
                    if packet["source_id"] == "ril/pilot" and key == vehicle and row["kind"] == "pilot_input":
                        pilot.append(packet["sequence"])
                    elif (not packet["source_id"].startswith(key + "/")
                          or row["kind"] not in ("measurement", "actuator_receipt", "actuator_telemetry")):
                        raise Error("unrecorded_external_input")
                if table == "invocations":
                    tasks = [{k: v for k, v in t.items() if k != "host_execution_duration_ns"}
                             for t in row["task_releases"]]
                    row = dict(row, task_releases=tasks)
                h.update(pack(row))
    return dict(fsw_sha256=h.hexdigest(), pilot_ticks=pilot)


def _file_digest(path):
    if not path.is_file() or path.is_symlink():
        raise Error("review_mismatch")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def completed(host, count):
    from sim.review import scene

    if not host.session.done:
        raise Error("incomplete_recording")
    root = Path(host.session.config.scenario.outputs.output_dir)
    result = host.session.result or host.session.run()
    source = scene.open_run(root).source
    receipt = result.payload["receipt_verification"]
    # Flight registers exactly one publisher. Its commands are pinned by the
    # RIL archive, while the scenario-only receipt remains nonportable. The
    # receipt deduplicates limitations, so check for other live sources too.
    if (source.samples != count or source.status != "recorded" or source.database_sha256 != receipt["observed_sha256"]
            or receipt.get("review_status") != "available" or receipt.get("status") != "nonportable"
            or receipt.get("limitations") != ["Live flight software input"]
            or host._flight is None or host.session.live_fsw_input_changes != 1):
        raise Error("review_mismatch")
    return dict(review=asdict(source), docking_sha256=_file_digest(root / "docking.json"),
                **_evidence(result.payload, host._flight.vehicle))


def _full(recording):
    if not isinstance(recording, Recording) or recording.manifest["mode"] != "reproducible":
        raise Error("presentation_only")
    return recording.manifest


def reexecute(recording, config, destination):
    """Apply each dispatched sample once through a fresh local pilot. No live lease is restored."""
    from sim.receipts.scenario import effective_identity_digest

    from .pilot import PilotGrant
    from .recording import DOCKING
    from .runtime import Runtime, engine_version
    from .views import ViewGrant

    meta = _full(recording)
    terminal = meta["terminal"]
    if meta["engine"] != engine_version() or meta["source_sha256"] != source_identity():
        raise Error("recording_engine")
    if (config.scenario_name != meta["scenario"] or str(config.scenario.metadata.get("seed", 123)) != meta["seed"]
            or effective_identity_digest(config.scenario) != meta["config_sha256"]):
        raise Error("recording_config")
    check_profile(config)
    ids = tuple(item["id"] for item in meta["catalog"])
    view = ViewGrant("recorder", ids, DOCKING)
    target = Path(destination)
    cfg = config.with_output_dir(target)
    vehicle = cfg.scenario.simulator.docking["probe"]["object_id"]
    initial = PilotGrant(**meta["pilot"])
    initial.check(cfg.scenario)
    if effective_identity_digest(cfg.scenario) != meta["config_sha256"]:
        raise Error("recording_config")
    target.mkdir(parents=True, exist_ok=False)
    with Runtime.open(cfg, seed=int(meta["seed"])) as host, host.local_client(view) as reader:
        flight = host.enable_pilot(initial)
        with ExitStack() as clients:
            writer = clients.enter_context(flight.local())
            for frame in recording.frames():
                tick = int(frame["tick"])
                expected = frame["flight"]
                if not tick:
                    sample = reader.subscribe(objects=ids, channels=DOCKING)
                else:
                    for event in frame["commands"]:
                        # A transfer also retires each queued command with its own ID.
                        # Only the owner receipt changes the pilot grant.
                        if event["status"] == "transferred" and "id" not in event:
                            writer.close()
                            host.transfer_pilot(PilotGrant(vehicle, event["controls"], int(event["through_tick"])))
                            writer = clients.enter_context(flight.local())
                    if expected["input"]:
                        writer.submit(str(tick), expected["input"]["controls"], for_tick=tick)
                    host.step()
                    sample = reader.poll()
                keys = ("time_s", "tick", "phase", "cursor", "events", "objects", "status")
                if (any(frame[k] != sample[k] for k in keys)
                        or any(expected[k] != flight.frame[k] for k in ("release", "applied", "observation"))):
                    raise Error(f"recording_diverged_tick_{tick}")
            actual = completed(host, terminal["rows"])
            if any(terminal[k] != actual[k] for k in ("fsw_sha256", "pilot_ticks", "docking_sha256")):
                raise Error("recording_evidence_mismatch")
    return dict(rows=terminal["rows"], phase=terminal["phase"], events=terminal["events"],
                released=len(actual["pilot_ticks"]), review=actual["review"])


def export_review(recording, run, destination):
    """Pin the original store and docking sidecar before producing Blender inputs."""
    from sim.rendering.blender import build_library
    from sim.review import scene

    meta = _full(recording)
    terminal = meta["terminal"]
    source = scene.open_run(run)
    if (asdict(source.source) != terminal["review"]
            or _file_digest(Path(run) / "docking.json") != terminal["docking_sha256"]):
        raise Error("review_mismatch")
    target = Path(destination)
    if target.resolve().is_relative_to(Path(run).resolve()):
        raise Error("review_destination")
    selection = source.select(objects=tuple(o["id"] for o in meta["catalog"]),
                              include_relative=True, include_thrust=True)
    target.mkdir(parents=True, exist_ok=False)
    scene_pin = selection.export(target / "scene")
    replay_pin = scene.export_replay(run, target / "engineering.json", groups=["docking", "flight"],
                                     selection=selection, required=["docking_samples", "actuator_realization"])
    replay = scene.load_replay(target / "engineering.json", replay_pin, selection=selection)
    if replay.context["docking_sha256"] != terminal["docking_sha256"]:
        raise Error("review_mismatch")
    build_library(target / "oel_blender.zip")
    return dict(scene_sha256=scene_pin, replay_sha256=replay_pin,
                library_sha256=_file_digest(target / "oel_blender.zip"))
