"""Run the optical docking experiment and audit image-to-actuator causality."""

import argparse
import io
import json
import time
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from sim import ril
from sim.api import SimulationConfig
from sim.flight_software.contracts import InputKind
from sim.flight_software.optical_docking import SENSOR, observation
from sim.ril.camera import CALIBRATION, PERIOD_NS, BlenderCamera, features, fixture, locate, project
from sim.security import ConfigPathPolicy
from sim.security.output_writes import write_output_bytes, write_output_text

from .launcher import ROOT
from .optics import check

CONFIG = ROOT / "public_optical_docking.yaml"
POSE = ril.ViewGrant("recorder", ("target", "chaser"), ("pose",))
MODES = ("ideal", "image", "shift", "drop", "bias")
FAULT_TICK = 10


def _summary(values):
    if not values:
        return None
    return dict(
        count=len(values),
        rms=float(np.sqrt(np.mean(np.square(values)))),
        max=float(max(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
    )


def _audit(evidence, truth, delivered):
    """Join only after completion. Check actual bus inputs, invocations and actuator realizations."""
    actual = {}
    for event in evidence["input_events"]:
        if event["kind"] in (InputKind.ACTUATOR_TELEMETRY, InputKind.ACTUATOR_RECEIPT):
            continue
        tick = event["packet_id"]["sequence"]
        if (
            event["kind"] != InputKind.MEASUREMENT
            or event["payload"]["sensor_id"] != SENSOR
            or event["source_time"]["ticks"] != tick * PERIOD_NS
            or tick in actual
        ):
            raise RuntimeError("Unexpected chaser input")
        actual[tick] = event["delivery_time"]["ticks"]
    if actual != delivered:
        raise RuntimeError("Camera delivery mismatch")
    realized = {r["source_command_id"]["sequence"]: r for r in evidence["realizations"] if r["source_command_id"]}
    decisions = []
    updates = {}
    for invocation, output in zip(evidence["invocations"], evidence["outputs"], strict=True):
        ns = invocation["invocation_time_ns"]
        fields = {f["name"]: f["value"] for f in output["telemetry"][0]["fields"]}
        source = fields["capture_tick"]
        wrench, latch = output["commands"]
        seq = wrench["command_id"]["sequence"]
        used = realized.get(seq)
        decision = dict(
            release_ns=ns,
            capture_tick=source,
            updated=fields["updated"],
            invocation=output["invocation_id"],
            command=seq,
            force_n=wrench["payload"]["force_n"],
            mechanism=latch["payload"],
            realized_force_n=used["realized_force_n"] if used else None,
        )
        if output["invocation_id"] != invocation["invocation_id"] or (
            ns < max(truth) and (not used or used["interval_start_ns"] != ns)
        ):
            raise RuntimeError("Actuator provenance mismatch")
        inputs = [p["sequence"] for p in invocation["input_packet_ids"] if p["source_id"] == SENSOR]
        if inputs != ([source] if fields["updated"] else []):
            raise RuntimeError("Observation did not reach navigation")
        if source >= 0:
            if not source * PERIOD_NS < actual[source] <= ns <= source * PERIOD_NS + 200_000_000:
                raise RuntimeError("Noncausal or expired update")
            estimate = [fields[k] for k in ("x", "y", "z")]
            decision.update(estimate_m=estimate, navigation_error_mm=float(1000 * np.linalg.norm(truth[ns] - estimate)))
            if fields["updated"]:
                updates[source] = ns
        decisions.append(decision)
    if updates != delivered:
        raise RuntimeError("Missing navigation update")
    return decisions


def _measure(camera, cap, matrix, mode, deadline, row):
    if mode == "ideal":
        row["status"] = "reference"
        return matrix[:3, 3], None
    if mode == "drop" and cap.tick == FAULT_TICK:
        row["status"] = "dropped"
        return None, None
    status = camera.request(cap, matrix, deadline_ns=deadline)
    if status != "pending":
        row["status"] = status
        return None, None
    status, rgb, timing = camera.receive()
    row.update(status=status, **timing)
    if rgb is None:
        return None, None
    start = time.monotonic_ns()
    if mode == "shift" and cap.tick == FAULT_TICK:
        rgb[:, 6:] = rgb[:, :-6].copy()
        rgb[:, :6] = 0
        row["shift_px"] = 6
    centers = features(rgb)
    value = locate(centers, cx=180.0 if mode == "bias" else 160.0)
    row["vision_ns"] = time.monotonic_ns() - start
    if centers is not None:
        row.update(centers_px=centers.tolist(), errors_px=np.linalg.norm(project(matrix) - centers, axis=1).tolist())
    if value is None:
        row["status"] = "no_fix"
    return value, rgb


def run(root, mode, camera=None, *, delay=1, deadline_ms=None):
    """Fixed 20 Hz owner, 10 Hz instrument, optional absolute wall deadline per capture."""
    if (
        mode not in MODES
        or (mode != "ideal" and camera is None)
        or type(delay) is not int
        or delay not in (1, 2, 3)
        or (deadline_ms is not None and not 0 < deadline_ms <= 50)
    ):
        raise ValueError("Invalid camera profile")
    root = Path(root)
    policy = ConfigPathPolicy.default(config_path=CONFIG, workspace_root=Path.cwd())
    policy.resolve_output_dir(root, purpose="camera experiment")
    config = SimulationConfig.from_yaml(CONFIG, path_policy=policy).with_output_dir(root / "run")
    root.mkdir(parents=True, exist_ok=False)
    truth, delivered, captures, steps = {}, {}, [], []
    with ril.Runtime.open(config, seed=123) as host, host.local_client(POSE) as client:
        view = client.subscribe(objects=POSE.objects, channels=POSE.channels)
        origin = time.monotonic_ns()
        while True:
            cap, matrix = fixture(view)
            truth[cap.sample_ns] = matrix[:3, 3].copy()
            if host.done:
                break
            due = origin + cap.sample_ns
            rgb = None
            if cap.tick % 2 == 0 and cap.tick + delay <= 160:
                deadline = None if deadline_ms is None else due + round(deadline_ms * 1e6)
                start = time.monotonic_ns()
                row = dict(tick=cap.tick, key=cap.key, sample_ns=cap.sample_ns, start_ns=start - origin)
                captures.append(row)
                xyz, rgb = _measure(camera, cap, matrix, mode, deadline, row)
                if xyz is not None:
                    event = observation(cap.generation, cap.tick, xyz, delay)
                    row["ready_ns"] = time.monotonic_ns() - origin
                    if deadline is not None and origin + row["ready_ns"] > deadline:
                        row["status"] = "late"
                    else:
                        host.session.publish_fsw_input("chaser", event)
                        delivered[cap.tick] = event.delivery_time.ticks
                        row.update(
                            delivery_ns=event.delivery_time.ticks,
                            measurement_m=xyz.tolist(),
                            measurement_error_mm=float(1000 * np.linalg.norm(xyz - truth[cap.sample_ns])),
                        )
                row["elapsed_ns"] = time.monotonic_ns() - start
                if row["status"] == "late" and deadline is not None:
                    row["miss"] = (
                        "before_request" if start >= deadline else "processing" if xyz is not None else "image"
                    )
            if deadline_ms is not None:
                # Do not invoke the next release ahead of its wall-clock boundary.
                time.sleep(max(0.0, (due + PERIOD_NS - time.monotonic_ns()) / 1e9))
            host.step()
            steps.append(time.monotonic_ns() - due - 2 * PERIOD_NS)
            if rgb is not None:
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                row["file"] = f"sensor/{cap.tick:03d}.png"
                row["sha256"] = sha256(buf.getvalue()).hexdigest()
                write_output_bytes(root / row["file"], buf.getvalue())
            view = client.poll()
            if not view or view["skipped"] or int(view["tick"]) != cap.tick + 1:
                raise RuntimeError("Camera lost a physical tick")
        _, events = host.session.docking_events_since(0)
        phase = host.session.docking_phase
        evidence = host.session.run().payload["flight_software_evidence_by_object"]["chaser"]
    decisions = _audit(evidence, truth, delivered)
    summary = dict(
        phase=phase,
        status=Counter(r["status"] for r in captures),
        pixel_error_px=_summary([v for r in captures for v in r.get("errors_px", [])]),
        navigation_error_mm=_summary([r["navigation_error_mm"] for r in decisions if r["capture_tick"] >= 0]),
        late_steps=sum(t > 0 for t in steps) if deadline_ms is not None else None,
    )
    for key in (
        "measurement_error_mm",
        "render_ns",
        "readback_ns",
        "request_to_reply_ns",
        "decode_ns",
        "vision_ns",
        "elapsed_ns",
    ):
        summary[key] = _summary([r[key] for r in captures if key in r])
    report = dict(
        schema="oel.optical_docking.v1",
        mode=mode,
        seed=123,
        session=cap.session,
        generation=cap.generation,
        config_sha256=sha256(CONFIG.read_bytes()).hexdigest(),
        provider=camera.identity if mode != "ideal" else "reference",
        calibration=CALIBRATION,
        estimator_cx=180 if mode == "bias" else 160,
        delay_ticks=delay,
        deadline_ms=deadline_ms,
        summary=summary,
        captures=captures,
        decisions=decisions,
        events=events,
        step_deadline_delta_ns=steps if deadline_ms is not None else [],
    )
    write_output_text(root / "trace.json", json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--delay", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--deadline-ms", type=float)
    parser.add_argument("--mode", choices=MODES, action="append")
    args = parser.parse_args()
    policy = ConfigPathPolicy.default(config_path=CONFIG, workspace_root=Path.cwd())
    policy.resolve_output_dir(args.root, purpose="camera experiment")
    with closing(BlenderCamera(args.blender)) as camera:
        geometry = check(camera)
        args.root.mkdir(parents=True, exist_ok=False)
        write_output_text(args.root / "geometry.json", json.dumps(dict(**geometry, **camera.identity), indent=2))
        results = {}
        for mode in args.mode or MODES:
            results[mode] = run(args.root / mode, mode, camera, delay=args.delay, deadline_ms=args.deadline_ms)[
                "summary"
            ]
            print(mode, json.dumps(results[mode]), flush=True)
        write_output_text(args.root / "comparison.json", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
