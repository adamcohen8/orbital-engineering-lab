"""Smoke-test camera timing and replay without a renderer. Run as a module."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sim import ril
from sim.api import SimulationConfig
from sim.flight_software import (
    DiagnosticTelemetry,
    FlightSoftwareInputBatch,
    FlightSoftwareOutput,
    StackIdentity,
    TelemetryField,
)


class BeaconReader:
    """An external-only flight stack. The renderer and orbital states stay outside."""

    numeric_backend = "python"
    external_measurements_only = True
    camera_inputs = ("nose", "side")
    identity = StackIdentity("example.beacon", "1.0", 1, sha256(Path(__file__).read_bytes()).hexdigest(), False)

    def boot(self, event):
        self.last_seen = None

    def step(self, inputs: FlightSoftwareInputBatch) -> FlightSoftwareOutput:
        frame = inputs.camera("nose")
        if frame is None:
            return FlightSoftwareOutput(inputs.satellite_id, inputs.invocation_id)
        rgb = np.asarray(frame.rgb)
        _, x = np.nonzero(rgb[:, :, 0] > 200)
        centroid = float(x.mean() + 0.5) if x.size else None
        self.last_seen = frame.packet_id.sequence
        observation = DiagnosticTelemetry(
            "beacon",
            inputs.invocation_time,
            (
                TelemetryField("capture_tick", self.last_seen),
                TelemetryField("centroid_px", centroid),
            ),
        )
        return FlightSoftwareOutput(inputs.satellite_id, inputs.invocation_id, telemetry=(observation,))

    def shutdown(self, event):
        pass

    def snapshot(self):
        raise NotImplementedError

    def restore(self, snapshot):
        raise NotImplementedError


def configuration(output: Path) -> SimulationConfig:
    return SimulationConfig.from_dict(
        {
            "scenario_name": "camera_input",
            "objects": {
                "observer": {
                    "kind": "satellite",
                    "specs": {"mass_kg": 100, "flight_software_hardware": {"max_force_n": 1.0, "max_torque_n_m": 1.0}},
                    "initial_state": {"position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]},
                    "knowledge": {"numeric_backend": "rust"},
                    "flight_software": {
                        "module": "examples.ril.camera_input",
                        "class_name": "BeaconReader",
                        "hardware_profile": "hardware.ideal_wrench.v1",
                        "task_period_s": 0.25,
                    },
                }
            },
            "simulator": {
                "duration_s": 1.0,
                "dt_s": 0.25,
                "dynamics": {
                    "orbit": {"model": "two_body", "integrator": "rk4", "numeric_backend": "rust"},
                    "attitude": {"enabled": True, "numeric_backend": "rust"},
                },
            },
            "outputs": {
                "output_dir": str(output),
                "plots": {"enabled": False},
                "stats": {"save_full_log": False},
                "review": {"enabled": True, "detail": "standard"},
            },
        }
    )


def run(output: Path, tape: Path, *, replay: bool):
    with ril.Runtime.open(configuration(output), seed=123) as host:
        camera = host.camera_input("observer", "nose", width=8, height=6, record_to=None if replay else tape)
        while not host.done:
            exposure = camera.capture()
            if replay:
                camera.replay(tape)
            else:
                # Deterministic instrument test pattern, independent of orbital state.
                rgb = np.zeros((6, 8, 3), dtype=np.uint8)
                rgb[2, exposure.tick, 0] = 255
                camera.submit(exposure, rgb)
            host.step()
        evidence = host.session.run().payload["flight_software_evidence_by_object"]["observer"]
        return [
            (t["generated_at"]["ticks"], t["fields"][1]["value"])
            for output in evidence["outputs"]
            for t in output["telemetry"]
        ]


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        root = Path(temp)
        measured = run(root / "live", root / "frames", replay=False)
        repeated = run(root / "replay", root / "frames", replay=True)
        expected = [((i + 1) * 250_000_000, i + 0.5) for i in range(4)]
        if measured != expected or repeated != expected:
            raise RuntimeError((measured, repeated))
        print("Live and replay matched (delivery ns, centroid px)", measured)
