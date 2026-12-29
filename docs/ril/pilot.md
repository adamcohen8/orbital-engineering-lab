# Fly the docking probe

This experimental [RIL](README.md) example separates a manual pilot, an instructor display and the simulation owner. The chaser has a manual flight stack and fixed-mass ideal wrench hardware. The receiver holds its attitude and controls its own docking mechanism. Both spacecraft must authorize capture and hard mate. The docking model decides whether they actually latch.

## Start the trainer

The [standalone menu](standalone.md) offers both launch modes. See [pacing and timing](pacing.md) to switch profiles, inspect the display delay or play a recorded attempt offline.

Use the [source installation](../installation.md) with the `game` extra for the Pygame dashboard. Run from the checkout root. The public scenario is trusted example code. Inspect unfamiliar files with safe validation before ordinary validation. Only execute trusted configurations and plugins.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python -m examples.ril.pilot
```

For a session hosted in a separate process, use `python -m examples.ril.pilot --worker`. To add a live Blender window run the following command with a trusted executable.

```sh
python -m examples.ril.pilot --blender /path/to/blender
```

The worker uses the [local transport](README.md#supervise-a-child). The interactive Blender keyboard companion still requires POSIX. The Blender example starts a new factory scene with illustrative housings. It joins the instructor feed and sends held keys over a private inherited channel to the trainer. Only the trainer holds the pilot invitation. The controller window and the Blender window can each supply keyboard input when focused. Use the controller window for gamepad, pause, restart and exit. The [OEL sidebar](blender.md) changes the view. Exiting the trainer detaches its companion and leaves the Blender editor open.

## Try the approach

The receiver is 210 mm ahead of the probe along the docking axis. The initial lateral error is 29.4 mm and the normal closing speed is 50 mm/s. The ring shows the 20 mm lateral capture threshold. The cooperative receiver also checks readiness within 12 mm. Watch the white dot and arrest lateral motion before contact. The displayed X and Y errors use the receiver port plane. Controls use the chaser body axes. The initial chaser attitude reverses Y and Z relative to the receiver.

| Action | Negative / positive key or button |
|---|---|
| X, Y, Z translation | A / D, S / W, F / Q |
| Body roll, pitch, yaw | J / L, K / I, U / O |
| Arm capture | Hold C through first contact |
| Request hard mate | Hold H after soft capture until the mate is confirmed |
| Emergency neutral and pause | Space |
| Pause or resume, restart, exit | P, R, Esc in the dashboard |
| Single interval while paused | N |
| Reduce or increase speed | [ and ] in the standalone cockpit |

The first Pygame joystick uses centered axes 0 through 5 in the table's order, inverting 1 and 4. A 15% dead zone rescales the rest of each axis. Buttons 0, 1 and 2 map to C, H and Space. Check device mapping before use, especially if triggers are uncentered. Keyboard input overrides the corresponding analog axis. H takes precedence over C. The modeled mechanism has a single capture-arm request. Physical capture is conditional and there is no direct attach or forced-release command. Space clears pilot inputs without separating joined bodies. Release controls before resuming.

The dashboard uses instructor truth, including port range, closing speed, lateral error, port misalignment, scalar-first body-from-inertial attitude and realized interval acceleration and torque. It does not represent a navigation estimate. The original simulation advances in 50 ms intervals with independent drawing. The optional nominal 60 Hz profile uses 16,666,667 ns intervals. Pacing is approximate. A failure stops the current attempt. See the owner console and restart for a fresh session.

## Reproduce the comparison

```sh
python -m examples.ril.pilot --headless --script coast
python -m examples.ril.pilot --headless --script armed
python -m examples.ril.pilot --headless --script corrected
python -m examples.ril.pilot --headless --worker --replay path/to/corrected-trace.json
```

Omit `--headless` to watch, or add `--blender /path/to/blender` to a graphical command. A script or replay owns the pilot axes for that attempt. Pressing Space pauses the attempt. The coast case submits no pilot samples. The armed and corrected cases request exactly the same mechanism actions. Only the corrected case adds two equal and opposite body-X commands, starting at 1.0 and 1.7 seconds and lasting 14 intervals each at 20 Hz or 42 each at nominal 60 Hz. The supplied scenario should rebound in the first two cases and reach hard mate in the third.

Each completed attempt saves a unique JSON file under `outputs/ril` or the directory selected with `--output`. The trace contains instructor truth. Keep it within the appropriate data boundary. Each frame records the requested input and acceptance tick if any, onboard release time and stack output when observed, realized interval quantities, port geometry and both poses. The summary reports the closest **sampled** port range, the separate event-time contact state, ordered transitions and terminal phase. Listed limits are observations at first contact. A missing joint request alone cannot identify which spacecraft withheld authorization. Replay resubmits the recorded controls to the same scenario and compares the resulting frames. It never loads executable configuration from a trace. This is a bounded eight-second training example.

## Grant control explicitly

A normal `ril.Grant` and an observer invitation remain read-only. Use the dedicated pilot API on a trusted, unsealed session. For example, this applies one X command to the first interval and inspects its release and realized effect.

```python
from sim import ril
from sim.api import SimulationConfig
from sim.ril.pilot import PilotGrant

cfg = SimulationConfig.from_yaml("examples/configs/public_docking_pilot.yaml")
with ril.Runtime.open(cfg, seed=123) as owner:
    flight = owner.enable_pilot(PilotGrant("chaser", ("x",), through_tick=160))
    with flight.local() as pilot:
        print(pilot.submit("1", {"x": -1.0}, for_tick=1))
        owner.step()
        print(pilot.receipt("1"), flight.frame["applied"])
```

For a separate pilot process use `flight.listen()` and `PilotClient.connect(invitation)` instead of claiming locally. A supervised `Worker(path, observer_grant, pilot=pilot_grant)` provides separate `invitation` and `pilot_invitation` values. Send invitations privately and exclude them from arguments, logs and recordings. Do not publish credentials with traces. The pilot can submit inputs and read its receipts. It has no observer, step, pause or reset rights. The owner can call `pause()` and `pause(False)`. Reset or create a fresh worker to grant a new writer.

- Only the manual probe accepts this grant. The configured task period must match the simulation step and be at most 100 ms. The example uses ideal measurements, an 8 N force limit and a 1.5 N m torque limit. Each normalized axis scales to 6 N or 1 N m before hardware limits. The stack inhibits motion during contact, capture and mating. It defaults to neutral at each release without a fresh sample.
- Tick 1 covers the interval from the initial state to sample 1. A command for tick N is selected before that step and supplied through a truth-free flight-software publisher at its starting boundary. The owner checks telemetry against the actual onboard release time. A release receipt alone does not prove thrust or a successful latch. The owner's applied values are interval-averaged ECI acceleration in km/s² and body torque in N m.
- Use increasing decimal string IDs and one complete sample per reserved interval. Missing channels are neutral. The [accepted input schema](pilot-input.schema.json) describes the payload. The owner also enforces grant membership, generation, order and timing. An exact retry returns the retained receipt. A conflicting retry raises `duplicate_conflict`. A late request raises `late_input`. Inspect `Rejected.receipt` for a negative response. Transport loss can leave delivery uncertain.
- There are 32 future slots and 256 retained receipts. A command reserves 1–4 consecutive intervals through the inclusive grant tick. A queued sample expires after 0.5 wall seconds even if the owner falls behind. Expiry frees all remaining intervals of that command. Use a new ID for a replacement and check the original receipt for any earlier releases. Use `pilot.release()` for emergency neutral. Explicit disconnect, pause, cancellation and reset clear pending input. An already dispatched interval can finish. Abrupt loss is bounded by the hold duration and expiry. The example renews controls one interval at a time and ignores Blender samples older than 200 ms.

See [the owner loop](../../examples/ril/pilot.py), [controller bindings](../../examples/ril/controls.py) and [manual flight software](../../sim/flight_software/manual_docking.py).
