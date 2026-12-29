# Render in the Loop · Local observer 1.0

To use your own validated OEL scenario in Unity, Unreal or Godot, start with the [scene worker and object bindings](sdk.md#drive-your-own-scenario).

Start with the [five-minute observer, integration kits and editor checks](starters.md).

Try the [editable approach and replay walkthrough](starters.md#first-integration-from-an-installed-package) or [connect a camera provider](camera-input.md#renderer-providers).

An application can step a trusted OEL session and read its poses directly. A separate process can join an explicitly offered session while it is running. The simulation owner controls time and motion. The display controls its own drawing schedule. RIL supports independently granted read-only views of Earth-centered single runs. The two-body docking examples exercise the interface.

Use the [source installation](../installation.md). The optional `ril` packaging extra requires only the core environment. Importing `sim.ril` starts no service. Direct observation needs no socket or renderer. The optional listener uses Unix-domain sockets on POSIX and authenticated IPv4 loopback on Windows. The worker uses the current Python installation. The [offline trainer](standalone.md) can also run from a development folder with a matching interpreter. See the [Windows client instructions](sdk.md#windows-development).

Fly [Port Zero](sdk.md#port-zero) for a standalone Godot docking game with a local OEL worker.

Use the [SDK conformance guide](sdk.md) to compare Python, browser, Blender, C#, C++, Godot and native host integration paths on the same docking exercise.

Use [many views of one simulation](views.md) for the cockpit, instructor, spectator, recorder, browser, handoff and station examples.

Use the [rendered camera experiment](camera.md) to steer a docking probe from Blender pixels and audit the resulting flight software commands.

Use [recording and replay](recording.md) to seek around docking contact, repeat a controlled run and export an editable Blender scene.

Use the [flight software bench](bench.md) for read-only software tests, loopback timing and post-test playback.

Use the [pacing and timing guide](pacing.md) for clock ownership, optional interpolation, step-by-step inspection and response measurements. The [qualification workflow](pacing.md#qualify-an-interactive-build) covers deterministic comparisons, frame scoring and endurance.

For [manual docking and pilot receipts](pilot.md), use a separate pilot grant with the compatible manual flight stack. Observer invitations remain read-only.

## Run the example

From the checkout root, inspect unfamiliar configurations with `--safe-validate` first. Only run trusted scenarios and plugins. Validate before execution.

```sh
python run_simulation.py --config examples/configs/public_docking_mate.yaml --validate-only
python -m examples.ril.observe
python -m examples.ril.observe --attached
```

The [example](../../examples/ril/observe.py) uses the public five-second, 10 Hz docking configuration. Its second mode starts a separate inspector and sends its private invitation over stdin. The inspector prints tick, simulation time, status, receive rate, sample age at service, visible IDs, skipped poses and last event. Rate and age describe the data feed. They do not measure GPU presentation or input latency. The example uses approximate pacing. Solver steps always follow the configuration.

## Own the session

```python
from sim import ril
from sim.api import SimulationConfig

config = SimulationConfig.from_yaml("examples/configs/public_docking_mate.yaml")
grant = ril.Grant("instructor", ("target", "chaser"), docking=True)
with ril.Runtime.open(config, seed=123) as host:
    with host.local_client(grant) as view:
        print(view.capabilities)
        sample = view.subscribe(objects=grant.objects, channels=("pose", "docking"))
        while True:
            print(sample["tick"], sample["phase"], sample["events"])
            if host.done:
                break
            host.step()
            sample = view.poll()
```

Opening resets once and publishes tick zero. The caller may pause by withholding steps. After normal completion call `host.session.run()` inside the context if completed OEL evidence is desired. Stepping alone produces no completed review packet. Use `host.cancel()` to publish cancellation at the last valid tick while clients can still read it. Allow the client to consume terminal status before closing. `host.reset(seed=123)` requires fresh clients and invitations. `close()` releases the endpoint and owned session and is safe to repeat. A failed step raises in the owner and publishes a failed status without exception details.

## Offer an existing session

The original owner calls `session.reset()` before creating `ril.Publisher(session)`. Use the publisher as a context manager. Call `publisher.capture()` immediately after every successful `session.step()`. Closing the publisher leaves the underlying session under its original owner's control. Close the publisher before an external reset or cancellation. A missed step fails the projection to avoid mislabeling event ticks. A session can be offered mid-run. Earlier events remain in the original owner's evidence.

Both host forms offer `invitation = host.listen(grant)` and `host.stop_listening()`. Give the invitation only to the intended local viewer, using an inherited pipe or another private channel. Never place it in logs, command-line arguments or source. It is a bearer capability for this endpoint until revocation, reset or close. On POSIX each endpoint lives inside a private temporary directory. On Windows each grant binds an exclusive ephemeral port on 127.0.0.1. The client accepts only a local port and a private invitation key. Each exchange uses fresh random challenges and HMAC-SHA256 to authenticate the endpoint, request and response. The key stays off the socket. Traffic is unencrypted, so use a trusted host. Never forward the port. The browser monitor uses its own optional listener. Treat code running inside the owner's Python process as trusted.

```python
from sim import ril

with ril.Client.connect(invitation) as view:
    print(view.capabilities)
    sample = view.subscribe(objects=["target", "chaser"], channels=["pose", "docking"])
    print(sample)
    # On subsequent application updates, poll once. None means no change.
    sample = view.poll()
```

An attached poll is one synchronous, time-limited local exchange. Keep it outside a graphics callback. A connection failure is a loss of contact. Never infer successful completion from a closed socket. Reconnect while the invitation remains valid. Compare session and generation before resuming a cursor.

## Supervise a child

```python
from pathlib import Path
from sim import ril
from sim.ril.worker import Worker

grant = ril.Grant("instructor", ("target", "chaser"), docking=True)
with Worker(Path("examples/configs/public_docking_mate.yaml"), grant, seed=123) as worker:
    with ril.Client.connect(worker.invitation) as view:
        print(view.subscribe(objects=grant.objects, channels=("pose", "docking")))
        while not worker.done:
            worker.step()
            print(view.poll())
        print(worker.usage())
```

Only the parent owns the private control channel. Startup checks the Python and OEL versions, protocol, and a fingerprint of the bridge and stepping sources. These checks detect mismatches and do not authenticate a distribution. The child reads trusted local YAML with the normal OEL path policy. A timed-out step ends the worker without retry. The parent reaps the child on close and removes any Unix socket directory. Windows uses two inherited binary pipes. An independent wait on the parent process handle ends the worker if the parent disappears. Use `worker.cancel()` before closing if a viewer needs a cancellation message.

## Live Blender view

For [live Blender cameras and bindings](blender.md), enable the optional velocity channel with
`ril.Grant("instructor", ("target", "chaser"), docking=True, velocity=True)`.
The client must also select `velocity` to receive ECI velocity in km/s. Existing pose-only subscriptions retain their original fields.

## Original pose grant contract

- `Client.capabilities` reports the negotiated version, transport, engine, scientific config digest, seed, session and generation, time basis and step, frame, filtered catalog, permitted channels and limits. Control rights are empty. Grant both docking participants to observe pair events. An instruments-only pilot has no truth access. Navigation requires the separate view profile.
- A subscription returns a full [baseline](baseline.json) at the latest complete tick. For new subscriptions, earlier events are excluded and the cursor points to the latest transition. Use `cursor="0"` to request history from the start if retained. A new subscriber joining after completion sees the actual phase and terminal status in its baseline.
- [Updates](update.schema.json) use decimal strings for counters. Positions are ECI kilometres. Quaternions are scalar-first passive C_bn. Subtract a local origin in double precision before scaling positions to metres. Use the [existing geometry helpers](../../sim/review/scene/geometry.py). Events carry exact simulation seconds and the tick at which they became observable. Several transitions can share a time and tick. Preserve event ID order.
- One latest pose is held. `skipped` counts intermediate poses replaced since this client read. The event window defaults to 64, configurable from 1 to 256. Resume with the last processed cursor in the same generation. On `cursor_expired`, record a gap and subscribe afresh. Never count a gap as successful delivery. The observer window does not cap simulator history or underlying scientific logs.
- The local transport uses one request and one response per connection. Frames contain a four-byte unsigned big-endian length and up to 262144 bytes of UTF-8 JSON. Exact version 1.0 is required. Duplicate keys, nonfinite numbers and unknown request fields are refused. The local SDK sends `hello` with version and token, then `read` with the same fields plus session, generation, objects, channels, tick, cursor and status. Tick and status start null. An omitted history request uses a null cursor. A response has either a result (possibly null) or a stable error code. A subscription supports up to 64 explicitly named objects.
- The owner API exposes `SimulationSession.current_snapshot()`, `docking_phase`, and `docking_events_since(cursor, limit=64)`. The last returns a high watermark and a bounded immutable page of (ID, name, phase, seconds). Page again from the last returned ID. Discard cursors on generation changes. These owner methods do not grant viewer permissions.
