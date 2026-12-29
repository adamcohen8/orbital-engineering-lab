# Deliver camera images to flight software

Can an onboard algorithm make a decision using only the pixels available at its task release? This experimental Python interface delivers camera exposures through the existing timestamped flight software measurement queue. It works with a trusted local RIL runtime and requires no renderer in the flight stack.

## Try it

From a [source installation](../installation.md), run the [example](../../examples/ril/camera_input.py).

```sh
python -m examples.ril.camera_input
```

A red dot moves one pixel per exposure in an 8 × 6 test pattern. The stack should report 0.5, 1.5, 2.5 and 3.5 pixels at 250, 500, 750 and 1000 ms. A second session replays the saved images and checks the same four results. This tests timing and pixel transport. The example removes its temporary directory on exit.

## Receive a frame

Add the declarations and lookup below to a custom Python stack with a non-checkpointable identity. Keep the other stack methods and return a normal flight software output. The guidance and missing-image behaviors belong to your stack.

```python
import numpy as np

class Guidance:
    numeric_backend = "python"
    external_measurements_only = True
    camera_inputs = ("nose",)

    def step(self, inputs):
        frame = inputs.camera("nose")
        if frame is None:
            return self.without_image(inputs)
        pixels = np.asarray(frame.rgb)
        pose = self.vision.estimate_pose(pixels)
        return self.control(inputs, pose, frame.captured_at)
```

- The name is local to the receiving satellite. A camera named `nose` on `chaser` uses sensor ID `chaser/nose`. Declare names as a tuple or frozenset. The runtime checks opt-in at submission. External-only sensing suppresses parallel simulator-generated navigation, target, docking and other built-in sensor observations. Actuator feedback still arrives.
- `frame.rgb` is a read-only H × W × 3 unsigned byte view, RGB order, rows from the top left. NumPy can view it without a copy. Use `.copy()` for an algorithm that draws on the array. Packed bytes are available as `frame.image.pixels`. Supply your own trusted intrinsics, distortion model, mounting geometry and exposure model to the stack.
- `frame.packet_id.sequence` is the owner capture tick. `captured_at` and `delivered_at` are onboard clock tags. Use `inputs.invocation_time` for the actual invocation. This adapter uses a zero-offset clock with a 1 ns quantum.
- The lookup returns the newest valid exposure in **this invocation** or `None`. It never repeats an old image. Inspect `inputs.events` for all individual measurement packets. A black image is a valid exposure. A missing image requires explicit behavior from the stack.

## Connect a renderer

On the RIL owner thread, create the port once after opening the runtime. The renderer may use authorized geometry to synthesize pixels. Keep transforms, reference states and scoring outside the flight code. The provider below stands for your synchronous renderer.

```python
from sim import ril

with ril.Runtime.open(config, seed=123) as host:
    camera = host.camera_input(
        "chaser", "nose", width=320, height=240,
        latency_ticks=1, record_to="outputs/new-camera-run",
    )
    while not host.done:
        exposure = camera.capture()
        image = provider.render(exposure)
        if image is not None:
            camera.submit(exposure, image)
        host.step()
```

Take the ticket **before** rendering. Submit packed immutable bytes or an H × W × 3 uint8 buffer at the same owner boundary. OEL copies mutable buffers. Submit at most one frame per camera per tick. To sample more slowly, skip ticks. The owner must advance using `host.step()`. A ticket belongs to one session, generation, camera and tick. Pause, terminal states, stale tickets and duplicates prevent submission. After reset, create a new port and a fresh recording directory.

For the [Blender docking instrument](camera.md) at its existing 50 ms step, use `capture, matrix = fixture(view)` on the owner side. Check the session, generation, tick and sample time against the ticket. Call `renderer.request(capture, matrix)`, receive the pending reply and submit only a valid RGB result. Use a stack that consumes raw frames. The existing optical docking example performs vision on the owner side and consumes derived observations.

Latency is measured in simulation steps, independently of wall time. Capture at tick 3 with a two-step delay yields delivery at tick 5. A due measurement can release a task between periodic releases. A frame due after termination remains undelivered. The port supports fixed integer-nanosecond steps, 1–64 ticks of delay, up to 16 cameras, at most 4096 × 2160 pixels per frame and a combined nominal pending payload of 64 MiB. This bounds the declared queue capacity for regular owner stepping. A stack can still retain its own copies.

## Inspect and replay

Standard flight input evidence records sensor, packet, capture and delivery tags and a `camera_rgb8_digest.v1` payload containing dimensions and SHA-256 of the packed bytes. This keeps images out of ordinary observation streams and review records. For a run with review enabled, inspect `fsw_input_events` using the [review workflow](../agent-review-queries.md).

```sql
SELECT packet_sequence, source_time_ns, delivery_time_ns, detail_json
FROM fsw_input_events WHERE packet_source_id = 'chaser/nose'
ORDER BY packet_sequence LIMIT 5
```

Full recording is opt-in. Use a fresh directory per camera. Each submitted exposure writes `<tick>.rgb8`, a one-line JSON header followed by packed bytes. Budget width × height × 3 bytes per exposure plus a small header. A 320 × 240 feed at 4 Hz needs about 55 MB per simulated minute. Protect recordings like any other sensor data.

To replay, open a fresh runtime with the same scenario, camera and delay. Omit `record_to` and use `camera.replay(directory)` instead of capture and submit at each recorded tick, repeating the original skips. Missing files raise `FileNotFoundError`. Wrong sensor, tick, dimensions, latency, length or checksum fails before enqueue. Replay uses the new generation. Compare the digest against your original review evidence when provenance matters. Replaying an input sequence does not synthesize new images if the trajectory changes.

This is a local trusted Python path. Camera files are separate from presentation recordings and manual pilot re-execution. Native and checkpointed stacks, network image transport, camera hardware and real-time deadline guarantees are outside this interface.

## Renderer providers

Use a trusted local renderer with a graphics device. These checks create disposable projects and start the specified executable. Unity needs an activated editor. Run one check at a time.

```sh
python -m examples.ril.instrument_check godot "$GODOT"
python -m examples.ril.instrument_check unity "$UNITY"
```

The check projects a known colored triad, including rotation, clipping and occlusion cases. Inspect the centroid residuals and visibility counts. A second test mounts the target on the observing body, submits four frames to flight software and compares telemetry with playback. This is a calibration fixture. It does not test guidance or establish real-time performance.

For an existing camera port, construct the sensor once. At each eligible capture tick, call the sensor before advancing the owner.

```python
from sim.ril.instrument import Instrument, Optics

sensor = Instrument(port, "target", scene="triad", optics=Optics(focal_px=400.0))
# One sample with a negotiated Mailbox named link
sensor.render(link)
owner.step()
```

For an in-process provider, use `ticket = sensor.capture()` and `sensor.submit(ticket, rgb_bytes)`. Use `sensor.replay(directory)` in a matching repeat with recording disabled. The bound recording checks the scene, camera, target, source poses, seed, configuration and simulation clock. A changed path needs new pixels. Use a distinct scene ID when assets change. Existing unbound camera recordings remain usable with the original port API. Never feed interpolated display poses into this path.

### Local mailbox contract

Create `Mailbox(new_path, provider=name, scene=scene_id)` under a private local directory. Start the trusted provider there and call `link.negotiate(process=child)`. Close the link in a finally block and reap the child. The instrument check shows how to supply a fixture model. This directory protocol offers no protection against a malicious peer.

1. Publish files atomically by renaming a complete sibling file. The provider writes `hello` with JSON fields `v` (oel.ril.instrument.v1), `provider`, `scenes` (loaded IDs), `encoding` (rgb8) and `max_pixels`. Metadata is bounded to 16 KiB. The example engines allow 76,800 pixels. For Godot and Unity keep each dimension at or below 2,048.
2. Consume and remove one `request` at a time. Treat the key as opaque. Session, generation, sensor, tick and nanosecond fields travel as strings. Capture is instantaneous. Delivery is scheduled by the owner. The row-major 3 by 4 matrix maps target-local metres into camera right, down, forward. Project with centered principal point, square pixels, focal length in pixels and top-left origin. Clip depths in metres. The mount offset is in body metres and its quaternion is scalar-first.
3. Publish `response` as the 64 ASCII key bytes, 64 lowercase ASCII SHA-256 hex digits of the image, then exactly width × height × 3 tightly packed RGB bytes in top-down row order. Exit on `stop`. Discard a failed or timed-out exchange and start a fresh link. Never reuse a previous image as a new sample. Hashes check consistency, not renderer authenticity.

The experimental Unreal header requires an application-owned capture scene. Include `OelInstrument.h` explicitly and call `Poll` on the game thread with the configured capture, target, shutter and matching clip planes. Before calling `FOelInstrument::Open`, load the materials, finish shader compilation and warm up the capture. Inspect the first image for placeholder materials and unintended background geometry. Keep warm-up captures outside the sensor mailbox. A docking client check does not qualify the camera.

By default the render target matches the sensor dimensions. At long range, a marker smaller than a pixel can disappear between samples. For a 320 × 240 sensor, use a 1280 × 960 render target and call `Poll(Camera, Target, Shutter, NearM, FarM, 4)` to match the Godot and Unity examples. Unreal averages each 4 × 4 block before hashing and delivering the 320 × 240 image. Keep the requested focal length in sensor pixels. This costs additional rendering and readback time. Only factors 1 and 4 are accepted. The 76,800-pixel limit applies to the delivered image.

Run `OEL.RIL.InstrumentPixels` in the Mac editor to check the reduction and RGB ordering. Test projection, occlusion and closed-loop behavior separately with the intended scene.
