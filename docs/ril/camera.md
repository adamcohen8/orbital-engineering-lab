# Steering a docking probe with rendered pixels

The experimental camera path uses Blender Cycles as a synthetic instrument. A known pattern on the receiver lets the chaser estimate the docking port's position from three colored spots. The chaser sends a body-frame force and a separate latch request to OEL. OEL owns both vehicles, contact dynamics and the docking outcome. The receiver runs the cooperative example with its normal ideal observations.

To process RGB pixels inside a custom flight software callback, see [Deliver camera images to flight software](camera-input.md).

## Try the comparison

Use the [source installation](../installation.md) and a trusted local Blender executable. The example was exercised with Blender 4.5 LTS. No add-on, GUI, network service or render YAML is required. Choose fresh directories under `outputs/`.

```sh
python run_simulation.py --config examples/configs/public_optical_docking.yaml --safe-validate
python run_simulation.py --config examples/configs/public_optical_docking.yaml --validate-only
python -m examples.ril.camera outputs/optics --blender /path/to/blender
python -m examples.ril.camera outputs/paced --blender /path/to/blender --mode image --deadline-ms 40
```

On macOS the executable is typically `/Applications/Blender.app/Contents/MacOS/Blender`. The CLI first checks the renderer against known poses. A standalone YAML run has no camera publisher and the probe stays neutral. For a real-render regression, set `OEL_TEST_BLENDER` to the executable and run `python -m pytest sim/tests/test_ril_camera.py`.

| Mode | Sensor input | Question |
|---|---|---|
| ideal | Exact port position through the same dated measurement adapter | How well does the controller work at this sampling rate? |
| image | Three RGB centroids from each Cycles image | Can the probe dock using pixels? |
| shift | Move one image six pixels right at 0.500 s, filling exposed pixels with black | Which command changes first? |
| drop | Omit that exposure | Can the estimator bridge the gap? |
| bias | Use 180 px for the principal point's horizontal coordinate instead of the true 160 px | Can a valid-looking image lead to rebound? |

Read `geometry.json` and `comparison.json` first. Each mode writes `run/` with OEL review evidence and a separate `trace.json`. Open `image/sensor/010.png` and `shift/sensor/010.png`. Compare capture tick 10 in each trace, then find the decision with `release_ns` equal to 550000000. The default delay is one tick. Earlier decisions must agree. The trace joins the capture tick to the bus packet sequence, invocation, command and realized body force. A final invocation can issue a command with no subsequent physical interval.

## Time and ownership

The owner uses a local recorder grant for the two pose channels. It transforms the receiver's port at body (0, 0, 0.5) m into the chaser camera frame at the same OEL tick. Only the dedicated rendering process needs that transform. Its scene contains the fiducials and, for one visibility check, an opaque screen. No labels or display effects enter the image.

* The 8 s experiment runs at 20 Hz with a 10 Hz camera. Exposures are instantaneous and aligned to even ticks in simulation nanoseconds. The application rejects subtick timestamps and finite exposures. The chaser's onboard clock has zero offset and a 1 ns quantum.
* In synchronized mode the owner waits for the image before advancing. A 30 s transport timeout marks a missing reply. `--delay 1`, `2` or `3` models 50, 100 or 150 ms from exposure to the eligible software release. A sample due after the run ends is never requested.
* `--deadline-ms` enables 1× pacing with a positive wall budget up to 50 ms from the scheduled exposure. Monotonic wall time determines eligibility, never the simulated timestamp. A measurement must be ready by its deadline. The owner waits for each next release boundary and preserves every physics step. A slow request keeps its single slot until drained. Later captures can be busy or late. No catch-up image is inserted retroactively.
* `oel.camera.v1` runs on local process pipes. Each request binds the session, generation, tick and sample time to one capture key. Both endpoints use `chaser/nose`. The parent checks the reply identity, timestamp, SHA-256, format, size and timing fields. Status distinguishes missing, duplicate, wrong camera (`wrong_camera`), stale, corrupt, busy, late, deliberate dropout and unavailable fix. The worker reuses one private temporary file and removes it on normal exit. The owner decodes a private RGB copy from at most 300,000 PNG bytes, saves the estimator input with its digest, then releases the live buffer. Images never travel on pose subscriptions.
* The chaser opts into `external_measurements_only`. The runtime suppresses its automatic measurements while retaining the normal release schedule, receipts and device telemetry. The input adapter publishes only `relative_observation.v1` range and unit line of sight to `target/receiver` in `OEL/BODY/chaser`. The control stack has no access to the physical pose. It predicts from a filtered difference of position samples, steers laterally until the last 20 mm and requests mating near settled range. After 200 ms without a fresh sample it commands zero force and neither mechanism request. No cFS wire format changes are involved.

## Interpretation and limits

The sensor is a 320 × 240 RGB8 pinhole at the chaser origin with body axes right, down and forward. Pixels are square with a 400 px focal length, top-left corner origin and half-integer centers. Red and green disk centers are 130 mm apart. The blue disk sits 20 mm right and 60 mm above the midpoint in the frontal view. The vision code uses their span for depth and midpoint for direction. It checks the asymmetric pattern and rejects clipped or missing marks. The estimator assumes a nearly frontal target. It cannot recover an arbitrary six-degree-of-freedom pose.

The analytic check covers six visible poses spanning 0.50 to 0.70 m with lateral offsets and roll, plus hidden, rear and outside-field targets. Acceptance requires zero visibility errors, at most 0.45 px RMS and 0.8 px maximum Euclidean error. The broader projection sweep does not qualify steering at large roll. The example uses emissive disks in darkness. Lens distortion, illumination, glare, shadows, physical housing occlusion, noise, saturation, motion blur and rolling shutter remain unmodeled.

Pixel residuals compare extracted centers to geometric projections. Measurement errors compare 3D port position at capture. Navigation errors compare valid predictions at release, including held estimates. The evaluator checks inputs after the run. Missing samples have separate counts and never contribute zero error. Times are nanoseconds. Render and readback (PNG encoding, file read and packing) are components of request-to-reply time. Decode, vision and overall elapsed time are separate. Wall offsets use the run origin. Positive step deadline deltas count releases whose step consumed the next 50 ms slot. Host timings do not qualify a real camera, display latency or hardware loop.
