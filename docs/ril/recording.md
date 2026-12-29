# Record a docking run and inspect contact

Why did one approach rebound and another latch? Record the two attempts with the same validated [manual docking scenario](pilot.md). Inspect the port offset just before contact, check the released controls, then repeat the maneuver in a fresh session. The observer and renderer never own the simulation clock.

## Run the example

Use the [activated source environment](../installation.md). Run from the source root and choose fresh destinations under `outputs`.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --safe-validate
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python -m examples.ril.record capture outputs/approach
python -m examples.ril.record capture outputs/rebound --mode armed
```

Each command prints two SHA-256 values. Keep the values independently of the directories. Use the **recording** value from the first run as `PIN` below. The **spectator** value opens the separate pose-only capture. Treat recordings, control logs and review products as sensitive to the same degree as the original study. Use only trusted local code and trusted inputs. Digests detect changes relative to the supplied pin. They do not establish who created a file.

```sh
PIN='paste the recording digest here'
REC=outputs/approach/recording
python -m examples.ril.record seek "$REC" "$PIN" 83
python -m examples.ril.record seek "$REC" "$PIN" 84
python -m examples.ril.record playback "$REC" "$PIN" outputs/approach.html
python -m examples.ril.record repeat "$REC" "$PIN" outputs/second-run
python -m examples.ril.record export "$REC" "$PIN" outputs/approach/run outputs/edit
```

- **Playback** reads the recorded samples without starting a simulator. Open the HTML locally. Scrub, press Play or jump to the tick before contact. The example displays recorded port offsets in the receiver plane, gap, closing speed and the scripted pilot's lateral force or latch request. It accepts full docking recordings up to 2,048 samples. The graph previews the recorded gap history. Buttons retain the event times. A tick can include multiple events, so the displayed phase is the state at the end of that tick. For the corrected 20 Hz example, tick 83 precedes contact, tick 84 includes contact and soft capture, and tick 110 shows hard mate.
- **Re-execution** requires the same trusted configuration, seed, engine version and source identity. It opens a new session with the matching local pilot grant. Each dispatched sample is delivered at its recorded tick. An accepted hold becomes one sample per applied interval. Pauses, expired commands and rejections remain audit evidence. The owner compares every pose, velocity, phase, event, cursor, output release, applied interval and docking observation. It also compares the full software evidence digest (excluding host execution duration), pilot packet ticks and docking report digest. A mismatch raises an error. An independent repeat creates its own review store.
- **Review export** requires the original completed run. The exporter checks the review database, schema, configuration and docking report identities before using the [existing scene and engineering replay exporters](../blender.md). Keep the run directory intact. A different successful run cannot substitute for it. Keep the printed scene, replay and library digests separately.

For the nominal 60 Hz fixture, validate `examples/configs/public_docking_pilot_60hz.yaml` and add `--profile 60` to both capture and repeat. The configured period is 16,666,667 ns. The selection retains the exact simulation endpoints and the replay retains the integer packet clocks. A boundary that differs by one floating-point step from its nanosecond representation uses the selection time. Contact events can fall between samples.

## Open an editable Blender scene

Use the trusted library ZIP from your own export and the three digests it printed. Use a fresh background instance of a supported Blender installation.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
  --python examples/ril/docking_edit.py -- outputs/edit \
  "$LIBRARY_SHA256" "$SCENE_SHA256" "$REPLAY_SHA256" outputs/docking.blend
```

The file contains a camera, lighting, editable body keyframes, port anchors and event markers. Frame 1 is tick 0. The receiver is the origin, axes follow ECI and distances are meters. The example uses the recorded body rotations and port frames. Colored housings, fasteners and indicator bands are illustrative. Use recorded sample frames for measurements. Blender interpolation and display geometry cannot establish contact loads or substep physics.

## Attach to your own owner

```python
from sim import ril

view = ril.ViewGrant("spectator", ("chaser",), ("pose",), minimum_ticks=8)
with ril.Recorder(host, "outputs/observer", view, max_bytes=8 << 20) as recorder:
    while not host.done:
        host.step()
    pin = recorder.finish()

recording = ril.Recording("outputs/observer", pin)
sample = recording.seek(recording.manifest["run_id"], 83)
print(sample["baseline"]["tick"], sample["baseline"]["objects"])
```

Attach at tick zero. Reproducible capture requires full history because it finalizes a simulation report. Live windows support presentation capture. Reset, cancellation and owner close retire unfinished writers without sealing a manifest. A [view grant](views.md) restricts the reader before encoding. A presentation capture follows its minimum cadence and retains docking events only with the appropriate grant. Pilot and spectator manifests omit the scenario name, seed and configuration digest. Use only asset names and SHA-256 values approved for the view when supplying `assets={...}`. No external assets are needed for the built-in example. Clock pauses and resumes come from the owner. Call `recorder.speed(factor)` when an external pacer changes speed. Recording this annotation does not change simulation time.

For deterministic docking, enable the pilot in a fresh runtime, then attach before submitting any controls. Use `ril.ViewGrant("recorder", ("target", "chaser"), ("pose", "velocity", "docking"))` with `reproduce=True`. See [the example owner](../../examples/ril/record.py). Keep both built-in manual and cooperative software stacks, ideal wrench hardware and full review enabled. Supply a matching trusted local configuration to `ril.reexecute`. The configuration and source are referenced by digest. The archive cannot load plugins or a scenario. Use a fresh destination allowed by the config path policy. Keep all external commands on the pilot channel. Other profiles, hardware-driven sessions and arbitrary external inputs have no reproducibility claim. Use presentation capture or the [bench observer](bench.md) for observation alone.

## Format and failure behavior

- `oel.ril.recording.v1` uses a new directory per capture. A canonical JSON manifest identifies the generation, run, engine, view, filtered catalog, channels, clock, Earth-centered frame and precision. Each numbered JSON Lines block holds up to 32 complete snapshots with round-trip binary64 values. The index gives first and last ticks, count, size and SHA-256. The terminal record binds event count, omissions and final tick. Full recordings also bind the pilot input digest, packet sequence, final phase, source identity, software evidence and original review. Sensor headers and available measurement details reside in the referenced review.
- `ril.Recording(directory, pin)` checks the index and all blocks. `frames()` streams the verified rows. `seek(run_id, tick)` reads at most two blocks and returns the prior sample and latest complete baseline at or before the requested tick. Check the returned tick when cadence omits poses. Each row carries its event cursor, last event and newly observed events. Playback never grants a lease, restores a live session or branches from a checkpoint.
- Up to four recorders can attach per publisher. The full recorder samples each interval before another client can coalesce it. The command journal retains up to 256 entries between owner drains. The disk worker queues at most 64 blocks and 8 MiB of block bytes. Maximums per capture are 64 KiB per row, 2,048 blocks, 1 MiB for the index and 256 MiB total. Separate review output and the simulator's own history use their normal budgets.
- Use a context manager. Check `status` and call `finish()` explicitly after completion. Full mode finalizes the ordinary session review at that point. Disk failure, queue overflow, missed reliable history, reset or cancellation prevents a successful seal. The owner can continue independently after a recorder failure. Finalization and close can wait for disk writes. A missing manifest or bad digest fails closed. Partial blocks are retained for inspection. No recording overwrites or automatically deletes an older attempt.
