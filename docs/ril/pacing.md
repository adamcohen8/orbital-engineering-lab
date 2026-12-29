# Clock ownership and display timing

Can a slower display change who docked? Use the same trusted scenario, seed and tick-indexed pilot samples. Compare every physical sample, the stack releases and the ordered docking events. Measure wall time separately.

## Try the trainer

Install the [game extra](../installation.md). Validate the second profile before its first run from a checkout. The original trainer defaults to 20 Hz. The additional profile uses 480 intervals of 16,666,667 ns, with one flight task period per interval on each spacecraft. Its exact duration is 8.00000016 s. The 60 Hz label rounds the rate to the nearest hertz.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot_60hz.yaml --validate-only
python -m examples.ril.pilot --profile 60 --script corrected --fps 30 --output outputs/lesson
python -m examples.ril.pilot --profile 60 --worker --replay TRACE.json --fps 120 --interpolate
python -m examples.ril.pilot --profile 60 --playback TRACE.json --speed .5
```

Replace `TRACE.json` with the saved attempt. A replay runs the solver with recorded controls and checks agreement. Playback reads a trusted, completed attempt offline. Left and right seek one nominal second in playback. Home returns to the baseline. Seeking restores the event cursor and clears interpolation history. Neither mode accepts live pilot controls.

The trainer keeps the latest raw measurements on the right. The left panel shows the chosen presentation time for the probe position. The footer reports the source ticks, view time, added simulation-time delay, speed, recent paint rate, overdue steps, superseded poses and missed paint deadlines. Each count has a different meaning. A 30 fps view of 60 Hz data will deliberately skip poses. A rising step backlog means the owner is falling behind. A completed trace still includes every physical interval. Quit or restart on an error. An uncertain step cannot be retried safely.

## One owner, several clocks

`sim.ril.pacing.Clock` schedules work and grants no authority. The existing runtime, grant and flight stack still determine who may step, publish and observe. In the following example, `host` is a trusted embedded runtime and `reader` is its authorized local client. Handle errors, disconnection, event cursor expiry and shutdown as in the [observer guide](README.md).

```python
from time import monotonic_ns
from sim.ril.pacing import Clock
from sim.ril.presentation import Presentation

clock = Clock.negotiate(reader.capabilities, display_hz=120, renderer_limit=60,
                        duration_s=host.session.config.scenario.simulator.duration_s)
view = Presentation(interpolate=True, max_gap_s=.06)
sample = reader.subscribe(objects=("target", "chaser"), channels=("pose", "docking"))
view.push(sample)
draw(view.draw())  # The application's own drawing callback.

def pump():
    if host.done:
        return
    budget = clock.advance(monotonic_ns())
    for _ in range(budget.steps):
        host.step()
        sample = reader.poll()
        record_authoritative_sample(sample)  # Includes cursor and events.
        view.push(sample)
        if host.done:
            break
    if budget.draw or host.done:
        draw(view.draw(1. if host.done else clock.fraction))
```

Use the application's event loop to call `pump`. The owner consumes each budget once. Periods derive from the configured decimal step and integer nanoseconds. The clock carries fractional time and outstanding whole steps forward. It defaults to four steps per pass. A known duration caps the budget at the final interval, including a shortened one. Always stop at the actual owner terminal state. The display ceiling is 240 Hz. `rates()` reports the negotiated rate and upper bound on fresh poses. Faster paint requests cannot increase the flight release rate.

| Policy | Input and behavior |
| --- | --- |
| `wall` | Supply absolute monotonic nanoseconds to `advance`. The first call anchors the clock. |
| `application` | Supply elapsed nanoseconds to `advance`. The application owns the accumulator input. |
| `external` | The harness calls `grant(tick)` for consecutive one-based ticks. Wall pacing, pause and warp are disabled. |
| `barrier` | Call `grant(tick, now_ns=..., timeout_ns=...)`. A second grant is blocked until `resolve(tick, now_ns, received=...)` reports received, missing or timeout. The harness must schedule the deadline check and apply its explicit stop or missing-measurement policy. |
| `playback` | Advance a recording index only. With a known duration, use `seek(tick)` and load the matching baseline and cursor. |

Pausing the owner must also neutralize inputs. Pausing a clock alone cannot do this. In the [cockpit loop](../../examples/ril/cockpit.py), P pauses both, N allows one whole interval while paused, and the bracket keys select ¼×, ½×, 1×, 2× or 4×. The Blender companion uses 1×. The external and barrier policies are scheduling interfaces. No clock synchronization, live hardware qualification, automatic timeout thread or camera model is implied.

## Presentation and receipts

Latest-state display is the default. Optional interpolation uses at most two samples, linearly blends position and any supplied velocity, and follows the shortest quaternion arc. It never extrapolates. The display result contains the bounding tick IDs, fraction, delay and displayed simulation time. Read raw data from the authorized client. Never use a buffered pose for flight control, scoring, a measurement or an evidence comparison.

A baseline, changed generation, session, frame, object set, channel layout, nonconsecutive tick, event, phase change, excessive time gap or terminal update cuts the blend. Use `cut()` on pause or seek and `push(sample, discontinuity=True)` for an additional known boundary. Request docking events for contact-capable scenes. The trainer switches to raw poses at first contact.

Each graphical attempt writes a separate `.timing.json` file alongside its deterministic trace. Each timing stream retains the latest 2,048 rows and reports truncation. The game caps a training attempt at 480 intervals. Drawing never trims OEL's engineering evidence. Longer studies still need memory and storage sized for their retained engine histories.

| Evidence | Clock and interpretation |
| --- | --- |
| `arrival_ns`, `received_ns` | Host observation of input and queue acceptance, on the local monotonic clock |
| `requested_tick`, `eligible_ns`, `published_ns` | Requested interval, owner dequeue and publication to the flight stack |
| `release_onboard_ns` | Onboard tag of the verified diagnostic telemetry. This is a different clock from host time. |
| `interval_s`, `applied`, `observed_ns`, `captured_ns` | Actual simulation interval, realized vectors, first owner inspection after stepping, and host capture |
| `draw_tick`, `draw_ns` | First completed dashboard draw with a changed numeric wrench readout. A later tick counts only while the input, stack output and displayed result stay identical. Superseded or unchanged levels can have no draw attribution. |

The timing log describes the instructor HUD. Its readout is distinct from interpolated geometry, GPU completion, display scanout or input-to-photon latency. Clock comparisons assume a shared monotonic timebase on the same machine.

## Reproduce a timing probe

```sh
python -m examples.ril.benchmark --fps 60 --output outputs/pulse.json
python -m examples.ril.benchmark --fps 60 --worker --interpolate --output outputs/smooth.json
python -m examples.ril.benchmark --mode corrected --stall draw --output outputs/stall.json
```

The pulse probe samples 120 scripted X-axis changes at five intended phases. It checks release tags, commands and realized X acceleration for this fixture before counting changed readouts. Report unseen changes alongside nearest-rank quantiles. The corrected case injects a 250 ms display stall only with `--stall draw`. Compare `evidence_sha256` for matching modes on the same build. It covers the full attempt report, excluding monotonic timing. The benchmark records the video driver and surface dimensions. A dummy driver measures software drawing only.

## Qualify an interactive build

Record the revision, native wheels, input hash, seed, Python, OS, CPU, GPU, power state, display refresh, actual drawable region, scene digest, render settings and other active workloads. Separate headless, windowed, off-screen and physical measurements. Use a fresh process and output directory per trial.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot_60hz.yaml --validate-only
python -m examples.ril.qualification --config examples/configs/public_docking_pilot_60hz.yaml
python -m examples.ril.benchmark --worker --profile-steps --output outputs/latency.json
python -m examples.ril.benchmark --worker --profile-steps --mode corrected --output outputs/normal.json
python -m examples.ril.benchmark --worker --profile-steps --mode corrected --stall draw --output outputs/delayed.json
```

The comparison replays one scripted pilot and seed with no subscribers, an embedded view, a local transport, a disconnect with cursor resume, a stalled reader and a supervised worker. Compare only like builds and inputs. The rolling `history_sha256` includes the baseline and every step, full truth vectors by object, pilot input, release and applied response, phase, status and ordered event changes. The `trace_sha256` covers complete reader histories with visible poses and velocities. Compare this second digest with the endurance recorder's `history_sha256`. Unique session IDs and host timings stay outside both digests. A resumed baseline and a continuously subscribed terminal update must both report completion with the outstanding events.

For diagnostics, open `Worker(..., profile=True)` and read `worker.profile` after each successful step. The private reply carries the rolling digest, monotonic start and end, owner thread CPU time and `capture_ns` sampled immediately before the stream swap. Publication completes between capture and end. The probe reports garbage collection time and highest generation observed inside the step. A value of −1 means none observed. Collection callbacks are process-wide. Timing overlap alone cannot prove causality. Hashing, parent transport and display work occur outside the step timer. The probe adds overhead and retains only its latest result. It changes no observer grant or collection policy.

The supervised trainer submits one step at a time on a background thread, pumps window events while the step runs and marks a wait after 100 ms. It handles queued controls after the outstanding interval resolves. Focus loss inhibits manual input until the controls return to neutral. An accepted interval cannot be withdrawn. Never retry an uncertain step.

### Choose a history window

A supervised `Worker` only serves live steps. It defaults to a 128-sample state window.
Pass `history_samples=None` to keep full simulation history. An embedded
`Runtime.open(config)` defaults to full history. To opt into the same live window
use `Runtime.open(config, history_samples=128)`. A window must be an integer of
at least two samples. It changes no observation grant or recorder limit.

The engine compacts state arrays in blocks. The size is a capacity, not a promise
that every earlier sample remains available. Live runs retain current docking
geometry and ordered transitions. Between serial steps OEL discards old typed
flight software packets, keeping the last release, current telemetry, recent
sensor inputs and the last own-state measurement. The actuator bus keeps active
and scheduled demands and a compact per-ID record for duplicate detection.
Tick numbers, event cursors and release counters remain absolute within a run.
A new generation starts fresh.

This reduces the work of cyclic garbage collection without changing Python's
collector settings. It does **not** cap process memory. Command IDs, discrete
events, adapter logs, external stacks and application recordings can grow.
Parallel object executors retain their own flight software evidence.
Monitor actual RSS and step timing. Keep full history for scientific reports,
replay checkpoints or a later `session.run()`. Live mode rejects full reports.
Record the display or command stream separately if needed.

### Score a viewport

Record the first callback for each new source tick on a shared monotonic clock. Log owner deadlines, confirmations and critical events separately. For interpolation also log the displayed time and source pair. Repeated draws of one source tick do not increase coverage. After five seconds of warmup in a nominal 60 Hz run, score 36,000 eligible poses.

```python
from examples.ril.qualification import callbacks

score = callbacks(
    draws,  # ordered (source_tick, callback_monotonic_ns) pairs
    start_ns=deadline_ns[300],
    end_ns=max(deadline_ns[36300], owner_completion_ns),
    warmup=300,
    last_tick=36300,
)
```

The window extends through the last observed draw. Leading and trailing misses count toward coverage and longest skip. Gap quantiles and stalls above 33.4 ms use adjacent fresh draws. `cadence_pass` checks 59 fresh callbacks/s, 99% coverage, P95 ≤ 25 ms and P99 ≤ 33.4 ms. Check terminal delivery, all owner ticks, event order and parity separately. Repeat three times at the intended drawable resolution and retain failed attempts. For the 60 Hz pilot fixture require all 120 changes accounted for and P95 ≤ 50 ms to the first corresponding HUD callback. Keep slower flight stacks and physical display latency separate.

### Check lifetime and reconnects

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python -m examples.ril.endurance --config examples/configs/public_docking_pilot.yaml --output outputs/check --reconnect 40
```

For a continuous hour, copy the 20 Hz YAML, change only `simulator.duration_s` to `3600.0` and choose a distinct `outputs.output_dir`. For a rapid lifecycle test use another copy with `0.10` seconds. Validate each copy before use.

```sh
python run_simulation.py --config hour.yaml --validate-only
python -m examples.ril.endurance --config hour.yaml --output outputs/hour --reconnect 600
python run_simulation.py --config reset.yaml --validate-only
python -m examples.ril.endurance --config reset.yaml --output outputs/reset --unpaced --repeat 100 --reconnect 1 --trace-mib 4 --worker-mib 1024
```

The pilot flies one corrected approach, then the session continues in the mated state. Two readers sample every fourth and twelfth tick and again at completion. A third lossless recorder polls every interval and reconnects using its bookmark. It writes `history.jsonl` incrementally. Every 200 intervals and at completion, `usage.jsonl` records parent counters and worker peak RSS. Install `psutil` for parent descriptor and RSS samples. A spike can exceed the worker limit before detection. The trace limit covers the two JSONL streams per session. Defaults are 8 GiB worker RSS and 512 MiB trace data. Allow additional disk for summaries and other outputs. Check cleanup in `result.json` and compare repeated histories. Choose the retention policy before sizing a long session.

A completed worker has up to 30 seconds to release retained engineering history. An interrupted worker keeps the three-second shutdown grace. Neither bound changes the observer timeout or pilot expiry. Inspect `shutdown_s`, `exit_code` and `shutdown_forced` separately from the final simulation status. An unsuccessful exit fails the trial even after terminal delivery. The recorder writes the result before reporting that failure.
