# Read-only flight software bench

A test owner can watch a software-in-the-loop (SIL) run, save the same display samples and reopen them without OEL. A hardware-in-the-loop (HIL) harness can supply copies of its existing telemetry. Physical HIL is untested. The display never opens a device, sends a flight command or changes the watchdog.

## Try the attitude test

From the source root in the [activated environment](../installation.md), validate the trusted example. Use a fresh output path.

```sh
python run_simulation.py --config examples/configs/public_ril_contact.yaml --safe-validate
python run_simulation.py --config examples/configs/public_ril_contact.yaml --validate-only
python -m examples.ril.bench --browser --output outputs/attitude-bench.html
```

The spacecraft starts 50 degrees from inertial alignment. The blue line shows OEL's modeled rotation. Gold points show new simulated star tracker samples at their onboard times. The tracker samples every four simulation seconds. A dash between readings means no new value. The initial attitude test uses aligned sensor and body axes with onboard time equal to simulation time. Only use this comparison with that mapping. The displayed angle is the shortest rotation to identity, independent of quaternion sign. It does not measure tracking error to a moving target.

Omit `--browser` for a headless run. With a browser, the example waits 100 ms before each software step to make the display watchable. Playback uses a separate presentation clock. The example steps a session and writes a display capture. Use the normal run workflow for a complete review product.

## Two other software paths

- **cFS v2 mock.** First run the unchanged [mock example](../../integrations/cfs_sil/README.md). For a separate observed test, start `python -m integrations.cfs_sil.mock_cfs_v2_endpoint` in a second activated terminal. Validate `configs/cfs_sil_single_sat.yaml` and run `python -m examples.ril.bench --trusted-cfs-mock configs/cfs_sil_single_sat.yaml --output outputs/mock.html`. Stop the endpoint with Ctrl+C. The Python mock responds to the existing loopback UDP adapter. No flight app changes are needed. A full NASA cFS mission requires its separate environment and qualification.
- **C ADCS over stdio.** Follow the [native starter workflow](../fsw-authoring.md) through trusted build, validation, component test and smoke. From the reviewed workspace, validate its generated smoke scenario and run `python -m examples.ril.bench --trusted-native-smoke fsw_candidates/my_native_adcs/configs/smoke.yaml --output outputs/native.html`. Only use a trusted local starter. This flag permits external config paths so the adapter can verify the sibling manifest and binary. The adapter owns the subprocess and response timeout. A compiled starter exercises a separate process and protocol. It carries no flight qualification.

These examples expect one target named `target`. Never run both owners on the same ports. A missing tracker or missing fault report stays unknown.

## Attach to an existing test

The harness retains its own session, pace, termination logic and failure handling. Attach after reset on its owner thread. Use a single trusted unsealed Earth run. The following excerpt assumes the existing owner provides a monotonic due time and has already selected the object.

```python
from time import monotonic_ns
from sim.ril.bench import BenchObserver
from sim.ril.browser import BenchMonitor

with BenchObserver(session, "target", period_s=0.2) as tap, BenchMonitor(tap) as display:
    # Give display.url directly to one local browser. Keep the invitation secret.
    while not session.done:
        due = harness.wait_for_release()
        started = monotonic_ns()
        try:
            session.step()
        except Exception as exc:
            tap.failed(exc)
            raise
        tap.capture(started, scheduled_ns=due)
    tap.render(output_path)
```

Attaching a tap never changes history retention. For a step-only display the
owner can create its session with
`SimulationSession.from_config(config, history_mode="live", max_history_samples=128)`.
Use the default full history for a complete review or continuation checkpoint.
See [history windows](pacing.md#choose-a-history-window) for the retained data
and memory limits.

Initialize outside timing-critical sections. The optional HTTP worker uses the same private loopback invitation and origin checks as the [station view](views.md). It has no command route. Remove the monitor for headless capture. Export after stepping. On failure, preserve the original exception and collect the partial trace separately. A bridge timeout, other cFS failure, native bridge failure or owner error leaves the last successful tick visible. Failure during boot precedes attachment. Use the original harness logs for boot, shutdown, application internals, complete command bytes and failed exchanges.

For a separate device stream, declare `source="external"` or `source="loopback"` at attachment. Pass `reading=BenchReading(sequence, sample_ns, q_bn_wxyz, vehicle_fault)` to capture. Copy only already available telemetry. Supply a strictly increasing nonnegative sequence, a sample time mapped by the harness into simulation nanoseconds, and optionally a unit passive body-from-inertial quaternion and an explicit vehicle fault boolean. Use a new attachment after a clock or sequence reset. Omit the reading for a gap. The observer never fills a gap with model state. Do not infer a sensor failure from sparse samples. Sequence gaps count missing packets between two readings. Fault state comes exclusively from the supplied report.

## Evidence and limits

- The optional `bench` channel in `oel.ril.view.v1` is available to explicitly authorized recorder and instructor views. It samples cumulative counts and the latest completed release. One simulator tick may include many calls. Last command sequence is scoped to the final command of that release. Receipts include dispositions of all kinds. Saturation refers to the last realization. Raw messages, addresses and command contents stay with the test owner.
- `oel.ril.bench.v1` holds a baseline and one row per observed successful tick. The browser shows the latest 128 rows. The owner retains up to 4,096 by default, configurable through 16,384 including baseline. Truncation, invalid readings, missed owner ticks and generation changes terminate the capture only. Check the status before drawing conclusions. Opening another view or closing one cannot resume a stopped capture.
- Host step time includes work from the supplied start through entry to capture. Last call is the profiled stack duration. Neither is packet round-trip time. Start offset uses the supplied monotonic due time. The deadline warning compares offset plus step time with the declared period. Measure publication separately from outside capture and include it in acceptance timing. Browser age is approximate at fetch. A live window older than two periods (two seconds if unpaced) shows stale. There is no real-time guarantee.
- Review the complete owner evidence for exact input batches, sequence IDs, simulated timestamps, commands, transport hashes, timeouts, receipts and physical histories. Compare matched runs with and without the display, excluding only identified host profiling and session identities. Preserve the endpoint's own receive and transmit timestamps independently. Playback has no control rights or deterministic re-execution claim.

## OEL-LOOP-5 emulated bench

| Item | Scope |
| --- | --- |
| Device and firmware | Python cFS v2 mock on the same machine. Pin interpreter, mock, codec and scenario revisions. No firmware or physical wiring. |
| Wiring and ownership | Owner on IPv4 loopback port 50100 and mock on 50101. The harness owns the clock, adapter, command path, and teardown. No external listener. |
| Telemetry | Release counters, timing, applied-state evidence in the owner log, modeled attitude and available measurements. Keep packet digests and monotonic timestamps in the private test log. |
| Budget | 200 ms owner period and 10 ms simulated software releases. Nominal and 25 ms single-delay trials require p99 wake-up lateness below 20 ms, p99 synchronous publication below 2 ms and all intervals complete within 200 ms including publication. |
| Watchdog and stop | Keep the adapter's 1 s timeout. Record overruns in the harness. A missing response ends the run. The operator interrupts the owner, closes the session and stops the mock. A display disconnect has no effect on the test. |

Exercise recorded telemetry first. Then compare loopback runs and introduce a 250 ms delay for a known deadline miss and a delay beyond the timeout for a transport fault. Use an independent endpoint clock log and confirm the same outcomes in both modes. Keep the deliberate faults separate from nominal timing statistics.

Before connecting physical hardware, agree a device-specific profile with the operator. Record serial number, firmware digest, approved wiring and passive telemetry path, clock alignment and uncertainty, limits, watchdog owner, independent timing instrument and stop procedure. Qualify that exact bench separately. Desktop results only describe the measured setup.
