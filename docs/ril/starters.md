# Build a Render in the Loop client

To use your own validated OEL scenario in Unity, Unreal or Godot, start with the [scene worker and object bindings](sdk.md#drive-your-own-scenario).

Can two applications see the same contact and agree on what the pilot did? Start with the observer, then choose the smallest client with the permissions you need. OEL advances the simulation. A game can own the lifetime of the worker or attach to an existing owner. A remote display needs only its permitted measurements.

For Windows, follow the [PowerShell setup and launcher checks](sdk.md#windows-development).

## Five-minute observer

Start in an [activated source checkout](../installation.md). Inspect a configuration before importing its plugins. Run ordinary validation only after you trust them.

```sh
python -m examples.ril.starter list
python run_simulation.py --config examples/configs/public_docking_mate.yaml --safe-validate
python run_simulation.py --config examples/configs/public_docking_mate.yaml --validate-only
python -m examples.ril.observe
python -m examples.ril.observe --attached
```

The first command returns JSON with the protocol, fixture digest and example paths. It does not probe installed editors or grant control. Compare the tick, times, contact events and terminal state in the two runs. The attached inspector samples a live stream and can skip poses. If it stops early, inspect the owner's terminal state and event cursor. Do not treat a closed connection as success. Use [runtime capabilities](README.md#own-the-session) to select objects and channels. No listener is needed for an embedded observer.

## Choose a starting point

| Engineering question | Entry point | Check and limitation |
| --- | --- | --- |
| Can a game own a simulation? | [Port Zero](sdk.md#port-zero) and [offline worker](standalone.md) | Try a guided dock, then coast. Expect hard mate and rebound respectively. One axis, one fixed profile. |
| Can an external scene track a vehicle? | [Blender](blender.md) | Bind target and chaser roots. Verify active origin and units. A missing binding should stop the view. |
| Can a browser show only approved data? | [Instructor](sdk.md#run-the-reference-first) and [multiple views](views.md) | Check for phase changes without private pilot receipts. Reopen from a fresh invitation after revocation. |
| Can a bench monitor follow delayed telemetry? | [SIL monitor](bench.md) | Distinguish sparse tracker samples from stale data. A missing measurement stays missing. |
| Can a frame drive a flight task? | [Camera input](camera-input.md) and [Blender sensor](camera.md) | Compare delivered timestamps and saved pixel replay. Test a missed exposure. Synthetic evidence only. |
| Can a reviewer reproduce a decision? | [Record and repeat](recording.md) | Check acquisition, release and contact ticks. A wrong pin must fail before playback. |

## Source kits for developers

Use a **new** directory per command. The kits contain example code and fixtures. Supply your own engine, permissions and trusted [worker](standalone.md). No editor, engine runtime, user license or OEL worker is copied by the generator.

```sh
python -m examples.ril.starter create unity outputs/UnityProbe
python -m examples.ril.starter create unreal outputs/UnrealProbe
python -m examples.ril.starter create godot outputs/GodotProbe
python -m examples.ril.starter create web outputs/WebProbe
```

- **Unity**. Open the project with a licensed Unity 6 editor. Add Probe to a child of an origin object and set Worker Path to the absolute executable. Use the legacy Input Manager or Both for the sample keys. Enter Play mode to start. The probe opens the worker off the main thread and awaits one exchange at a time. A focus loss inhibits controls until a neutral sample. The Editor test exercises the real object and decoder in Edit mode without keyboard input.
- **Unreal**. Build the Mac editor target with matching Xcode. The example module enables C++ exceptions. Add the component to a movable actor with a root, set Worker and call `RequestAdvance("")` for the baseline. A true return means accepted. While `Pending` is true, keep the last transform and do not queue input. Once it clears, inspect `Receipt` before requesting another interval. An empty receipt is normal for baseline or coast. A control should return `released_to_stack`. On `closed`, stop and require a new baseline. A false return accepts no request. Worker construction, stepping and retirement run in the background. Only the game thread updates actors. The deprecated synchronous `Advance` remains for compatibility and the original editor fixture. It can block the caller. Use the asynchronous entry point for play and check that ending play during a slow request never updates a destroyed actor.
- **Godot**. Set `OEL_WORKER` to an absolute path and launch `godot --path outputs/GodotProbe`. Press G for a live scripted approach. Use Link.gd for your own project. [Controls and export](sdk.md#port-zero) describe the full repository example.
- **Web**. Start `python -m examples.ril.docking_sdk instructor` for the working display. The kit supplies client code for a trusted same-origin loopback host implementing the same authenticated POST. Opening the HTML as a file cannot attach. Keep the invitation in memory and out of logs. The server must restrict requests and remove private fields before sending them.

### Verify the actual editors

Use the trusted pilot YAML validated below. On macOS set `UNITY` and `UNREAL` to the editor executables inside their app bundles, `BUILD` to the Unreal Engine Mac Build.sh, and `WORKER` to oel-worker. Run only after the required licenses and toolchains are active. These commands create fresh test projects and never load an existing user project.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --safe-validate
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python -m examples.ril.starter check unity outputs/UnityCheck --worker "$WORKER" --editor "$UNITY"
python -m examples.ril.starter check unreal outputs/UnrealCheck --worker "$WORKER" --editor "$UNREAL" --build "$BUILD"
```

Allow up to 30 minutes each for the Unreal build and editor check. A cold start on external storage can take several minutes to load plugins. The Unity editor check has a 10-minute limit.

Require a successful exit and a fresh completion marker in editor.log. Each test checks a rotated, asymmetric pose and large IDs, 161 live frames, pilot releases, event order and an early close. Inspect the failed project and log before retrying in a fresh directory. A console test verifies the C# or C++ client only. Editor checks do not cover packaged players, user input, graphics performance or redistribution.

## One cockpit, two observers

Can the pilot, instructor and external renderer follow the same maneuver? Use the above pilot scenario and the game extra. Set `BLENDER` to a trusted executable. From the source installation use the command below. From a fresh [bundle](standalone.md), substitute the path to `Docking Lab.command` for `python -m examples.ril.pilot`.

```sh
python -m examples.ril.pilot --worker --script corrected --instructor --blender "$BLENDER" --output outputs/crew
```

Allow the local browser to receive the baseline. The packaged cockpit owns advancement. The instructor receives a fixed read-only projection and Blender follows the same worker. The Blender companion can relay keyboard input to the manual cockpit. In scripted mode the script owns the controls. The instructor option is restricted to the live 20 Hz cockpit. It opens a local listener for one attempt. Closing the browser leaves the owner running. Close the example windows after inspecting the last phase.

Repeat with `--script armed` in a fresh folder. The corrected flight reverses thrust to arrest drift and reaches contact and soft capture on tick 84, then hard mate on tick 110. Arming alone leaves the initial 29.4 mm offset outside the 20 mm lateral limit. Inspect the rebound event. Replay each saved attempt with `python -m examples.ril.pilot --headless --replay PATH --output FRESH_FOLDER` to rerun its inputs. For stored-only playback, use `--playback PATH` instead of the headless command. Live viewers may skip poses. Compare the recordings for evidence.

## Integration and release checklist

1. Record the engine build, configuration, seed, protocol, fixture digest, OS, client and start mode. Run [SDK conformance](sdk.md#check-other-clients) before adding assets. The local observer protocol and the fixed docking worker protocol are separate. Reject unknown versions. Validate old fixtures before retiring any supported revision.
2. Keep one clock owner. Use integer ticks and elapsed simulation time for commands. Measure wall time separately. See [pacing](pacing.md) for interpolation, discontinuities, lag and profiling. Never advance a second physics model in a renderer.
3. Convert metres, handedness and scalar-first attitude as a unit using the [axes fixture](sdk.md#offline-helper-protocol). Subtract the origin before converting to display precision. Keep pilot grants separate from view grants. A loss of authority requires a fresh grant. Stop on a missing receipt or uncertain step. Do not retry a maneuver blindly.
4. For hardware, first test recorded and loopback data with a deliberate gap. Agree on clock mapping, uncertainty, watchdog owner, limits, stop procedure and independent timing capture before connecting a device. Use the [bench checklist](bench.md) and record the actual configuration. A desktop pass cannot establish physical timing.
5. On a clean installation, ask a second developer to run the applicable card without private files. Repeat a non-RIL scenario, compare its saved physics and events, and record any differences. Require a separate receipt for each editor and packaged application claimed. Review rights and notices for each dependency and asset. Keep incomplete combinations explicitly experimental.

## First integration from an installed package

Use a fresh virtual environment with the [installation prerequisites](../installation.md), the OEL wheel and its matching native dependencies. Change to an empty working directory outside the source tree. No editor is required for this exercise.

```sh
python -m pip check
python -m examples.ril.walkthrough create first
oel-sim --config first/approach.yaml --safe-validate
oel-sim --config first/approach.yaml --validate-only
python -m examples.ril.walkthrough run first/approach.yaml outputs/corrected
python -m examples.ril.walkthrough run first/approach.yaml outputs/armed --mode armed
```

Read the generated YAML before ordinary validation. It adapts the pilot example to a 3 cm radial offset. Keep 20 Hz, eight seconds, the docking definitions and both object IDs for this input script. Use fresh folders for each run. Revalidate after every edit.

The example asks for velocity with a pose-only motion grant. Inspect `channel_denied`, read the offered channels and narrow the subscription. Bind the port to target and the vehicle to chaser by ID. A local Grant has flat position_eci_km fields. ViewGrant groups pose fields under pose. The scene worker has a separate metre-based contract. Check units before drawing.

Pilot authority is granted separately. The corrected script should mate and the armed-only script should separate. Inspect receipt.json for scenario identity, subscription recovery, binding, terminal phase and repeat evidence. Keep recording.sha256 separately from the recording. The example seeks the final baseline and reruns the accepted input history through OEL. A stored display frame alone cannot verify the repeat.

### Independent acceptance exercise

Have a developer unfamiliar with the integration start with only the public package and guide. Create a distinct offset, name the scenario, validate it and explain the initial separation using the bindings. Diagnose the denied request, issue a supported control and compare playback with re-execution. Record the change, expected outcome, actual outcome, exact errors and workarounds. An edited approach may miss. Save the package digest, versions, scenario, receipt and recording pin. Report any step requiring private data or author assistance.

Repeat the observer, starter generation and SDK checks above. Compare a non-RIL run on both installations with identical YAML, seed and native dependencies. Compare sample times, object states and ordered events. Exercise an older observer against the new runtime and check that incompatible protocol versions are rejected. Keep separate results for each OS, editor and player.

The kits provide source and procedural examples. Obtain editors and toolchains separately. Check package notices and the rights for any added models, textures, fonts and sounds before distributing an application.
