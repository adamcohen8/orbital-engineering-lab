# RIL SDK conformance and offline docking

Can a client built outside Python steer the same OEL exercise and reproduce the order of contact events? The [SDK directory](../../examples/ril/sdk/) contains the wire contract, fixtures and source examples. OEL alone advances the vehicles, runs the flight software and resolves contact. The original docking helper exposes one exercise with an explicit pilot and an instructor view. It does not accept arbitrary scenarios.

## Drive your own scenario

Use **scene v1** when a local game owns the pace of a supported OEL Earth-centered single run. The developer selects the trusted simulation and the granted objects. The worker owns the clock, integration, flight software and events. No rendering fields go into YAML. For a display joining a simulation already running elsewhere, use the [Python observer](README.md) with its own grant instead.

### Windows development

Use a trusted CPython environment with OEL and both matching native wheels. Keep the simulation owner and its clients on one machine. The C# and Godot clients can start a Python script directly through the selected interpreter. C++ and Unreal still use the macOS executable path.

From PowerShell in an activated source installation, inspect the YAML and referenced plugins before ordinary validation. Choose an unused, private development folder.

```powershell
$env:OEL_PYTHON = (python -c "import sys; print(sys.executable)")
$case = "examples/configs/public_ril_contact.yaml"
python run_simulation.py --config $case --safe-validate
python run_simulation.py --config $case --validate-only
$work = New-Item -ItemType Directory -Path "Flight Δ"
$worker = Join-Path $work.FullName "Observe bus.py"
python -m examples.ril.scene --config $case --objects bus --velocity --write-worker $worker
python -m examples.ril.starter create godot (Join-Path $work.FullName "My Game")
```

Launch your editor in the same environment and give the scene client the absolute script path in $worker. Use the bindings below. Set OEL_PYTHON to your trusted absolute python.exe path before starting the client. For a [local folder](standalone.md) with its own interpreter, clear the variable to select runtime/python.exe alongside the script. Protect both the script and the interpreter from edits by other users. Never pass an untrusted path to a launcher.

To check both profiles, also inspect and validate the manual docking example below. Supply the tools you have. The C# check needs the .NET 8 targeting pack and runtime. Use the Godot executable itself.

```powershell
python -m examples.ril.sdk_check --scenes --dotnet (Get-Command dotnet).Source --godot "C:\Tools\Godot.exe"
```

Expect 91 satellite frames and 161 controlled frames per client, including tick zero. Each check creates fresh workers. On POSIX use --python-workers with those two clients to exercise the same script path. The original shell launchers still work. For a separate display, follow the [attached observer walkthrough](starters.md#five-minute-observer) and the [worker example](README.md#supervise-a-child). A game-owned scene worker uses standard input and output. It never publishes a viewer invitation automatically.

### First flight

From a source installation, inspect the scenario and its plugins before importing it. Validate again after any edit. Start with a non-docking satellite. Use fresh paths.

```sh
CFG=examples/configs/public_ril_contact.yaml
python run_simulation.py --config "$CFG" --safe-validate
python run_simulation.py --config "$CFG" --validate-only
mkdir -p outputs
python -m examples.ril.scene --config "$CFG" --objects bus --velocity --write-worker outputs/observe-bus
python -m examples.ril.starter create godot outputs/MyGame
```

The generated worker is a **local development launcher**. Pass its absolute path to a scene client. It pins the top-level YAML bytes, Python installation path and source location. It does not freeze plugin code, included files or dependencies. Review and trust all of them. Use a new launcher after edits. The child works in a temporary directory for relative outputs. Use portable scenarios without absolute output destinations. Only use trusted workers. Closing the client releases its child. Start a new child to reset.

The first sample has `bus` at 7,000,000 m on ECI X with velocity 7,500 m/s on ECI Y. At one step per second of simulated time the exercise ends at tick 90. To follow another scenario, substitute its validated path and exact object IDs. Use `--origin <granted-id>` for close relative motion or scale the parent node for orbital displays. Object order follows `--objects`. There is no implicit selection of other objects.

### Bind a game object

The Unity, Unreal and Godot [source kits](starters.md) include both clients. Choose the scene client explicitly. The included docking trainer still uses its original worker. Read the baseline once, then ask for one step at a time at your application's cadence. Keep rendering the last valid sample while waiting. Never integrate a second trajectory or step an actor with game physics.

**Godot 4.5**. Attach this script to a Node3D with a child named Satellite. Set the absolute worker path in the inspector. This example scales metres to kilometres and draws under an ECI-aligned parent.

```gdscript
extends Node3D
const Client = preload("res://SceneClient.gd")
@export var worker: String
var link = Client.new()
var remaining := 0.0

func _ready():
    scale = Vector3.ONE * 0.001
    link.open(worker)

func _process(delta):
    var f = link.poll()
    if link.error != "":
        push_error(link.error)
        link.close()
        set_process(false)
        return
    if not f.is_empty():
        for p in f.objects:
            if p.id == "bus":
                Client.apply_pose($Satellite, p)
        if f.status == "completed":
            link.close()
            set_process(false)
            return
        remaining = f.dt_s
    remaining -= delta
    if remaining <= 0 and not link.deadline:
        link.request("")

func _exit_tree():
    link.close()
```

**Unity**. Hold one `Oel.SceneClient` for the scene. Construct the client off the engine thread and keep process disposal off that thread as well. Await a single `Next()` on startup for the baseline, then call it once per requested interval. Pass a permitted action name to control a vehicle. Run transform updates on the main thread. Dispose on shutdown, including exceptions. This example assumes an ID-to-Transform dictionary called `bindings`.

```csharp
var frame = await client.Next();
foreach (var p in frame.objects)
    if (bindings.TryGetValue(p.id, out var target)) p.Apply(target);
bool finished = frame.status == "completed";
```

**Unreal on Mac**. Include `unreal/OelScene.h` from the kit's private module and enable C++ exceptions as in the starter. Construct one `oel::SceneClient` with the absolute executable path as UTF-8. Read `client.frame()` first. Run blocking construction and `step()` on a dedicated owner thread, copy the returned frame before the next step and hand the copy to the game thread. Bind to movable actors under a shared parent. Catch exceptions, destroy the client and require a new worker on error.

```cpp
// Game thread, given a copied oel::SceneFrame and TMap<FString, AActor*> Bindings
for (const auto& Pose : Frame.objects) {
    AActor* Actor = Bindings.FindRef(UTF8_TO_TCHAR(Pose.id.c_str()));
    if (IsValid(Actor)) Actor->SetActorRelativeTransform(OelSceneTransform(Pose));
}
```

All three helpers convert both bases for the passive quaternion. Unity uses X,Z,Y in metres, Godot X,Z,−Y in metres and Unreal X,−Y,Z in centimetres. Use double precision for origin subtraction before converting to engine vectors. Actor meshes may need their own static alignment.

### Optional controls

Only the existing manual docking stack supports a pilot grant here. The game owner explicitly combines an instructor pose grant with a separate pilot grant for this local game. Do not use this combined view as a restricted pilot instrument or camera input.

```sh
CFG=examples/configs/public_docking_pilot.yaml
python run_simulation.py --config "$CFG" --safe-validate
python run_simulation.py --config "$CFG" --validate-only
python -m examples.ril.scene --config "$CFG" --objects target chaser --origin target \
  --docking --pilot chaser --actions '{"trim":{"x":-0.25},"capture":{"arm_capture":true}}' \
  --write-worker outputs/practice
```

Use `Next("trim")`, `step("trim")` or `request("trim")` after the baseline. Each binding is a [pilot sample](pilot.md) lasting one interval. Empty action sends no input. A receipt confirms delivery to the stack. Inspect phase and ordered events for physical outcomes. Without `--pilot` and bindings the client can pace its own worker but cannot send flight inputs. Unsupported objects, origins, channels or pilot configurations fail closed.

### Scene protocol and checks

The [schema](../../examples/ril/sdk/scene.schema.json) is copied into each kit. Use compact UTF-8 JSON with one LF per record, maximum 262,144 bytes before LF, canonical output key order for C++. Use decimal strings for tick and generation. Commands cannot select files, objects, channels, origins, leases or clock increments.

1. Read tick zero. Every frame repeats the session and generation, effective configuration digest, simulation time and step interval in seconds, origin, vehicle, permitted action names and ordered object IDs. Empty origin means Earth center. `m` and optional `mps` are position and velocity relative to the origin in ECI-parallel axes. Disabled velocity yields an empty array. `bn` is scalar-first passive body-from-ECI. Only `--docking` exposes phase and ordered `id/name` events for the granted pair.
2. Send exactly `{"v":"oel.ril.scene.v1","session":"…","generation":"1","tick":"1","action":""}` with the actual identity and next tick. Wait for the reply before sending again. Hold the simulation by withholding the next request. Stop at `completed`. Closing stdin ends an unfinished attempt.
3. Treat rejection, identity mismatch, process exit without completion, invalid data or timeout as a stopped session. Never retry an uncertain step. Check stderr for local startup errors. A fresh worker creates a new session.
4. After validating **both** public fixtures above, run the command below from the installation. Omit unavailable tool flags. It compares the two live sessions to Python references. The fixed docking checks remain separate. Local source-client checks do not establish editor, packaging, Windows or real-time support.

```sh
python -m examples.ril.sdk_check --scenes --cxx /usr/bin/clang++ --dotnet "$DOTNET" --godot "$GODOT"
```

## Run the reference first

Use the [source environment](../installation.md) with the trusted example. Start in a writable workspace.

```sh
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --safe-validate
python run_simulation.py --config examples/configs/public_docking_pilot.yaml --validate-only
python -m examples.ril.sdk_check
python -m examples.ril.docking_sdk instructor
```

The check validates the schema and compares all 161 samples on the embedded runtime and via a supervised local worker with attached observer and pilot clients. The last command opens a read-only local display for one run. Close the browser tab afterwards. The display retries transient fetch failures with bounded backoff. A closed or denied grant requires a new invitation. Live displays can skip events between polls. Use the lossless fixture or [recording](recording.md) for analysis.

For other validated scenarios, use [scene v1](#drive-your-own-scenario) or the general Python interfaces in the [observer guide](README.md). `ril.Runtime.open` owns time. `ril.Client.connect` attaches to a granted session and `subscribe` chooses objects and channels within that grant. Use a separate [pilot](pilot.md) capability for input, and inspect receipts, skipped ticks and discontinuities. `ril.Recorder` needs owner access. Use `ril.Recording` with the expected digest for playback and seeking. The [Blender library and panel](blender.md) use the existing live observation protocol over a private socket. The library can edit existing scene roots without installing NumPy or OEL in Blender.

## Offline helper protocol

Launch a trusted `oel-worker` executable from the [local bundle](standalone.md) without arguments, or use `python -m examples.ril.docking_sdk pipe` from the matching environment. Each child runs a fresh 8 s, 20 Hz attempt with seed 123. The child owns an isolated temporary working directory and a local OEL runtime. Only the parent has the pipes. The parent owns child teardown. Keep diagnostics on stderr and read the baseline before sending anything.

* The [schema](../../examples/ril/sdk/profile.schema.json) defines `oel.ril.dock.v1`. This is a separate, fixed human-readable profile. The main RIL transport still uses its length prefix. Here each message is a compact UTF-8 JSON object on one line with LF. The body limit is 2,048 bytes. There is no binary byte order. Use canonical key order as emitted in the [golden trace](../../examples/ril/sdk/golden.jsonl) for the small C++ decoder. No duplicate keys, nonfinite numbers, extra fields or alternate unit conventions.
* After baseline tick 0 send exactly one next-tick request per reply. For example, send `{"v":"oel.ril.dock.v1","tick":"1","action":"coast"}` followed by LF. The next valid tick is always the previous tick plus one. A malformed, stale, unsupported or out-of-order request returns `{"v":"oel.ril.dock.v1","error":"rejected"}` and ends the exchange. EOF closes early. After tick 160 the helper exits. On timeout or uncertain delivery discard the session, close the pipe, wait for the process and terminate only that owned child if necessary. Never retry an uncertain step.
* `left` and `right` command negative and positive body X. `arm` and `mate` request capture and hard mate. Each action lasts one release. `coast` lets controls expire. A receipt pairs the command ID with `released_to_stack`, which indicates delivery. Read the phase and events for physical results. A neutral release has empty command and receipt strings. Browsers always receive both fields empty. They have no command channel.
* `tick`, `time_ns`, command and event IDs are unsigned 64-bit decimal strings without leading zeros. Validate the numeric upper bound in consumers. Simulation time is elapsed nanoseconds. The event list contains ordered `id/name` strings for this tick only. Never infer simultaneous event order by sorting the names.
* `m` is chaser center minus target center in metres, parallel to ECI axes. `bn` is the chaser's scalar-first passive body-from-ECI quaternion. To draw a body axis, apply the transpose of its direction cosine matrix. Keep binary64 coordinates until the display conversion. The [asymmetric fixture](../../examples/ril/sdk/axes.json) checks large IDs, position (1, 2, 3) and body +X pointing along ECI +Y. It is a codec test outside the eight-second chronology. Unity uses (X,Z,Y), Godot uses (X,Z,−Y) and the Unreal example uses 100 × (X,−Y,Z) in centimetres. Apply the basis change to both sides of the rotation.
* The protocol version is exact. Changed fields, units, timing or privileges require a new profile, schema, fixtures and endpoint opt-in. Keep v1 unchanged for existing readers. Do not fall back silently or pass helper credentials to a browser.

The reference sequence sends left on 21–34, right on 35–48, arm on 61–84 and mate on 85–140. Coast on all other ticks. Check for 108 delivered commands, first contact and soft capture in that order at tick 84, then hard mate at tick 110. Compare all position and quaternion components to absolute tolerance 1e−8, and match all IDs, phases and events exactly.

## Check other clients

Use the [starter kits](starters.md#source-kits-for-developers) for source projects and separate Unity and Unreal editor checks. Add `--blender /path/to/blender` to check all 161 live Blender poses and ordered events against the fixture. The observer acknowledges every sample for comparison, so this test does not measure real-time rendering performance.

Pass only local trusted tools. Omit flags for tools you do not have. The example uses a POSIX bundle with the current public wheel, local runtime and pinned dependencies. The worker must be executable on the same machine.

```sh
python -m examples.ril.sdk_check --worker "/absolute/bundle/oel-worker" \
  --node "$(command -v node)" --tsc "$(command -v tsc)" \
  --cxx "$(command -v clang++)" --dotnet "$(command -v dotnet)" \
  --godot /path/to/Godot
```

| Client | Attached | Offline child | In process |
|---|---|---|---|
| Python | Granted local client with subscriptions | Supervised worker and profile helper | OEL runtime, recording and replay |
| Blender Python | Live ZIP, sidebar and editable roots | Can attach to an offered worker session | Display only |
| Browser / TypeScript | Read-only loopback instructor with reconnect | No child ownership | Display only |
| C# | No general socket client | .NET 8 console check, scene client and Unity component source | No |
| C++ | No general socket client | macOS C++17 docking and scene clients with Unreal bindings | No stable native ABI |
| Godot 4.5 | No general socket client | GDScript docking and scene clients | No |
| C host | No general socket client | No | CPython 3.11 evaluation below |

The console checks exercise language bindings. Engine support requires the actual editor and exported application on each platform. No Unity, Unreal or Godot distribution is qualified by this example.

* **Browser.** Import `web/client.mjs` alongside `client.d.mts`. The served instructor inlines the same module. It consumes the private fragment once, clears it from browser history and posts only to the same local origin. Never log or share the URL.
* **C#.** The check publishes a console program using the local .NET 8 targeting pack. For Unity, use the [source kit](starters.md) or copy `Docking.cs` and `Probe.cs` to Scripts and attach Probe to a chaser under a target-centered root. Set Worker Path to an external trusted executable during development. The default path expects a worker bundle under StreamingAssets. Preserve executable permissions. The component uses the legacy input API on desktop. The Unity JSON branch requires editor validation.
* **C++.** The header-only POSIX example owns its subprocess, is noncopyable and returns a borrowed frame until the next advance or destruction. No C++ objects cross the process boundary. For Unreal, copy the cpp headers and unreal directory with their relative layout into a module with C++17 and exceptions enabled. Attach the component to a chaser under a target-centered root. Set the executable path and call Advance with an empty string to read the baseline, then an action per tick. This synchronous example can stall the game thread. It requires a macOS build.
## Port Zero

Port Zero is a single-player, one-axis precision docking game. Open the locally built **Port Zero.app** on an Apple silicon Mac. It carries the OEL runtime, Godot player and exercise. It works offline without Blender, a developer environment or a separately running server. The source project needs a compatible worker.

Press **G** to see a guided approach. Both modes send live controls to a new OEL run. The game scores the absolute lateral error on the first contact frame of a successful manual dock. Try to beat your best in the current session.

| Control | Action |
| --- | --- |
| Enter | Start from ready. Press again after soft capture to request hard mate until the latch settles. |
| A / D or left / right | Pulse or hold lateral thrust. Drift continues after release. Use opposite thrust to brake. |
| Space | Toggle capture. While thrusting, the single-action profile sends thrust first. Release before contact. |
| T | Cycle quarter, half and full speed. Simulation steps remain 50 ms. |
| P or Escape | Pause or resume. The outstanding step may finish. Losing focus also pauses play. |
| R | Start a fresh attempt at the selected speed. |

At quarter speed, you have about 17 real seconds before first contact. Try four quick taps left soon after starting, arm with Space, then brake with right taps near +5 mm. Aim for the center of the green ±20 mm band with little drift. The band marks one latch threshold. Alignment, speed, contact geometry and timing also matter. Coasting from the initial offset should produce a rebound. A captured probe still needs a hard mate request before time runs out.

The axial sight magnifies lateral displacement and scales the station with range. It uses the chaser pose, the known 0.5 m probe and receiver offsets and the stationary receiver attitude during approach in this fixture. Drift is the difference of successive displayed probe offsets divided by the sample interval. Measurements freeze at the first contact frame. The art is illustrative. OEL owns motion, contact events and latch state. This is an instructor display with pilot controls, separate from the [camera feedback experiment](camera.md).

### Run or build the Godot client

Validate the scenario above first. With a trusted [offline folder](standalone.md) and Godot 4.5.1, set the following paths. The SDK check compares the complete reference run and exercises pause, rebound, retry and manual docking.

```sh
export OEL_WORKER="/absolute/Docking Lab/oel-worker"
export GODOT="/absolute/Godot.app/Contents/MacOS/Godot"
python -m examples.ril.sdk_check --worker "$OEL_WORKER" --godot "$GODOT"
example=$(mktemp -d)
cp -R examples/ril/sdk/godot "$example/"
"$GODOT" --path "$example/godot"
```

For a local Apple silicon build, install the matching macOS export template and use a fresh output directory. Use a relocatable arm64 worker and its reviewed dependencies. The app resolves its worker inside Resources and ignores the developer environment variable. The editor runs the external worker specified above.

```sh
project="$example/godot"
app="$example/Port Zero.app"
"$GODOT" --headless --path "$project" --import
"$GODOT" --headless --path "$project" --export-release macOS "$app"
ditto "$(dirname "$OEL_WORKER")" "$app/Contents/Resources/OEL"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
"$app/Contents/MacOS/Port Zero" --headless -- --check "$PWD/examples/ril/sdk"
```

Use only a dedicated worker bundle directory. Keep the application together when moving it. This local ad hoc build is for development. Review dependencies, Godot and third-party notices, signing, notarization and platform compatibility before distribution.

## Native embedding experiment

[The C host](../../examples/ril/sdk/native/embed.c) uses the CPython API directly. Build against matching CPython 3.11 headers and its shared library with an appropriate runtime library search path. Pass the absolute path of a virtual environment interpreter with the public wheel, data and native dependencies installed. Redirect stdout to a new file and compare its 161 lines with the golden trace. The host exercises a rejected request, reset, advance, frame reads, destruction and finalization. It sets the process character locale before CPython startup so the site loader can read non-ASCII paths. Do this only in a host that controls startup and locale.

On the tested macOS development layout with a shared Python library, the build looks like this.

```sh
inc=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
lib=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
clang -std=c11 -Wall -Wextra -I"$inc" examples/ril/sdk/native/embed.c \
  -L"$lib" -Wl,-rpath,"$lib" -lpython3.11 -o embed
./embed /absolute/environment/bin/python > native.jsonl
cmp native.jsonl examples/ril/sdk/golden.jsonl
```

Exact bytes are useful on a matching build. Across platforms use the component tolerances above.

This arrangement initializes one isolated interpreter on the main thread, uses the GIL and releases owned references. Use a clean process for the next run. Numerical extensions, Python data paths, exception propagation, host signal policy and loader lifetime remain host responsibilities. No hot unload, repeated interpreter initialization, foreign-thread entry, cross-version ABI or freestanding native solver is claimed. Use the packaged worker when the application cannot own this interpreter lifecycle.
