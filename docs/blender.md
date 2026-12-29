# A recorded rendezvous in Blender

For an interactive local simulation, see [Live Blender observation](ril/blender.md).

Start with the engineering question. How close did the chaser get in the
recorded run, and does the final sample establish a rendezvous? Find the
smallest sampled separation before choosing a view. A minimum on the last
row leaves the later trajectory unknown.

This local Python workflow produces an editable project, a silent movie
and two perspectives from one [review export](review-store.md#portable-scene-evidence).
It adds no rendering settings to a simulation. The existing managed
review-animation recipes remain separate. No MCP tool runs Blender scripts.

## Install and inspect

Use a development wheel built from this revision or the corresponding
[developer installation](installation.md#developer-source-installation).
Use a fresh CPython 3.11 environment with matching native wheels. Add
the optional `blender` extra to the OEL install. For a wheel, give pip its
exact path, for example `python -m pip install '/path/to/build.whl[blender]'`
with the actual wheel filename. An unpinned name can select an older
stable package without these modules. For a checkout, run
`python -m pip install -e '.[blender]'` from the source root after
building the native wheels. It adds imageio-ffmpeg for silent H.264.
The core environment can inspect and export without this extra. Install
standalone Blender separately. Its bundled Python uses the generated ZIP
and needs no OEL installation.

| Host and device | Status of this example |
| --- | --- |
| Apple silicon macOS, CPython 3.11, Blender 4.5.18 LTS build `4b433dc91dcc`, Cycles CPU | Local reference, 720p example and 1080p review |
| Apple silicon Metal, Intel macOS, other GPUs | Untested |
| Linux headless, Windows including paths with spaces | Untested |
| EEVEE, other Blender builds, 4K | Outside the tested example. EEVEE lost Earth and stars in comparison. 4K has budget checks only |

Start in an empty directory with the environment active. The commands
below use a POSIX shell. The doctor reports paths and packaged resources
without starting Blender. The example command copies a public study,
trusted scripts, a deterministic ZIP and schemas. Read the study and
scripts before executing them.

```sh
python -m sim.rendering.blender doctor
python -m sim.rendering.blender example kit
oel-sim --config kit/rendezvous.yaml --safe-validate
oel-sim --config kit/rendezvous.yaml --validate-only
oel-sim --config kit/rendezvous.yaml
RUN=outputs/agent_auto_02_rendezvous_demo
python -m sim.rendering.blender inspect "$RUN"
python -m sim.rendering.blender inspect "$RUN" --objects target chaser --relative
```

Read the source status, object order, events, limitations and
`minimum_sampled_range`. This study uses a target and a feedback-controlled
chaser. It disables attitude dynamics. An onboard camera would require
a recorded body orientation and a registered sensor mount. The wide
script demonstrates that refusal and uses external markers. Both scripts
enlarge the markers 98 times. The star field, Earth and lighting illustrate
the view. Neither script changes the physical separation.

The example uses the final 24 samples, including the last burn boundary.
Check this choice against the run before exporting. A different study may
need another window and camera. The read-only inspection binds all selected
columns, sample IDs, events and source identities. Retain the digest from
this selection. Repeating the selection at export detects drift.

```sh
python -m sim.rendering.blender inspect "$RUN" --objects target chaser --relative --thrust --window 1085 1200 > selection.json
cat selection.json
PIN=$(python -c 'import json; print(json.load(open("selection.json"))["manifest_sha256"])')
python -m sim.rendering.blender export "$RUN" scene --objects target chaser --relative --thrust --window 1085 1200 --expected-sha256 "$PIN"
python -m sim.rendering.blender verify scene --expected-sha256 "$PIN"
```

## Preview, then change the view

Use the absolute path of a trusted executable. The explicit doctor probe
launches only the packaged worker. Check `probe.compatible` and
`probe.device_available`. Discovery alone does not qualify a device.
Make deliberate local choices about code execution, time and output
space. Permission to write artifacts does not grant permission to run
arbitrary code. Auto-execution protection on a project does not sandbox
a Python script explicitly passed to Blender.

```sh
BL=/Applications/Blender.app/Contents/MacOS/Blender
python -m sim.rendering.blender doctor --executable "$BL"
"$BL" -b -t 6 --factory-startup --disable-autoexec --python-exit-code 1 --python kit/wide.py -- scene "$PIN" wide
```

Inspect `wide/plate/color.png` and `wide/result.json`. The wide RIC view
places the camera relative to the target. R is radial, I is along track
and C is cross track. The chase view follows the chaser and looks at the
target using an offset in the target's RIC frame.

Both rigs default to rectangular RIC. To place the camera by orbital
arc length or read the chaser's curved relative track, see
[curvilinear RIC in Blender](review-store.md#curvilinear-ric-in-blender).
The Python option works with the same recorded Earth ECI export.

```text
Camera space, looking along -Z         Projected image, pixel edges

      +Y up                             (0,0) -----------> +u right
        ^                                  |  (0.5,0.5) first centre
        |                                  |
        o ------> +X right                 v
   -Z into page                         +v down           (width,height)
```

Geometry uses ECI axes in metres after subtracting the moving origin.
Camera coordinates are local to the evaluated camera. Pixel bounds
exclude the far edges. Lens shift can move the principal point.

The included chase script renders at 1280 × 720 with five CPU samples,
six frames per second and a 2 GiB capture budget. For a cost estimate
inspect `wide/result.json` and use
[`movie_plan`](review-store.md#silent-review-movies-and-recovery) with
measured startup and three representative render times. Uncompressed
storage estimates include working copies. Keep additional space for the
project and scratch files. Allow roughly a minute for this small example
on the reference host. Measure again on other systems.

```sh
"$BL" -b -t 6 --factory-startup --disable-autoexec --python-exit-code 1 --python kit/chase.py -- scene "$PIN" chase
```

Inspect `chase/result.json` for the verified project indices. The native
`camera.data.shift_x` setting in `kit/chase.py` is a point of customization.
Try changing 0.03 to −0.03 in a trusted copy beside the original scripts,
choose a fresh output and compare `target_pixel` and `manifest_sha256`.
The projected point changes while the evidence remains the same.

## Finish and verify

Use the original host Python environment. The saved project contains
baked motion and the camera. The host draws captions and encodes the film.
Keep the trusted capture pin and the digest of the finished inventory.

```sh
python - <<'PY'
import hashlib, json
from pathlib import Path
from sim.rendering.blender import deliver_movie

pin = json.loads(Path("chase/result.json").read_text())["capture_sha256"]
deliver_movie(
    "chase/capture", "film", expected_sha256=pin,
    work_dir="checkpoints", budget_bytes=2 << 30,
    default=dict(preset="captioned", caption="The orange chaser approaches the blue target.",
                 layers=[], credit="OEL   /   Simulation   ·   30× speed"),
)
Path("inventory.txt").write_text(hashlib.sha256(Path("film/hashes.json").read_bytes()).hexdigest())
PY
python -m sim.rendering.blender verify-delivery film --expected-sha256 "$(cat inventory.txt)"
```

Inspect `film/movie.mp4` and `film/movie.contact-sheet.png`, including the
opening and closing samples, phone-size text and motion across transitions.
Record the review against the movie hash separately. Verification checks
the pinned inventory, member bytes and sample mapping. It cannot judge
legibility or certify a physical model.

## Diagnose and recover

- No installed Blender is needed for selection. If the probe cannot find
  a binary, check the absolute executable path and build before running
  a script. For a missing movie dependency install the extra in the host
  environment. Never install packages into the bundled interpreter.
- To reproduce an unsupported projection, rerun the wide command with
  `wide` replaced by `pano --diagnose-panorama`. Expect a nonzero exit,
  JSON code `unsupported_projection` and no output directory. Remove the
  flag and choose full-frame mono perspective or orthographic projection.
- On `stale_selection`, inspect the source and requested window again.
  On a digest mismatch, return to the original files and trusted pin.
  A new pin is a new review decision.
- On interruption during encoding, use the same capture pin, checkpoint
  directory and still-unused delivery destination. Verified segments
  resume at 12-frame boundaries. A failed live capture requires a fresh
  output. See [recovery and limits](review-store.md#silent-review-movies-and-recovery).
- The CLI prints JSON for completed operations and operational errors.
  A failed operation returns a nonzero exit status. Blender logs include
  native diagnostics. Read `result.json` only after a successful exit.

## Interfaces and records

| Task | Earlier manual work | Local workflow |
| --- | --- | --- |
| Choose epochs | Join histories and reconstruct time | Inspect a selection and export its exact digest once |
| Change camera | Rebuild keyframes and annotations | Load the same scene in either script and inspect the new projection |
| Revise captions | Repeat a render | Reuse pinned plates and matching encoded segments |
| Check the result | Compare a few screenshots | Inspect every decoded timestamp, hashes, sampled poses and the final movie |

`sim.rendering.blender.record_schemas()` returns the Draft 2020-12 JSON
schemas copied into `kit/schemas/`. The evidence files are `manifest.json`
and `samples.json`. Use `capture-frames` for the original clock and
`frames` for a finished delivery. The other schemas cover asset manifests,
overlay data, plate and composition receipts, capture, shot, quality and
inventory. Structural validation complements the runtime checks for
mesh bounds, rotations, identity, projection and clock consistency.
See [the Python API guide](review-store.md#editable-markers-in-blender)
for registered assets, Earth, native cameras, tracks and passes.

## Simulated binary systems

A separate experimental Python path accepts model output already expressed
in a right-handed, nonrotating binary barycentric frame. This path is for
simulations with two declared primary bodies. It does not convert Earth
review rows or recover trajectories from camera detections. Use the
[CR3BP coordinate contract](cr3bp-research.md) to transform rotating OEL
states with the same explicit system, epoch and reference angle for every
track. Preserve the source run or calculation and its assumptions outside
the track file.

```python
from sim.rendering.blender import export_binary

pin = export_binary(
    "binary.json", model=model_description, source_sha256=source_digest,
    primaries=("primary", "secondary"), times_s=elapsed_seconds,
    tracks=tracks,
)
```

Provide a mapping from each object ID to `positions_km` (one XYZ triple
per sample), `dimensions_m` (positive full body extents along local axes)
and `q_bn` (one scalar-first OEL attitude per sample or `None` for
unavailable attitude). Use plain JSON numbers, 2–512 distinct objects
and 2–10,000 common, strictly increasing nonnegative times. The canonical
file is limited to 64 MiB. The author supplies the source SHA-256 and
checks its provenance independently. Retain the returned file digest.

In a trusted Blender session with the matching ZIP on the Python path,
load the data and apply a common sample to independent unparented objects.

```python
import oel_blender as oel

data = oel.load_binary("binary.json", expected_sha256=pin)
data.place(anchors, 0, origin_km=(0.0, 0.0, 0.0))
```

Match the anchor mapping to all track IDs. Use
`data.tracks[name].dimensions_m` to size each mesh in metres. An unknown
rotation sets the anchor to identity with `oel_attitude_valid` false.
The origin is a translation in inertial kilometres. Subtract the same
origin from the camera and its targets. Inspect individual poses with
`data.pose(name, index, origin_km=origin)`. The author owns scene setup,
baking, timing, appearance and camera verification. This data-only adapter
does not create an Earth, choose a light source or authorize a managed
render.

## Engineering replays

The optional `oel.scene.replay.v1` file keeps event timing independent of the
pose cadence. An ordinary scene still has just its manifest and samples.
The renderer never propagates a vehicle or executes code from the replay.
Use a fresh destination outside the completed run and keep the SHA-256
returned by the exporter separately from the data.

### Reproduce the flight software example

In the working directory from the rendezvous example, prepare a sidecar
for the **same** selection. Object order and feature flags matter.

```python
from sim.review import scene
from sim.review.scene.timeline import schedule
from sim.rendering.blender import build_library

run = "outputs/agent_auto_02_rendezvous_demo"
selection = scene.open_run(run).select(
    objects=("target", "chaser"), window_s=(1085., 1200.),
    include_relative=True, include_thrust=True,
)
pin = scene.export_replay(run, "flight.json", groups=["flight"],
                          selection=selection, required=["actuator_realization"])
review = scene.load_replay("flight.json", pin, selection=selection)
print(pin, review.missing)
clock = schedule(selection, holds={selection.samples[2].sample_index: 4})
for frame, records in review.frames(clock):
    for interval in records["actuator_realization"]:
        command, receipt = review.command_chain(interval)
        print(frame.index, interval.epoch_s, interval.end_s,
              interval.data["requested_norm_n"], interval.data["realized_norm_n"])
build_library("engineering.zip")
```

In Blender, import `oel_blender` from that ZIP. Pass the existing scene
selection from `oel_blender.load` to `oel_blender.load_replay`. For an
animated shot, `shot.replay_frames(path, pin)` returns the same iterator
over baked frames. Use the frame index with the existing camera report
and overlay helpers. Keep the records and pins beside the edit.

The reference run has 24 poses and 115 one-second application intervals.
`between(layer, previous_s, t)` reports new records in (previous, t].
A hold emits none. An edit cut retains intervening events. A sampling
gap starts a new segment with just the new instant. Mark a gap explicitly
with the appropriate `max_gap_s` on the shot. Use `at(layer, t)` for exact
samples or half-open active intervals and `history(layer, t)` for evidence
through t. Aggregate window statistics describe the full window. Never
present estimated delivered bits as a timestamped reception.

`as_of(t, max_age_s=...)` returns the last published navigation estimate
and age per object within the chosen threshold. Header-only input events
cannot supply raw measurements. Keep the independent observer's
`knowledge_state` separate. Compare positions at matching epochs and frames.
Use scalar norms when the force frame is unknown. A source stamp can
precede delivery. A prediction carries a future target epoch inside the
record available at issue. `require` fails for a missing layer. Optional
lookups return empty tuples and `missing` explains omissions.

### Build a native inspection project

An installed example constructs editable geometry and prints scalar
readouts for an exact time. Change its Python to add cameras, lighting,
materials, projection or different editorial timing. Use only a trusted ZIP
you built yourself. The script resets its own background Blender session.

```sh
SCRIPT=$(python -c 'from sim.rendering.blender.examples import replay; print(replay.__file__)')
"$BLENDER" --background --factory-startup --disable-autoexec --python-exit-code 1 --python "$SCRIPT" -- engineering.zip flight.json "$FLIGHT_PIN" inspection.blend --scene scene --time 1100
```

Set `FLIGHT_PIN` to the digest printed above. Omit `--scene` for an independent
product. Use `oel_blender.EngineeringRig(review)` for direct access to native
objects in your own scripts. Handles store the replay digest. The reusable
reader needs only the standard library. Inspection projects are local Python
edits outside the managed movie receipt. The existing managed frame and
duration limits are unchanged.

### Select evidence by question

For the other completed-run views, call `scene.export_replay(run, path,
groups=[...])`. Use a selection when sharing an Earth scene. For a separate
product use `scene.load_replay(path, pin)` and its own declared frame.

| Group | Evidence and native use |
| --- | --- |
| `devices` | Try `controller_rcs_allocation_smoke.yaml` or `controller_gimbaled_thruster_smoke.yaml` with full review detail. `review.devices(t, object_id)` exposes individual wrench, saturation and retained device fields. `rig.device` points local +Z of a body-parented plume opposite a registered nozzle's applied force. Zero force, missing device telemetry or an unknown mount hides it. Interpret rate limits only with a recorded command, angle and applicable hardware limit. `rig.joint` requires a zero-rest pivot tagged with the object and actuator IDs and a retained position in radians. Wheel speeds and momentum do not determine panel angles. `scene.export_actuator_bench` accepts OEL hardware realizations separately. |
| `docking` | Run the [docking examples](models/docking.md). `rig.ports()` creates port-local children. `rig.pose(t, origin="target")` requires a recorded body epoch. Query `docking_samples` separately for substep peaks. Use `left.aligned(right, event=("contact", "event", "first_contact"))` and add each offset to the comparison time. The no-argument alignment uses compatible absolute UTC origins. Keep both clocks and both identities. Hard-mate reactions are unavailable. |
| `resources` | Use `public_rocket_coupled_resources.yaml`. Join `resource_events`, `resource_limits` and cumulative `resource_loads` by ID and time. Compare 302 K at 2 s with the served and withheld energy at 4 s. A mesh tagged with `object_id` and `node_id` can use `rig.component` and an Object Info color shader. Without a mesh, use the readout. Distinguish W, W/m² and K. These are in-run records. |
| `communications` | Use `public_coverage_and_link_analysis.yaml` or `ground_segment_demo.yaml`. `rig.radio` draws a directed link in local ECI axes and returns the margin sample. Station rendering requires the recorded epoch and supported Earth rotation. Keep coverage brackets, physical access, service outages, link windows and actual `ground_segment_packets` independent. A link alone leaves reception unknown. |
| `planetary` | Use [powered cruise](planetary-encounters.md). Read `planetary_state`, `planetary_thrust` and `body_orientation` at the same elapsed TAI instant. The source body radius and rotation definition are in `context["provenance"]`. `rig.planetary` requires the correct physical center, local origin, scale and required resolution. Change origin before narrowing coordinates. Lunar, solar and other J2000 origins use the recorded environment. |

### Analysis products

- `scene.export_imaging(product_dir, path, selection=selection)` reads a
  verified [imaging product](imaging-coverage.md). The selection enables
  sensor locations at retained epochs with supported Earth rotation.
  Inspect `collections` and `footprint` for framing, pushbroom, stripmap or
  spotlight. `rig.footprint` creates a point mesh in ECEF. `rig.look` requires
  a supported target and exact sensor epoch. A sampled footprint is sparse.
  Independent opportunity solutions cannot establish simultaneous collection.
  No image or detection is implied.
- `scene.export_conjunction(problem_dict, path)` runs the existing assessment
  and checks repropagated states at each refined closest approach. Load
  [the synthetic crossing](../examples/conjunction/synthetic_crossing.json)
  as JSON. `rig.encounter("baseline", sigma=2)` uses plane metres and a
  combined hard-body circle. `rig.ellipsoid` uses local ECI metres instead.
  Only quote the corresponding assessment probability. Geometry alone
  cannot establish operational risk.
- `scene.export_forecasts(revisions, path)` verifies ordered tuples of
  (issue, assessment, trusted issue hash, trusted assessment hash) from
  [forecast revisions](forecast-revisions.md). Use `history` separately for
  estimates, predictions, observations and residuals. `forecast_comparison(t)`
  returns only matching observable epochs. Disjoint schedules give no
  comparison. Preserve missing observations and range-only units. The
  original claim remains frozen and residuals cannot establish intent.
- `scene.export_three_body` takes OEL rotating barycentric six-states, km
  and km/s, a system, elapsed epochs, reference angle and time, an object
  ID and optional burn intervals or a verified periodic member. See
  [CR3BP research](cr3bp-research.md). Each `three_body` record exposes both
  rotating and inertial states and its Jacobi value. `rig.zero_velocity(t)`
  supplies the signed mesh attribute `two_omega_minus_C`. Pass `fixed=True`
  for the initial value. Negative values exclude coast motion only on the
  named slice. Use an independent export per tracer.
- `scene.export_encounters(product, path, expected_sha256=pin,
  participants=ordered_ids_by_event)` checks the trusted OEL semantic
  digest, packet hashes, ordered common-center position and velocity,
  mass-bearing handoffs, release times and ephemeris identity. Provide the
  vehicle followed by the partner, or the vehicle alone for a centered
  flyby. Use a previously evaluated product. The exporter does no optimization.
  An encounter epoch cannot certify continuous clearance.

Each replay is limited to 60,000 records and 32 MB. Upstream query limits
also apply. Select a shorter interval or smaller imaging region on overflow.
When a source, selection or product changes, inspect and export again.
