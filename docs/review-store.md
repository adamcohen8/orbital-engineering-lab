# Review Store Contract

Status: implementation contract for the single-run review store and common
workflow review evidence layer.

Current recommendation: use the `sim.review` Python/CLI query API for plain
scripted and routine table review, and use `sim.review.EvidencePlotter` or
`.venv/bin/python -m sim.review plot` for custom OEL-styled figures from
completed runs.

The review store is the durable data layer for inspecting completed OEL outputs.
It is intended to make simulation outputs queryable after a run finishes,
without requiring the simulator to keep full in-memory state alive.

Single-run scenarios can opt into a detailed SQLite review store. Workflow
outputs for Monte Carlo campaigns, controller bench, sensitivity, and
validation now write a common `review/workflow_manifest.json`; the supported
workflow reporters also write table-backed `review/run.sqlite` stores for
run-level review evidence.

## Product Goal

OEL should support this workflow:

1. A user or agent creates or edits scenario YAML.
2. The simulator validates and runs the scenario through the deterministic
   engine.
3. The output writer saves normal artifacts plus a review store.
4. Agents or scripts query the review store through the SELECT-only review API.
5. Users or agents create custom figures, tables, and saved insights from the
   same structured evidence.

The review store is not a replacement for the physics engine. It is a
post-processing and review surface over saved simulation evidence.

## Portable scene evidence

For a complete local workflow, start with the [installed two-camera Blender example](blender.md).

The experimental `sim.review.scene` Python API exports recorded single-run
evidence after analysis. It runs without Blender. It adds no scenario fields,
camera settings, interpolation, or executable code to the data. Use a local
source environment with the normal OEL dependencies.

After completing the rendezvous example in
`configs/agent_auto_02_rendezvous_demo.yaml`, inspect its range history and
events. Choose a fresh export directory outside the run. For example, keep
one minute on either side of the smallest sampled separation, clipped at
the recorded endpoints.

```python
from sim.review import scene

run = scene.open_run("outputs/agent_auto_02_rendezvous_demo")
print(run.objects, run.source.status, run.source.last_time_s, run.source.reason)
pair = run.select(objects=("target", "chaser"), include_relative=True)
closest = pair.minimum_sampled_range()
print(closest.time_s, closest.range_m, closest.sample_ids)
window = pair.window_around(closest, before_s=60, after_s=60, bounds="clip")
digest = window.export("exports/approach")
print(window.interval_s, digest)

replay = scene.load_bundle("exports/approach", expected_sha256=digest)
for mark in replay.events:
    event = replay.event(mark.event_id)
    sample = replay.at(event.sample_index)
    print(event.event_type, event.time_s, sample.sample_index, sample.time_s)
```

- Supply the original run directory with a checkpointed review DB and
  schema version 0.17. Slices, workflow summaries, rotating frames and
  planetary histories need other adapters. This version supports Earth ECI and a
  clock beginning at zero. It accepts irregular recorded time steps.
- `objects` selects 1–16 distinct enabled IDs in the requested order.
  `window_s=(start, end)` selects inclusive elapsed seconds inside the
  recorded interval. The clock and individual queries are bounded at
  10,000 rows and each selection at 10,000 object states. Query byte and
  execution limits also apply. A truncated query fails.
- Each sample carries its original index and time in seconds. Each state
  has an ID, ECI position in km and velocity in km/s. A missing absolute
  epoch stays null. A scalar-first `q_bn` maps inertial to body axes.
  Disabled attitude or an absent quaternion yields null. A placeholder
  identity alone cannot establish pointing.
- Two-object range is the Euclidean separation in metres. Equal minima
  choose the first recorded sample. No continuous closest approach is
  inferred. Opt into `include_relative=True` to check recorded range for
  the ordered chief and deputy and retain signed range rate in km/s.
  `include_thrust=True` retains the recorded ECI acceleration in km/s².
  Required rows must exist. A null vector at an unmeasured epoch stays
  null. A zero vector means a recorded zero.
- Events use their recorded sample associations, including off-grid event
  times. Seek by source key, never by window offset. Termination is
  retained in the source disposition even outside the selected window.
  `recorded` describes coverage, without asserting mission success.
  A short history or missing state stops ordinary selection. With
  `allow_prefix=True`, inspect `source.status`, `source.reason`,
  `prefix_reason` and `interval_s` before using the contiguous prefix.
  Invalid clocks, nonfinite states and conflicting axes still fail.
- Keep the returned manifest SHA-256 separately. Reopening verifies
  canonical JSON, supported fields, units, hashes and sample alignment.
  Passing `expected_sha256` also detects replacement of the entire
  directory. These checks establish data integrity. A digest does not
  establish scientific accuracy or identify the producer.
- `scene.FEATURES` lists supported features. `scene.schemas()` returns
  JSON Schemas for `manifest.json` and `samples.json`. The manifest
  binds the source DB, schema, normalized configuration, selection and
  sample file. Its content digest covers the canonical manifest before
  adding `content_sha256`. Canonical bytes use UTF-8, ASCII escaping,
  sorted keys, compact separators and no trailing newline. Output limits
  are 256,000 and 16,000,000 bytes respectively. Offline reads need only
  the bundle and OEL Python environment. To export a new selection,
  reopen the original run.

Run `python -m pytest -q sim/tests/test_review_scene.py` for a small
synthetic example and negative contract tests.

## Editable markers in Blender

Once you have reviewed the evidence and chosen a sample, use the
experimental local Python bridge. OEL and Blender can have independent
Python installations. Continue the example above in OEL Python.

```python
from pathlib import Path
from sim.rendering import blender

archive = blender.build_library("exports/oel_blender.zip")
print(archive.resolve(), Path("exports/approach").resolve(), digest)
print(replay.samples[-1].sample_index)
```

In a fresh Blender scene, run the following in the Python console or a
trusted script. Substitute the two absolute paths and the independently
retained manifest digest. The ZIP contains Python code, so use a copy
built from a trusted OEL checkout. The separate evidence directory
contains data. No add-on installation or changes to startup settings
are needed.

```python
import sys
import bpy

sys.path.insert(0, "/absolute/path/to/exports/oel_blender.zip")
import oel_blender as oel

data = oel.load("/absolute/path/to/exports/approach", expected_sha256="PASTE_DIGEST")
shot = oel.Scene(data, sample_index=data.samples[-1].sample_index)
target = shot.add_marker("target", radius_m=50)
chaser = shot.add_marker("chaser", radius_m=50, color=(1, 0.23, 0.04))
camera = shot.add_camera()
bpy.context.scene.camera = camera
camera.data.lens = 58
chaser.scale = (1.35,) * 3
print(shot.evaluated_positions())
shot.save_project("/absolute/path/to/approach.blend")
```

The physical anchors use ECI axes and metres relative to the first
selected object at each sample. The mesh sizes here are exaggerated.
Edit the native mesh children and camera freely. Use
`shot.anchor("chaser")` to inspect the parent and
`shot.seek(source_sample_index)` to move the anchors to another recorded
sample. The camera stays fixed. This example saves one pose.
Use the following playback API to bake the complete selection.

The import creates a dedicated collection. Existing objects, including
any default cube, remain in the scene. Hide them yourself if needed.
A duplicate bundle or collection name fails before import. Retain
`shot` in the current session for further edits. Saving requires a new
`.blend` path and writes a copy of the whole project. Reopening restores
the native objects and their source IDs. Keep the evidence and script
separately to repeat the import in a fresh scene.

### Recorded playback in Blender

Continue in the same Blender session, with all desired markers created.
Use a separate scene for each playback clock. The following example
starts on the first sample and adds five extra frames at the last one.

```python
first, last = data.samples[0], data.samples[-1]
shot.seek(first.sample_index)
clock = shot.animate(sampling="recorded", fps=10, holds={last.sample_index: 5})
print(clock.at(0).pts, clock.sample(last.sample_index).number)
for event in data.events:
    frame = clock.event(event.event_id)
    print(event.time_s, frame.time_s, frame.index, frame.number)
    shot.seek_event(event.event_id)
shot.seek_frame(0)
print(shot.verify())
shot.save_project("/absolute/path/to/approach-playback.blend")
```

- `clock.at(index)` and `shot.seek_frame(index)` use zero-based presentation
  indices. Blender's timeline starts at frame 1. Each frame has an exact
  fractional presentation time `pts`, the original `sample_index` and
  physical `time_s`. Sample and event lookups choose the first occurrence.
  `clock.state("chaser", index)` retrieves the original state. An off-grid
  event keeps its recorded time and associated sample.
- Every sample appears in order. A hold repeats one pose without firing
  its event again. Uneven source intervals change the physical time
  covered per frame. Use 1–60 integer fps, at least two samples and at
  most 600 frames or 30 seconds including holds, whichever is smaller.
  Choose a shorter window if needed. No easing, interpolation or
  extrapolated samples are generated.
- The default origin follows the first object. Pass `origin="chaser"`
  or a fixed ECI tuple in km to `oel.Scene` to change it. Local metres
  are computed after subtraction in double precision.
  `clock.trail("chaser", index)` returns separate polylines, all expressed
  relative to that frame's origin. Events and gaps break the path. By
  default intervals longer than the shortest recorded step count as gaps.
  Set `max_gap_s` explicitly for known irregular sampling, and pass
  `cuts=(sample_index,)` to break before a known discontinuity.
- With attitude enabled, anchors rotate body axes into ECI using the
  transpose of OEL's inertial-to-body matrix. Missing attitudes stop
  the bake. Disabled attitude gives unpointed markers with
  `oel_attitude_valid` false. The default camera stays fixed in local
  coordinates. Authors can rig cameras and display children directly.
- Baking sets the scene range, frame step, frame rate and unity time
  mapping, disables preview range and motion blur, and inserts constant
  keys on the physical anchors. The project embeds the JSON returned by
  `clock.to_json()` in a text block named by `shot.collection["oel_frames"]`.
  Native keys play after reopening with automatic script execution off.
  Keep the pinned evidence to resolve the recorded sample IDs.
- `shot.verify()` checks the clock, frame map, keys and evaluated anchor
  transforms at every frame. It rejects constraints on physical anchors,
  scale or orientation drift above a basis error of 1e-5 radians, and
  position errors over 1 mm by default. Pass a smaller positive
  `resolution_m` to `animate` for tighter position checks. Only a fixed
  Earth-centred origin of `(0, 0, 0)` allows explicitly relaxing this
  tolerance up to 1 m for a global shot. Source floating-point spacing
  and Blender rounding must support the requested precision. These checks
  cannot recover coordinates rounded before export or certify camera
  projection, visibility or rendered appearance.

Run `python -m pytest -q sim/tests/test_blender_playback.py` for the clock
and geometry cases. Set `OEL_TEST_BLENDER` as described below to include
the native tests.

### Rigid spacecraft and body axes

The experimental Blender ZIP includes two original synthetic designs,
`panel_bus` and `survey_bus`. Both use a nose along body +X and an
example sensor 0.8 m forward of the recorded origin. These are generic
visuals. No flight hardware, mass properties or optical calibration is
implied. Start in a fresh scene using a verified export with attitude
enabled, such as a selection of `bus` from the attitude demo. Set
`data` with `oel.load` as above.

```python
shot = oel.Scene(data)
bus = shot.add_spacecraft("bus", oel.builtin_asset("panel_bus"))
bpy.context.scene.camera = shot.add_camera()
clock = shot.animate(fps=12)
shot.seek_frame(0)
print(shot.attachment("bus", "sensor").matrix_world)
alternate = shot.add_spacecraft("bus", oel.builtin_asset("survey_bus"), replace=True)
print(shot.verify(), shot.asset_report())
axes = shot.add_axes("bus", length_m=1.5)
```

Use native lights or a studio environment for the opaque materials.
Body axes are red X, green Y and blue Z. The sensor is a native empty
whose local −Z points along its declared direction. The display and
mount share a physical anchor. Replacing a display hides its prior mesh
and mounts, preserves edits and reuses the same baked anchor. Fetch the
new mount after a swap. For a marker-only view, call
`shot.add_marker("bus", radius_m=0.2, replace=True)`. Omit `replace`
for the first display. Use markers when attitude evidence is missing.

Both display methods accept a `mode` and `display_scale`.

- `true_distance` preserves registered dimensions at factor 1. A marker's
  radius is symbolic. It does not establish spacecraft dimensions.
- `enlarged` requires a factor above 1. Only the visual child changes.
  Physical range, trail origins and sensor offsets stay in real metres.
- `explanatory` allows a positive illustrative factor and can display a
  model without recorded attitude. In that case the pose is illustrative
  and no physical mount or body triad is available.

`shot.asset_report()` records the registration, requested and current
scale, and disclosure text. The library creates a camera-local label for
scaled or explanatory displays. Use the OEL camera as the active camera,
call `shot.update_labels()` after lens, resolution or scale edits and
check the rendered result. Native scripts with custom camera rigs must
keep the disclosure visible. The optional
`shot.asset_report(calibrated=True)` rejects markers, illustrative modes,
scale changes, axes and altered mesh registrations. Passing this filter
alone cannot establish calibrated visibility or qualify an optical model.
`shot.verify()` continues to verify the physical anchors independently.

#### Local registration

Use `oel.register_asset(manifest_path, glb_path, expected_sha256=digest)`
with trusted local files and a separately retained SHA-256 of the exact
manifest bytes. The same builder and reader are available in OEL Python
via `sim.rendering.blender`. Inspect `oel.builtin_asset("panel_bus").manifest`
for a complete example. An asset exposes `manifest_bytes`, `glb_bytes`
and the manifest `digest`.

- The closed JSON manifest uses `schema="oel.spacecraft_asset.v1"`,
  `id`, `revision`, GLB `sha256`, `source`, `rights`, `credit` and
  `materials=["opaque_metallic_roughness"]`. Check distribution rights
  separately. The manifest never chooses files or executes code.
- Declare `units` as m, cm or mm. Set `pivot` to the raw mesh coordinate
  that corresponds to the recorded anchor. The proper rotation
  `body_from_mesh` uses row-major order and maps raw GLB axes directly
  into body axes. The library subtracts the pivot before applying units,
  display scale and rotation. Declare body-aligned extents in
  `dimensions_m`, a unit `nose_mesh` direction, and an `attachments`
  mapping with `position_body_m` and unit `axis_body` for each mount.
  The center of mass, mesh centroid and optical center are independent.
- The bounded reader accepts a self-contained GLB 2.0 up to 16 MiB with
  one scene, one identity node and one rigid mesh. Use tightly packed
  float32 POSITION and NORMAL vectors, unsigned triangle indices and
  opaque metallic-roughness factors. Provide position bounds, outward
  normals and consistent winding. The limit is 100,000 vertices and
  100,000 triangles across at most 64 primitives. Textures, external
  resources, additional attributes, compression, extensions, skins and
  animation are unsupported. Invalid input fails before mesh creation.
- `oel.twin_summary(mapping)` copies a twin ID and version and reads
  explicit body extents from v1 `metadata.dimensions_m` or v0
  `geometry.dimensions_m` when supplied. Pass this detached result as
  `twin=` to check dimensions. Unknown extents stay unknown. No profile
  or source paths are opened and no physical parameters are written.

Run `python -m pytest -q sim/tests/test_blender_assets.py` for registration,
malformed input and optional native swap checks.

### Optional Earth and illumination

Use `shot.add_earth()` for an editable, untextured sphere. The default
radius is OEL's 6378.137 km. An explicit `radius_km` must be between
6300 and 6500. Earth follows the shot origin and shares the recorded
clock, including holds. No Earth, world or light is added automatically.
Only Earth ECI selections are supported.

For an undated run, try the following in a fresh scene with the loaded
`data`. Studio lighting uses a fixed direction **toward** a source in
ECI axes. The camera label discloses the studio setup. There is no
ground alignment or local solar time claim.

```python
shot = oel.Scene(data)
shot.add_marker(data.objects[0])
earth = shot.add_earth(lighting="studio", studio_direction=(1, -1, 0.6),
                       stars=True, limb=True, atmosphere=True)
bpy.context.scene.camera = shot.add_camera()
print(shot.verify_earth())
```

For geographic orientation, start from the original review selection
in OEL. Use a run with an absolute UTC Julian date, `simple_gmst` and
`utc_only`. For modeled sunlight the recorded simulator environment must
also explicitly select `analytic_enhanced` without Sun or epoch overrides.
OEL evaluates its frame and ephemeris routines at the recorded times.
It never imports a provider from the run. Omit `sunlight=True` for
rotation alone. Export to fresh paths outside the completed run.

```python
from sim.review import scene

run = scene.open_run("outputs/dated_run")
selection = run.select(objects=("spacecraft",))
digest = selection.export("exports/orbit")
earth_digest = scene.export_earth_context(selection, "exports/earth.json", sunlight=True)
print(digest, earth_digest)
```

Keep both digests separately. In a fresh Blender scene with the trusted
ZIP imported as `oel`, use the exact matching pair. The optional JSON
contains sample references, Greenwich vectors, optional modeled Sun
positions and available resource sunlight fractions. It is limited to
8 MB. Presentation choices stay in Python.

```python
data = oel.load("/absolute/path/to/exports/orbit", expected_sha256="BUNDLE_DIGEST")
context = oel.load_earth_context(data, "/absolute/path/to/exports/earth.json",
                                 expected_sha256="EARTH_DIGEST")
shot = oel.Scene(data, origin=(0, 0, 0))
shot.add_marker("spacecraft", mode="enlarged", display_scale=100000)
earth = shot.add_earth(context=context, lighting="sun", limb=True)
clock = shot.animate(fps=15, resolution_m=1.0)
report = shot.verify()["earth"]
print(report["recorded_transitions"], report["render_transitions"], report["mismatches"])
```

- Set up a native camera for the desired scale. For example, aim a
  45 mm camera from 35 million metres away at the origin, with clipping
  from 100 km to 100 million metres. Assign the camera to the scene
  and call `shot.update_labels()` after framing. A local origin is
  preferable for spacecraft close-ups.
- With a context, add `texture=path, credit="source and attribution"`
  to the Earth call for a trusted, north-up equirectangular JPEG or PNG.
  Use a 2:1 map centred on Greenwich with east to the right, up to
  8192 pixels wide and 32 MiB. Check geographic content and rights
  before use. Blender packs a copy. The mesh object's `oel_earth`
  JSON records the credit, hashes, lighting and effects.
- `stars=True` replaces the active scene's world with a procedural
  star field. The limb and atmosphere options add surface glow.
  Stars, exposure, cloud imagery and glow are illustrative. There
  is no volumetric atmosphere, relief or radiometric calibration.
- `shot.verify_earth()` checks a single pose or the entire baked range.
  Verification checks the centre within 1 m, basis and light directions
  within 1e-5 unit-vector distance, and the original mesh, UVs and
  registered map. It cannot detect inaccurate geography inside the
  supplied image or certify arbitrary shader and lighting edits.
- For modeled sunlight, a parallel ray from each displayed object's
  physical anchor toward the source tests the evaluated sphere.
  A recorded `spacecraft_resources.sunlit_fraction` below 0.5 counts
  as blocked for this comparison only. The report preserves the
  fraction on each discrepancy and transition. Missing values count
  as unknown, holds count once, and transitions across gaps are
  omitted. A faceted sphere and point-direction shadow can disagree
  with the simulation near the limb or in penumbra. Always use the
  recorded fraction for analysis.

Run `python -m pytest -q sim/tests/test_blender_earth.py` with
`OEL_TEST_BLENDER` set to include native orientation and rendered limb
checks.

### Recorded cameras and projection

Set the render dimensions and pixel aspect first. Create the physical
anchors and call `shot.animate()` before building a camera policy.
Each helper creates and activates an editable Blender camera with
constant position and orientation keys at every recorded frame. It
shares the shot clock and leaves the source and anchor tracks unchanged.
The earlier `add_camera()` remains a simple fixed local view.

For example, use an exported rendezvous with `target` and `chaser` in a
fresh Blender scene. The offsets below are illustrative metres. Choose
them after reviewing the separation and direction of motion.

```python
shot = oel.Scene(data, origin="target")
target = shot.add_marker("target")
chaser = shot.add_marker("chaser")
clock = shot.animate(fps=10)
chase = shot.chase_camera(follow=chaser, look_at=target,
                          offset_m=(400, -2600, 1000), offset_frame="target_ric",
                          up_eci=(0.7, 0.4, 0.55), lens_mm=35)
chief = shot.ric_camera(chief="target", offset_ric_m=(2450, -1300, 7100),
                        up_ric=(1, 0, 0), lens_mm=39)
chief_report = shot.camera_report()
shot.use_camera(chase)
chase_report = shot.camera_report(landmarks_m={"local_reference": (0, 0, 10)})
print(chase_report["frames"][0]["points"]["target"])
```

An object argument accepts an ID, the corresponding physical anchor
or its active display. All four policies start with a 36 mm horizontal
sensor and a 5–250 mm lens. Adjust the clipping planes for the scene.
Use `shot.update_labels()` after changing the lens or framing.

| Method | Reference and pointing |
| --- | --- |
| `inertial_camera(position_eci_km=..., focus_eci_km=..., up_eci=..., lens_mm=...)` | Both fixed points are absolute ECI **km**. A moving shot origin changes the local keys. For a distant global eye, consider a fixed Earth-centred shot with an explicit precision tolerance. |
| `chase_camera(...)` | Offset from the follow anchor in `eci`, `follow_ric` or `target_ric`. Aim at the look-at anchor. Project the declared ECI up direction into the image plane. Optional `smooth_radius=1` through `60` averages only the eye in ECI over a centred window of that many neighbours on either side, truncated at segment boundaries. Holds do not add weight. Default zero. |
| `ric_camera(...)` | Aim at the named chief. The offset defaults to rectangular RIC. Up is always a direction in the local radial, in-track and cross-track basis. R follows the chief position, C follows position cross velocity, and I is C cross R. The shot origin can differ from the chief. |
| `onboard_camera(vehicle="bus", mount="sensor", up_body=(0, 0, 1), lens_mm=45)` | The registered mount supplies the body-frame optical centre and boresight. Declare body up and lens explicitly. Requires recorded attitude, a true-scale registered vehicle and millimetre or tighter playback precision. No smoothing. The optics are a declaration, with no inferred calibration. |

Undefined directions, parallel up and gaze, coincident chase anchors
and degenerate RIC states fail. For an external view, more than 90°
of roll between samples after transporting the old right axis to
the new gaze, or a gaze reversal, requires a different up choice or
an explicit cut. Body-fixed views always follow the recorded attitude.

#### Curvilinear RIC in Blender

For a camera that follows orbital curvature, choose `convention="curvilinear"`.
The default is `"rectangular"`. Both use metres. The examples below reuse
the baked shot above.

```python
view = shot.ric_camera(chief="target", convention="curvilinear",
                       offset_ric_m=(0, 10000, 0), up_ric=(0, 0, 1))
position = shot.ric_position("chaser", 0, chief="target", convention="curvilinear")
segments = shot.ric_trail("chaser", len(clock.frames) - 1,
                          chief="target", convention="curvilinear")
chase = shot.chase_camera(follow="chaser", look_at="target",
                          offset_frame="target_ric", convention="curvilinear",
                          offset_m=(400, -2600, 1000), up_eci=(0.7, 0.4, 0.55))
```

At each recorded epoch let ρ be the chief's geocentric radius in metres.
R is the difference in geocentric radii. I is ρ times signed longitude
measured from R toward I in the orbital plane. C is ρ times signed
latitude toward positive C. Both angles use radians. For example, at a
7,000 km radius, a 10 km in-track arc at zero R and C places the eye about
7.14 m inward from the tangent line while preserving the orbital radius.

For `follow_ric`, use the follow object's frame and radius. For
`target_ric`, express the follow object in the look-at target's frame,
add the requested offset to those three coordinates and convert the
result to ECI before any smoothing. ECI offsets reject curvilinear mode.
Supply in-track increments within ±πρ. The resulting radius must be
positive and latitude strictly inside ±π/2. Longitude becomes undefined
at the geocentre and poles. Near those singularities choose rectangular
coordinates. The camera still enforces the shot's position precision.

Position and trail queries take zero-based playback indices. Use selected
IDs or active displays. Each trail segment contains (R, I, C) triples in
metres through that frame. Holds add no point. Cuts and jumps across
±π longitude start a new segment. Use these polylines for a separate
relative-motion plot. The world, projected paths and physical range
stay in their original geometry. No angular unwrapping or RIC rates
are inferred.

The camera policy records `ric_convention` for RIC offsets. For each
displayed object, `shot.overlay_frame(i)["objects"][name]["ric_position"]`
records `chief`, `convention` and `position_m`. Check `omitted` for
undefined positions. Technical overlays label curvilinear cameras.
The RIC arrows remain local unit directions.

#### Inspecting the active camera

Use `shot.use_camera(native_camera)` for your own Blender camera,
including keyframes or constraints. This also moves the disclosure
label. `shot.camera_report()` reads the scene's active camera and returns
a JSON-compatible record. It verifies the baked anchors, checks the
selected helper's evaluated pose against its policy and captures each
frame's actual lens, clipping, image size, sensor fit, pixel aspect,
field of view where applicable, cut reasons and landmarks. Re-run it
after edits. A change of aspect requires rebuilding a helper. Onboard
intrinsics are fixed. Use a separate native camera for custom motion
and inspect one active camera per shot.

- `origin_eci_km` locates the local frame. `eye_m` and any
  `landmarks_m` are in local ECI-aligned metres. An extra landmark
  stays fixed **in that local frame**. The 3×4 `world_to_camera`
  matrix acts on local homogeneous coordinates. Camera +X is right,
  +Y is up and the optical axis is −Z.
- The top-left image corner is (0, 0), with pixel centres at
  (i + 0.5, j + 0.5). Bounds include the top and left edges and
  exclude the bottom and right. Perspective focal scales are in pixels,
  orthographic scales in pixels per metre. Intrinsics are compared
  against Blender's projection matrix. Panoramic, multiview and
  cropped render setups retain their camera with an
  `optics["unsupported"]` reason and no projected points.
- Anchor centres and extra landmarks carry depth, pixel coordinates
  when in front and a status of `behind`, `near_clipped`, `far_clipped`,
  `outside`, `in_frame` or `obscured`. The geometric test takes the first
  hit from the near plane, allowing an anchor's own display. Set
  `occlusion=False` to skip it. Display scale, viewport geometry,
  transparency, render-only changes, lens effects and compositing can
  affect the image. A centre test cannot establish full silhouette
  visibility, illumination, sensor access or detection.

Set `OEL_TEST_BLENDER` and run
`python -m pytest -q sim/tests/test_blender_cameras.py` to include
the native landmark, rig and rejection tests.

### Engineering overlays and captioned frames

Keep analysis and shot design separate. Once you have selected the
recorded interval, baked playback and chosen a recorded camera or a native
camera with `shot.use_camera(camera)`, capture a color plate in Blender.
An overlay is a separate transparent image. Composing it does not key
a spacecraft, alter a trajectory or change the simulation.

In a trusted Blender session with the ZIP on the Python path, continue
the rendezvous example above. Use one enabled view layer and a Cycles
camera. Choose fresh directories outside the run for all outputs.

```python
shot.use_camera(chase)
index = len(clock.frames) // 2
data = shot.overlay_frame(index, path_reference="target")
print(data["metrics"], data["events"], data["projection"]["optics"])
plate_digest = shot.render_plate(
    "/absolute/path/to/plates/middle", index=index,
    path_reference="target", trail_samples=120,
    transparent=False, passes=("depth", "id"),
)
print(plate_digest)
```

- The index is the **zero-based playback index**, including holds.
  `overlay_frame` returns a JSON-compatible record for a custom
  compositor script. It includes the evidence digest, source disposition,
  frame and sample IDs, presentation timestamp, time in seconds, active
  camera, projected points, paths, screen directions and omissions.
  Use the evaluated camera's pixel convention above. Unsupported
  projections stop capture. Each call checks the recorded camera track.
- `render_plate` always renders a new still. It temporarily bypasses
  compositor and sequencer edits, restores the render settings and time,
  and writes `color.png` and `plate.json`. Set `transparent=True` for
  RGBA foreground. Optional `depth` and `id` passes add the native
  multilayer `passes.exr`. The plate records the assigned object indices
  for displayed objects and Earth. Use no extra passes by default.
- Retain the returned SHA-256 independently. A plate identifies a
  **frozen rendering**. It makes no claim about later edits to a live
  project. Capture a new plate after changing the camera, visibility,
  geometry, lighting, time, render settings or other scene dependencies.
  There is no automatic search for matching Blender projects.

Back in OEL Python, use the same plate and its digest for each style.
Pillow and the DejaVu font from Matplotlib run in the OEL environment.
The ZIP needs neither dependency.

```python
from sim.rendering.blender import compose_plate

plate = "/absolute/path/to/plates/middle"
digest = "PASTE_RETAINED_PLATE_DIGEST"
engineering = compose_plate(plate, "views/engineering", expected_sha256=digest)
print(engineering["labels"], engineering["omitted"])
compose_plate(plate, "views/clean", expected_sha256=digest, preset="clean")
compose_plate(
    plate, "views/captioned", expected_sha256=digest, preset="captioned",
    caption="The camera follows the chaser.",
    credit="Orbital Engineering Lab", accent="#FFBE6B",
)
```

Every composition checks the plate record, color and any EXR hashes.
Each fresh destination contains `overlay.png`, `frame.png` and
`composition.json` with the labels, measured quantities, omissions,
style and hashes. The clean preset copies the original color bytes,
including native scale and lighting disclosures. Captioned frames
support a short two-line caption and credit without audio. Use at
least 360 pixels on the short side for annotations. Inspect results
at delivery size, especially when adding native labels or effects.

#### Choosing layers and interpreting measurements

- Engineering shows elapsed seconds, camera policy, event labels and
  burn intervals. With exactly two selected objects it adds range
  in metres and the norm of the difference of their ECI velocities
  in m/s. Signed range rate is separate, available in the record
  when exported. Closing speed is the negative of range rate.
- Select `layers=("names", "paths", "velocity", "acceleration", "tracks")`
  for the engineering defaults. Use `layers=("names", "body")` for
  body XYZ or `layers=("names", "ric")` for each object's RIC axes.
  Use `required=("body",)` to fail if no body axes can be drawn.
  Otherwise inspect the receipt for individual missing or overlapping
  components. Missing attitude never produces an assumed body basis.
- Arrows show projected **directions**. Screen lengths are illustrative.
  Velocity is inertial ECI. The acceleration arrow uses only the
  exported applied thrust sample, converted from km/s² to m/s².
  Select `include_thrust=True` when exporting. Missing and zero
  vectors are distinguished. The recorded burn interval can begin
  before the first measured acceleration and end at the last nonzero
  sample. There is no inferred nozzle, plume or interpolated thrust.
- Paths stop at cuts and gaps, use distinct recorded samples through
  the current epoch and project in the current camera. The default
  is ECI history relative to the current origin. With `path_reference`,
  subtract that object's simultaneous position on each sample and
  anchor the resulting ECI offsets at its current position. This is
  a relative path in inertial axes. No RIC rotation is applied.
- Markers behind the camera, clipped, off-screen, hidden or obscured
  receive no ordinary label. `show_obscured=True` explicitly marks
  an obscured centre with a ring and explanatory text. Paths and arrows
  are engineering guides drawn above the scene. They do not prove
  visibility, and the host overlay does not depth-test their strokes.
- Optional `tracks` on the Blender calls accept a sequence of dictionaries
  with `name`, `source`, `role` (`observation` or `fit`), `available_from`
  (first usable sample ID) and `positions_eci_km` (integer sample IDs
  to ECI triples). Supply trusted, already aligned positions and the
  actual availability of the inputs, including the last observation
  used to produce a fit. Only available history is displayed. Split
  tracks for different availability times. Observations use open
  circles and fits use dashed lines with distinct labels. OEL does
  not estimate or validate these author-supplied tracks.

Run `python -m pytest -q sim/tests/test_blender_overlays.py` with
`OEL_TEST_BLENDER` set for the optional native pass checks.

### Silent review movies and recovery

Use ordinary Python after reviewing the completed run. This local workflow
requires a trusted Blender script, the generated ZIP and the OEL Python
environment with Pillow, Matplotlib and imageio-ffmpeg (including libx264).
Keep the source run, capture, checkpoints and delivery in separate
directories. The script and any external assets remain with their author.

In the script, set the render dimensions **before building the camera**.
Choose 1280 × 720 (`720p`), 1920 × 1080 (`1080p`, default) or 3840 × 2160
(`4K`, opt in). Use full resolution, square pixels, a single view layer
and opaque Cycles output. There is no upscaling. EEVEE is outside this
profile. The studio Earth and stars did not reproduce in the engine
comparison. A short preview can use three `render_plate` calls at the
first, most complex and final frames. Measure startup separately from
those three wall times. The estimate covers capture, not the time to
compose, encode or inspect.

```python
from oel_blender import movie_plan

plan = movie_plan(
    len(clock.frames), clock.at(0).fps, profile="1080p",
    geometry_bytes=mesh_size, texture_bytes=texture_size,
    startup_s=startup, frame_times_s=(first, complex_frame, last),
)
print(plan["estimated_bytes"], plan["estimated_render_s"])
```

Count all holds. Review playback allows up to 600 frames and 30 seconds
at 1–60 integer fps, so 30 fps permits 20 seconds. Independent Blender
projects retain their own output controls. Budget for the project copies,
textures, color and optional multilayer EXR, composites, temporary files,
encoding, checkpoints and retained stills. Estimates use uncompressed
buffers and allowances. They are not a filesystem quota. Reserve additional
space for custom assets and Blender's own scratch files.

After checking the estimate, continue the trusted script with a fresh
destination and an explicit byte budget. Supply the saved script path
and list the files used by custom code under `assets`. Include imported
creative helpers as well as unembedded resources. Check redistribution
rights and keep a copy of each dependency. Use a stable scene without
frame-changing callbacks. Each call renders afresh. No cache decision
depends on assuming a live script or unsaved scene is unchanged.

```python
pin = shot.capture_sequence(
    capture, script=__file__, assets=(), budget_bytes=budget,
    profile="1080p", projects=True, path_reference="target",
    cameras={0: chase},  # Add later zero-based cut indices and camera objects here.
)
print(pin)
```

The default uses the active camera. Optional `passes=("depth", "id")`
retains native passes. With `projects=True` each cut gets a separate
editable project with the full baked clock, active camera and its labels.
Open **trusted copies only**. In a disposable background Blender process
started with `--factory-startup --disable-autoexec`, import the same ZIP
and call `oel_blender.verify_projects(capture, expected_sha256=pin)`.
This replaces the open scene. It checks project hashes and compares camera
and anchor transforms at the start, middle and last frame of each segment.
Keep the returned indices with the inspection record. Hand edits create
a derivative requiring a new capture.

Back in the host Python environment, use the returned pin from the trusted
capture. Treat checkpoints as trusted local working files. Use a dedicated
directory with one writer. Each styles entry supplies the complete
`compose_plate` options for its frame. Omitted indices use the default.

```python
from sim.rendering.blender import deliver_movie

hashes = deliver_movie(
    capture, destination, expected_sha256=pin,
    work_dir=checkpoints, budget_bytes=budget,
    default=dict(preset="captioned", caption="Simulated rendezvous"),
    styles={0: dict(preset="captioned", caption="The approach begins")},
)
print(hashes["movie.mp4"])
```

- Only a completed capture has a `capture.json` pin. A failed Blender
  capture leaves diagnostics and individual plates for inspection. Fix
  the cause and start a fresh capture. Automatic recovery starts from
  frozen, pinned plates.
- The host verifies the scene, schedule, projects, plate receipts, PNGs
  and requested passes. It checks cached file hashes on every reuse.
  A new camera invalidates the sequence. A caption change can reuse the
  plates and unaffected compositions. Each independent 12-frame H.264
  segment is reusable only with matching frame and encoder identities.
- An optional `progress(done, total)` callback runs at segment boundaries.
  Raise `InterruptedError` there to stop. Rerun the same call with the
  same pin, work directory and fresh destination to resume. If a hash
  fails, investigate the modified input or use a fresh work directory for
  damaged checkpoints. Never replace the expected pin to bypass a failure.
- The host publishes a new directory after decoding every frame, checking
  dimensions, comparing RGB values and verifying timestamps within one
  container tick. It removes temporary files and retains checkpoints
  under the explicit budget. Keep them for recovery and future edits.
- Keep both files in `scene/` together. See `shot.json` for dependencies,
  seeds, settings and digests, `frames.json` for sample IDs and dispositions,
  `quality.json` for automated checks and resource use, `hashes.json` for
  file hashes, and `REPLAY.md` for external steps. The PNGs in `stills/`
  include host overlays. Inspect `movie.mp4` and `movie.contact-sheet.png`
  for readability, cuts, jitter and disclosure at delivery and phone sizes.
  Record visual sign-off separately against the movie hash. Automated
  checks leave visual status pending.

Run `python -m pytest -q sim/tests/test_blender_delivery.py` with
`OEL_TEST_BLENDER` set for the optional native project checks.

### Optional background check

OEL can also run a fixed CPU Cycles check from the original Python
session. Supply an absolute path to a trusted local standalone Blender
4.5.18 LTS executable (build `4b433dc91dcc`). With no path, discovery
checks the standard Blender application on macOS, Blender Foundation's
4.5 directory on Windows, or `/usr/bin` and `/usr/local/bin` on Linux,
then searches `PATH`. Only use discovery with trusted search locations.

```python
exe = "/absolute/path/to/blender"
print(blender.probe(executable=exe))
result = blender.check(
    "exports/approach", "exports/checked", executable=exe,
    expected_sha256=digest, sample_index=replay.samples[-1].sample_index,
)
print(result["max_position_error_m"], result["process"]["warnings"])
```

Use a new output directory outside the bundle. The check stages the two
verified data files and the library, runs with factory settings and
automatic script execution disabled, then validates the sample identity,
evaluated positions (1 mm tolerance) and rendered PNG. It writes
`markers.png` and `check.json`. The receipt records the executable,
runtime capabilities, device, process results and library identity.
Review the image for framing and occlusion. A passing smoke test covers
this sample only. It grants no production qualification.

The managed route accepts no custom scripts or assets. It uses two CPU
threads, monitors 256 MiB of scratch space and defaults to a 60 second
timeout. Pass a `threading.Event` as `cancel` for cancellation.
A GPU request requires explicit `allow_cpu_fallback=True` to proceed
on CPU. Detected GPU backends and importer availability are informational.
Set `OEL_TEST_BLENDER` to a trusted executable to include the native test
in `python -m pytest -q sim/tests/test_blender_bridge.py`.

## Review Evidence Tiers

OEL uses three review evidence tiers:

- `single_run_review`: opt-in detailed SQLite evidence for a deterministic
  single-run scenario.
- `workflow_review_manifest`: a common manifest doorway for completed workflow
  outputs, including Monte Carlo, controller bench, sensitivity, and validation.
- `workflow_review_tables`: normalized workflow-specific SQLite tables when a
  workflow has run-level evidence worth querying.

## Output Layout

When `outputs.review.enabled: true`, single-run outputs include:

```text
outputs/<scenario_name>/
  index.md
  master_run_summary.json
  master_run_log.json   # optional full log
  review/
    run.sqlite
    schema.json
    saved_views.json
    generated_artifacts.json
    figures/
```

Supported workflow outputs include:

```text
outputs/<workflow_output>/
  index.md
  <workflow summary artifacts>
  review/
    workflow_manifest.json
    run.sqlite
    schema.json
    saved_views.json
    generated_artifacts.json
    figures/
```

Required review paths:

- `review/run.sqlite`: SQLite database with normalized run data.
- `review/schema.json`: schema version, table inventory, units, and column
  descriptions.

Optional paths:

- `review/workflow_manifest.json`: common workflow review doorway for campaign,
  controller-bench, sensitivity, and validation outputs.
- `review/saved_views.json`: named queries, filters, and chart definitions.
- `review/generated_artifacts.json`: custom figures/tables saved from the
  workbench or agent review API.
- `review/figures/`: OEL-styled custom figures generated from review queries.
- `review/run.sqlite.gz` plus `review/evidence_capsule.json`: a content-bound
  compressed review store. `ReviewWorkspace`, the review CLI, profile
  qualification, and maturation readers hydrate this form into a hash-checked
  temporary file and remove the temporary copy when the reader closes.

Legacy output folders without `review/run.sqlite` should still open in limited
mode by reading `master_run_summary.json`, `master_run_log.json`, CSV files, and
plot artifacts when available.

## Detail Levels

The scenario config exposes a review output section:

```yaml
outputs:
  review:
    enabled: true
    detail: "standard"
```

Recommended detail levels:

- `compact`: metadata, summary metrics, artifact inventory, events, and
  downsampled or derived histories.
- `standard`: compact plus per-sample state, relative state, thrust, attitude
  errors, normalized FSW diagnostic fields, normalized actuator realization
  vectors/device state, and configured access/mission diagnostics. Standard
  detail does not repeat complete FSW envelopes, snapshots, task releases, or
  realization records in `detail_json`; restartable snapshot state is retained
  in the compressed `fsw_snapshots.detail_gzip` column.
- `full`: standard plus lower-stability debug histories that are useful for
  engineering review but may be large.

The current default is disabled so existing quickstart and smoke-test runs do
not grow extra artifacts unless a scenario opts in. When enabled, the writer
accepts `compact`, `standard`, and `full`; the core table set focuses on
standard single-run review data.

## Database Rules

SQLite is the preferred initial format because it is portable, inspectable,
available in the Python standard library, and directly supports SQL-like review
queries.

Rules:

- The database must be written under the run output directory.
- Table and column names must be stable, lowercase, and snake_case.
- Values should use SI or OEL-documented units, with unit names in column names
  where practical.
- Time-series tables should include `sample_index` and `time_s`.
- Object-specific tables should include `object_id`.
- Pair-specific tables should include `deputy_id` and `chief_id`.
- The writer should use transactions so partial stores are not mistaken for
  complete review evidence.
- The store should include enough metadata to detect the OEL version and schema
  version that wrote it.

The review store should be treated as derived evidence. The authoritative
simulation is still the scenario config plus deterministic simulator behavior.

### Evidence capsules

Large retained SQLite stores can be converted with a content-bound two-step
workflow:

```bash
.venv/bin/python tools/evidence_capsules.py plan \
  outputs/<run>/review/run.sqlite \
  --output /tmp/oel-evidence-capsule-plan.json
.venv/bin/python tools/evidence_capsules.py apply \
  /tmp/oel-evidence-capsule-plan.json
```

The apply step refuses file size, modification-time, or SHA-256 drift. Before
removing the exact source it records and verifies the original and compressed
digests, SQLite `quick_check`, per-table row counts, run/config provenance,
known qualification-query results, reader/writer source hashes, verification
time, and a restoration command. Restore a logical database explicitly with:

```bash
.venv/bin/python tools/evidence_capsules.py restore \
  outputs/<run>/review/run.sqlite
```

An unmanifested or changed gzip file is never accepted as review evidence.
Plain `run.sqlite` remains preferred when both forms are present.

Close readers and writers on the destination database before restoring it.
Restore requires a destination with no SQLite WAL, shared-memory, or
rollback-journal files, including when `--overwrite` is supplied.

### Partial single-run review slices

Status: experimental.

A completed single-run store can produce a smaller, separately identified
artifact without changing the source run:

```bash
.venv/bin/python -m sim.review slice create outputs/my_run /tmp/my-review-slice \
  --start-s 120 --end-s 180 --object chaser --object target \
  --family state --family relative --family control --family events
.venv/bin/python -m sim.review slice query /tmp/my-review-slice \
  --sql "SELECT time_s, range_km FROM relative_state ORDER BY time_s LIMIT 20"
```

The new directory contains `review_slice.sqlite` and `slice_manifest.json`.
The manifest records the source review digest, run/config identity, exact
selection, retained row counts, slice digest, and a self-check digest. Slice
times and sample indices retain
their original values. Object filtering requires both objects for pair rows.
Timed events without an object are included when the slice has no object filter.
Run/config identity remains, while output and source file paths that would
point back into the original workspace are cleared from `run_metadata`.
Available families are `state`, `relative`, `control`, `fsw`, `access`, `events`,
and `global_metrics`. The `state` family includes planetary state, planetary
attitude, additional-gravity acceleration, covariance state, rocket and
re-entry metrics, aerodynamic heating, and observer knowledge histories when
available. Own-state belief components follow the `state` family and applied
body-torque vectors follow `control`. Rocket landing contacts, limit checks, and landing-leg rows follow
the `state` family and remain keyed to their recorded contact event. The
`relative` family includes relative covariance, conjunction
screening, and docking samples. The `access` family includes ground-segment,
coverage, directed-link, and access-chain records. Docking rows record
`probe_id` and `receiver_id`. Access-chain rows record their spacecraft
participants in `participant_object_ids_json`. A slice can retain a fully
selected path even when it omits the aggregate for the full chain. Whole-chain
durations and ranks keep their original interpretation. Game input events follow
their FSW invocation, while game observer and scoring events follow the
`events` family. Mission-recovery summary and candidate tables follow
`global_metrics`.

The manifest's `full_run_facts.tables` field identifies summary tables retained
as run-level facts. These rows do not become sample histories. Analysis child
rows are retained only when their source summary remains in scope. Transition
rows are selected by their recorded bracket when a bracket is present. Metadata
stays for provenance. Artifact references remain omitted.

For older stores, the slicer checks the embedded configuration against
`run_metadata.config_sha256` before recovering participant IDs. Docking uses
the configured probe and receiver, checked against recorded docking events
when present. Access chains use their configured links and the original path
resolver. The saved path counts, IDs and link endpoints must agree with that
configuration. The slicer writes the recovered IDs into the slice copy.
Rows whose participants cannot be established remain available in the source
store and in time-only slices.

A slice is partial review evidence, never a replacement for a completed run or
a continuation source. The normal `ReviewWorkspace.open` path deliberately does
not open it; use the slice query command, which verifies the manifest and
database digest. Creating a slice temporarily needs enough space to copy the
source SQLite database before pruning and vacuuming. Source retention and any
later retirement are separate decisions.

## Query And Schema Discovery

Use `.venv/bin/python -m sim.review` for routine agent and scripted inspection. Keep
queries read-only and use only `SELECT` or `WITH` statements:

```bash
.venv/bin/python -m sim.review outputs/my_run --query "SELECT scenario_name, duration_s, samples FROM run_metadata"
.venv/bin/python -m sim.review outputs/my_workflow --manifest
.venv/bin/python -m sim.review outputs/my_workflow --list-artifacts
```

Before writing custom queries against an unfamiliar table, inspect the run's
schema or sample one row instead of guessing column names:

```bash
.venv/bin/python -m sim.review outputs/my_run --query "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name" --json
.venv/bin/python -m sim.review outputs/my_run --query "SELECT * FROM object_state LIMIT 1" --json
```

The saved `review/schema.json` lists the tables available for that run.
For a recognized historical OEL sidecar, `ReviewWorkspace.schema()` exposes
the stored and effective units and identifies each corrected column. For example,
a recorded `speed_m_s` column could have the old generated unit `s`. The
reader returns `m/s` while retaining `s` in `stored_unit` and preserving the
source file and its digest.

Common
agent query recipes and column names are maintained in
[`agent-review-queries.md`](agent-review-queries.md).

JSON review-query output from the CLI and MCP encodes a non-finite float as
`{"type": "nonfinite_float", "value": "inf"}`, with `"-inf"` or `"nan"`
as applicable. SQL NULL is JSON `null`. The Python query API returns native
SQLite values.

Workflow review stores expose common tables such as `workflow_metadata`,
`workflow_summary`, and `workflow_artifacts`, plus workflow-specific tables:

- controller bench: `bench_runs`, `bench_variant_summaries`,
  `bench_leaderboard`, and `bench_failures`,
- sensitivity: `sensitivity_runs` and `sensitivity_rankings`,
- Monte Carlo: `campaign_runs` and `campaign_metrics`,
- validation: `validation_benchmarks` and `validation_artifacts`.

## Current Single-Run Schema

The per-run `review/schema.json` is authoritative. In addition to the core
tables described below, current stores may include these conditional families:

- frame/object provenance: `frame_provenance`, `object_propagation`,
  `object_initialization`, and `object_state_frame`;
- ground segment knowledge: `ground_segment_state`,
  `ground_segment_contacts`, and `ground_segment_packets` when enabled;
- flight-software evidence: loads, invocations, task timing, objectives,
  commands/receipts/realization, raw and normalized diagnostics, snapshots, and
  device state;
- game evidence: input events, observer policy, and scoring rows;
- recovery evidence: summary, elements, metrics, candidates, burns, and
  `mission_recovery_candidate_elements`;
- rocket and atmospheric time histories in `rocket_metrics`, `reentry_metrics`
  and `aerodynamic_heating`. Each row identifies the object, sampled time,
  metric and unit. Nonfinite recorded values appear as SQL NULL.
- landing events in `rocket_landing_contacts`. Join the corresponding
  `rocket_landing_limit_checks` and `rocket_landing_legs` rows by
  `object_id` and `event_index` to inspect a recorded check or leg.
- per-observer knowledge estimates in `knowledge_state` and measurement
  components in `knowledge_measurements`. Filter on both observer and target.
  A sample with a NULL component supplies no value for that component.
- `object_belief` stores each object's own retained state, with one row per
  component, object and saved sample. `torque` stores the three applied
  body-axis torque components in N m at the producer's saved sample. Both
  histories are available at standard and full detail independently of the
  optional NPZ history archive.
- normalized access windows: `ground_access_windows`;
- coverage and link summaries/samples/windows/transitions.

Conditional tables can be absent or empty when their producer was disabled;
detail-heavy diagnostic rows depend on configured review detail.

### `run_metadata`

One row per run.

Recommended columns:

- `run_id`
- `scenario_name`
- `scenario_description`
- `oel_version`
- `review_schema_version`
- `generated_utc`
- `duration_s`
- `dt_s`
- `samples`
- `output_dir`
- `config_path`
- `config_sha256`
- `config_json`
- `summary_json_path`
- `run_log_json_path`

`generated_utc` is provenance-only and is empty by default so identical review
content remains byte-reproducible. Set `OEL_GENERATED_UTC` to an explicit ISO
timestamp when a release or operator workflow needs a recorded generation time;
semantic parity checks must not derive physics identity from that field. Interchange
adapters preserve the missing source timestamp and record the actual adapter
creation time separately in product envelopes whose versioned schemas require
one (or a caller-supplied `export_created_utc`); those products mark source
timestamp availability and age freshness explicitly.

### `objects`

One row per active simulation object.

Recommended columns:

- `object_id`
- `object_type`
- `enabled`
- `mass_initial_kg`
- `role`

`role` is optional and should not be treated as a fixed engine role. Object IDs
remain the stable identifiers.

### `time_samples`

One row per retained time sample.

Recommended columns:

- `sample_index`
- `time_s`

### `object_state`

One row per object per retained time sample.

Recommended columns:

- `sample_index`
- `time_s`
- `object_id`
- `pos_x_eci_km`
- `pos_y_eci_km`
- `pos_z_eci_km`
- `vel_x_eci_km_s`
- `vel_y_eci_km_s`
- `vel_z_eci_km_s`
- `quat_w`
- `quat_x`
- `quat_y`
- `quat_z`
- `omega_x_rad_s`
- `omega_y_rad_s`
- `omega_z_rad_s`
- `mass_kg`

Columns may be null when a state component is unavailable for an object type.

### `object_orbital_elements`

Derived ECI radius, speed, and classical orbital elements for each object and
retained sample. Conversion status and circular/equatorial conditioning flags
identify cases where angular elements need careful interpretation.

Recommended columns:

- `sample_index`
- `time_s`
- `object_id`
- `radius_km`
- `speed_km_s`
- `a_km`
- `ecc`
- `inc_deg`
- `raan_deg`
- `argp_deg`
- `true_anomaly_deg`
- `circular_conditioned`
- `equatorial_conditioned`
- `conversion_status`

### `object_state_covariance`

One optional full state-covariance row per object and retained sample. The
table is part of the additive current schema but is empty unless a supported producer has
a complete matching covariance matrix.

Recommended columns:

- `sample_index`
- `time_s`
- `object_id`
- `frame`
- `component_order_json`
- `units_json`
- `covariance_json`
- `mathematically_valid`
- `calibrated`
- `calibration_scope`
- `source`

The table stores the complete 6x6 matrix so consumers do not reconstruct a
diagonal approximation from sigma summaries. Completed-run continuation uses
a row only when object, sample, time, frame, ordering, units, and mathematical
validity all match the selected state.

### `relative_state`

One row per object pair per retained time sample for configured/default review
pairs.

Recommended columns:

- `sample_index`
- `time_s`
- `deputy_id`
- `chief_id`
- `r_radial_km`
- `i_intrack_km`
- `c_crosstrack_km`
- `v_radial_km_s`
- `v_intrack_km_s`
- `v_crosstrack_km_s`
- `range_km`
- `range_rate_km_s`

The default pair should come from `summary.primary_object_pair` when available.
Future implementations may allow additional configured review pairs.

### `thrust`

One row per object per retained time sample when thrust history is available.

Recommended columns:

- `sample_index`
- `time_s`
- `object_id`
- `accel_x_eci_km_s2`
- `accel_y_eci_km_s2`
- `accel_z_eci_km_s2`
- `accel_norm_km_s2`
- `burn_active`

Future versions may add RIC components for pair-aware review. If both ECI and
RIC components are present, column names must make the frame explicit.

### `planetary_thrust`

Standard and full planetary reviews record applied acceleration as
`accel_x_inertial_km_s2`, `accel_y_inertial_km_s2` and
`accel_z_inertial_km_s2`. Each sample carries its object, time, origin center
ID and inertial axes. The `planetary_thrust_history` query also returns the
central body. These rows travel with the `control` slice family.
The legacy `thrust` columns remain readable by existing clients.

### GNC decision tables

Standard review runs record compact GNC decisions even when
`outputs.stats.controller_debug` is false:

- `controller_decisions`: controller/mission identities, requested and applied
  acceleration/torque norms, burn state, saturation, deadlines, and field
  provenance;
- `mission_modes`: strategy, execution, phase, and mission-executive mode;
- `mission_transitions`: fired executive transitions with trigger evidence;
- `command_gates`: alignment, fuel, actuator, and deadline gating outcomes.

These are decision and continuity records, not independent proof of controller
stability or mission safety. Detailed beliefs and raw commands remain in the
opt-in `controller_debug_by_object` payload when engineering debug is enabled.

Useful saved queries are `controller_decisions`, `mission_mode_timeline`,
`mission_transitions`, and `command_gate_activity`.

### `attitude_error`

One row per object per retained time sample when desired attitude history is
available.

Recommended columns:

- `sample_index`
- `time_s`
- `object_id`
- `pointing_error_deg`
- `quat_error_angle_deg`

The first implementation may omit this table if robust attitude error
reconstruction is not yet centralized.

### `ground_access`

One row per station/object/time sample when ground-station access histories are
available.

Recommended columns:

- `sample_index`
- `time_s`
- `station_id`
- `object_id`
- `access`
- `line_of_sight`
- `range_km`
- `elevation_deg`
- `reason`

### `ground_access_windows`

Normalized access intervals retain sampled bounds and explicitly record
run-boundary censoring and any event-refinement disposition. These windows are
derived from the recorded access samples; they do not imply finer evidence than
the stored cadence and refinement result support.

Recommended columns include `station_id`, `object_id`, `start_s`, `end_s`,
`duration_s`, `start_censored`, `end_censored`, `minimum_range_km`,
`maximum_elevation_deg`, `boundary_semantics`, `last_access_sample_s`,
`first_no_access_sample_s`, `sample_span_s`, `credited_duration_s`, and
`refinement_status`.

### Ground segment knowledge tables

When `ground_segment.enabled: true` and review output is enabled, the store may
include:

- `ground_segment_state`: one row per recorded ground-segment time and object,
  with `orbit_json`, `telemetry_json`, and `tracking_json`;
- `ground_segment_contacts`: one row per time, station, and object, with
  `tracking`, `downlink`, `uplink`, `access_reason`, and
  `disabled_services_json`;
- `ground_segment_packets`: packet processing time in `time_s`, measurement
  epoch in `measurement_time_s`, reception epoch in `received_time_s`, plus
  station/object identity, kind, disposition, and `data_json`.

These are ground knowledge and contact records, separate from `object_state`
simulation truth and onboard navigation belief. Contact flags describe
geometric availability and configured service outages; they are not an RF
link-budget or command-execution result. See
[Ground segment](models/ground-segment.md) for timing and model limits.

### Coverage and directed-link tables

When `outputs.orbital_analysis.enabled: true`, the review store records the
evidence-only post-processing products in eight additive tables:

- `coverage_summary`: source object, state-provider identity, product kind,
  refinement source, semantic hash, and summary JSON;
- `coverage_samples`: time-indexed covered-cell count and instantaneous covered
  fraction;
- `coverage_intervals`: per-cell start/end/duration, censoring, transition
  disposition, and reasons;
- `coverage_transitions`: acquisition/loss time, bracket, disposition,
  iterations, and reason change;
- `link_summary`: directed endpoint/provider identities, refinement source,
  semantic hash, and summary JSON;
- `link_samples`: time-indexed range, margin, availability, and primary reason;
- `link_windows`: interval/censoring evidence, margin statistics, minimum range,
  and estimated delivered bits; and
- `link_transitions`: acquisition/loss time, bracket, disposition, iterations,
  and reason change.

For compatibility, the link tables name generalized endpoint-ID fields
`tx_object_id` and `rx_object_id`. A fixed site uses the same columns. Endpoint
kind remains in the orbital-analysis run summary/config and is not
independently established by a review row.

These rows retain analysis evidence; they do not make the review database an
RF environment, scheduler, or causal simulation input.

### `events`

One row per review event.

Recommended columns:

- `event_id`
- `time_s`
- `sample_index`
- `object_id`
- `event_type`
- `severity`
- `message`
- `source`

The current writer records early termination and thrust-derived burn interval
start/stop events. Threshold crossings, safety-zone violations, guardrail
events, and review-derived observations are potential additive event classes;
their absence from the table must not be interpreted as evidence that they did
not occur.

### `metrics`

One row per scalar metric.

Recommended columns:

- `metric_id`
- `metric_name`
- `object_id`
- `deputy_id`
- `chief_id`
- `value`
- `units`
- `source`

Examples include closest approach, final range, total delta-v, peak pointing
error, access duration, and termination time.

### `mission_recovery_summary`

One row for a configured `analysis.mission_recovery` post-run estimate.

Recommended columns:

- `object_id`
- `goal`
- `method`
- `assessment_time_s`
- `assessment_sample_index`
- `recovery_available`
- `recovery_delta_v_m_s`
- `recovery_time_s`
- `recovery_time_basis`
- `propellant_kg`
- `propellant_fraction`
- `disturbance_delta_v_m_s`
- `disturbance_apsis`
- `slot_recovery_found`
- `slot_recovery_orbits`
- `slot_recovery_time_s`
- `slot_recovery_phase_error_deg`
- `best_slot_orbits`
- `best_slot_time_s`
- `best_slot_phase_error_deg`
- `local_orbit_shape_delta_v_m_s`
- `local_orbit_shape_position_error_km`
- `notes_json`

### `mission_recovery_elements`

Initial and assessment-state classical orbital elements used by the mission
recovery estimate.

Recommended columns:

- `object_id`
- `state_label`
- `a_km`
- `ecc`
- `inc_deg`
- `raan_deg`
- `argp_deg`
- `true_anomaly_deg`

`state_label` is `initial`, `target`, or `final`. When no explicit target orbit
is configured, the target row matches the initial orbit; retaining the row
makes the comparison basis explicit for downstream review queries.

### `mission_recovery_candidates`

Planner candidate rows for configured mission recovery and Orbit Transfer
Planner trade-space analysis.

Recommended columns:

- `candidate_id`
- `object_id`
- `goal`
- `source`
- `source_family` (`analytic_reconstitution` or `orbit_transfer`)
- `target_basis` (`initial_orbit` or `configured_target_orbit`)
- `description`
- `planned_delta_v_m_s`
- `simulated_delta_v_m_s`
- `planned_time_s`
- `simulated_recovery_time_s`
- `propellant_kg`
- `propellant_fraction`
- `feasible`
- `verified`
- `within_tolerances`
- `score`
- `recommended_modes_json`
- `transfer_type` (`zero_impulse`, `one_impulse_departure`,
  `one_impulse_arrival`, or `two_impulse_lambert` for Orbit Transfer Planner
  candidates)
- `departure_wait_s`
- `time_of_flight_s`
- `arrival_time_s`
- `target_phase_deg`
- `lambert_short_way`
- `lambert_revolutions`
- `solver_iterations`
- `solver_residual_s`
- `position_residual_km`
- `velocity_residual_m_s`
- `notes_json`

### `mission_recovery_burns`

Burn sequence rows for each planner candidate. Orbit Transfer Planner
candidates omit Lambert impulses whose delta-v is at or below the configured
`impulse_epsilon_m_s`, so a valid candidate can have zero, one, or two burn
rows.

Recommended columns:

- `candidate_id`
- `burn_index`
- `start_time_s`
- `duration_s`
- `frame`
- `axis`
- `delta_v_m_s`
- `delta_v_eci_m_s_json`

### `mission_recovery_candidate_elements`

Expected candidate final classical orbital elements and element-error JSON. For
`orbit_slot` planner candidates, `element_errors_json` includes
`slot_phase_deg`, the direct position-angle phase error used for slot
verification.

Recommended columns:

- `candidate_id`
- `object_id`
- `a_km`
- `ecc`
- `inc_deg`
- `raan_deg`
- `argp_deg`
- `true_anomaly_deg`
- `element_errors_json`

### `artifacts`

One row per known output artifact.

Recommended columns:

- `artifact_id`
- `artifact_type`
- `path`
- `title`
- `source`
- `created_utc`

Artifact paths should be relative to the output directory when possible.

## Query API Requirements

The review API exposes a small safe interface for agents, notebooks, and future
review surfaces:

```python
from sim.review import ReviewWorkspace

workspace = ReviewWorkspace.open("outputs/my_run")
workspace.tables()
workspace.schema()
result = workspace.query("SELECT time_s, range_km FROM relative_state", max_rows=10)
workspace.saved_views()
```

The same safe query surface is available from the CLI for smoke checks and
agent workflows:

```bash
.venv/bin/python -m sim.review outputs/my_run --query "SELECT time_s, range_km FROM relative_state LIMIT 10"
.venv/bin/python -m sim.review outputs/my_run --query "SELECT scenario_name FROM run_metadata" --json
```

Use the custom review plotting API when a completed output folder has the
review evidence needed for a plot that was not generated during the simulation:

```bash
.venv/bin/python -m sim.review plot outputs/my_run --recipe relative_velocity_components --style light
.venv/bin/python -m sim.review.plot outputs/my_run \
  --sql "SELECT time_s, range_km FROM relative_state ORDER BY time_s" \
  --x time_s --y range_km \
  --title "Relative range over time" \
  --dry-run --json
```

Python callers use the same implementation:

```python
from sim.review import EvidencePlotter, ReviewWorkspace

plotter = EvidencePlotter(ReviewWorkspace.open("outputs/my_run"))
plotter.line(
    sql="SELECT time_s, range_km FROM relative_state ORDER BY time_s",
    x="time_s",
    y="range_km",
    title="Relative range over time",
)
```

Prefer `.venv/bin/python -m sim.review` when you only need scripted or
agent-friendly tabular inspection. See `docs/agent-custom-plots.md` for custom
plot examples and agent rules.

Safety requirements:

- User queries must run through a read-only database connection.
- The public query surface allows only statements that start with `SELECT` or
  `WITH`.
- A SQLite authorizer denies mutation, schema changes, PRAGMA statements,
  attaches/detaches, transactions, and extension loading even if a query passes
  the first-token check.
- Queries have a configurable row limit.
- Query errors should be returned as review-friendly messages.
- SQL must not be able to write files, mutate tables, attach external
  databases, or load extensions.
- Custom plot creation must go through the review plotting API so SQL remains
  read-only, generated figures retain OEL style, and provenance is recorded.

Agents should use this API instead of ad hoc parsing of large JSON logs when a
review store is present.

## Saved Views And Generated Artifacts

A saved view should record:

- `view_id`
- `title`
- `description`
- `query`
- `created_utc`
- `chart_type`
- `x_column`
- `y_columns`
- `filters`

A generated artifact should record:

- artifact path
- source query or saved view ID
- chart options (the `table()` helper creates a table-shaped figure; it does
  not export a durable data-table artifact)
- generated UTC
- OEL version
- review schema version
- style name

Custom figures should use the OEL plotting style helpers so generated figures
visually match simulator-generated artifacts. Saved figures are written under
`review/figures/`, and generated-figure provenance is appended to
`review/generated_artifacts.json`.

## Built-In Insight Recipes

The following are calculation patterns. Registered equivalents are named in
parentheses; patterns without a registered name require explicit SQL:

- closest approach (`rendezvous_closest_approach`)
- first range threshold crossing (custom SQL)
- final relative state (`relative_state` with ordering/limit)
- burn intervals (`burn_events`)
- total delta-v by object (custom aggregation over `thrust`)
- peak acceleration by object (`burn_activity` plus a custom peak query)
- ground-station access windows (`ground_access_windows`)
- termination summary (`run_metadata` or `event_log`)
- artifact inventory (`artifacts`)

Recipes should be transparent: users should be able to inspect the generated
query or the documented calculation.

## Thermal component evidence

Resource-enabled runs retain aggregate spacecraft resource samples in
`spacecraft_resources`. Thermal-network runs also retain two component ledgers

- `spacecraft_thermal_nodes` is keyed by `object_id`, `time_s`, and `node_id`.
  It records node temperatures and heat terms, including optional stored,
  applied, and peak fields when the configured network provides them.
- `spacecraft_thermal_faces` is keyed by `object_id`, `time_s`, and `face_id`.
  It records face area, applied flux, applied heat, and accumulated applied
  heat energy. When trajectory atmospheric heating is routed to a named face,
  the same row also records `atmospheric_heat_w` and
  `atmospheric_heat_energy_j` for that face.

Controlled resource runs may additionally retain sparse tables named
`resource_events`, `resource_loads`, `resource_limits`,
`resource_activities`, and `resource_link_flows`. They preserve threshold
transitions, requested and served loads, requirement margins, planned versus
realized activity windows, and signed conductive transfers when those records
are available. Their rows include `record_index` so simultaneous records at
one object and time remain distinct. These tables are additive and may be
absent from older review stores.

`resource_loads` and `resource_link_flows` also expose `interval_start_s`;
load rows retain the per-load energy ledger and link rows retain signed
`heat_w` plus interval-integrated `heat_energy_j`.

When `specs.thermal.atmospheric_heating.enabled` is true, the aggregate
`spacecraft_resources` row records the trajectory heat-rate diagnostic and
resource transfer as `atmospheric_heat_rate_w_m2`, `atmospheric_heat_w`,
`atmospheric_heat_energy_j`, and `atmospheric_heat_load_j_m2`. These are
simulation-truth quantities, not sensor or estimator values. The initial row
starts cumulative energy/load at zero; rate and absorbed-power fields are
unevaluated until the first accepted resource interval.

The ledgers are truth evidence from the deterministic resource model. They do
not represent a sensor estimate or a qualified hardware temperature. The
tables are additive review products, so readers must discover their columns in
`review/schema.json` and tolerate older stores that contain only the aggregate
resource table.

The `oel.review.scientific.v1` operation exposes component quantities such as
`thermal_node_temperature_k` and `thermal_face_applied_flux_w_m2`. Supply the
recorded spacecraft as `object_id` and the exact `node_id` or `face_id` as
`component_id`. Component identity is required for exact, nearest, bracket,
extremum, and difference operations. Returned rows include `component_id`, and
the selection receipt records the identity column and component kind. This
keeps two nodes at the same saved epoch distinct and makes component queries
safe to carry into review slices.

Named atmospheric-heating faces additionally expose
`thermal_face_atmospheric_heat_w` and
`thermal_face_atmospheric_heat_energy_j`. The face timeline and extrema saved
queries include these nullable fields; their workspace-bound query form emits
nulls when reading a pre-coupling face table that lacks them.

The aggregate atmospheric ledger is available through the registered
`resource_atmospheric_heat_rate_w_m2`, `resource_atmospheric_heat_w`,
`resource_atmospheric_heat_energy_j`, and
`resource_atmospheric_heat_load_j_m2` quantities. The saved queries
`spacecraft_atmospheric_heating_timeline` and
`spacecraft_atmospheric_heating_extrema` expose the same fields. On a legacy
resource table that predates these nullable columns, the named saved queries
return null atmospheric fields and the typed catalog reports the new quantity
as `column_unavailable`; older aggregate and thermal queries remain usable.

## Compatibility With Existing Outputs

The review store must not break current output artifacts.

Compatibility rules:

- `index.md`, `master_run_summary.json`, and `master_run_log.json` remain valid
  entry points.
- Existing plotting and custom-analysis scripts should keep working.
- If the review store fails to write, normal simulation artifacts should still
  be preserved unless strict review output is explicitly requested.
- Legacy folders without a review store open in limited mode.
- `review/schema.json` includes a `compatibility` block. The current policy is
  `stable_1_x_additive`: existing stable table/column names, units, and meanings
  remain supported throughout OEL 1.x. New tables or nullable columns may be
  added. Breaking successors require an independent schema version and must
  preserve the supported 1.x read contract. See the
  [compatibility policy](compatibility-policy.md).
- The single-run writer uses schema `0.17`, independently of the OEL
  release number. Use each store's schema for the applicable table inventory.
  Historical stores retain their original schema and compatibility metadata.
- The authoritative stable-table inventory is `compatibility.stable_tables`
  in `schema.json`. It includes `run_metadata`, `objects`, `time_samples`,
  `object_state`, `relative_state`, `thrust`, `metrics`, `artifacts`, and
  the listed maneuver, covariance, command, mission, and flight-software tables.
- Legacy FSW query rewriting is narrow and is applied only by profile
  qualification/maturation readers for selected diagnostic/receipt forms.
  General CLI and `ReviewWorkspace.query()` calls do not rewrite SQL; author
  them against normalized current tables and the run's `schema.json`.

## Local Edition And Private-Service Boundary

The v1 local edition supports single-run review stores, bounded campaign and
controller-benchmark review, and local output-folder inspection.

Private-service extensions include:

- orchestration and retention in Hosted OEL and the OEL Manifold,
- provider-driven report assembly,
- customer or governed data stores,
- richer agent-assisted insight recipes.

Public review stores should not include private/customer data beyond what the
user's scenario and deterministic outputs already contain. Public export rules
should continue to exclude generated `outputs/` directories.
