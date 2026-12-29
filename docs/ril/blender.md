# Live Blender observation

Use Blender as a read-only display for an [OEL local session](README.md). The OEL owner runs the simulation. Blender only needs its built-in Python and the importable OEL Blender ZIP. This experimental path targets Blender 4.5 LTS. The ZIP includes the Windows observer transport. Validate Blender separately on each host. It leaves Blender's Python, materials, lighting, shaders and UI available for customization.

## Try an approach

Activate the [source environment](../installation.md) and choose a trusted Blender executable. From the checkout root run one pair of commands at a time.

```sh
python run_simulation.py --config examples/configs/public_docking_mate.yaml --validate-only
python -m examples.ril.blender /path/to/blender --case mate

python run_simulation.py --config examples/configs/public_docking_rebound.yaml --validate-only
python -m examples.ril.blender /path/to/blender --case rebound
```

The [launcher](../../examples/ril/blender.py) opens a fresh factory scene with [illustrative housings](../../examples/ril/blender_scene.py) and passes a private invitation over stdin. The orange probe and blue receiver should mate in the aligned case and separate in the tilted case. After initial attachment the owner advances the five-second scenario at about 10 ticks per second. The window stays open at the last pose. Close it to end the example. The display supplies no forces, plume estimates or contact logic.

## Use existing assets

Build the library once into an unused path from the OEL environment.

```python
from sim.rendering.blender import build_library
build_library("oel_blender.zip")
```

With a running [owner](README.md#own-the-session), expose only the objects and channels needed by this display.

```python
grant = ril.Grant("instructor", ("target", "chaser"), docking=True, velocity=True)
invitation = host.listen(grant)
```

The owner advances via `host.step()`. Hold steps to pause. Keep the owner open for inspection after the final tick. Treat invitations like passwords. Pass one to the trusted Blender process through a private pipe, as in the example. Keep it out of command lines, files, logs and console history. A reset requires a new invitation.

Inside Blender, add the ZIP itself to the import path and optionally register the sidebar.

```python
import sys
sys.path.insert(0, "/absolute/path/to/oel_blender.zip")
from oel_blender import live
live.register()
```

In a 3D View press **N** and select **OEL**. Enter the invitation, select channels and provide comma-separated bindings such as `target=Station,chaser=Vehicle.001`. A bare ID means the object has the same name. Set the origin and vehicle by OEL ID. Select **Connect and subscribe**. In camera view use **Apply view** to change cameras. **Disconnect** restores the scene. Reconnect to change the subscription or origin. The panel clears the invitation field on a connection attempt.

Add `interpolate=True` to `live.connect` with `docking=True` for the optional [two-sample display buffer](pacing.md). The HUD shows the bounding ticks and delay. The observer preserves the raw update in `view.latest` and exposes the buffered pose in `view.presented`. A baseline completes the join without a pending read. During live motion the client normally starts the next read before redraw. At most one request is outstanding.

When publication and redraw run at nearly the same rate, a read can repeatedly land just before a new pose becomes available. After two single-pose skips within half a second, the Blender observer on a Unix socket switches the next read between the UI timer and the end of viewport drawing. It waits at least half a second between switches. If no viewport draws, the next timer poll takes over. This keeps reads nonblocking and preserves the latest-state and event cursor rules. Windows loopback retains its challenge timing. Check [fresh callbacks and missed poses](pacing.md#score-a-viewport) on your own hardware.

For a script with a privately supplied `invitation`, use the same connection directly.

```python
import bpy
roots = bpy.context.scene.objects
view = live.connect(invitation, bindings={"target": roots["Station"], "chaser": roots["Vehicle.001"]},
                    origin="target", vehicle="chaser", mode="curvilinear",
                    offset=(4.4, -2.4, .55), docking=True, velocity=True)
```

The UI timer acquires the baseline asynchronously. Once `view.latest` is available, call `view.set_view("chase", offset=(1, .5, -1))` or another view from Blender's main thread. A background process must call `view.poll()` periodically. Use `view.close()` or `live.disconnect()` to detach and `live.unregister()` to remove the optional panel.

## Frames and cameras

Bind each stable catalog ID to a distinct visible local root. If a root carries an `oel_id` property it must match. Use unparented roots without constraints, rigid bodies, drivers, NLA tracks or transform deltas. Set up child geometry in metres and body axes. Live motion temporarily releases each root's action, leaves child animation intact and writes changed transforms only. The client subtracts the origin position in ECI before converting kilometres to Blender metres. Axes stay parallel to ECI. Choose a closer origin if float storage would lose over a millimetre of position accuracy.

| View | Eye and direction |
|---|---|
| scene | Existing authored camera |
| free | Temporary camera for manual movement or a Python camera path |
| cockpit | Vehicle body offset in metres. Forward and up default to +Z and +Y. Override with `axis_body` and `up_body` in `set_view`. |
| chase | Vehicle body offset aimed at the midpoint of the vehicle and origin |
| inertial | ECI-axis offset from the translating origin, looking at the midpoint |
| ric | Rectangular radial, in-track and cross-track offset in metres about the origin, looking at the midpoint |
| curvilinear | Same aim using the [Blender bridge](../blender.md) curvilinear RIC arc convention |

Both RIC modes need the origin's ECI velocity. The owner must grant velocity and the display must request it. A denied request returns `channel_denied`. Docking requires both participants. Unavailable or inconsistent geometry fails closed. Keep the selected roots and camera in the scene while connected. Normal detach, save, file load, undo, redo and polling failures release live bindings. Detach before structural edits.

## Interpret the HUD

The overlay shows connection status, optional phase, simulation seconds, average received updates per second since the baseline, estimated sample age and skipped intermediate ticks. Age includes time at service and local elapsed time after receipt. Transit delay is excluded. Rate includes pauses between updates. These are observation statistics, independent of display refresh. Set `hud=False` to supply your own overlay.

A healthy connection with no new tick shows **Connected** after half a second. **Waiting** indicates delayed responses. A two-second exchange timeout detaches the client. Inspect `view.error` for the failure type. Rejoin for a fresh baseline with prior events excluded. For durable event history use the owner's evidence. A completed session remains visible until disconnect or endpoint closure.

For the optional real Blender regression, set `OEL_TEST_BLENDER` to the trusted executable and run `python -m pytest -q sim/tests/test_ril_blender.py`.
