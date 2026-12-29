"""Read-only RIL observer for Blender. All Blender operations stay on its main thread."""

from __future__ import annotations

from time import monotonic

from .live_rig import LiveRig

if __package__ == "oel_blender":
    from .ril.presentation import Presentation
    from .ril.transports.polling import PollingClient
else:
    from sim.ril.presentation import Presentation
    from sim.ril.transports.polling import PollingClient

_KEY = "oel_blender.live.1"


def current():
    import bpy

    return bpy.app.driver_namespace.get(_KEY)


def disconnect(*_):
    view = current()
    if view:
        view.close()


def register():
    from . import live_panel

    live_panel.register()


def unregister():
    from . import live_panel

    disconnect()
    live_panel.unregister()


class Observer:
    def __init__(self, invitation, scene, bindings, origin, vehicle, mode, offset, docking, velocity, interpolate=False):
        if interpolate and not docking:
            raise ValueError("Buffered docking views require the docking event channel")
        self.buffer = Presentation(interpolate=True) if interpolate else None
        self.presented = None
        self._next_paint = 0.
        self.client = PollingClient(invitation, tuple(bindings), docking=docking, velocity=velocity)
        self.scene = scene
        self.bindings = dict(bindings)
        self.origin, self.vehicle = origin, vehicle
        self.mode, self.offset = mode, offset
        self.rig = self.latest = None
        self.closed = False
        self.error = None
        self.received = self.skipped = self.changed = 0
        self._last = self._start = self._refresh = monotonic()
        self._hooks = []
        self._background = None
        self._draw = self._timer = None
        self._defer = False
        self._last_skip = None
        self._settle_until = 0.
        self._tick = self._pump
        self._pumping = False

    @property
    def age_s(self):
        return None if self.latest is None else self.latest["age_s"] + monotonic() - self._last

    @property
    def status(self):
        if self.closed:
            return self.error or "disconnected"
        if self.latest is None:
            return "connecting"
        if self.latest["status"] != "running":
            return self.latest["status"]
        if monotonic() - self.client.last_contact > .5:
            return "waiting"
        return "connected" if monotonic() - self._last > .5 else "live"

    def set_view(self, mode, *, offset=None, **kwargs):
        if self.rig is None:
            raise RuntimeError("Wait for the live baseline")
        if mode in ("ric", "curvilinear") and "velocity" not in self.client.channels:
            raise ValueError("Reconnect with velocity enabled for RIC")
        try:
            self.rig.set_view(mode, offset=offset, **kwargs)
        except Exception:
            self.close()
            raise
        self.mode = mode
        self._redraw()

    def _redraw(self):
        import bpy

        for window in bpy.context.window_manager.windows:
            if window.scene == self.scene:
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()

    def _track_skips(self, skipped, now):
        # Near equal refresh and publication rates a read can repeatedly
        # land on either side of publication. Move the next read across
        # the draw, then allow half a second for the new timing to settle.
        if self._draw is None or skipped != 1 or now < self._settle_until:
            return
        if self._last_skip is None or now - self._last_skip > .5:
            self._last_skip = now
            return
        self._defer = not self._defer
        self._last_skip = None
        self._settle_until = now + .5

    def _after_draw(self, hud):
        import bpy

        if self.closed or bpy.context.scene != self.scene:
            return
        self.client.prefetch()
        if hud:
            self._hud()

    def _hud(self):
        import blf
        import gpu
        from gpu_extras.batch import batch_for_shader

        if self._background is None:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            corners = ((22, 20), (624, 20), (22, 118), (624, 118))
            self._background = shader, batch_for_shader(shader, "TRI_STRIP", {"pos": corners})
        shader, batch = self._background
        blend = gpu.state.blend_get()
        try:
            gpu.state.blend_set("ALPHA")
            shader.bind()
            shader.uniform_float("color", (.008, .021, .045, .88))
            batch.draw(shader)
        finally:
            gpu.state.blend_set(blend)
        status = self.status.upper()
        font = 0
        blf.size(font, 24)
        blf.enable(font, blf.SHADOW)
        try:
            blf.shadow(font, 5, 0, 0, 0, 1)
            blf.color(font, .32, .9, .92, 1.)
            blf.position(font, 42, 78, 0)
            phase = (self.latest or {}).get("phase") or ""
            label = f"OEL    /    {status}      {phase.upper()}"
            if self.presented:
                a, b = self.presented["ticks"]
                label += f"    {a}/{b}   +{1000 * self.presented['delay_s']:.0f} ms"
            blf.draw(font, label)
            if self.latest:
                rate = (self.received - 1) / max(1e-9, self._last - self._start)
                blf.position(font, 42, 39, 0)
                blf.color(font, 1., 1., 1., 1.)
                blf.size(font, 21)
                shown = self.presented or self.latest
                blf.draw(font, f"T + {shown['time_s']:.3f} s      {rate:.1f} Hz      "
                               f"age {1000 * self.age_s:.0f} ms      skipped {self.skipped}")
        finally:
            blf.disable(font, blf.SHADOW)

    def start(self, *, hud):
        import bpy

        for hooks in (bpy.app.handlers.load_pre, bpy.app.handlers.save_pre,
                      bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
            hooks.append(disconnect)
            self._hooks.append(hooks)
        if not bpy.app.background:
            self._draw = bpy.types.SpaceView3D.draw_handler_add(self._after_draw, (hud,), "WINDOW", "POST_PIXEL")
            self._timer = bpy.context.window_manager.event_timer_add(.001, window=bpy.context.window)
        bpy.app.timers.register(self._tick, first_interval=0.)

    def poll(self):
        """One bounded poll. The normal UI path schedules this automatically."""
        if self.closed:
            return None
        try:
            item = self.client.poll(defer_prefetch=self._defer)
            now = monotonic()
            if item is not None:
                if self.rig is None:
                    self.rig = LiveRig(self.scene, self.bindings, self.origin, self.vehicle,
                                       mode=self.mode, offset=self.offset)
                    self._start = now
                if self.buffer:
                    self.buffer.push(item)
                else:
                    self.changed = self.rig.apply(item)
                self.latest = item
                self.received += 1
                self.skipped += item["skipped"]
                self._track_skips(item["skipped"], now)
                self._last = now
            moving = self.presented and self.presented["delay_s"] > 0 and now >= self._next_paint
            if self.buffer and (item or moving):
                period = self.client.capabilities["dt_s"]
                fraction = min(1., (now - self._last + self.latest["age_s"]) / period)
                self.presented = self.buffer.draw(fraction)
                self.changed = self.rig.apply(self.presented)
                self._next_paint = now + 1 / 120
            if item or moving or now >= self._refresh:
                self._refresh = now + .2
                self._redraw()
            return item
        except BaseException as exc:
            self.error = type(exc).__name__
            self.close()
            raise

    def _pump(self):
        import bpy

        self._pumping = True
        try:
            if self.closed or bpy.context.scene != self.scene:
                self.close()
                return None
            self.poll()
            return .025 if self.status in ("completed", "cancelled", "failed") else 0.
        except Exception as exc:
            self.close()
            print("OEL live view detached:", type(exc).__name__)
            return None
        finally:
            self._pumping = False

    def close(self):
        import bpy

        if self.closed:
            return
        self.closed = True
        self.client.close()
        if current() is self:
            bpy.app.driver_namespace.pop(_KEY, None)
        for hooks in self._hooks:
            if disconnect in hooks:
                hooks.remove(disconnect)
        if not self._pumping and bpy.app.timers.is_registered(self._tick):
            bpy.app.timers.unregister(self._tick)
        if self._draw is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw, "WINDOW")
        if self._timer is not None:
            bpy.context.window_manager.event_timer_remove(self._timer)
        if self.rig:
            self.rig.close()
        self._background = None
        self._redraw()


def connect(invitation, *, bindings, origin, vehicle, mode="scene", offset=None,
            docking=False, velocity=False, hud=True, interpolate=False):
    """Bind explicitly chosen asset roots. Use the returned observer to detach."""
    import bpy

    if current():
        raise RuntimeError("Disconnect the current observer before connecting")
    if origin not in bindings or vehicle not in bindings:
        raise ValueError("Choose a bound origin and vehicle")
    if mode in ("ric", "curvilinear") and not velocity:
        raise ValueError("Request velocity for a RIC view")
    view = Observer(invitation, bpy.context.scene, bindings, origin, vehicle, mode, offset,
                    docking, velocity, interpolate)
    bpy.app.driver_namespace[_KEY] = view
    try:
        view.start(hud=hud)
    except BaseException:
        view.close()
        raise
    return view
