"""Optional 3D View sidebar. Session controls are never stored in a scene."""

import bpy

from . import live
from .live_rig import MODES


class OEL_OT_live_connect(bpy.types.Operator):
    bl_idname = "oel.live_connect"
    bl_label = "Connect and subscribe"

    def execute(self, context):
        wm = context.window_manager
        try:
            roots = {}
            for entry in wm.oel_live_bindings.split(","):
                oid, _, name = entry.strip().partition("=")
                if not oid or oid in roots:
                    raise ValueError("Choose unique object IDs")
                roots[oid] = context.scene.objects[name or oid]
            live.connect(wm.oel_live_invitation, bindings=roots, origin=wm.oel_live_origin,
                         vehicle=wm.oel_live_vehicle, mode=wm.oel_live_view,
                         docking=wm.oel_live_docking, velocity=wm.oel_live_velocity)
        except (KeyError, ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            wm.oel_live_invitation = ""
        return {"FINISHED"}


class OEL_OT_live_disconnect(bpy.types.Operator):
    bl_idname = "oel.live_disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        live.disconnect()
        return {"FINISHED"}


class OEL_OT_live_camera(bpy.types.Operator):
    bl_idname = "oel.live_camera"
    bl_label = "Apply view"

    def execute(self, context):
        view = live.current()
        try:
            if view:
                view.set_view(context.window_manager.oel_live_view)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class OEL_PT_live(bpy.types.Panel):
    bl_idname = "OEL_PT_live"
    bl_label = "Live observation"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OEL"

    def draw(self, context):
        view = live.current()
        wm = context.window_manager
        self.layout.label(text=view.status.title() if view else "Disconnected")
        if not view:
            for field in ("invitation", "bindings", "origin", "vehicle", "docking", "velocity"):
                self.layout.prop(wm, "oel_live_" + field)
        self.layout.prop(wm, "oel_live_view")
        if view:
            self.layout.operator("oel.live_camera")
            self.layout.operator("oel.live_disconnect")
        else:
            self.layout.operator("oel.live_connect")


_CLASSES = (OEL_OT_live_connect, OEL_OT_live_disconnect, OEL_OT_live_camera, OEL_PT_live)
_FIELDS = ("invitation", "bindings", "origin", "vehicle", "docking", "velocity", "view")


def register():
    if hasattr(bpy.types.WindowManager, "oel_live_view"):
        return
    wm = bpy.types.WindowManager
    props = bpy.props
    wm.oel_live_invitation = props.StringProperty(name="Invitation", subtype="PASSWORD", options={"SKIP_SAVE"})
    wm.oel_live_bindings = props.StringProperty(name="ID=Root", default="target,chaser", options={"SKIP_SAVE"})
    wm.oel_live_origin = props.StringProperty(name="Origin ID", default="target", options={"SKIP_SAVE"})
    wm.oel_live_vehicle = props.StringProperty(name="Vehicle ID", default="chaser", options={"SKIP_SAVE"})
    wm.oel_live_docking = props.BoolProperty(name="Docking events", options={"SKIP_SAVE"})
    wm.oel_live_velocity = props.BoolProperty(name="Velocity for RIC", options={"SKIP_SAVE"})
    wm.oel_live_view = props.EnumProperty(name="Camera", items=[(m, m.title(), "") for m in MODES],
                                         options={"SKIP_SAVE"})
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    if hasattr(bpy.types.WindowManager, "oel_live_view"):
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)
        for field in _FIELDS:
            delattr(bpy.types.WindowManager, "oel_live_" + field)
