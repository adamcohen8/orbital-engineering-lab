"""Example-only Blender controls. Send held keys over a private inherited channel."""

import json
import socket
import sys
import time


def main():
    import bpy
    from oel_blender import live

    link = socket.socket(fileno=int(sys.argv[-3]))
    link.setblocking(False)
    roots = live.current().bindings
    keys = set()

    class OEL_OT_pilot_keys(bpy.types.Operator):
        bl_idname = "oel.pilot_keys"
        bl_label = "Docking trainer keyboard"

        def invoke(self, context, event):
            self.timer = context.window_manager.event_timer_add(.04, window=context.window)
            context.window_manager.modal_handler_add(self)
            self.sent = 0
            return {"RUNNING_MODAL"}

        def modal(self, context, event):
            if event.type == "WINDOW_DEACTIVATE":
                keys.clear()
            if event.type == "ESC":
                keys.clear()
                return self.finish(context)
            key = event.type.lower()
            if key in {"a", "d", "s", "w", "f", "q", "j", "l", "k", "i", "u", "o", "c", "h", "space"}:
                if event.value == "PRESS":
                    keys.add(key)
                elif event.value == "RELEASE":
                    keys.discard(key)
                return {"RUNNING_MODAL"}
            if event.type == "TIMER" and time.monotonic() - self.sent >= .025:
                self.sent = time.monotonic()
                try:
                    try:
                        message = link.recv(1024)
                    except BlockingIOError:
                        message = None
                    if message == b"stop":
                        return self.finish(context)
                    if message == b"detach":
                        keys.clear()
                        live.disconnect()
                        link.send(b"detached")
                        return {"PASS_THROUGH"}
                    if message:
                        keys.clear()
                        live.disconnect()
                        live.connect(message.decode(), bindings=roots, origin="target", vehicle="chaser",
                                     mode="curvilinear", offset=(5.3, -3, .7), velocity=True, docking=True,
                                     interpolate="--oel-interpolate" in sys.argv)
                    view = live.current()
                    if view and view.latest:
                        link.send(json.dumps([self.sent, sorted(keys), view.latest["session"]]).encode())
                except BlockingIOError:
                    pass
                except (OSError, ValueError, RuntimeError):
                    return self.finish(context)
            return {"PASS_THROUGH"}

        def finish(self, context):
            context.window_manager.event_timer_remove(self.timer)
            live.disconnect()
            link.close()
            return {"FINISHED"}

    bpy.utils.register_class(OEL_OT_pilot_keys)
    bpy.ops.oel.pilot_keys("INVOKE_DEFAULT")


if __name__ == "__main__":
    main()
