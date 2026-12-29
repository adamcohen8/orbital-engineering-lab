"""Inside a fresh Blender process, acknowledge every verified pose so no sample coalesces."""

import json
import math
import sys
import time
from pathlib import Path


def main():
    import bpy

    archive, trace = sys.argv[-2:]
    sys.path.insert(0, archive)
    from oel_blender import live

    roots = {}
    for key in ("target", "chaser"):
        roots[key] = bpy.data.objects.new(key, None)
        bpy.context.scene.collection.objects.link(roots[key])
    live.register()
    try:
        view = live.connect(sys.stdin.readline().strip(), bindings=roots, origin="target", vehicle="chaser", docking=True)
        for line in Path(trace).read_text().splitlines():
            ref = json.loads(line)
            deadline = time.monotonic() + 10
            while not view.latest or view.latest["tick"] != ref["tick"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Missing docking sample")
                view.poll()
                time.sleep(.001)
            obj = roots["chaser"]
            events = [e["id"] + "/" + e["event"] for e in view.latest["events"]]
            q = tuple(obj.rotation_quaternion)
            if (math.dist(obj.location, ref["m"]) > 1e-6 or events != ref["events"]
                    or min(math.dist(q, ref["bn"]), math.dist(q, [-v for v in ref["bn"]])) > 1e-6):
                raise ValueError("Blender projection mismatch at " + ref["tick"])
            print("OEL_POSE " + ref["tick"], flush=True)
    finally:
        live.disconnect()
        live.unregister()


if __name__ == "__main__":
    main()
