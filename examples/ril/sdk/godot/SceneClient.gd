extends "Link.gd"
## A single local worker, with one outstanding response. Supply an absolute trusted launcher.
const SCENE = "oel.ril.scene.v1"
var last := {}


func open(executable: String):
    last.clear()
    open_pipe(executable, "")


func max_line() -> int:
    return 262145


func request(action: String = ""):
    if not pipe or deadline or error or last.is_empty() or last.status != "running":
        error = "Step unavailable"
        return
    if action != "" and not last.actions.has(action):
        error = "Control denied"
        return
    tick += 1
    last_action = action
    write_request(JSON.stringify({"v":SCENE, "session":last.session, "generation":last.generation,
        "tick":str(tick), "action":action}) + "\n")


func accept_frame(f) -> bool:
    if not f is Dictionary or f.get("v") != SCENE or f.get("tick") != str(tick):
        return false
    for key in ["session", "generation", "config_sha256", "origin", "vehicle", "phase"]:
        if not f.get(key) is String: return false
    if f.session.is_empty() or f.generation.is_empty() or f.config_sha256.length() != 64: return false
    if f.get("status") not in ["running","completed"]: return false
    if f.get("command") != ("" if last_action == "" else f.tick): return false
    if f.get("receipt") != ("" if last_action == "" else "released_to_stack"): return false
    for key in ["time_s","dt_s"]:
        if not f.get(key) is float or not is_finite(f[key]): return false
    if f.dt_s <= 0: return false
    for key in ["events","actions"]:
        if not f.get(key) is Array or not f[key].all(func(e): return e is String and not e.is_empty()): return false
    if not f.get("objects") is Array or f.objects.size() < 1 or f.objects.size() > 64: return false
    var ids := []
    for p in f.objects:
        if not p is Dictionary or not p.get("id") is String or p.id.is_empty() or p.id in ids: return false
        ids.append(p.id)
        for key in ["m","bn","mps"]:
            if not p.get(key) is Array or not p[key].all(func(x): return x is float and is_finite(x)): return false
        if p.m.size()!=3 or p.bn.size()!=4 or p.mps.size() not in [0,3]: return false
        if abs(Quaternion(p.bn[1],p.bn[2],p.bn[3],p.bn[0]).length()-1)>0.00002: return false
    if f.origin != "" and f.origin not in ids or f.vehicle != "" and f.vehicle not in ids: return false
    if not last.is_empty():
        for key in ["session","generation","config_sha256","origin","vehicle","dt_s","actions"]:
            if f[key] != last[key]: return false
        if ids != last.objects.map(func(p): return p.id): return false
    last = f.duplicate(true)
    return true


static func apply_pose(node: Node3D, pose: Dictionary):
    node.transform = Transform3D(basis(pose), position_m(pose))
