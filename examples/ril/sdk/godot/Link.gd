extends RefCounted
## One request in flight. A quiet pipe after a reply is an intentional pause.
const VERSION = "oel.ril.dock.v1"
var child: Dictionary
var pipe: FileAccess
var tick := 0
var deadline := 0
var buffer := PackedByteArray()
var error := ""
var last_action := "coast"


func start():
    var executable := OS.get_environment("OEL_WORKER")
    var base := OS.get_executable_path().get_base_dir()
    if OS.has_feature("macos") and not OS.has_feature("editor"):
        executable = base.path_join("../Resources/OEL/oel-worker").simplify_path()
    elif executable.is_empty():
        executable = base.path_join("oel-worker.py" if OS.has_feature("windows") else "oel-worker")
    open_pipe(executable)


func open_pipe(executable: String, baseline_action: String = "coast"):
    if pipe or not child.is_empty():
        close()
    tick = 0
    deadline = 0
    buffer.clear()
    error = ""
    last_action = baseline_action
    if not executable.is_absolute_path() or not FileAccess.file_exists(executable):
        error = "Worker missing"
        return
    var args := PackedStringArray()
    if executable.ends_with(".py"):
        var python := OS.get_environment("OEL_PYTHON")
        if python.is_empty():
            python = executable.get_base_dir().path_join("runtime/python.exe")
        if not python.is_absolute_path() or not FileAccess.file_exists(python):
            error = "OEL interpreter missing"
            return
        args = PackedStringArray(["-I", "-B", "-X", "utf8", executable])
        executable = python
    child = OS.execute_with_pipe(executable, args, false)
    if child.is_empty():
        error = "Launch failed"
        return
    pipe = child.stdio
    deadline = Time.get_ticks_msec() + 30000


func close():
    if pipe:
        pipe.close()
        pipe = null
    # EOF lets the worker release its private attempt directory. Bound the
    # grace period even if a launch, solver step or shutdown has stalled.
    var until := Time.get_ticks_msec() + 450
    while child.has("pid") and OS.is_process_running(child.pid) and Time.get_ticks_msec() < until:
        OS.delay_msec(5)
    if child.has("stderr"):
        child.stderr.close()
    if child.has("pid") and OS.is_process_running(child.pid):
        OS.kill(child.pid)
    child.clear()


func request(action: String):
    if not pipe or deadline or error or tick >= 160:
        error = "Step unavailable"
        return
    tick += 1
    last_action = action
    var msg := JSON.stringify({"v":VERSION, "action":action, "tick":str(tick)}) + "\n"
    write_request(msg)


func write_request(msg: String):
    if not OS.is_process_running(child.pid) or not pipe.store_buffer(msg.to_utf8_buffer()):
        error = "Write failed"
    deadline = Time.get_ticks_msec() + 15000


func poll() -> Dictionary:
    if not pipe or not deadline:
        return {}
    if Time.get_ticks_msec() > deadline:
        error = "Worker timeout"
        return {}
    var pending := pipe.get_length()
    if pending <= 0:
        if not OS.is_process_running(child.pid):
            error = "Worker stopped"
        return {}
    if pending + buffer.size() > max_line():
        error = "Oversized frame"
        return {}
    buffer.append_array(pipe.get_buffer(pending))
    if buffer.is_empty() or buffer[-1] != 10:
        return {}
    var f = JSON.parse_string(buffer.get_string_from_utf8())
    buffer.clear()
    deadline = 0
    if not accept_frame(f):
        error = "Invalid frame"
        return {}
    return f


func max_line() -> int:
    return 2049


func accept_frame(f) -> bool:
    return (valid(f) and f.tick == str(tick) and f.time_ns == str(tick * 50000000)
            and (last_action == "coast") == f.command.is_empty())


static func position_m(f):
    return Vector3(f.m[0], f.m[2], -f.m[1])

static func basis(f):
    return Basis(Quaternion(f.bn[1], f.bn[3], -f.bn[2], f.bn[0]).normalized())

static func valid(f):
    if not f is Dictionary or f.size() != 11 or f.get("v") != VERSION or f.get("id") != "chaser" or f.get("origin") != "target":
        return false
    for name in ["tick","time_ns","phase","command","receipt"]:
        if not f.get(name) is String:
            return false
    if f.phase not in ["approach", "contact", "captured", "mated", "separated"]:
        return false
    if not f.get("events") is Array or not f.events.all(func(e): return e is String):
        return false
    if not f.get("m") is Array or not f.get("bn") is Array or f.m.size()!=3 or f.bn.size()!=4:
        return false
    for n in f.m + f.bn:
        if not n is float or not is_finite(n):
            return false
    return abs(Quaternion(f.bn[1], f.bn[2], f.bn[3], f.bn[0]).length()-1)<0.00001 and ((f.command=="" and f.receipt=="") or (f.command==f.tick and f.receipt=="released_to_stack"))

static func demo(step: int) -> String:
    if step >= 21 and step <= 34: return "left"
    if step >= 35 and step <= 48: return "right"
    if step >= 61 and step <= 84: return "arm"
    if step >= 85 and step <= 140: return "mate"
    return "coast"
