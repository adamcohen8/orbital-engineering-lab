extends Node2D
## Port Zero. The worker owns every step and all docking decisions.
const Link = preload("res://Link.gd")
const FlightPanel = preload("res://Panel.gd")
const RATES = [0.25, 0.5, 1.0]
const LIMIT = 20.0 # mm, public_docking_pilot.yaml
var link
var frame: Dictionary
var expected: FileAccess
var state := "loading"
var outcome := ""
var demo := false
var rate := 0
var accumulator := 0.0
var drift := 0.0
var offset := 0.0
var gap := 0.0
var contact := -1.0
var armed := false
var mating := false
var pressed := 0
var pulse := 0
var best := -1.0
var panel


func _ready():
    var args := OS.get_cmdline_user_args()
    if args.size() == 2 and args[0] == "--check":
        expected = FileAccess.open(args[1].path_join("golden.jsonl"), FileAccess.READ)
        var axes = JSON.parse_string(FileAccess.get_file_as_string(args[1].path_join("axes.json")))
        if (not expected or not Link.valid(axes) or axes.tick != "9007199254740993"
                or axes.time_ns != "18446744073709551615"
                or not Link.basis(axes).x.is_equal_approx(Vector3(0,0,-1))
                or Link.position_m(axes) != Vector3(1,3,-2)):
            fail("Fixture mismatch")
            get_tree().quit(1)
            return
    panel = FlightPanel.new()
    add_child(panel)
    restart()


func restart():
    if link: link.close()
    state = "loading"
    outcome = ""
    frame = {}
    contact = -1.0
    demo = false
    armed = false
    mating = false
    pressed = 0
    pulse = 0
    accumulator = 0.0
    link = Link.new()
    link.start()


func _exit_tree():
    if link: link.close()


func _notification(what):
    if what == NOTIFICATION_APPLICATION_FOCUS_OUT and not expected:
        if state == "flying": state = "paused"
        pressed = 0
        pulse = 0


func fail(reason: String):
    state = "error"
    outcome = reason
    if link: link.close()
    push_error(reason)
    if expected: get_tree().quit(1)


func _input(event):
    if expected: return
    if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
        if not event.pressed:
            pressed = 0
            return
        var code = panel.hit(event.position)
        if code == KEY_LEFT: pressed = -1
        if code == KEY_RIGHT: pressed = 1
        activate(code)
    elif event is InputEventKey and event.pressed and not event.echo:
        activate(event.keycode)


func activate(code):
    if code == KEY_R:
        restart()
    elif code == KEY_T:
        rate = (rate + 1) % RATES.size()
    elif code == KEY_P or code == KEY_ESCAPE:
        if state == "flying":
            state = "paused"
            pulse = 0
        elif state == "paused":
            state = "flying"
    elif state == "ready" and code in [KEY_ENTER, KEY_KP_ENTER, KEY_G]:
        demo = code == KEY_G
        state = "flying"
    elif state == "flying" and not demo:
        if code == KEY_SPACE and frame.phase in ["approach", "contact"]:
            armed = not armed
        if code in [KEY_ENTER, KEY_KP_ENTER] and frame.phase == "captured":
            mating = true
        if code in [KEY_A, KEY_LEFT]: pulse = -1
        if code in [KEY_D, KEY_RIGHT]: pulse = 1


func control() -> String:
    if demo: return Link.demo(link.tick + 1)
    if frame.phase == "captured":
        return "mate" if mating else "coast"
    var left := Input.is_key_pressed(KEY_LEFT) or Input.is_key_pressed(KEY_A) or pressed < 0
    var right := Input.is_key_pressed(KEY_RIGHT) or Input.is_key_pressed(KEY_D) or pressed > 0
    var direction := int(right) - int(left) if left or right else pulse
    pulse = 0
    if frame.phase == "approach":
        if direction < 0: return "left"
        if direction > 0: return "right"
    return "arm" if armed else "coast"


func _process(delta):
    if state in ["error", "finished"]: return
    if state == "flying": accumulator += minf(delta, 0.05) * RATES[rate]
    var f: Dictionary = link.poll()
    if link.error:
        fail(link.error)
        return
    if not f.is_empty():
        if expected and not matches_trace(f):
            fail("Trace mismatch at " + f.tick)
            return
        # Difference of observed probe positions. The ideal target stays fixed
        # in attitude through approach. Freeze the contact display after impact.
        if contact < 0:
            var port: Vector3 = Link.position_m(f) + Link.basis(f).y * 0.5
            drift = (port.x * 1000 - offset) / 0.05 if link.tick else 0.0
            offset = port.x * 1000
            gap = (port.y - 0.5) * 1000
            if f.events.any(func(e): return e.ends_with("/first_contact")):
                contact = absf(offset)
        frame = f
        if link.tick == 0:
            demo = expected != null
            state = "flying" if demo else "ready"
        if expected and link.tick == 160:
            print("Godot 161 frames passed")
            link.close()
            get_tree().quit()
            return
        if not expected:
            if f.phase == "mated":
                finish("Hard mate")
                if not demo and contact >= 0:
                    best = contact if best < 0 else minf(contact, best)
            elif f.phase == "separated":
                finish("Rebound")
            elif link.tick == 160:
                finish("Time expired")
    if state == "flying" and not link.deadline and (expected or accumulator >= 0.05):
        accumulator = clampf(accumulator - 0.05, 0, 0.05)
        link.request(control())


func finish(result: String):
    outcome = result
    state = "finished"
    link.close()


func matches_trace(f) -> bool:
    var ref = JSON.parse_string(expected.get_line())
    if not ref is Dictionary: return false
    for k in ["tick","time_ns","events","phase","command","receipt"]:
        if ref[k] != f[k]: return false
    for k in ["m","bn"]:
        for i in f[k].size():
            if abs(f[k][i] - ref[k][i]) > 1e-8: return false
    return true
