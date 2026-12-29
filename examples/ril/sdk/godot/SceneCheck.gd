extends SceneTree
## Headless conformance against a Python-generated reference.
const Client = preload("res://SceneClient.gd")
var client = Client.new()
var trace: FileAccess
var body := Node3D.new()
var count := 0
var first_session := ""


func _initialize():
    trace = FileAccess.open(OS.get_environment("OEL_TRACE"), FileAccess.READ)
    client.open(OS.get_environment("OEL_WORKER"))


func finish(code: int):
    client.close()
    body.free()
    if code == 0: print("Godot scene passed ", count)
    else: printerr("Scene mismatch at ", count, " ", client.error)
    quit(code)


func _process(_dt):
    var frame = client.poll()
    if client.error != "" or not trace:
        finish(1)
    elif not frame.is_empty():
        var ref = JSON.parse_string(trace.get_line())
        if not ref is Dictionary:
            finish(1)
            return false
        ref.session = frame.session
        if frame != ref:
            finish(1)
            return false
        for pose in frame.objects:
            Client.apply_pose(body, pose)
            if not body.transform.is_finite():
                finish(1)
                return false
        # Reuse the same client after early close. A new worker starts at tick zero.
        if count == 1 and first_session.is_empty():
            first_session = frame.session
            client.close()
            trace.seek(0)
            count = 0
            client.open(OS.get_environment("OEL_WORKER"))
            return false
        if frame.session == first_session:
            finish(1)
            return false
        count += 1
        if frame.status == "completed":
            finish(0 if trace.get_position() == trace.get_length() else 1)
        else:
            client.request(Client.demo(count) if frame.actions.size() and Client.demo(count) != "coast" else "")
    return false
