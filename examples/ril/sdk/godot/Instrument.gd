# Run as a standalone SceneTree with a real graphics device.
extends SceneTree

var folder := OS.get_environment("OEL_INSTRUMENT")
var scene := OS.get_environment("OEL_SCENE")
var viewport := SubViewport.new()
var camera := Camera3D.new()
var target := Node3D.new()
var shutter := MeshInstance3D.new()
var key := ""
var scale_factor := 4

func pixel_material(color: Color) -> StandardMaterial3D:
    var material := StandardMaterial3D.new()
    material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    material.albedo_color = color
    return material

func publish(filename: String, data: PackedByteArray) -> void:
    var path := folder.path_join(filename)
    var out := FileAccess.open(path + ".tmp", FileAccess.WRITE)
    out.store_buffer(data)
    out.close()
    if DirAccess.rename_absolute(path + ".tmp", path) != OK:
        quit(1)

func _initialize() -> void:
    if folder.is_empty() or scene.is_empty():
        quit(1)
        return
    viewport.own_world_3d = true
    viewport.render_target_update_mode = SubViewport.UPDATE_DISABLED
    root.add_child(viewport)
    viewport.add_child(camera)
    viewport.add_child(target)
    camera.environment = Environment.new()
    camera.environment.background_mode = Environment.BG_COLOR
    camera.environment.background_color = Color.BLACK
    camera.current = true
    # Replace these fixture meshes with your own target in local metres.
    var model = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("model.json")))
    for mark in model.marks:
        var item := MeshInstance3D.new()
        var mesh := SphereMesh.new()
        mesh.radius = model.radius
        mesh.height = 2 * model.radius
        item.mesh = mesh
        item.material_override = pixel_material(Color(mark[3], mark[4], mark[5]))
        target.add_child(item)
        item.position = Vector3(mark[0], mark[1], mark[2])
    shutter.mesh = BoxMesh.new()
    shutter.material_override = pixel_material(Color.BLACK)
    viewport.add_child(shutter)
    shutter.position.z = -0.2
    shutter.scale = Vector3(1, 1, 0.01)
    publish("hello", JSON.stringify({"provider":"godot", "v":"oel.ril.instrument.v1",
        "encoding":"rgb8", "scenes":[scene], "max_pixels": 76800}).to_utf8_buffer())

func _process(_delta: float) -> bool:
    if FileAccess.file_exists(folder.path_join("stop")):
        return true
    var path := folder.path_join("request")
    if key.is_empty() and FileAccess.file_exists(path):
        var r = JSON.parse_string(FileAccess.get_file_as_string(path))
        if r == null or r.v != "oel.ril.instrument.v1" or r.scene != scene or r.encoding != "rgb8" \
                or r.matrix.size() != 12 or r.width < 1 or r.height < 1 or r.width * r.height > 76800 or max(r.width, r.height) > 2048:
            return true
        if DirAccess.remove_absolute(path) != OK:
            return true
        key = r.key
        viewport.size = Vector2i(int(r.width), int(r.height)) * scale_factor
        camera.set_perspective(rad_to_deg(2.0 * atan(r.height / (2.0 * r.focal_px))), r.near_m, r.far_m)
        var m: Array = r.matrix
        # Godot camera axes are right, up, back. Columns are target local axes.
        target.transform = Transform3D(Vector3(m[0], -m[4], -m[8]), Vector3(m[1], -m[5], -m[9]),
            Vector3(m[2], -m[6], -m[10]), Vector3(m[3], -m[7], -m[11]))
        shutter.visible = r.get("occluded", false)
        viewport.render_target_update_mode = SubViewport.UPDATE_ONCE
        RenderingServer.frame_post_draw.connect(readback, CONNECT_ONE_SHOT)
    return false

func readback() -> void:
    var image := viewport.get_texture().get_image()
    image.convert(Image.FORMAT_RGB8)
    image.shrink_x2()
    image.shrink_x2()
    var data := image.get_data()
    var digest := HashingContext.new()
    digest.start(HashingContext.HASH_SHA256)
    digest.update(data)
    publish("response", (key + digest.finish().hex_encode()).to_ascii_buffer() + data)
    key = ""
