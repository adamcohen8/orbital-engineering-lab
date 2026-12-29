extends SceneTree
## Run in a source project with --headless --script res://Exercise.gd.
## Drive the same UI as the player, independent of --check and the guided flight.
var game
var stage := 0
var last := -1
var paused_tick := -1
var paused_frames := 0
var started := Time.get_ticks_msec()


func _initialize():
    game = load("res://Dock.tscn").instantiate()
    root.call_deferred("add_child", game)


func key(code):
    var e = InputEventKey.new()
    e.keycode = code
    e.pressed = true
    game._input(e)
    e.pressed = false
    game._input(e)


func click(x, y, hold=false):
    var e = InputEventMouseButton.new()
    e.button_index = MOUSE_BUTTON_LEFT
    e.position = Vector2(x, y)
    e.pressed = true
    game._input(e)
    if not hold:
        e.pressed = false
        game._input(e)


func _process(_delta):
    if game.state == "error" or Time.get_ticks_msec() - started > 60000:
        push_error("Exercise failed at stage " + str(stage))
        quit(1)
        return false
    if game.state == "loading": return false
    var tick = int(game.frame.tick)
    if stage == 0:
        key(KEY_T)
        key(KEY_T)
        click(1080, 675)
        stage = 1
    elif stage == 1 and tick >= 4:
        key(KEY_P)
        stage = 2
    elif stage == 2:
        paused_frames += 1
        if not game.link.deadline and paused_tick < 0: paused_tick = tick
        if paused_frames >= 30 and paused_tick >= 0:
            if tick != paused_tick or game.state != "paused": quit(1)
            key(KEY_P)
            stage = 3
    elif stage == 3 and game.state == "finished":
        if game.frame.phase != "separated": quit(1)
        key(KEY_R)
        stage = 4
    elif stage == 4 and game.state == "ready":
        key(KEY_ENTER)
        stage = 5
    elif stage == 5 and tick != last:
        last = tick
        if tick == 20: click(100, 850, true)
        if tick == 34: click(370, 850, true)
        if tick == 48: click(740, 850)
        if tick == 84:
            if game.frame.phase != "captured": quit(1)
            key(KEY_ENTER)
        if game.state == "finished":
            if tick != 110 or game.outcome != "Hard mate" or game.demo or game.best < 0:
                quit(1)
            else:
                print("Godot pause, rebound, retry and manual hard mate passed")
                quit(0)
    return false
