extends Node2D
## The left pane is a magnified translation instrument, not a pinhole camera.
const Station = preload("res://Station.gd")
const SKY = preload("res://Orbit.gdshader")
const PAPER = Color("edf5ff")
const MUTED = Color("96b0c9")
const CYAN = Color("66f5d2")
const GOLD = Color("ffbe64")
const LINE = Color("273c50")
const BASE = Color("091320")
const MID = Vector2(469,408)
const SCALE = 4.0
const START = Rect2(974,649,430,60)
const WATCH = Rect2(974,721,430,48)
const SPEED = Rect2(1135,16,136,44)
const PAUSE = Rect2(1283,16,121,44)
const KEYS = [KEY_LEFT,KEY_RIGHT,KEY_SPACE,KEY_ENTER,KEY_R]
const LABELS = ["A   /   LEFT", "D   /   RIGHT", "SPACE    Arm", "ENTER    Mate", "R    Restart"]
var game
var sky := ColorRect.new()
var station := Station.new()
var font: Font
var bold := FontVariation.new()
var hover := 0


func _ready():
    game = get_parent()
    font = ThemeDB.fallback_font
    bold.base_font = font
    bold.variation_embolden = 0.62
    sky.size = Vector2(938,724)
    sky.position.y = 76
    sky.material = ShaderMaterial.new()
    sky.material.shader = SKY
    sky.z_index = -2
    sky.mouse_filter = Control.MOUSE_FILTER_IGNORE
    add_child(sky)
    station.z_index = -1
    add_child(station)


func key_rect(i):
    return Rect2(36 + i*277,824,260,52)


func hit(p):
    if SPEED.has_point(p): return KEY_T
    if PAUSE.has_point(p): return KEY_P
    if START.has_point(p):
        match game.state:
            "paused": return KEY_P
            "ready": return KEY_ENTER
            "flying": return KEY_ENTER if game.frame.phase == "captured" else KEY_SPACE
            _: return KEY_R
    if WATCH.has_point(p) and game.state == "ready": return KEY_G
    for i in KEYS.size():
        if key_rect(i).has_point(p): return KEYS[i]
    return 0


func _process(_delta):
    if not game: return
    hover = hit(get_local_mouse_position())
    var time = 0 if game.frame.is_empty() else int(game.frame.tick) * 0.05
    sky.material.set_shader_parameter("elapsed", time)
    station.position = MID - Vector2(clampf(game.offset*SCALE,-780,780),0)
    station.scale = Vector2.ONE * clampf(1.39 - game.gap*0.002,0.8,1.4)
    station.visible = not game.frame.is_empty()
    queue_redraw()


func text(x,y,s,size=18,tint=PAPER,strong=false,align=0):
    var face = bold if strong else font
    var w = face.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
    draw_string(face,Vector2(round(x-w*align),y),s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,tint)


func line(x,y,u,v,color=LINE,w=1):
    draw_line(Vector2(x,y),Vector2(u,v),color,w,true)


func button(rect,caption,code,active=false,accent=CYAN):
    var over = hover == code
    draw_rect(rect,accent if active else (LINE if over else Color("132437")))
    draw_rect(rect,accent if active or over else Color("32495f"),false,1.5)
    text(rect.get_center().x,rect.get_center().y+6,caption,18,BASE if active else PAPER,true,0.5)


func sight():
    var tint = CYAN if absf(game.offset) <= 5 else GOLD
    # A fixed cross marks the probe. Two vertical marks bound the capture band.
    for i in [-1,1]:
        var x = MID.x + i * SCALE * game.LIMIT
        line(x,337,x,479,Color("66f5d28a"),1.5)
        for y in [337,479]: line(x,y,x-i*13,y,CYAN,2)
        for j in [-1,1]:
            x = MID.x + i*430
            var y = 424 + j*308
            line(x,y,x-i*29,y,MUTED,2)
            line(x,y,x,y-j*29,MUTED,2)
        line(MID.x+i*10,MID.y,MID.x+i*43,MID.y,CYAN,3)
        line(MID.x,MID.y+i*10,MID.x,MID.y+i*43,CYAN,3)
    draw_arc(MID,9,0,TAU,32,CYAN,2,true)
    var target = station.position
    draw_arc(target,31,0,TAU,48,tint,3,true)
    for angle in [0,PI/2,PI,3*PI/2]:
        draw_arc(target,station.scale.x*191,angle-0.17,angle+0.17,48,tint,3,true)
    text(59,144,"CAM  01     /     AXIAL SIGHT",16,MUTED,true)
    text(881,144,"PORT   01",16,PAPER,true,1)
    draw_rect(Rect2(162,682,614,88),Color("07121fed"))
    text(186,710,"LATERAL",14,MUTED,true)
    text(752,710,"±20 mm",15,CYAN,true,1)
    line(288,730,650,730,MUTED,2)
    line(389,730,549,730,CYAN,4)
    for i in range(-4,5):
        var x = MID.x+40*i
        line(x,723,x,737,PAPER if i==0 else MUTED,1)
    var u = clampf(target.x,288,650)
    draw_colored_polygon(PackedVector2Array([Vector2(u,728),Vector2(u-8,714),Vector2(u+8,714)]),tint)
    text(469,758,"AT FIRST CONTACT" if game.contact >= 0 else "STEER TOWARD THE MARKER",14,MUTED,true,0.5)
    if game.state == "paused" or game.state == "finished":
        var status = "PAUSED" if game.state == "paused" else ("DOCKED" if game.outcome == "Hard mate" else "NO DOCK")
        draw_rect(Rect2(302,374,334,68),Color("07121ff5"))
        text(469,420,status,32,GOLD if status == "NO DOCK" else CYAN,true,0.5)


func instructions():
    if game.state == "loading": return ["Starting OEL", "Loading the offline worker…"]
    if game.state == "error": return ["Link lost", game.outcome + ". Press R to retry."]
    if game.state == "paused": return ["Paused", "The simulation clock is stopped."]
    if game.state == "finished":
        if game.outcome == "Hard mate":
            if game.demo: return ["Demo complete", "Try the same approach yourself."]
            return ["Docking complete", "Best contact error    %.2f mm" % game.best]
        if game.frame.phase == "captured": return ["Time expired", "Press Enter after soft capture."]
        if game.contact < 0: return ["Missed the port", "Use short taps. Brake with opposite thrust."]
        if game.contact > game.LIMIT: return ["Outside tolerance", "Get inside the green band before contact."]
        if not game.armed: return ["Unarmed at contact", "Press Space before the gap reaches zero."]
        return ["Capture failed", "Aim closer to zero and brake your drift."]
    if game.frame.phase == "captured":
        if game.mating or game.demo: return ["Locking ports", "Waiting for the latch to settle."]
        return ["Soft capture", "Press Enter now to request hard mate."]
    if game.demo: return ["Guided flight", "Watch the highlighted pilot controls."]
    if game.state == "ready": return ["Center the port", "Try 4 taps of A. Brake near center with D."]
    if game.frame.phase == "contact": return ["Port contact", "Waiting for the capture mechanism."]
    if absf(game.drift) > 15 or (absf(game.drift) > 1 and (absf(game.offset) < 5 or game.offset * game.drift > 0)):
        return ["Brake drift", "Tap %s to slow down." % ("D" if game.drift < 0 else "A")]
    if absf(game.offset) > 5 and absf(game.drift) < 10:
        return ["Align the probe", "Tap %s toward the amber ring." % ("A" if game.offset > 0 else "D")]
    if not game.armed: return ["Arm capture", "Press Space. Coast toward the center."]
    if absf(game.drift) > 1: return ["Coast to center", "Brake near zero offset with opposite thrust."]
    return ["Capture armed", "Stay centered. Release thrust for contact."]


func _draw():
    if not game: return
    var loaded = not game.frame.is_empty()
    var phase = game.frame.phase if loaded else ""
    var tick = int(game.frame.tick) if loaded else 0
    var action = game.link.last_action
    var live = game.state == "flying"
    var done = game.state == "finished"
    if loaded: sight()
    draw_rect(Rect2(0,0,1440,76),BASE)
    draw_rect(Rect2(938,76,502,724),BASE)
    draw_rect(Rect2(0,800,1440,100),BASE)
    line(0,76,1440,76)
    line(938,76,938,800)
    line(0,800,1440,800)
    for i in range(3):
        draw_arc(Vector2(55,38),19,i*TAU/3+0.15,(i+1)*TAU/3-0.15,20,CYAN,5,true)
    draw_circle(Vector2(55,38),5,CYAN)
    text(92,48,"PORT ZERO",28,PAPER,true)
    text(287,46,"OEL    /    DOCKING SIMULATOR",16,MUTED,true)
    draw_circle(Vector2(767,38),5,MUTED if done else (CYAN if loaded else GOLD))
    text(784,44,"RIL   END" if done else ("RIL   ONLINE" if loaded else "RIL   OFFLINE"),15,MUTED if done else (CYAN if loaded else GOLD),true)
    text(974,45,"T + %05.2f s" % (tick*0.05),20,PAPER,true)
    button(SPEED,["T    ¼×","T    ½×","T    1×"][game.rate],KEY_T)
    button(PAUSE,"P   Play" if game.state=="paused" else "P   Pause",KEY_P)
    text(974,126,"GUIDED FLIGHT" if game.demo else "MANUAL FLIGHT",16,CYAN,true)
    text(1404,126,"TICK   %03d" % tick,16,MUTED,true,1)
    var tip = instructions()
    text(974,182,tip[0],34,PAPER,true)
    text(974,219,tip[1],18,MUTED)
    line(974,254,1404,254)
    var contact = game.contact >= 0
    text(974,296,"CONTACT ERROR" if contact else "PORT GAP",16,MUTED,true)
    text(974,365,("%.2f" % game.contact if contact else "%.1f" % game.gap) if loaded else "—",58,PAPER,true)
    text(1404,363,"mm",23,MUTED,true,1)
    text(974,417,"Offset at contact" if contact else "Lateral offset",19,PAPER)
    text(1404,417,"%+.1f mm" % game.offset if loaded else "—",22,CYAN if absf(game.offset)<=5 else GOLD,true,1)
    text(974,461,"Drift at contact" if contact else "Lateral drift",19,PAPER)
    text(1404,461,"%+.1f mm/s" % game.drift if loaded else "—",22,PAPER,true,1)
    line(974,495,1404,495)
    var locked = phase == "mated"
    var caught = phase == "captured" or locked
    var flags = [action == "arm" or caught, caught, locked]
    for i in range(3):
        var x = 981 + 150*i
        draw_circle(Vector2(x,550),7,CYAN if flags[i] else LINE)
        if i < 2: line(x+14,550,x+135,550,CYAN if flags[i+1] else LINE,2)
        text(x-7,590,["ARM","CAPTURE","HARD MATE"][i],16,CYAN if flags[i] else MUTED,true)
    if game.state == "ready":
        button(START,"Start approach     ↵",KEY_ENTER,true)
        button(WATCH,"G     Watch guided flight",KEY_G)
    elif live and not game.demo:
        if caught:
            button(START,"Mating…" if game.mating else "ENTER     Hard mate",KEY_ENTER,true)
        else:
            button(START,"SPACE     Disarm" if game.armed else "SPACE     Arm capture",KEY_SPACE,not game.armed)
        text(1189,756,"Thrust overrides arming while held.",16,MUTED,false,0.5)
    elif game.state == "paused":
        button(START,"P     Resume",KEY_P,true)
    elif done or game.state == "error":
        button(START,"R     Fly again",KEY_R,true)
    elif game.demo:
        text(974,681,"R     Return to manual flight",19,CYAN)
    for i in KEYS.size():
        var active = live and action == ["left","right","arm","mate",""][i]
        button(key_rect(i),"ENTER    Start" if i == 3 and game.state == "ready" else LABELS[i],KEYS[i],active,GOLD if i<2 else CYAN)
