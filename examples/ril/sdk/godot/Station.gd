extends Node2D
## Stylized axial sight. All detail is procedural and drawn in station space.
const WHITE = Color("e4e8e4")
const STEEL = Color("899bb1")
const DARK = Color("25364c")
const INK = Color("0b172a")
const GOLD = Color("f7b346")
const LAMP = Color("71ffe0")


func box(x, y, w, h, color):
    draw_rect(Rect2(x, y, w, h), color)


func ring(r, color, width):
    draw_arc(Vector2.ZERO, r, 0, TAU, 160, color, width, true)


func band(r, angle, half, color, width):
    draw_arc(Vector2.ZERO, r, angle-half, angle+half, 24, color, width, true)


func _draw():
    # Solar wings, articulated spars and utility canisters.
    for side in [-1, 1]:
        draw_set_transform(Vector2.ZERO, 0, Vector2(side,1))
        box(152,-21,480,42,INK)
        for i in range(17):
            var x = 157 + i * 28
            draw_line(Vector2(x,16),Vector2(x+14,-16),STEEL,3,true)
            draw_line(Vector2(x+14,-16),Vector2(x+28,16),DARK.lightened(0.25),3,true)
        for y in [-20,16]: box(155,y,478,4,STEEL)
        for i in range(6):
            var x = 224 + 74*i
            for y in [-167,27]:
                box(x-2,y-2,73,144,STEEL)
                box(x,y,69,140,INK)
                for j in range(4):
                    for k in range(10):
                        var shade = 0.18 + 0.35 * (1.0-k/10.0) + 0.09*sin(j+i)
                        box(x+2+j*16.5,y+2+k*13.6,15.2,12.5,Color("102549").lerp(Color("417acc"),shade))
                for k in [34,69,104]: box(x,y+k,69,1,Color("6586b8"))
                box(x+33,y,2,140,Color("91b0d5"))
                box(x,y,69,2,WHITE)
        box(147,-61,62,122,DARK)
        box(160,-57,46,102,STEEL)
        box(162,-55,39,68,WHITE)
        for y in [-43,28]: box(164,y,41,8,DARK)
        for x in [207,213,219]: box(x,-29,4,58,GOLD)
    draw_set_transform(Vector2.ZERO)
    for sign_y in [-1,1]:
        draw_set_transform(Vector2.ZERO, 0, Vector2(1,sign_y))
        box(-45,146,90,63,INK)
        box(-40,146,80,53,STEEL)
        box(-33,155,66,43,WHITE)
        for x in range(-25,30,6): box(x,174,3,20,DARK)
        for x in [-58,51]: box(x,151,7,39,GOLD)
    draw_set_transform(Vector2.ZERO)
    draw_circle(Vector2.ZERO,178,INK)
    ring(174,STEEL,4)
    ring(149,DARK,45)
    for i in range(24):
        var a = TAU*i/24
        var light = (1.0 - sin(a+0.6))*0.5
        var metal = Color("60718b").lerp(WHITE,light)
        band(151,a,0.124,metal,38)
        band(168,a,0.12,metal.lightened(0.35),3)
        band(134,a,0.117,metal.darkened(0.36),5)
        if i%3 == 0: band(152,a,0.096,INK,16)
        if i%3 == 0: band(152,a,0.074,LAMP,5)
        for r in [141,162]: draw_circle(Vector2.from_angle(a+0.082)*r,2,DARK)
    ring(124,INK,12)
    ring(115,STEEL,6)
    ring(109,DARK,8)
    ring(103,WHITE,3)
    ring(89,Color("384960"),22)
    for i in range(12):
        var a = TAU*i/12
        band(118,a,0.11,GOLD if i%3 == 0 else DARK,9)
        band(92,a,0.21,STEEL,12)
        band(92,a,0.18,WHITE.darkened(0.18),6)
        draw_circle(Vector2.from_angle(a)*92,3,INK)
    ring(75,INK,8)
    ring(72,STEEL,2)
    draw_circle(Vector2.ZERO,67,Color("172336"))
    for i in range(4):
        draw_set_transform(Vector2.ZERO,i*PI/2)
        box(-4,36,8,31,INK)
        box(-2,48,4,18,STEEL)
        box(-12,73,24,11,DARK)
        box(-8,76,16,5,GOLD)
    draw_set_transform(Vector2.ZERO)
    ring(33,INK,8)
    ring(28,STEEL,2)
    ring(21,WHITE,2)
    draw_circle(Vector2.ZERO,5,WHITE)
