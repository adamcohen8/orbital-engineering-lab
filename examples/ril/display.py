"""Two-dimensional port alignment and actual interval feedback for training."""

import math

import pygame as pg

from sim.ril.presentation import linear
from sim.ril.timing import readout

BG, PANEL, GRID = "#07121e", "#0e2030", "#254350"
MUTED, WHITE, GREEN, GOLD = "#99b3c2", "#f0f7f5", "#61e1c5", "#ffba64"
SIZE = (1080, 690)


class Display:
    def __init__(self, screen):
        self.screen = self.window = screen
        width, height = screen.get_size()
        self.scale = min(width / SIZE[0], height / SIZE[1])
        self.offset = ((width - SIZE[0] * self.scale) / 2, (height - SIZE[1] * self.scale) / 2)
        self.fonts = {n: pg.font.Font(None, round(n * self.scale)) for n in (20, 23, 26, 32, 39)}

    def point(self, x, y):
        return round(x * self.scale + self.offset[0]), round(y * self.scale + self.offset[1])

    def panel(self, x, y, width, height, color=PANEL):
        box = (*self.point(x, y), round(width * self.scale), round(height * self.scale))
        pg.draw.rect(self.screen, color, box, border_radius=round(14 * self.scale))

    def text(self, pos, value, color=WHITE, size=23, right=False):
        image = self.fonts[size].render(value, True, color)
        x, y = self.point(*pos)
        self.screen.blit(image, (x - (image.get_width() if right else 0), y))

    def waiting(self):
        self.panel(0, 540, SIZE[0], 150)
        self.text((32, 584), "Waiting for the worker", GOLD, 32)
        self.text((32, 632), "Holding the last confirmed pose", WHITE)
        self.flip()

    def failure(self):
        self.panel(0, 540, SIZE[0], 150, BG)
        self.text((32, 571), "Attempt stopped. See the owner console for details.", GOLD, 26)
        self.text((32, 623), "R    Restart        Esc    Exit", GREEN)
        self.flip()

    def flip(self):
        pg.display.flip()

    def draw(self, game, status, mode, *, view=None, health=None):
        s = self.screen
        text = self.text
        s.fill(BG)
        frame = game.frames[-1]
        row = frame["observation"]["current"]
        point = row["offset_receiver_m"]
        objects = frame["objects"]
        if view:
            if view["fraction"] < 1:
                prior = game.frames[-2]["observation"]["current"]
                point = linear(prior["offset_receiver_m"], point, view["fraction"])
        x, y, _ = point
        text((32, 26), "OEL    /    DOCKING LAB", GREEN, 32)
        text((338, 30), f"{mode}    /    INSTRUCTOR", MUTED)
        text((1048, 26), f"{status}     T + {row['time_s']:.2f} s", WHITE, 26, True)
        self.panel(30, 76, 510, 466)
        title = "RECEIVER PLANE" + ("    /    BUFFERED" if view and view["delay_s"] else "")
        text((53, 97), title, MUTED)
        text((517, 97), "20 mm gate", GREEN, right=True)
        origin = self.point(285, 304)
        for r in (50, 100, 150, 180):
            pg.draw.circle(s, GREEN if r == 100 else GRID, origin, round(r * self.scale), round(2 * self.scale) if r == 100 else 1)
        for a, b in (((86, 304), (484, 304)), ((285, 125), (285, 485))):
            pg.draw.line(s, GRID, self.point(*a), self.point(*b), 1)
        text((486, 296), "+X", MUTED, 20)
        text((298, 132), "+Y", MUTED, 20)
        scale = min(5000., 177 / max(1.e-12, math.hypot(x, y)))
        tip = self.point(285 + scale * x, 304 - scale * y)
        color = GOLD if math.hypot(x, y) > .02 else GREEN
        pg.draw.line(s, color, origin, tip, 2)
        pg.draw.circle(s, color, tip, round(13 * self.scale), round(3 * self.scale))
        pg.draw.circle(s, WHITE, tip, round(4 * self.scale))
        text((53, 501), f"X   {x * 1000:+.1f} mm      Y   {y * 1000:+.1f} mm", WHITE, 23)
        text((516, 501), "OFF SCALE" if scale < 5000 else "PROBE", color, right=True)
        text((571, 92), "DOCKING STATE    /    LATEST", MUTED, 20)
        text((1046, 84), row["phase"].upper(), GREEN, 39, True)
        values = (
            ("Port range", f"{math.hypot(row['gap_m'], row['lateral_m'])*1000:.1f} mm"),
            ("Normal closing speed", f"{-row['normal_speed_m_s']*1000:+.1f} mm/s"),
            ("Lateral error", f"{row['lateral_m']*1000:.2f} mm"),
            ("Port misalignment", f"{math.degrees(row['angle_rad']):.2f} deg"),
            ("Chaser attitude   w x y z", "  ".join(f"{v:.2f}" for v in objects[1]["q_bn_wxyz"])),
        )
        for i, (label, value) in enumerate(values):
            top = 134 + 43 * i
            pg.draw.line(s, GRID, self.point(572, top), self.point(1048, top))
            text((572, top + 13), label, MUTED)
            text((1048, top + 12), value, WHITE, 26, True)
        self.panel(565, 366, 485, 176)
        text((585, 387), "APPLIED   /   LAST INTERVAL", GREEN, 20)
        applied = frame["applied"]
        if applied:
            fields = readout(applied)
            accel = "   ".join(fields[:3])
            torque = "   ".join(fields[3:])
            text((585, 416), f"ECI    {accel}    mm/s²")
            text((585, 444), f"Body    {torque}    N m")
        contact = frame["observation"]["first_contact"]
        if contact:
            text((585, 488), f"Contact   {contact['speed_m_s']*1000:.1f} mm/s    ·    {contact['lateral_m']*1000:.2f} mm lateral", GOLD)
        else:
            command = (frame["release"] or {}).get("output", {})
            text((585, 488), "Capture arm requested" if command.get("capture_armed") else "Center probe, then hold C", GOLD)
        if game.host.done:
            result = game.report()["summary"]
            note = "Hard mate confirmed" if result["phase"] == "mated" else ", ".join(result["observations"])
            text((32, 568), note.replace("_", " ").upper(), GREEN if result["phase"] == "mated" else GOLD, 26)
        else:
            text((32, 568), "A D    X         S W    Y         F Q    Z          /          J L    Roll         K I    Pitch         U O    Yaw", WHITE, 23)
        if game.host.done:
            hint = "End of recording" if mode == "PLAYBACK" else "End of attempt    /    R to fly again"
        else:
            hint = "Hold C to arm capture     /     Hold H after capture for hard mate"
        if mode == "PLAYBACK":
            hint = "Left / right   Seek one second     /     Home   Start    /    Offline recording"
        text((32, 606), hint, MUTED)
        text((32, 646), "P  Pause     N  Step     [ ]  Speed     R  Restart     Space  Neutral     Esc  Exit", GREEN)
        if health:
            text((1046, 608), health["samples"], MUTED, 20, True)
            text((1046, 646), health["label"], GOLD if health["late"] else GREEN, 20, True)
        else:
            text((1046, 646), "INSTRUCTOR VIEW", MUTED, 20, True)
        self.flip()
