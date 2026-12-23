"""Deterministic camera-space annotation in display RGB. No changes to source geometry."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=48)
def _font(size, bold):
    from matplotlib import get_data_path

    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / face), size)


class Canvas:
    def __init__(self, size, accent):
        w, h = size
        self.factor = 2 if w * h <= 2500000 else 1
        self.image = Image.new("RGBA", (w * self.factor, h * self.factor))
        self.draw = ImageDraw.Draw(self.image)
        self.k = min(w / 960, h / 540)
        self.w, self.h = w / self.k, h / self.k
        self.s = self.k * self.factor
        self.accent = accent
        self.busy = []
        self.omitted = []
        self.drawn = set()
        self.labels = []
        self.text_sizes = []
        self.path_points = []

    def xy(self, *v):
        return tuple(round(x * self.s) for x in v)

    def omit(self, name, reason):
        self.omitted.append(dict(layer=name, reason=reason))

    def font(self, size, bold=True):
        return _font(max(1, round(size * self.s)), bold)

    def width(self, text, size, bold=True):
        return self.font(size, bold).getlength(text) / self.s

    def text(self, x, y, text, size, fill="white", bold=True, anchor="lm", outline=0):
        self.draw.text(
            self.xy(x, y),
            text,
            font=self.font(size, bold),
            fill=fill,
            anchor=anchor,
            stroke_width=round(outline * self.s),
            stroke_fill="#07111F",
        )
        self.labels.append(text)
        self.text_sizes.append(size * self.k)

    def box(self, rect, fill="#071728EE", border=None):
        self.draw.rounded_rectangle(
            self.xy(*rect), radius=round(9 * self.s), fill=fill, outline=border, width=max(1, round(self.s))
        )
        self.busy.append(rect)

    def line(self, a, b, color, width=2):
        self.draw.line(self.xy(*a, *b), fill=color, width=max(1, round(width * self.s)))

    def free(self, rect):
        x, y, r, b = rect
        return (
            x >= 8
            and y >= 8
            and r <= self.w - 8
            and b <= self.h - 8
            and not any(x < R + 4 and r > X - 4 and y < B + 4 and b > Y - 4 for X, Y, R, B in self.busy)
        )

    def tag(self, point, name, color):
        x, y = point
        w = self.width(name, 15) + 24
        for dx, dy in ((40, -68), (-40 - w, -68), (40, 44), (-40 - w, 44), (48, -16), (-48 - w, -16)):
            left, top = x + dx, y + dy
            rect = (left, top, left + w, top + 31)
            if self.free(rect):
                end = (left if dx > 0 else left + w, top + 15)
                self.line((0.55 * x + 0.45 * end[0], 0.55 * y + 0.45 * end[1]), end, color, 1.5)
                self.box(rect, border=color)
                self.text(left + 12, top + 15, name, 15)
                return True
        self.omit(name, "no free label position")
        return False

    def arrow(self, point, vector, symbol, color, length):
        x, y = point
        u, v = vector["screen_direction"]

        def at(d, c=0):
            return x + u * d - v * c, y + v * d + u * c

        for n in (length, length * 0.72, length + 44):
            a, b = at(12), at(n)
            i, j = at(n + 14)
            rect = (i - 11, j - 11, i + 11, j + 11)
            if self.free(rect):
                self.line(a, b, "#091526", 5)
                self.line(a, b, color, 2.5)
                self.draw.polygon([self.xy(*p) for p in (b, at(n - 12, 5), at(n - 12, -5))], fill=color)
                self.text(i, j, symbol, 16, color, anchor="mm", outline=2)
                self.busy.append(rect)
                self.busy.append((b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6))
                return True
        return False

    def path(self, points, color, role):
        previous = None
        phase = 0.0
        drawn = False
        for item in points:
            p = item["pixel"]
            if p is None:
                previous = None
                phase = 0.0
                continue
            x, y = p[0] / self.k, p[1] / self.k
            self.path_points.append((x, y))
            if role == "observation":
                self.draw.ellipse(self.xy(x - 4, y - 4, x + 4, y + 4), outline=color, width=max(1, round(2 * self.s)))
                drawn = True
            elif previous and math.dist(previous, (x, y)) > 0.02:
                a, b = previous
                if role == "fit":
                    # Carry dash phase across short segments in densely sampled fits.
                    dist = math.hypot(x - a, y - b)
                    j = -phase
                    while j < dist:
                        if j + 8 > 0:
                            start = max(0, j) / dist
                            end = min(1, (j + 8) / dist)
                            self.line(
                                (a + (x - a) * start, b + (y - b) * start),
                                (a + (x - a) * end, b + (y - b) * end),
                                color,
                            )
                        j += 14
                    phase = (phase + dist) % 14
                else:
                    self.line(previous, (x, y), color)
                drawn = True
            previous = (x, y)
        return drawn

    def banner(self, data, caption):
        m = data["metrics"]
        if caption:
            lines = [""]
            for word in caption.split():
                joined = (lines[-1] + " " + word).strip()
                if self.width(joined, 25) > self.w - 94:
                    lines.append(word)
                else:
                    lines[-1] = joined
            if len(lines) > 2 or any(self.width(line, 25) > self.w - 94 for line in lines):
                raise ValueError("Shorten the caption to fit two lines")
            self.box((24, 22, self.w - 24, 78 + 34 * len(lines)))
            self.text(45, 47, f"T + {m['time_s']:,.1f} s", 16, self.accent)
            for i, line in enumerate(lines):
                self.text(45, 80 + 34 * i, line, 25)
            return
        groups = [("ELAPSED TIME", f"{m['time_s']:,.1f} s")]
        if "range_m" in m:
            groups.extend(
                [("RANGE", f"{m['range_m']:,.2f} m"), ("RELATIVE SPEED", f"{m['relative_speed_m_s']:,.3f} m/s")]
            )
        else:
            self.omit("range and relative speed", "requires a pair")
        camera = data["policy"]["mode"].upper()
        if data["policy"].get("ric_convention") == "curvilinear":
            camera += " · Curvilinear"
        groups.append(("CAMERA", camera))
        self.box((24, 22, self.w - 24, 102), border="#28445D")
        dx = (self.w - 48) / len(groups)
        for i, (label, val) in enumerate(groups):
            x = 24 + dx * i
            if i:
                self.line((x, 40), (x, 84), "#314860", 1)
            self.text(x + 20, 46, label, 13, self.accent)
            size = 23
            while size > 12 and self.width(val, size) > dx - 32:
                size -= 1
            if self.width(val, size) > dx - 32:
                raise ValueError("Numerical label exceeds available space")
            self.text(x + 20, 76, val, size)
        notes = [
            f"{e['object_id'] or 'Run'}  /  {e['event_type'].replace('_', ' ')} at {e['time_s']:g} s"
            for e in data["events"]
        ]
        for oid, start in data["burning_since_s"].items():
            if not any(e["object_id"] == oid and e["event_type"] == "burn_start" for e in data["events"]):
                notes.append(f"{oid}  /  burn interval since {start:g} s")
        for i, note in enumerate(notes):
            y = 128 + i * 35
            w = self.width(note, 15)
            if y > self.h * 0.4 or w > self.w - 80:
                self.omit("event", note)
                continue
            self.box((24, y - 15, 50 + w, y + 15))
            self.text(37, y, note, 15, "#FFC777")

    def footer(self, items):
        y = self.h - 34
        right = self.w - 24
        # Keep the guide key off the recent track when there is room beside it.
        span = max((self.width(t, 14) + 22 for t, _ in items), default=0)
        crossing = [
            x for x, v in self.path_points if v > self.h - 35 * len(items) - 20 and right - span - 8 < x < right + 8
        ]
        if crossing and min(crossing) - span - 16 > self.w * 0.42:
            right = min(crossing) - 16
        for text, color in items:
            w = self.width(text, 14)
            rect = (right - w - 22, y - 15, right, y + 15)
            while y > 130 and not self.free(rect):
                y -= 35
                rect = (right - w - 22, y - 15, right, y + 15)
            if w > self.w * 0.53 or not self.free(rect):
                raise ValueError("Shorten credits or reduce overlay layers to fit the frame")
            self.box(rect)
            self.text(right - 11, y, text, 14, color, anchor="rm")
            y -= 35


_AXES = dict(zip("RICXYZ", ("#FF8479", "#89E5B4", "#67BFFF") * 2, strict=True))


def draw(data, size, *, preset, caption, accent, credit, layers, show_obscured):
    c = Canvas(size, accent)
    if preset != "clean":
        if min(size) < 360:
            raise ValueError("Use at least 360 pixels on the short side for annotated frames")
        c.banner(data, caption)
        notes = [(credit, "white")] if credit else []
        if "tracks" in layers:
            for track in data["tracks"]:
                role = track["role"]
                color = "#F8FAFF" if role == "observation" else "#FF9ED3"
                if c.path(track["points"], color, role):
                    c.drawn.add("tracks")
                    notes.append(
                        (
                            track["name"]
                            + ("  /  observations ○" if role == "observation" else "  /  fitted prediction – –"),
                            color,
                        )
                    )
                else:
                    c.omit(track["name"], "no visible track segment")
            if not data["tracks"]:
                c.omit("tracks", "no available observation or fit")
        anchors = []
        for name, obj in data["objects"].items():
            status = obj["status"]
            if status != "in_frame":
                c.omit(name, status)
                if status == "obscured" and show_obscured:
                    x, y = (a / c.k for a in obj["pixel"])
                    c.draw.ellipse(c.xy(x - 9, y - 9, x + 9, y + 9), outline=accent, width=round(2 * c.s))
                    if c.tag((x, y), name + " · obscured", accent):
                        c.drawn.add("names")
                continue
            xy = tuple(a / c.k for a in obj["pixel"])
            anchors.append((name, xy, obj))
            if "paths" in layers:
                if c.path(obj["path"], accent, "history"):
                    c.drawn.add("paths")
                else:
                    c.omit(name + ".paths", "no resolved history in view")
        if "paths" in c.drawn:
            ref = data["path_reference"]
            notes.append(("Path  /  " + ("relative to " + ref if ref else "ECI"), accent))
        for _, xy, _ in anchors:
            x, y = xy
            c.busy.append((x - 24, y - 24, x + 24, y + 24))
        for name, xy, obj in anchors:
            for group, keys in (
                ("acceleration", ("acceleration",)),
                ("velocity", ("velocity",)),
                ("body", "XYZ"),
                ("ric", "RIC"),
            ):
                if group not in layers:
                    continue
                for key in keys:
                    if key not in obj["vectors"]:
                        c.omit(
                            name + "." + key, obj["omitted"].get(key, obj["omitted"].get(group, "no recorded vector"))
                        )
                        continue
                    symbol, color, n = {"velocity": ("v", accent, 97), "acceleration": ("a", "#FFC168", 76)}.get(
                        key, (key, _AXES.get(key), 62)
                    )
                    if c.arrow(xy, obj["vectors"][key], symbol, color, n):
                        c.drawn.add(group)
                    else:
                        c.omit(name + "." + key, "no free arrow position")
        if "body" in c.drawn:
            notes.append(("XYZ  /  body axes", accent))
        if "ric" in c.drawn:
            notes.append(("RIC  /  local orbital axes", accent))
        if "velocity" in c.drawn:
            notes.append(("v  /  ECI velocity", accent))
        if "acceleration" in c.drawn:
            notes.append(("a  /  applied thrust acceleration", "#FFC168"))
        if c.drawn & {"body", "ric", "paths", "velocity", "acceleration", "tracks"}:
            notes.append(("Projected guides · drawn over scene", "white"))
        c.footer(notes)
        if "names" in layers:
            for name, xy, _ in anchors:
                if c.tag(xy, name, accent):
                    c.drawn.add("names")
    return c.image.resize(size, Image.Resampling.LANCZOS), dict(
        minimum_text_px=min(c.text_sizes, default=None),
        labels=c.labels,
        drawn=sorted(c.drawn),
        omitted=c.omitted,
        metrics=data["metrics"],
        font="DejaVu Sans Bold",
    )
