"""Draws the operator view: annotated video, bird's-eye road map and incident feed."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, PANEL, LINE = (15, 20, 28), (24, 31, 42), (58, 70, 88)
TEXT, MUTED, OK, ALERT = (232, 237, 243), (147, 160, 178), (45, 200, 180), (255, 107, 74)


def font(size, bold=False):
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F = {k: font(*v) for k, v in {"title": (19, True), "body": (14, False), "bold": (14, True), "small": (12, False)}.items()}


def bgr(c):
    return c[::-1]


class Dashboard:
    """Keeps short trails and the incident feed between frames."""

    def __init__(self, camera, frame_wh, limit_label=None):
        self.cam = camera
        self.vw, self.vh = 900, round(900 * frame_wh[1] / frame_wh[0])
        self.k = self.vw / frame_wh[0]
        self.size = (self.vw + 300, self.vh + 44)
        self.limit_label = limit_label
        self.trails, self.flagged, self.feed = {}, {}, []

    def draw(self, frame, result):
        for i in result.incidents:
            self.flagged[i.track_id] = i.kind
            self.feed.insert(0, i)
        video = cv2.resize(frame, (self.vw, self.vh), interpolation=cv2.INTER_CUBIC)
        zone = (np.array(self.cam.source_px) * self.k).astype(np.int32)
        tint = video.copy()
        cv2.fillPoly(tint, [zone], bgr(OK))
        video = cv2.addWeighted(tint, 0.18, video, 0.82, 0)
        cv2.polylines(video, [zone], True, bgr(OK), 2, cv2.LINE_AA)
        labels = []
        for v in result.vehicles:
            x1, y1, x2, y2 = (int(c * self.k) for c in v.box)
            seen = v.road is not None or v.track_id in self.trails
            colour = ALERT if v.track_id in self.flagged else OK if seen else MUTED
            cv2.rectangle(video, (x1, y1), (x2, y2), bgr(colour), 2 if seen else 1, cv2.LINE_AA)
            if v.road:
                self.trails.setdefault(v.track_id, []).append((*v.road, result.time_s))
            if v.road and v.speed_kmh:
                labels.append((x1, y1, f"#{v.track_id}  ~{v.speed_kmh:.0f} km/h", colour))

        img = Image.new("RGB", self.size, BG)
        img.paste(Image.fromarray(cv2.cvtColor(video, cv2.COLOR_BGR2RGB)), (0, 44))
        d = ImageDraw.Draw(img)
        for x, y, text, colour in labels:
            w = d.textlength(text, F["bold"])
            top = max(46, y + 44 - 22)
            d.rectangle((x, top, x + w + 12, top + 21), fill=colour)
            d.text((x + 6, top + 2), text, BG, F["bold"])
        d.text((14, 10), "RoadWatch", TEXT, F["title"])
        head = f"{result.time_s:5.1f} s     {len(result.vehicles)} vehicles in view"
        if self.limit_label:
            head += f"     {self.limit_label}"
        d.text((140, 14), head, MUTED, F["body"])
        self._map(d, result)
        self._feed(d)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _map(self, d, result):
        x0, y0, h = self.vw + 20, 78, int(self.vh * 0.5)
        d.text((x0, 50), "Bird's-eye view (metres)", TEXT, F["bold"])
        rw = 120
        left = x0 + 70
        d.rectangle((left, y0, left + rw, y0 + h), fill=PANEL, outline=LINE)
        for m in range(0, int(self.cam.length_m) + 1, max(2, int(self.cam.length_m) // 4)):
            y = y0 + h * m / self.cam.length_m
            d.line((left, y, left + rw, y), fill=LINE)
            d.text((left - 40, y - 8), f"{m} m", MUTED, F["small"])
        for tid, tr in list(self.trails.items()):
            if result.time_s - tr[-1][2] > 1.2:
                if tid not in {v.track_id for v in result.vehicles}:
                    del self.trails[tid]
                continue
            pts = [(left + rw * x / self.cam.width_m, y0 + h * y / self.cam.length_m) for x, y, _ in tr]
            c = ALERT if tid in self.flagged else OK
            if len(pts) > 1:
                d.line(pts, fill=c, width=3)
            x, y = pts[-1]
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=c)
            d.text((left + rw + 8, y - 9), f"#{tid}", TEXT, F["body"])

    def _feed(self, d):
        x0, y = self.vw + 20, 78 + int(self.vh * 0.5) + 22
        d.text((x0, y), f"Incidents ({len(self.feed)})", TEXT, F["bold"])
        y += 26
        for i in self.feed:
            if y > self.size[1] - 40:
                break
            d.rectangle((x0, y + 2, x0 + 4, y + 36), fill=ALERT)
            d.text((x0 + 12, y), i.kind.replace("_", " ").capitalize() + f"  #{i.track_id}", TEXT, F["bold"])
            d.text((x0 + 12, y + 19), f"{i.time_s:.1f} s, ~{i.speed_kmh:.0f} km/h", MUTED, F["small"])
            y += 44
