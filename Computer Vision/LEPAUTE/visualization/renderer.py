"""PIL renderer for the live L.E.P.A.U.T.E. geometry dashboard.

The layout is fixed at 1600 x 1000 so screenshots are reproducible.  The Tk
front-end may scale the finished image to fit smaller displays.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .reconstruction import Snapshot
from .theme import RGB, depth_color, mix

DESIGN_W, DESIGN_H = 1600, 1000

BG = (8, 12, 18)
BG_GRID = (13, 20, 29)
PANEL = (15, 21, 30)
PANEL_INNER = (9, 14, 22)
EDGE = (29, 41, 56)
EDGE_SOFT = (22, 32, 45)
TEXT = (235, 243, 250)
SOFT = (179, 196, 214)
MUTED = (128, 147, 168)
DIM = (81, 99, 120)
CYAN = (86, 226, 255)
GREEN = (96, 240, 178)
AMBER = (255, 191, 103)
RED = (255, 104, 124)
PURPLE = (183, 160, 255)

_T = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def _rounded_mask(w: int, h: int, r: int) -> Image.Image:
    @lru_cache(maxsize=128)
    def make(width: int, height: int, radius: int) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
        return mask

    return make(int(w), int(h), int(r))


class Fonts:
    """Small cross-platform font resolver with a macOS-first type pairing."""

    _CANDIDATES: Dict[str, Sequence[Tuple[str, int]]] = {
        "display": (
            ("/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", 0),
            ("/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", 0),
            ("C:/Windows/Fonts/bahnschrift.ttf", 0),
            ("DejaVuSans-Bold.ttf", 0),
        ),
        "bold": (
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("DejaVuSans-Bold.ttf", 0),
        ),
        "demi": (
            ("/System/Library/Fonts/Avenir Next.ttc", 2),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("DejaVuSans-Bold.ttf", 0),
        ),
        "medium": (
            ("/System/Library/Fonts/Avenir Next.ttc", 5),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
            ("DejaVuSans.ttf", 0),
        ),
        "body": (
            ("/System/Library/Fonts/Avenir Next.ttc", 7),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("DejaVuSans.ttf", 0),
        ),
        "mono": (
            ("/System/Library/Fonts/Menlo.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ("DejaVuSansMono.ttf", 0),
        ),
        "monob": (
            ("/System/Library/Fonts/Menlo.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
            ("DejaVuSansMono-Bold.ttf", 0),
        ),
    }

    def __init__(self) -> None:
        self._resolved: Dict[str, Tuple[str, int]] = {}
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        for role, candidates in self._CANDIDATES.items():
            for raw_path, index in candidates:
                path = Path(raw_path)
                if path.is_file():
                    try:
                        ImageFont.truetype(str(path), 12, index=index)
                        self._resolved[role] = (str(path), index)
                        break
                    except OSError:
                        continue
            if role not in self._resolved:
                # Pillow ships DejaVu and can always resolve it by filename.
                try:
                    ImageFont.truetype("DejaVuSans.ttf", 12)
                    self._resolved[role] = ("DejaVuSans.ttf", 0)
                except OSError:
                    self._resolved[role] = ("", 0)

    def get(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        key = (role, int(size))
        if key not in self._cache:
            path, index = self._resolved[role]
            if path:
                self._cache[key] = ImageFont.truetype(path, int(size), index=index)
            else:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


def _tracked(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: RGB,
    spacing: float = 1.25,
) -> float:
    """Draw uppercase micro-type with letter spacing; return final x."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill, anchor="la")
        x += font.getlength(ch) + spacing
    return x


def _fmt(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "--"
    return f"{value:+.{digits}f}"


class CachedDraw:
    """``ImageDraw`` proxy that caches rendered text tiles.

    Text is by far the most repeated work in the dashboard (the same headings,
    labels, legends and control hints are drawn every frame).  PIL's FreeType
    call has no glyph cache of its own, so caching small RGBA text tiles cuts
    the per-frame UI cost substantially while keeping full-resolution text.
    Geometry calls are delegated unchanged to a regular ``ImageDraw``.
    """

    _cache: "OrderedDict[tuple, tuple[Image.Image, int, int]]" = OrderedDict()
    _max_entries = 3000

    def __init__(self, img: Image.Image) -> None:
        self._img = img
        self._draw = ImageDraw.Draw(img)

    def __getattr__(self, name):
        return getattr(self._draw, name)

    def text(self, xy, text, fill=None, font=None, anchor=None, *args, **kwargs):
        if font is None or args or kwargs or fill is None:
            return self._draw.text(xy, text, fill=fill, font=font, anchor=anchor, *args, **kwargs)
        if isinstance(fill, int):
            rgba = (fill, fill, fill, 255)
        elif len(fill) == 3:
            rgba = (int(fill[0]), int(fill[1]), int(fill[2]), 255)
        else:
            rgba = tuple(int(v) for v in fill)
        anchor = anchor or "la"
        text = str(text)
        font_key = (getattr(font, "path", None), getattr(font, "index", None), getattr(font, "size", None))
        key = (text, font_key, anchor, rgba)
        entry = self._cache.get(key)
        if entry is None:
            bbox = font.getbbox(text, anchor=anchor)
            x0, y0, x1, y1 = (int(math.floor(bbox[0])), int(math.floor(bbox[1])),
                               int(math.ceil(bbox[2])), int(math.ceil(bbox[3])))
            pad = 2
            tw, th = max(1, x1 - x0), max(1, y1 - y0)
            tile = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text((pad - x0, pad - y0), text, font=font, fill=rgba, anchor=anchor)
            entry = (tile, x0 - pad, y0 - pad)
            self._cache[key] = entry
            if len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        tile, ox, oy = entry
        px, py = int(round(xy[0] + ox)), int(round(xy[1] + oy))
        if self._img.mode == "RGBA":
            self._img.alpha_composite(tile, (px, py))
        else:
            self._img.paste(tile, (px, py), tile)


class DashboardRenderer:
    """Compose one complete 1600 x 1000 dashboard image."""

    def __init__(self, *, scale_prior: float = 2.0, native_c: bool = True,
                 resolution: Tuple[int, int] = (360, 270)) -> None:
        self.fonts = Fonts()
        self.base = self._make_base()
        self.scale_prior = float(scale_prior)
        self.native_c = bool(native_c)
        self.resolution = resolution
        # Orbit state.  ``radius`` is adapted smoothly to the current cloud.
        self.yaw = 0.52
        self.pitch = 0.27
        self.zoom = 1.0
        self.auto_orbit = True
        self.radius = 4.6
        self._radius_ready = False
        self._target: Optional[np.ndarray] = None
        self._last_wall = time.monotonic()
        self.last_render_ms = 0.0

    def reset_view(self) -> None:
        """Re-centre the 3D view after a session reset or input loop."""
        self.radius = 4.6
        self._radius_ready = False
        self._target = None

    def _font(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        return self.fonts.get(role, size)

    def _make_base(self) -> Image.Image:
        yy, xx = np.mgrid[0:DESIGN_H, 0:DESIGN_W].astype(np.float32)
        base = np.empty((DESIGN_H, DESIGN_W, 3), dtype=np.float32)
        base[:] = BG
        glow = np.exp(-(((xx - 130.0) / 760.0) ** 2 + ((yy - 40.0) / 560.0) ** 2))
        base[:, :, 0] += glow * 5.0
        base[:, :, 1] += glow * 11.0
        base[:, :, 2] += glow * 19.0
        glow2 = np.exp(-(((xx - 1300.0) / 430.0) ** 2 + ((yy - 780.0) / 380.0) ** 2))
        base[:, :, 0] += glow2 * 5.0
        base[:, :, 1] += glow2 * 3.0
        base[:, :, 2] += glow2 * 12.0
        img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
        draw = CachedDraw(img)
        for x in range(0, DESIGN_W, 80):
            draw.line((x, 0, x, DESIGN_H), fill=BG_GRID, width=1)
        for y in range(0, DESIGN_H, 80):
            draw.line((0, y, DESIGN_W, y), fill=BG_GRID, width=1)
        return img

    # ---------------------------------------------------------------- primitives
    def _panel(self, draw: ImageDraw.ImageDraw, box, *, fill=PANEL, outline=EDGE, radius=18) -> None:
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)

    def _pill(self, draw: ImageDraw.ImageDraw, x: float, y: float, text: str,
              *, font: ImageFont.FreeTypeFont, fg: RGB, bg: RGB, dot: Optional[RGB] = None,
              pad_x: int = 13, height: int = 30, outline: Optional[RGB] = None) -> float:
        dot_w = 16 if dot is not None else 0
        tw = float(draw.textlength(text, font=font))
        w = tw + 2 * pad_x + dot_w
        draw.rounded_rectangle((x, y, x + w, y + height), radius=height // 2, fill=bg,
                               outline=outline, width=1)
        tx = x + pad_x
        if dot is not None:
            draw.ellipse((tx, y + height / 2 - 3.5, tx + 7, y + height / 2 + 3.5), fill=dot)
            tx += 15
        draw.text((tx, y + height / 2), text, font=font, fill=fg, anchor="lm")
        return w

    def _section_header(self, draw: ImageDraw.ImageDraw, x: int, y: int, number: str,
                        title: str, subtitle: str) -> None:
        f_num = self._font("monob", 11)
        f_title = self._font("display", 19)
        f_sub = self._font("body", 12)
        draw.rounded_rectangle((x, y + 1, x + 28, y + 22), radius=6, fill=(20, 35, 48))
        draw.text((x + 14, y + 11), number, font=f_num, fill=CYAN, anchor="mm")
        draw.text((x + 40, y), title, font=f_title, fill=TEXT, anchor="la")
        draw.text((x + 40, y + 27), subtitle, font=f_sub, fill=MUTED, anchor="la")

    # -------------------------------------------------------------------- render
    def render(
        self,
        snap: Snapshot,
        *,
        paused: bool = False,
        ended: bool = False,
        source_label: str = "PROCEDURAL FEED",
        toast: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Image.Image:
        t0 = time.perf_counter()
        now = time.monotonic() if now is None else now
        dt = min(max(now - self._last_wall, 0.0), 0.08)
        self._last_wall = now
        if self.auto_orbit:
            self.yaw = (self.yaw + dt * 0.115) % (2.0 * math.pi)

        img = self.base.copy()
        draw = CachedDraw(img)

        self._draw_header(img, draw, snap, paused=paused, ended=ended, source_label=source_label)
        self._draw_match_panel(img, draw, snap, paused=paused, ended=ended)
        self._draw_3d_panel(img, draw, snap, paused=paused, ended=ended)
        self._draw_cards(draw, snap, paused=paused, ended=ended)
        self._draw_footer(draw, paused=paused)
        if toast:
            self._draw_toast(img, toast)

        self.last_render_ms = (time.perf_counter() - t0) * 1000.0
        return img

    # -------------------------------------------------------------------- header
    def _draw_header(self, img: Image.Image, draw: ImageDraw.ImageDraw, snap: Snapshot,
                     *, paused: bool, ended: bool, source_label: str) -> None:
        draw.rounded_rectangle((24, 23, 29, 72), radius=2, fill=CYAN)
        # A small stacked-bar mark next to the wordmark.
        draw.text((43, 19), "L.E.P.A.U.T.E.", font=self._font("display", 28), fill=TEXT, anchor="la")
        _tracked(draw, (44, 57), "LIVE GEOMETRY  /  SEE WHAT THE TRACKER SEES",
                 self._font("demi", 11), MUTED, spacing=1.45)

        if paused:
            status, color = "PAUSED", AMBER
        elif ended:
            status, color = "ENDED", MUTED
        elif snap.status in ("TRACKING", "ACQUIRING"):
            status, color = ("LIVE" if snap.status == "TRACKING" else "ACQUIRING"), (GREEN if snap.status == "TRACKING" else CYAN)
        elif snap.status == "LOST":
            status, color = "LOST", RED
        else:
            status, color = "REACQUIRING", AMBER

        right = DESIGN_W - 24
        # FPS chip (reserve its width first).
        fps_text = f"{snap.fps:4.1f} FPS" if snap.fps > 0.5 else "-- FPS"
        fps_w = float(draw.textlength(fps_text, font=self._font("monob", 13))) + 26
        draw.rounded_rectangle((right - fps_w, 36, right, 68), radius=16, fill=(19, 28, 40), outline=EDGE, width=1)
        draw.text((right - fps_w / 2, 52), fps_text, font=self._font("monob", 13), fill=TEXT, anchor="mm")
        right -= fps_w + 10

        src_text = f"SOURCE  {source_label.upper()}"
        src_w = float(draw.textlength(src_text, font=self._font("demi", 11))) + 26
        draw.rounded_rectangle((right - src_w, 36, right, 68), radius=16, fill=(18, 26, 38), outline=EDGE, width=1)
        draw.text((right - src_w / 2, 52), src_text, font=self._font("demi", 11), fill=SOFT, anchor="mm")
        right -= src_w + 10

        status_text = f"{status}"
        status_w = float(draw.textlength(status_text, font=self._font("monob", 13))) + 43
        bg = mix(PANEL, color, 0.15)
        draw.rounded_rectangle((right - status_w, 35, right, 69), radius=17, fill=bg, outline=mix(PANEL, color, 0.42), width=1)
        cx = right - status_w + 16
        draw.ellipse((cx - 4, 48, cx + 4, 56), fill=color)
        draw.text((cx + 12, 52), status_text, font=self._font("monob", 13), fill=color, anchor="lm")

    # ---------------------------------------------------------------- match panel
    def _draw_match_panel(self, img: Image.Image, draw: ImageDraw.ImageDraw, snap: Snapshot,
                          *, paused: bool, ended: bool) -> None:
        x, y, w, h = 24, 98, 804, 542
        self._panel(draw, (x, y, x + w, y + h))
        self._section_header(
            draw, x + 24, y + 20, "01", "TRACKED CORRESPONDENCES",
            "Keyframe to live frame: ORB matches checked against L.E.P.A.U.T.E.'s SE(3) pose",
        )
        ratio = (snap.inliers / snap.total_matches) if snap.total_matches else 0.0
        chip_color = GREEN if ratio >= 0.55 else (AMBER if snap.total_matches else MUTED)
        chip_text = f"{snap.inliers} / {snap.total_matches} INLIERS" if snap.total_matches else "WAITING FOR MATCHES"
        cw = float(draw.textlength(chip_text, font=self._font("monob", 11))) + 24
        draw.rounded_rectangle((x + w - 24 - cw, y + 23, x + w - 24, y + 48), radius=13,
                               fill=mix(PANEL, chip_color, 0.14), outline=mix(PANEL, chip_color, 0.38), width=1)
        draw.text((x + w - 24 - cw / 2, y + 35.5), chip_text, font=self._font("monob", 11),
                  fill=chip_color, anchor="mm")

        img_w, img_h, gap = 360, 270, 36
        left_x = x + (w - (2 * img_w + gap)) // 2
        right_x = left_x + img_w + gap
        img_y = y + 94

        # Frame labels.
        f_demi = self._font("demi", 11)
        f_mono = self._font("mono", 11)
        draw.ellipse((left_x, img_y - 23, left_x + 6, img_y - 17), fill=CYAN)
        _tracked(draw, (left_x + 13, img_y - 28), "KEYFRAME", f_demi, SOFT, spacing=1.1)
        draw.text((left_x + 92, img_y - 28), f"{snap.keyframe_index:04d}", font=f_mono, fill=MUTED, anchor="la")
        draw.ellipse((right_x, img_y - 23, right_x + 6, img_y - 17), fill=GREEN)
        _tracked(draw, (right_x + 13, img_y - 28), "LIVE FRAME", f_demi, SOFT, spacing=1.1)
        draw.text((right_x + 104, img_y - 28), f"{snap.frame_index:04d}", font=f_mono, fill=MUTED, anchor="la")

        # Crisp, rounded frame thumbnails.
        for source, px in ((snap.keyframe_bgr, left_x), (snap.current_bgr, right_x)):
            rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            tile = Image.fromarray(rgb, "RGB").resize((img_w, img_h), _T).convert("RGBA")
            img.paste(tile, (px, img_y), _rounded_mask(img_w, img_h, 12))
            draw.rounded_rectangle((px, img_y, px + img_w - 1, img_y + img_h - 1), radius=12,
                                   outline=(41, 58, 77), width=1)

        # Correspondence overlay.  Draw it in a local RGBA crop so lines get
        # real alpha without rebuilding an RGBA full-screen image.
        stage_w = right_x + img_w - left_x
        stage_h = img_h
        stage = img.crop((left_x, img_y, left_x + stage_w, img_y + stage_h)).convert("RGBA")
        overlay = Image.new("RGBA", (stage_w, stage_h), (0, 0, 0, 0))
        od = CachedDraw(overlay)
        sx = img_w / float(snap.current_bgr.shape[1])
        sy = img_h / float(snap.current_bgr.shape[0])
        draw_gap = right_x - left_x

        # Outliers first, inliers last so the bright correspondences stay on top.
        for line in sorted(snap.lines, key=lambda item: item.inlier):
            p1 = (line.key[0] * sx, line.key[1] * sy)
            p2 = (draw_gap + line.current[0] * sx, line.current[1] * sy)
            if line.inlier:
                od.line((p1[0], p1[1], p2[0], p2[1]), fill=line.color + (185,), width=2)
            else:
                od.line((p1[0], p1[1], p2[0], p2[1]), fill=(114, 136, 162, 58), width=1)
        for line in snap.lines:
            if not line.inlier:
                continue
            p1 = (line.key[0] * sx, line.key[1] * sy)
            p2 = (draw_gap + line.current[0] * sx, line.current[1] * sy)
            for px, py in (p1, p2):
                od.ellipse((px - 3.3, py - 3.3, px + 3.3, py + 3.3), fill=(6, 11, 18, 235))
                od.ellipse((px - 2.0, py - 2.0, px + 2.0, py + 2.0), fill=line.color + (255,))
        overlay.putalpha(Image.composite(overlay.getchannel("A"), Image.new("L", overlay.size, 0),
                                         _rounded_mask(stage_w, stage_h, 12)))
        stage = Image.alpha_composite(stage, overlay).convert("RGB")
        img.paste(stage, (left_x, img_y))

        # Status messages sit above the images, not in a separate log.
        banner = None
        banner_color = SOFT
        if paused:
            banner, banner_color = "PAUSED  /  PRESS SPACE TO RESUME", AMBER
        elif ended:
            banner, banner_color = "END OF INPUT  /  PRESS R TO RESTART", AMBER
        elif snap.status == "LOST":
            banner, banner_color = "TRACKER LOST  /  HOLDING THE LAST GOOD POSE", RED
        elif snap.status == "REACQUIRING":
            banner, banner_color = "REACQUIRING  /  STARTING A FRESH ANCHOR", AMBER
        elif snap.status == "ACQUIRING" or not snap.lines:
            banner, banner_color = "ACQUIRING GEOMETRY FROM THE LIVE FEED", CYAN
        if banner:
            bw = float(draw.textlength(banner, font=self._font("monob", 11))) + 30
            cx = left_x + stage_w / 2.0
            cy = img_y + img_h / 2.0
            draw.rounded_rectangle((cx - bw / 2, cy - 19, cx + bw / 2, cy + 19), radius=19,
                                   fill=(8, 13, 21), outline=mix(PANEL, banner_color, 0.5), width=1)
            draw.text((cx, cy), banner, font=self._font("monob", 11), fill=banner_color, anchor="mm")

        # Depth key: same ramp as the match lines and 3D points.
        key_y = img_y + img_h + 22
        bar_w = 144
        for i in range(bar_w):
            t = i / float(bar_w - 1)
            draw.line((left_x + i, key_y, left_x + i, key_y + 7), fill=depth_color(t))
        draw.rounded_rectangle((left_x - 1, key_y - 1, left_x + bar_w, key_y + 8), radius=4,
                               outline=(47, 66, 86), width=1)
        draw.text((left_x, key_y + 15), "NEAR", font=self._font("demi", 10), fill=MUTED, anchor="la")
        draw.text((left_x + bar_w, key_y + 15), "FAR", font=self._font("demi", 10), fill=MUTED, anchor="ra")
        draw.text((left_x + bar_w + 16, key_y + 15), "COLOUR = TRIANGULATED DEPTH", font=self._font("demi", 10),
                  fill=MUTED, anchor="la")
        err_text = "INLIER WHEN REPROJECTION ERROR < 2.4 px"
        draw.text((x + w - 24, key_y + 15), err_text, font=self._font("demi", 10), fill=MUTED, anchor="ra")

        # Three compact numeric readouts make the image panel self-explanatory.
        stat_y = y + h - 66
        draw.line((x + 24, stat_y - 14, x + w - 24, stat_y - 14), fill=EDGE_SOFT, width=1)
        stats = [
            ("DESCRIPTOR MATCHES", f"{snap.total_matches}"),
            ("GEOMETRIC INLIERS", f"{snap.inliers}"),
            ("MEDIAN INLIER DEPTH", f"{snap.median_depth:.2f} m" if snap.median_depth > 0 else "--"),
        ]
        col_x = [x + 24, x + 283, x + 512]
        for i, (label, value) in enumerate(stats):
            if i:
                draw.line((col_x[i] - 24, stat_y - 1, col_x[i] - 24, stat_y + 39), fill=EDGE_SOFT, width=1)
            _tracked(draw, (col_x[i], stat_y), label, self._font("demi", 10), MUTED, spacing=0.9)
            draw.text((col_x[i], stat_y + 16), value, font=self._font("display", 24),
                      fill=GREEN if i == 1 and snap.inliers else TEXT, anchor="la")

    # ------------------------------------------------------------------- 3D view
    def _draw_3d_panel(self, img: Image.Image, draw: ImageDraw.ImageDraw, snap: Snapshot,
                       *, paused: bool, ended: bool) -> None:
        x, y, w, h = 848, 98, 728, 542
        self._panel(draw, (x, y, x + w, y + h))
        self._section_header(
            draw, x + 24, y + 20, "02", "3D RECONSTRUCTION",
            "World-frame landmarks triangulated from the pose the tracker just estimated",
        )
        view_text = f"YAW {math.degrees(self.yaw) % 360:03.0f}°   ZOOM {self.zoom:.2f}x"
        draw.text((x + w - 24, y + 35), view_text, font=self._font("monob", 11), fill=MUTED, anchor="ra")

        bx, by, bw, bh = x + 18, y + 72, w - 36, 392
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), radius=12, fill=PANEL_INNER, outline=EDGE_SOFT, width=1)

        # ----- camera-space geometry -------------------------------------
        S = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        camera_display = (S @ snap.camera_pose)[:3, 3]
        landmarks = np.asarray([lm.xyz for lm in snap.landmarks], dtype=np.float64)
        if len(landmarks):
            lm_disp = landmarks * np.array([1.0, -1.0, 1.0])
            if len(landmarks) >= 12:
                cloud_centre = np.median(lm_disp, axis=0)
            else:
                cloud_centre = camera_display + (S @ snap.camera_pose)[:3, 2] * 1.2
            desired_target = 0.36 * camera_display + 0.64 * cloud_centre
            if self._target is None:
                self._target = desired_target.copy()
            else:
                self._target = 0.90 * self._target + 0.10 * desired_target
            target = self._target
            dists = np.linalg.norm(lm_disp - target, axis=1)
            if len(dists) >= 12:
                desired = float(np.percentile(dists, 74)) + 0.55
            else:
                desired = float(np.percentile(dists, 92)) + 0.8 if len(dists) else 4.6
            desired = float(np.clip(desired, 2.0, 16.0)) / max(self.zoom, 0.25)
            if not self._radius_ready:
                self.radius, self._radius_ready = desired, True
            else:
                self.radius = 0.88 * self.radius + 0.12 * desired
        else:
            lm_disp = np.zeros((0, 3), dtype=np.float64)
            target = camera_display
            self.radius = 4.6 / max(self.zoom, 0.25)

        eye = target + self.radius * np.array([
            math.sin(self.yaw) * math.cos(self.pitch),
            math.sin(self.pitch),
            math.cos(self.yaw) * math.cos(self.pitch),
        ])
        forward = target - eye
        forward /= max(np.linalg.norm(forward), 1e-9)
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, forward)
        cx, cy = bw / 2.0, bh / 2.0 + 5.0
        fov_y = math.radians(47.0)
        focal = (bh / 2.0) / math.tan(fov_y / 2.0)

        def project(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            rel = pts - eye
            dx = rel @ right
            dy = rel @ up
            dz = rel @ forward
            safe = np.where(np.abs(dz) < 1e-6, 1e-6, dz)
            px = cx + focal * dx / safe
            py = cy - focal * dy / safe
            return np.column_stack((px, py)), dz

        overlay = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        od = CachedDraw(overlay)

        # Ground grid: a readable world reference even when there is no floor
        # in the reconstructed cloud.  It is intentionally subtle.
        floor_y = target[1] - 0.7
        if len(lm_disp) >= 12:
            floor_y = min(floor_y, float(np.percentile(lm_disp[:, 1], 5)) - 0.08)
        grid_extent, step = 5.0, 1.0
        center_x, center_z = float(round(target[0])), float(round(target[2]))
        for k in range(-5, 6):
            # Lines parallel to X.
            z = center_z + k * step
            xs = np.array([center_x - grid_extent, center_x + grid_extent])
            pts = np.column_stack((xs, np.full(2, floor_y), np.full(2, z)))
            pix, dz = project(pts)
            if np.all(dz > 0.08):
                od.line((pix[0, 0], pix[0, 1], pix[1, 0], pix[1, 1]), fill=(42, 58, 77, 70), width=1)
            # Lines parallel to Z.
            gx = center_x + k * step
            zs = np.array([center_z - grid_extent, center_z + grid_extent])
            pts = np.column_stack((np.full(2, gx), np.full(2, floor_y), zs))
            pix, dz = project(pts)
            if np.all(dz > 0.08):
                od.line((pix[0, 0], pix[0, 1], pix[1, 0], pix[1, 1]), fill=(42, 58, 77, 70), width=1)

        # Landmarks, far-to-near, with the same depth colour as the line view.
        if len(lm_disp):
            pix, dz = project(lm_disp)
            order = np.argsort(-dz)
            for idx in order:
                if dz[idx] <= 0.08:
                    continue
                px, py = float(pix[idx, 0]), float(pix[idx, 1])
                if px < -8 or px > bw + 8 or py < -8 or py > bh + 8:
                    continue
                radius = 2.0 if dz[idx] > self.radius * 1.15 else 2.8
                alpha = int(np.clip(110 + 135 * (1.0 - dz[idx] / (self.radius * 1.9 + 1e-6)), 90, 238))
                color = snap.landmarks[int(idx)].color
                od.ellipse((px - radius, py - radius, px + radius, py + radius), fill=color + (alpha,))

        # Camera trajectory.
        path = np.asarray(snap.path, dtype=np.float64)
        if len(path) >= 2:
            pd = path * np.array([1.0, -1.0, 1.0])
            pp, pz = project(pd)
            n = len(pp)
            for i in range(1, n):
                if pz[i - 1] <= 0.06 or pz[i] <= 0.06:
                    continue
                f = i / float(n - 1)
                col = mix((36, 100, 156), (110, 237, 255), 0.25 + 0.75 * f)
                width = 2 if f < 0.72 else 3
                od.line((pp[i - 1, 0], pp[i - 1, 1], pp[i, 0], pp[i, 1]),
                        fill=col + (175 + int(65 * f),), width=width)
            # Start marker.
            if pz[0] > 0.06:
                sx, sy = float(pp[0, 0]), float(pp[0, 1])
                od.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), outline=GREEN + (235,), width=2)
                od.ellipse((sx - 2, sy - 2, sx + 2, sy + 2), fill=GREEN + (240,))

        # Current camera frustum.  It sits at the live pose in the same world
        # as the landmarks, so translation and rotation are visually obvious.
        T_disp = S @ snap.camera_pose
        R_cam, t_cam = T_disp[:3, :3], T_disp[:3, 3]
        z_near = 0.20
        hw = z_near * (snap.current_bgr.shape[1] * 0.5 / self._fx_for(snap))
        hh = z_near * (snap.current_bgr.shape[0] * 0.5 / self._fx_for(snap))
        corners_local = np.array([
            [-hw, -hh, z_near], [hw, -hh, z_near], [hw, hh, z_near], [-hw, hh, z_near]
        ])
        corners_world = (R_cam @ corners_local.T).T + t_cam
        frustum_pix, frustum_z = project(np.vstack([t_cam, corners_world]))
        origin_pix = frustum_pix[0]
        c_pix = frustum_pix[1:]
        if np.all(frustum_z > 0.05):
            for i in range(4):
                j = (i + 1) % 4
                od.line((origin_pix[0], origin_pix[1], c_pix[i, 0], c_pix[i, 1]),
                        fill=(112, 239, 255, 235), width=2)
                od.line((c_pix[i, 0], c_pix[i, 1], c_pix[j, 0], c_pix[j, 1]),
                        fill=(112, 239, 255, 235), width=2)
        # Camera origin marker.
        ox, oy = float(origin_pix[0]), float(origin_pix[1])
        od.ellipse((ox - 5, oy - 5, ox + 5, oy + 5), fill=(9, 20, 29, 255), outline=CYAN + (255,), width=2)
        od.ellipse((ox - 1.8, oy - 1.8, ox + 1.8, oy + 1.8), fill=CYAN + (255,))

        # Small orientation gizmo, bottom-left.
        gx, gy = 46.0, bh - 40.0
        for vec, label, col in (
            (np.array([1.0, 0.0, 0.0]), "X", (255, 124, 132)),
            (np.array([0.0, 1.0, 0.0]), "Y", (129, 242, 170)),
            (np.array([0.0, 0.0, 1.0]), "Z", (102, 206, 255)),
        ):
            dx, dy = float(vec @ right), float(vec @ up)
            ex, ey = gx + dx * 22.0, gy - dy * 22.0
            od.line((gx, gy, ex, ey), fill=col + (210,), width=2)
            od.text((ex + dx * 4.0, ey - dy * 4.0), label, font=self._font("monob", 10),
                    fill=col + (235,), anchor="mm")
        od.ellipse((gx - 2.5, gy - 2.5, gx + 2.5, gy + 2.5), fill=(190, 205, 220, 230))
        od.text((bw - 12, bh - 12), "DRAG TO ORBIT  /  SCROLL TO ZOOM", font=self._font("demi", 10),
                fill=MUTED + (210,), anchor="rb")

        # Clip all 3D artwork to the rounded viewport, then paste it in one go.
        overlay.putalpha(Image.composite(overlay.getchannel("A"), Image.new("L", overlay.size, 0),
                                         _rounded_mask(bw, bh, 12)))
        viewport = img.crop((bx, by, bx + bw, by + bh)).convert("RGBA")
        img.paste(Image.alpha_composite(viewport, overlay).convert("RGB"), (bx, by))
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), radius=12, outline=EDGE_SOFT, width=1)

        # View badges.
        orbit_text = "AUTO ORBIT" if self.auto_orbit else "MANUAL VIEW"
        orbit_col = GREEN if self.auto_orbit else SOFT
        self._pill(draw, bx + 12, by + 12, orbit_text, font=self._font("monob", 10),
                   fg=orbit_col, bg=mix(PANEL_INNER, orbit_col, 0.12), dot=orbit_col,
                   pad_x=10, height=26, outline=mix(PANEL_INNER, orbit_col, 0.32))
        if paused:
            self._pill(draw, bx + bw - 104, by + 12, "PAUSED", font=self._font("monob", 10),
                       fg=AMBER, bg=mix(PANEL_INNER, AMBER, 0.13), pad_x=10, height=26,
                       outline=mix(PANEL_INNER, AMBER, 0.36))
        elif snap.status in ("LOST", "REACQUIRING"):
            txt = "LOST" if snap.status == "LOST" else "REACQUIRING"
            pw = float(draw.textlength(txt, font=self._font("monob", 10))) + 20
            self._pill(draw, bx + bw - pw - 12, by + 12, txt, font=self._font("monob", 10),
                       fg=RED if snap.status == "LOST" else AMBER,
                       bg=mix(PANEL_INNER, RED if snap.status == "LOST" else AMBER, 0.13),
                       pad_x=10, height=26,
                       outline=mix(PANEL_INNER, RED if snap.status == "LOST" else AMBER, 0.36))

        # Footer statistics under the 3D viewport.
        fy = y + 482
        stat_x = [x + 24, x + 246, x + 470]
        values = [
            ("LANDMARKS", f"{len(snap.landmarks):,}"),
            ("MEDIAN DEPTH", f"{snap.median_depth:.2f} m" if snap.median_depth > 0 else "--"),
            ("PATH LENGTH", f"{snap.path_length:.2f} m"),
        ]
        for i, (label, value) in enumerate(values):
            _tracked(draw, (stat_x[i], fy), label, self._font("demi", 10), MUTED, spacing=0.95)
            draw.text((stat_x[i], fy + 17), value, font=self._font("display", 27),
                      fill=CYAN if i == 0 else TEXT, anchor="la")

    @staticmethod
    def _fx_for(snap: Snapshot) -> float:
        # The visualisation feed is always 4:3; the tracker's nominal horizontal
        # FOV is 65.8 degrees, i.e. fx = 0.78 * width.  Kept local so the camera
        # frustum is independent of the scene generator.
        return 0.78 * snap.current_bgr.shape[1]

    # -------------------------------------------------------------- bottom cards
    def _draw_cards(self, draw: ImageDraw.ImageDraw, snap: Snapshot, *, paused: bool, ended: bool) -> None:
        y, h = 660, 250
        # 1) Track-quality card.
        x, w = 24, 262
        self._panel(draw, (x, y, x + w, y + h))
        _tracked(draw, (x + 22, y + 20), "TRACK QUALITY", self._font("demi", 10), MUTED, spacing=1.2)
        ratio = snap.inliers / snap.total_matches if snap.total_matches else 0.0
        if paused or ended:
            label, col = ("PAUSED" if paused else "ENDED"), MUTED
        elif snap.aligned and snap.status == "TRACKING":
            label, col = "POSE LOCKED", GREEN
        elif snap.status == "ACQUIRING":
            label, col = "ACQUIRING", CYAN
        else:
            label, col = snap.status, RED if snap.status == "LOST" else AMBER
        chip_font = self._font("monob", 9)
        chip_w = float(draw.textlength(label, font=chip_font)) + 18 + 16
        self._pill(draw, x + w - 18 - chip_w, y + 12, label, font=chip_font, fg=col,
                   bg=mix(PANEL, col, 0.12), dot=col, pad_x=9, height=23,
                   outline=mix(PANEL, col, 0.32))
        draw.text((x + 22, y + 50), f"{ratio * 100:.0f}%", font=self._font("display", 59), fill=TEXT, anchor="la")
        draw.text((x + 166, y + 82), "INLIER", font=self._font("demi", 11), fill=MUTED, anchor="la")
        draw.text((x + 166, y + 99), "RATIO", font=self._font("demi", 11), fill=MUTED, anchor="la")
        bar_x, bar_y, bar_w = x + 22, y + 140, w - 44
        draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + 8), radius=4, fill=(25, 37, 51))
        fill_w = max(7.0, bar_w * ratio) if ratio > 0 else 0
        if fill_w:
            draw.rounded_rectangle((bar_x, bar_y, bar_x + fill_w, bar_y + 8), radius=4, fill=col if not paused else AMBER)
        draw.text((bar_x, bar_y + 18), f"{snap.inliers} of {snap.total_matches} matches fit the pose",
                  font=self._font("body", 11), fill=SOFT, anchor="la")
        score_col = GREEN if snap.score >= 0.08 else (AMBER if snap.aligned else MUTED)
        draw.text((bar_x, bar_y + 44), "ALIGNMENT SCORE", font=self._font("demi", 10), fill=MUTED, anchor="la")
        draw.text((bar_x + bar_w, bar_y + 42), f"{snap.score:.3f}", font=self._font("monob", 14),
                  fill=score_col, anchor="ra")
        _tracked(draw, (bar_x, y + h - 22), "NATIVE C-LM" if self.native_c else "PYTORCH LM", self._font("demi", 9),
                 DIM, spacing=0.9)
        draw.text((bar_x + bar_w, y + h - 22), "DIRECT SE(3)", font=self._font("demi", 9), fill=DIM, anchor="ra")

        # 2) SE(3) live increment card.
        x, w = 302, 486
        self._panel(draw, (x, y, x + w, y + h))
        _tracked(draw, (x + 22, y + 20), "CAMERA MOTION", self._font("demi", 10), MUTED, spacing=1.2)
        draw.text((x + w - 22, y + 20), "PER ACCEPTED FRAME / CAMERA FRAME", font=self._font("demi", 10),
                  fill=DIM, anchor="ra")
        cells = [
            ("dX  (m)", snap.motion_xyz[0]), ("dY  (m)", snap.motion_xyz[1]), ("dZ  (m)", snap.motion_xyz[2]),
            ("ROLL  (deg)", snap.motion_rpy_deg[0]), ("PITCH (deg)", snap.motion_rpy_deg[1]),
            ("YAW  (deg)", snap.motion_rpy_deg[2]),
        ]
        cell_w = (w - 44 - 20) / 3.0
        for i, (label, value) in enumerate(cells):
            col, row = i % 3, i // 3
            cx = x + 22 + col * (cell_w + 10)
            cy = y + 48 + row * 78
            draw.rounded_rectangle((cx, cy, cx + cell_w, cy + 66), radius=10, fill=PANEL_INNER,
                                   outline=EDGE_SOFT, width=1)
            draw.text((cx + 13, cy + 10), label, font=self._font("demi", 10), fill=MUTED, anchor="la")
            value_col = GREEN if label.startswith("dZ") and value > 0.0005 else TEXT
            draw.text((cx + 13, cy + 29), _fmt(value, 3), font=self._font("monob", 20),
                      fill=value_col if snap.aligned else MUTED, anchor="la")
        draw.text((x + 22, y + h - 26), "xi is integrated on SE(3): T_world <- T_world * inv(exp(xi))",
                  font=self._font("body", 10), fill=DIM, anchor="la")

        # 3) Session card.
        x, w = 804, 318
        self._panel(draw, (x, y, x + w, y + h))
        _tracked(draw, (x + 22, y + 20), "SESSION", self._font("demi", 10), MUTED, spacing=1.2)
        session = [
            ("FRAMES", f"{snap.frame_index:04d}"),
            ("LIVE RATE", f"{snap.fps:.1f} fps"),
            ("PATH", f"{snap.path_length:.2f} m"),
            ("LANDMARKS", f"{len(snap.landmarks):,}"),
        ]
        for i, (label, value) in enumerate(session):
            col, row = i % 2, i // 2
            cx = x + 22 + col * 150
            cy = y + 52 + row * 74
            _tracked(draw, (cx, cy), label, self._font("demi", 10), MUTED, spacing=0.9)
            draw.text((cx, cy + 20), value, font=self._font("monob", 22), fill=TEXT, anchor="la")
        draw.line((x + 22, y + 202, x + w - 22, y + 202), fill=EDGE_SOFT, width=1)
        draw.text((x + 22, y + 212), f"INPUT {self.resolution[0]} x {self.resolution[1]}  /  SCALE PRIOR {self.scale_prior:.2f} m",
                  font=self._font("demi", 9), fill=DIM, anchor="la")

        # 4) Inlier-ratio history sparkline.
        x, w = 1138, 438
        self._panel(draw, (x, y, x + w, y + h))
        _tracked(draw, (x + 22, y + 20), "TRACK HISTORY", self._font("demi", 10), MUTED, spacing=1.2)
        draw.text((x + w - 22, y + 20), "INLIER RATIO / LAST 180 FRAMES", font=self._font("demi", 10),
                  fill=DIM, anchor="ra")
        gx, gy, gw, gh = x + 22, y + 52, w - 44, 132
        for level, flip in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)):
            yy = gy + gh - gh * flip
            draw.line((gx, yy, gx + gw, yy), fill=EDGE_SOFT if level != 0.0 else (37, 53, 71), width=1)
            draw.text((gx - 4, yy), f"{int(level * 100)}", font=self._font("monob", 9), fill=DIM, anchor="rm")
        vals = [float(v[1]) for v in snap.history[-180:]]
        if len(vals) >= 2:
            n = len(vals)
            pts = [(gx + gw * i / (n - 1), gy + gh - gh * max(0.0, min(1.0, v))) for i, v in enumerate(vals)]
            poly = [(gx, gy + gh)] + pts + [(gx + gw, gy + gh)]
            # Subtle filled area then a crisp line.
            draw.polygon(poly, fill=(18, 41, 49))
            draw.line(pts, fill=GREEN, width=2)
            lx, ly = pts[-1]
            draw.ellipse((lx - 6, ly - 6, lx + 6, ly + 6), fill=mix(PANEL, GREEN, 0.25))
            draw.ellipse((lx - 3, ly - 3, lx + 3, ly + 3), fill=GREEN)
            draw.text((gx + 8, gy + 10), f"{vals[-1] * 100:.0f}%", font=self._font("monob", 20),
                      fill=GREEN, anchor="la")
        else:
            draw.text((gx + gw / 2, gy + gh / 2), "waiting for the first tracked frames",
                      font=self._font("body", 12), fill=MUTED, anchor="mm")
        draw.text((gx, y + 202), "A drop means fewer correspondences agree with the estimated pose.",
                  font=self._font("body", 11), fill=SOFT, anchor="la")
        draw.text((gx, y + 220), "Every plotted value comes from the live tracker.",
                  font=self._font("body", 11), fill=MUTED, anchor="la")

    # -------------------------------------------------------------------- footer
    def _draw_footer(self, draw: ImageDraw.ImageDraw, *, paused: bool) -> None:
        draw.line((24, 924, DESIGN_W - 24, 924), fill=EDGE_SOFT, width=1)
        items = [
            ("SPACE", "Resume" if paused else "Pause"),
            ("R", "Reset session"),
            ("O", "Auto-orbit"),
            ("S", "Save PNG"),
            ("+ / -", "Zoom 3D"),
            ("Q", "Quit"),
        ]
        x = 24
        y = 943
        for key, label in items:
            key_w = max(34, float(draw.textlength(key, font=self._font("monob", 11))) + 18)
            draw.rounded_rectangle((x, y, x + key_w, y + 27), radius=7, fill=(22, 33, 47),
                                   outline=(44, 62, 83), width=1)
            draw.text((x + key_w / 2, y + 13.5), key, font=self._font("monob", 11), fill=SOFT, anchor="mm")
            x += key_w + 8
            draw.text((x, y + 13.5), label, font=self._font("body", 11), fill=MUTED, anchor="lm")
            x += float(draw.textlength(label, font=self._font("body", 11))) + 24
        draw.text((DESIGN_W - 24, y + 13.5), "NO VIDEO FILE WRITTEN  /  OPENCV HIGHGUI  /  L.E.P.A.U.T.E. CORE",
                  font=self._font("demi", 9), fill=DIM, anchor="rm")

    # --------------------------------------------------------------------- toast
    def _draw_toast(self, img: Image.Image, text: str) -> None:
        draw = CachedDraw(img)
        font = self._font("monob", 11)
        w = float(draw.textlength(text, font=font)) + 38
        x, y = (DESIGN_W - w) / 2.0, 607
        draw.rounded_rectangle((x, y, x + w, y + 36), radius=18, fill=(8, 14, 23),
                               outline=mix(PANEL, CYAN, 0.55), width=1)
        draw.text((DESIGN_W / 2, y + 18), text, font=font, fill=CYAN, anchor="mm")
