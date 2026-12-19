"""Presentation layer for the live demo.

Both outputs -- the on-screen window and a recorded ``.gif``/``.png`` -- consume
the *same* composited :class:`PIL.Image`: the MuJoCo camera view plus a HUD
panel.  Keeping one rendering path means the recording is exactly what the
audience saw, and it lets the demo be verified headlessly (no display needed).

Layout (960x560)::

    +---------------------------+-------------------------+
    |                           |  title / status         |
    |   cam_side  560x560       |  force readouts + bars  |
    |   (the encoder's eye)     |  onset probability      |
    |   [model input inset]     |  force-vs-time chart    |
    |                           |  training progress      |
    |                           |  live score / footer    |
    +---------------------------+-------------------------+
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE = 560
PANEL = 400
WIDTH = SCENE + PANEL
HEIGHT = SCENE

BG = (14, 16, 22)
PANEL_BG = (23, 26, 35)
PANEL_LINE = (38, 43, 56)
GRID = (33, 37, 48)
FG = (232, 236, 245)
DIM = (128, 137, 156)
ACCENT = (53, 208, 186)      # measured
ORANGE = (255, 163, 77)      # model prediction
WHITE = (245, 247, 250)
RED = (255, 107, 107)
BLUE = (110, 168, 254)

X0 = SCENE + 18
X1 = WIDTH - 18
CX = X0

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _font(size: int, bold: bool = False):
    names = []
    if bold:
        names += ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf"]
    names += list(_FONT_CANDIDATES)
    for path in names:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


@dataclass
class Hud:
    """Everything the panel displays for one frame."""

    mode: str = "trained"
    variant: str = "pdl_full"
    device: str = "cpu"
    episode: int = 0
    template: int = -1
    phase: str = ""
    force_target: float = 0.0
    force_measured: float = 0.0
    force_pred: float = float("nan")
    onset_prob: float = float("nan")
    projection: float = float("nan")
    epoch: int = -1
    n_epochs: int = 0
    loss: float = float("nan")
    del_loss: float = float("nan")
    val_r2: float = float("nan")
    calib_r2: float = float("nan")
    train_state: str = "idle"
    score_r2: float = float("nan")
    score_mae: float = float("nan")
    onset_acc: float = float("nan")
    fps: float = 0.0
    speed: float = 1.0
    paused: bool = False
    note: str = ""
    history: deque = field(default_factory=lambda: deque(maxlen=600))
    time_window: float = 14.0


class HudCanvas:
    """Renders the scene + HUD panel into one RGB :class:`PIL.Image`."""

    def __init__(self):
        self.f = {
            "title": _font(21, True),
            "sub": _font(11),
            "cap": _font(10),
            "label": _font(11),
            "value": _font(19, True),
            "small": _font(11),
            "smallb": _font(11, True),
            "mono": _font(12),
            "tiny": _font(10),
        }

    # -- public -------------------------------------------------------------
    def render(self, scene: np.ndarray, model_inset: np.ndarray | None, hud: Hud) -> Image.Image:
        img = Image.new("RGB", (WIDTH, HEIGHT), BG)
        scene_img = Image.fromarray(np.ascontiguousarray(scene)).convert("RGB")
        if scene_img.size != (SCENE, SCENE):
            scene_img = scene_img.resize((SCENE, SCENE), Image.BILINEAR)
        img.paste(scene_img, (0, 0))
        draw = ImageDraw.Draw(img, "RGBA")

        # frame around the camera view
        draw.rectangle([0, 0, SCENE - 1, HEIGHT - 1], outline=PANEL_LINE, width=1)
        self._inset(draw, img, model_inset)

        draw.rectangle([SCENE, 0, WIDTH - 1, HEIGHT - 1], fill=PANEL_BG)
        draw.line([SCENE, 0, SCENE, HEIGHT], fill=PANEL_LINE, width=1)

        y = 16
        y = self._header(draw, hud, y)
        y = self._force_block(draw, hud, y + 6)
        y = self._chart(draw, hud, y + 8)
        y = self._training(draw, hud, y + 8)
        self._footer(draw, hud, y + 8)
        return img

    # -- pieces -------------------------------------------------------------
    def _inset(self, draw, img: Image.Image, model_inset: np.ndarray | None) -> None:
        """Picture-in-picture of the exact 128x128 frame the encoder receives."""
        if model_inset is None:
            return
        size = 136
        thumb = Image.fromarray(np.ascontiguousarray(model_inset)).convert("RGB")
        thumb = thumb.resize((size, size), Image.NEAREST)
        x, y = 12, 12
        draw.rectangle([x - 5, y - 5, x + size + 5, y + size + 24], fill=(10, 12, 16, 205))
        img.paste(thumb, (x, y))
        draw.rectangle([x, y, x + size, y + size], outline=(70, 78, 96), width=1)
        draw.text((x, y + size + 4), "MODEL INPUT  128x128", font=self.f["cap"], fill=DIM)

    def _header(self, draw, hud: Hud, y: int) -> int:
        draw.text((CX, y), "PDL  ·  OpenArm", font=self.f["title"], fill=WHITE)
        draw.text((CX, y + 27), "Physical-Dimensional Latent Space  ·  live MuJoCo demo",
                  font=self.f["sub"], fill=DIM)
        y += 46

        # mode badge
        badge = {
            "train": ("TRAINING MODE", (255, 163, 77)),
            "trained": ("TRAINED MODEL", ACCENT),
        }.get(hud.mode, (hud.mode.upper(), BLUE))
        text, colour = badge
        tw = draw.textlength(text, font=self.f["smallb"])
        draw.rounded_rectangle([CX, y, CX + tw + 18, y + 20], radius=5, fill=(colour[0], colour[1], colour[2], 38),
                               outline=(colour[0], colour[1], colour[2], 150), width=1)
        draw.text((CX + 9, y + 4), text, font=self.f["smallb"], fill=colour)
        draw.text((CX + tw + 30, y + 4), f"{hud.variant}", font=self.f["smallb"], fill=FG)
        y += 26
        tpl = "" if hud.template < 0 else f"tpl {hud.template:02d}  ·  "
        draw.text((CX, y), f"{hud.device}  ·  {tpl}episode {hud.episode}  ·  {hud.phase}"
                  f"  ·  {hud.speed:.1f}x", font=self.f["tiny"], fill=DIM)
        y += 18
        draw.line([CX, y, X1, y], fill=PANEL_LINE, width=1)
        return y + 12

    def _force_block(self, draw, hud: Hud, y: int) -> int:
        draw.text((CX, y), "CONTACT FORCE", font=self.f["cap"], fill=DIM)
        draw.text((X1, y), "[N]", font=self.f["cap"], fill=DIM, anchor="ra")
        y += 18

        rows = [
            ("target", hud.force_target, WHITE),
            ("measured (env)", hud.force_measured, ACCENT),
            ("model  F\u0302", hud.force_pred, ORANGE),
        ]
        for label, value, colour in rows:
            draw.text((CX, y + 4), label, font=self.f["label"], fill=DIM)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                text = "\u2014"
            else:
                text = f"{max(value, 0.0):6.1f}"     # contact can dip a hair below 0
            draw.text((X1, y), text, font=self.f["value"], fill=colour, anchor="ra")
            y += 25
        y += 2

        # shared bar: target tick, measured fill, predicted marker
        scale = max(20.0, min(70.0, max(hud.force_target, hud.force_measured,
                                      0.0 if math.isnan(hud.force_pred) else hud.force_pred) * 1.15))
        bar = [CX, y, X1, y + 12]
        draw.rounded_rectangle(bar, radius=3, fill=(31, 35, 46))
        filled = np.clip(hud.force_measured / scale, 0, 1)
        if filled > 0:
            draw.rounded_rectangle([bar[0], bar[1], bar[0] + max(3, int((bar[2] - bar[0]) * filled)), bar[3]],
                                   radius=3, fill=(ACCENT[0], ACCENT[1], ACCENT[2], 210))
        tx = bar[0] + int((bar[2] - bar[0]) * np.clip(hud.force_target / scale, 0, 1))
        draw.line([tx, bar[1] - 3, tx, bar[3] + 3], fill=WHITE, width=2)
        if not math.isnan(hud.force_pred):
            px = bar[0] + int((bar[2] - bar[0]) * np.clip(hud.force_pred / scale, 0, 1))
            draw.polygon([(px, bar[1] - 5), (px - 5, bar[1] - 12), (px + 5, bar[1] - 12)], fill=ORANGE)
        y += 20

        # onset
        prob = hud.onset_prob
        if math.isnan(prob):
            state = "\u2014"
        else:
            state = "CONTACT" if prob >= 0.5 else "no contact"
        col = ACCENT if (not math.isnan(prob) and prob >= 0.5) else DIM
        draw.text((CX, y), "onset", font=self.f["label"], fill=DIM)
        draw.text((CX + 52, y), "\u2014" if math.isnan(prob) else f"p = {prob:.2f}", font=self.f["smallb"], fill=FG)
        draw.text((X1, y), state, font=self.f["smallb"], fill=col, anchor="ra")
        y += 18
        if not math.isnan(hud.projection):
            draw.text((CX, y), f"u\u1d40z = {hud.projection:+.3f}", font=self.f["tiny"], fill=DIM)
        y += 14
        draw.line([CX, y, X1, y], fill=PANEL_LINE, width=1)
        return y + 10

    def _chart(self, draw, hud: Hud, y: int) -> int:
        height = 128
        draw.text((CX, y), "FORCE vs TIME", font=self.f["cap"], fill=DIM)
        draw.text((X1, y), "last 14 s", font=self.f["cap"], fill=DIM, anchor="ra")
        y += 15
        box = [CX, y, X1, y + height]
        draw.rectangle(box, fill=(17, 20, 27), outline=GRID, width=1)

        hist = hud.history
        if len(hist) >= 2:
            t_now = hist[-1][0]
            t0 = t_now - hud.time_window
            rows = [r for r in hist if r[0] >= t0]
            if len(rows) >= 2:
                # vectorised so the panel stays cheap at 20+ fps
                ts = np.fromiter((r[0] for r in rows), dtype=np.float64, count=len(rows))
                measured_v = np.fromiter((r[1] for r in rows), dtype=np.float64, count=len(rows))
                pred_v = np.fromiter((r[2] for r in rows), dtype=np.float64, count=len(rows))
                target_v = np.fromiter((r[3] for r in rows), dtype=np.float64, count=len(rows))
                peak = float(np.nanmax(np.concatenate([measured_v, pred_v, target_v, [12.0]])))
                ymax = min(70.0, peak * 1.2)
                for frac in (0.5, 1.0):
                    gy = box[3] - frac * (box[3] - box[1])
                    draw.line([box[0], gy, box[2], gy], fill=GRID, width=1)
                    # keep the top label inside the plot instead of over the caption
                    draw.text((box[0] + 3, gy + (1 if frac == 1.0 else -11)),
                              f"{ymax * frac:.0f}", font=self.f["tiny"], fill=(70, 78, 94))
                draw.text((box[0] + 3, box[3] - 13), "0", font=self.f["tiny"], fill=(70, 78, 94))

                span = max(hud.time_window, 1e-6)
                xs = box[0] + (ts - t0) / span * (box[2] - box[0])
                ys = box[3] - np.clip(measured_v / max(ymax, 1e-6), 0, 1) * (box[3] - box[1] - 2) - 1
                draw.line(list(zip(xs.tolist(), ys.tolist())), fill=ACCENT, width=2)
                finite = np.isfinite(pred_v)
                if finite.sum() >= 2:
                    yp = box[3] - np.clip(pred_v[finite] / max(ymax, 1e-6), 0, 1) * (box[3] - box[1] - 2) - 1
                    draw.line(list(zip(xs[finite].tolist(), yp.tolist())),
                              fill=(ORANGE[0], ORANGE[1], ORANGE[2], 220), width=2)
                yt = box[3] - np.clip(target_v / max(ymax, 1e-6), 0, 1) * (box[3] - box[1] - 2) - 1
                for i in range(0, len(xs) - 1, 2):
                    draw.line([(xs[i], yt[i]), (xs[i + 1], yt[i + 1])],
                              fill=(150, 160, 180), width=1)
                draw.ellipse([xs[-1] - 2, ys[-1] - 2, xs[-1] + 2, ys[-1] + 2], fill=WHITE)

        draw.text((box[0] + 4, box[1] + 2), "\u2500 measured", font=self.f["tiny"], fill=ACCENT)
        draw.text((box[0] + 62, box[1] + 2), "\u2500 model F\u0302", font=self.f["tiny"], fill=ORANGE)
        return box[3] + 6

    def _training(self, draw, hud: Hud, y: int) -> int:
        draw.line([CX, y, X1, y], fill=PANEL_LINE, width=1)
        y += 9
        draw.text((CX, y), "TRAINING", font=self.f["cap"], fill=DIM)
        state_col = {"done": ACCENT, "failed": RED, "training": ORANGE,
                     "idle": DIM, "starting": BLUE,
                     "pretrained": ACCENT}.get(hud.train_state, DIM)
        label = {"done": "complete", "failed": "failed", "training": "running",
                 "idle": "off", "starting": "starting",
                 "pretrained": "checkpoint loaded"}.get(hud.train_state, hud.train_state)
        text = f"{hud.n_epochs} epochs \u00b7 {label}" if hud.n_epochs > 0 else label
        draw.text((X1, y), text, font=self.f["tiny"], fill=state_col, anchor="ra")
        y += 16

        if hud.n_epochs > 0:
            frac = np.clip((hud.epoch + 1) / hud.n_epochs, 0, 1)
            bar = [CX, y, X1, y + 8]
            draw.rounded_rectangle(bar, radius=3, fill=(31, 35, 46))
            draw.rounded_rectangle([bar[0], bar[1], bar[0] + max(3, int((bar[2] - bar[0]) * frac)), bar[3]],
                                   radius=3, fill=(ORANGE[0], ORANGE[1], ORANGE[2], 200))
            y += 14

        def fmt(value: float, fmt_spec: str = "{:.3f}") -> str:
            return "\u2014" if value is None or math.isnan(value) else fmt_spec.format(value)

        cols = [
            ("epoch", f"{hud.epoch}" if hud.epoch >= 0 else "\u2014"),
            ("loss", fmt(hud.loss, "{:.4f}")),
            ("L_DEL", fmt(hud.del_loss, "{:.3f}")),
            ("R\u00b2 val", fmt(hud.val_r2)),
            ("R\u00b2 in-scene", fmt(hud.calib_r2)),
        ]
        span = (X1 - CX) / len(cols)
        for i, (name, value) in enumerate(cols):
            cx = CX + i * span
            draw.text((cx, y), name, font=self.f["tiny"], fill=DIM)
            draw.text((cx, y + 12), value, font=self.f["smallb"], fill=FG)
        y += 30
        if hud.train_state == "failed" and hud.note:
            draw.text((CX, y), hud.note[:64], font=self.f["tiny"], fill=RED)
            y += 13
        return y

    def _footer(self, draw, hud: Hud, y: int) -> None:
        y = min(y, HEIGHT - 46)
        draw.line([CX, y, X1, y], fill=PANEL_LINE, width=1)
        y += 8
        score = "\u2014" if math.isnan(hud.score_r2) else f"{hud.score_r2:.3f}"
        mae = "\u2014" if math.isnan(hud.score_mae) else f"{hud.score_mae:.1f} N"
        acc = "\u2014" if math.isnan(hud.onset_acc) else f"{hud.onset_acc * 100:.0f}%"
        draw.text((CX, y), "LIVE SCORE", font=self.f["cap"], fill=DIM)
        draw.text((X1, y), f"R\u00b2 {score}   MAE {mae}   onset {acc}",
                  font=self.f["smallb"], fill=FG, anchor="ra")
        y += 18
        hint = "[q] quit   [space] pause   [w] camera" if hud.paused is False else \
               "[q] quit   [space] resume   [w] camera"
        draw.text((CX, y), hint, font=self.f["tiny"], fill=(92, 100, 118))
        fps = "\u2014" if not hud.fps else f"{hud.fps:.0f} fps"
        draw.text((X1, y), fps, font=self.f["tiny"], fill=(92, 100, 118), anchor="ra")


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
class LiveWindow:
    """Tk window showing the composited frame; keyboard driven."""

    def __init__(self, title: str = "PDL on OpenArm - live demo", scale: float = 1.0):
        import tkinter as tk
        from PIL import ImageTk

        self._tk = tk
        self._ImageTk = ImageTk
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#0e1016")
        self.root.resizable(False, False)
        self.scale = float(scale)
        size = (int(WIDTH * self.scale), int(HEIGHT * self.scale))
        self.root.geometry(f"{size[0]}x{size[1]}+40+40")
        self.label = tk.Label(self.root, borderwidth=0, highlightthickness=0, bg="#0e1016")
        self.label.pack(fill="both", expand=True)
        self._photo = None
        self.quit_requested = False
        self.paused = False
        self.view_cycle = 0
        self._started = time.perf_counter()
        self._frames = 0
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        for key in ("q", "Q", "Escape"):
            self.root.bind_all(f"<KeyPress-{key}>", self._on_quit)
        self.root.bind_all("<KeyPress-space>", self._on_pause)
        self.root.bind_all("<KeyPress-w>", self._on_wide)
        self.root.update()

    # -- keys ---------------------------------------------------------------
    def _on_close(self) -> None:
        self.quit_requested = True

    def _on_quit(self, _event=None) -> None:
        self.quit_requested = True

    def _on_pause(self, _event=None) -> None:
        self.paused = not self.paused

    def _on_wide(self, _event=None) -> None:
        self.view_cycle = (self.view_cycle + 1) % 4

    # -- API ----------------------------------------------------------------
    @property
    def should_quit(self) -> bool:
        return self.quit_requested

    def show(self, image: Image.Image) -> None:
        if self.quit_requested:
            return
        if self.scale != 1.0:
            image = image.resize((int(WIDTH * self.scale), int(HEIGHT * self.scale)),
                                 Image.BILINEAR)
        if self._photo is None or (self._photo.width(), self._photo.height()) != image.size:
            self._photo = self._ImageTk.PhotoImage(image)
            self.label.configure(image=self._photo)
        else:
            # Reusing one PhotoImage and pasting is ~35x faster than rebuilding
            # the Tk image every frame, which is what makes 20+ fps possible.
            self._photo.paste(image)
        try:
            self.root.update()
        except self._tk.TclError:
            self.quit_requested = True
        self._frames += 1

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


class SilentView:
    """No window: for ``--headless`` runs, tests and CI."""

    quit_requested = False
    paused = False
    view_cycle = 0

    @property
    def should_quit(self) -> bool:
        return self.quit_requested

    def show(self, image: Image.Image) -> None:
        pass

    def close(self) -> None:
        pass


class Recorder:
    """Collects composited frames into a GIF (or a PNG sequence)."""

    def __init__(self, path: str | Path, fps: float = 12.0, max_frames: int = 900,
                 scale: float = 0.75):
        self.path = Path(path)
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.scale = float(scale)
        #: the session sets this from display_fps / fps so playback is real time
        self.every = 1
        self.frames: list[Image.Image] = []

    def add(self, image: Image.Image) -> None:
        if len(self.frames) >= self.max_frames:
            return
        if self.scale != 1.0:
            image = image.resize((int(WIDTH * self.scale), int(HEIGHT * self.scale)),
                                 Image.BILINEAR)
        self.frames.append(image.convert("RGB"))

    def save(self) -> Path | None:
        if not self.frames:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".gif":
            palette = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in self.frames]
            palette[0].save(self.path, save_all=True, append_images=palette[1:],
                            duration=int(1000 / self.fps), loop=0, optimize=True)
            return self.path
        if self.path.suffix.lower() in (".png", ""):
            out = self.path if self.path.suffix else self.path.with_suffix(".png")
            idx = max(1, len(self.frames) // 6)
            for i in range(0, len(self.frames), idx):
                out.with_name(f"{out.stem}_{i:04d}.png").save(self.frames[i])
            self.frames[-1].save(out)
            return out
        raise ValueError(f"unsupported recording format {self.path.suffix!r} (use .gif or .png)")


class GLWindow:
    """OpenGL window (GLFW + PyOpenGL): one textured quad, GPU blit.

    Tk has to push every pixel through the Tcl interpreter (~30 ms per
    960x560 frame on macOS), which caps the demo at ~10 fps.  Both GLFW and
    PyOpenGL already ship with MuJoCo, so drawing the same composited frame as
    a texture costs ~3 ms and the demo stays smooth.  Falls back to
    :class:`LiveWindow` when no GL context can be created.
    """

    def __init__(self, title: str = "PDL on OpenArm - live demo", scale: float = 1.0):
        import glfw
        from OpenGL import GL

        self._glfw = glfw
        self._GL = GL
        self.scale = float(scale)
        self.size = (int(WIDTH * self.scale), int(HEIGHT * self.scale))
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(self.size[0], self.size[1], title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not create a GLFW window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)

        self.quit_requested = False
        self.paused = False
        self.view_cycle = 0
        glfw.set_key_callback(self.window, self._on_key)

    # -- input --------------------------------------------------------------
    def _on_key(self, _win, key, _scancode, action, _mods) -> None:
        glfw = self._glfw
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            self.quit_requested = True
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_W:
            self.view_cycle = (self.view_cycle + 1) % 4

    @property
    def should_quit(self) -> bool:
        return self.quit_requested or bool(self._glfw.window_should_close(self.window))

    # -- drawing ------------------------------------------------------------
    def draw(self, image: Image.Image) -> None:
        GL = self._GL
        # MuJoCo's offscreen renderer makes its own context current; rebind ours
        # or every draw lands on a framebuffer that is not ours.
        self._glfw.make_context_current(self.window)
        width, height = self._glfw.get_framebuffer_size(self.window)
        if width <= 0 or height <= 0:              # minimised
            return
        if image.size != self.size:
            image = image.resize(self.size, Image.BILINEAR)
        data = image.convert("RGB").tobytes()
        # Viewport is in FRAMEBUFFER pixels, not window points: on a Retina
        # display the framebuffer is 2x, and using self.size would draw the
        # frame into the bottom-left quarter of the window.
        GL.glViewport(0, 0, width, height)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glOrtho(0.0, 1.0, 0.0, 1.0, -1.0, 1.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, image.width, image.height, 0,
                        GL.GL_RGB, GL.GL_UNSIGNED_BYTE, data)
        GL.glBegin(GL.GL_QUADS)
        # v is flipped: PIL row 0 is the top of the image, GL v=0 its bottom
        GL.glTexCoord2f(0.0, 1.0); GL.glVertex2f(0.0, 0.0)
        GL.glTexCoord2f(1.0, 1.0); GL.glVertex2f(1.0, 0.0)
        GL.glTexCoord2f(1.0, 0.0); GL.glVertex2f(1.0, 1.0)
        GL.glTexCoord2f(0.0, 0.0); GL.glVertex2f(0.0, 1.0)
        GL.glEnd()
        self._glfw.swap_buffers(self.window)
        self._glfw.poll_events()

    def show(self, image: Image.Image) -> None:
        if not self.should_quit:
            self.draw(image)

    def read_pixels(self) -> np.ndarray:
        """What is actually on the screen (for tests / screenshots)."""
        GL = self._GL
        GL.glReadBuffer(GL.GL_FRONT)
        width, height = self._glfw.get_framebuffer_size(self.window)
        buf = GL.glReadPixels(0, 0, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        array = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
        return np.ascontiguousarray(array[::-1])

    def close(self) -> None:
        try:
            self._glfw.destroy_window(self.window)
            self._glfw.terminate()
        except Exception:
            pass
