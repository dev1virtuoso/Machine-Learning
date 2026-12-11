"""Target-pose estimation for deployment.

The reference policy consumes a 3-D target-object pose (`model.use_target_pose`).
On a real robot that pose is not given, so the deployment runner can supply it
from a small, calibrated perception front-end. The environment is deliberately
simple: two 4 cm objects on a white sheet, distinguished by colour, viewed from
the fixed Cell ceiling camera. A colour-blob detector is therefore a valid and
inspectable front-end -- not a general perception claim.

The detector works in the *observation crop* (the same cropped frame the policy
sees) and maps the blob centroid back to world coordinates using the crop
rectangle recorded in the bundle manifest. This is exact for the fixed,
top-down Cell camera and is the pixel-to-world calibration that
``docs/DEPLOYMENT.md`` asks the operator to verify.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TargetPoseEstimator", "ColorThresholds", "detect_color_centroid"]

#: RGB thresholds (0-255). The objects are saturated red/blue on a pale sheet.
_COLOR_RULES = {
    "red": lambda r, g, b: (r > 110) & (r > 1.55 * g) & (r > 1.55 * b),
    "blue": lambda r, g, b: (b > 110) & (b > 1.55 * r) & (b > 1.25 * g),
}


@dataclass
class ColorThresholds:
    min_pixels: int = 6


def detect_color_centroid(
    frame: np.ndarray, color: str, min_pixels: int = 6
) -> tuple[float, float, int] | None:
    """Return ``(u, v, n_pixels)`` of the largest blob of ``color`` in the frame.

    Coordinates are normalised to ``[0, 1]`` image coordinates.  Returns
    ``None`` when fewer than ``min_pixels`` match.
    """
    img = np.asarray(frame)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] > 3:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    rule = _COLOR_RULES.get(color.lower())
    if rule is None:
        return None
    r = img[..., 0].astype(np.float32)
    g = img[..., 1].astype(np.float32)
    b = img[..., 2].astype(np.float32)
    mask = rule(r, g, b)
    n = int(mask.sum())
    if n < int(min_pixels):
        return None
    v_idx, u_idx = np.nonzero(mask)
    h, w = mask.shape
    u = float(u_idx.mean() + 0.5) / max(w, 1)
    v = float(v_idx.mean() + 0.5) / max(h, 1)
    return u, v, n


class TargetPoseEstimator:
    """Map a colour-blob centroid in the policy observation to a world pose.

    ``crop_world`` is ``(x0, x1, y0, y1)`` in metres -- the world rectangle that
    the policy's observation covers.  For the OpenArm Cell ceiling camera the
    image right direction is world ``-y`` and image up is world ``+x``; the
    mapping is therefore a fixed affine transform, not a learned model.
    """

    def __init__(
        self,
        crop_world: tuple[float, float, float, float],
        goal_z: float,
        target_color: str = "red",
        image_size: int = 96,
        min_pixels: int = 20,
        pixel_to_world_affine: list[list[float]] | None = None,
    ) -> None:
        self.x0, self.x1, self.y0, self.y1 = (float(v) for v in crop_world)
        self.goal_z = float(goal_z)
        self.target_color = str(target_color).lower()
        self.image_size = int(image_size)
        self.min_pixels = int(min_pixels)
        self.affine = (
            np.asarray(pixel_to_world_affine, dtype=np.float64)
            if pixel_to_world_affine is not None else None
        )

    def pixel_to_world(self, u: float, v: float) -> np.ndarray:
        """Normalised image coordinate -> world ``(x, y)`` on the task plane."""
        if self.affine is not None:
            return np.asarray(self.affine, dtype=np.float64) @ np.array([u, v, 1.0])
        x = self.x1 - v * (self.x1 - self.x0)
        y = self.y1 - u * (self.y1 - self.y0)
        return np.array([x, y], dtype=np.float64)

    def estimate(self, frame: np.ndarray) -> np.ndarray | None:
        """Return the target pose ``(x, y, goal_z)`` or ``None`` if not seen."""
        det = detect_color_centroid(frame, self.target_color, self.min_pixels)
        if det is None:
            return None
        u, v, _ = det
        x, y = self.pixel_to_world(u, v)
        return np.array([x, y, self.goal_z], dtype=np.float64)
