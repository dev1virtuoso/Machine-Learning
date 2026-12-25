"""Colour and numeric helpers shared by the live visualisation."""

from __future__ import annotations

from typing import Tuple

RGB = Tuple[int, int, int]

# A compact, colour-blind-friendly-enough depth ramp: cyan → mint → lime →
# amber → pink.  Keeping it in one place makes the match lines and the 3D
# point cloud use exactly the same depth encoding.
_DEPTH_STOPS: Tuple[RGB, ...] = (
    (70, 232, 255),
    (83, 242, 184),
    (216, 242, 108),
    (255, 190, 99),
    (255, 96, 188),
)


def depth_color(t: float) -> RGB:
    """Map normalised depth ``t`` in [0, 1] to an RGB colour."""
    t = float(max(0.0, min(1.0, t)))
    scaled = t * (len(_DEPTH_STOPS) - 1)
    i = min(int(scaled), len(_DEPTH_STOPS) - 2)
    f = scaled - i
    a, b = _DEPTH_STOPS[i], _DEPTH_STOPS[i + 1]
    return (
        int(round(a[0] + (b[0] - a[0]) * f)),
        int(round(a[1] + (b[1] - a[1]) * f)),
        int(round(a[2] + (b[2] - a[2]) * f)),
    )


def mix(a: RGB, b: RGB, f: float) -> RGB:
    """Linear blend of two RGB colours."""
    f = float(max(0.0, min(1.0, f)))
    return tuple(int(round(a[i] + (b[i] - a[i]) * f)) for i in range(3))  # type: ignore[return-value]
