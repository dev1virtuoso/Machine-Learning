"""The two morphologies used in the paper's experiments.

``S6`` -- a 6-DoF tabletop arm (source embodiment, used for pre-training).
``T7`` -- a 7-DoF redundant arm with longer links and a different base height
          (target embodiment, used for adaptation).

The two arms differ in kinematic structure *and* appearance, so adaptation has
to bridge both a geometric gap (the subject of the theory) and a small visual
domain gap.  Both arms are described with the same :class:`SerialArm` type.
"""

from __future__ import annotations

import numpy as np

from .kinematics import SerialArm

__all__ = ["make_arm", "S6", "T7", "EMBODIMENTS", "DOWN_ROTATION", "OPENARM_NAMES"]

#: The canonical goal orientation: tool +z pointing at world -z (straight down).
DOWN_ROTATION = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
)


def _deg(x: float) -> float:
    return float(np.deg2rad(x))


def _make(
    name: str,
    axes: list[tuple[float, float, float]],
    origins: list[tuple[float, float, float]],
    home_deg: list[float],
    tool: tuple[float, float, float],
    base: tuple[float, float, float] = (0.0, 0.0, 0.0),
    limit_deg: float = 170.0,
    damping: float = 0.05,
) -> SerialArm:
    n = len(home_deg)
    lower = np.full(n, _deg(-limit_deg))
    upper = np.full(n, _deg(limit_deg))
    return SerialArm(
        name=name,
        axes=np.asarray(axes, dtype=np.float64),
        origins=np.asarray(origins, dtype=np.float64),
        home=np.deg2rad(np.asarray(home_deg, dtype=np.float64)),
        lower=lower,
        upper=upper,
        tool=np.asarray(tool, dtype=np.float64),
        base=np.asarray(base, dtype=np.float64),
        damping=damping,
    )


S6 = _make(
    name="S6",
    axes=[(0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)],
    origins=[(0, 0, 0), (0, 0, 0.22), (0, 0, 0.32), (0, 0, 0.26), (0, 0, 0), (0, 0, 0)],
    home_deg=[0, 45, 90, 45, 0, 0],
    tool=(0, 0, 0.10),
)

T7 = _make(
    name="T7",
    axes=[(0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)],
    origins=[
        (0, 0, 0),
        (0, 0, 0.26),
        (0, 0, 0.26),
        (0, 0, 0.24),
        (0, 0, 0.20),
        (0, 0, 0),
        (0, 0, 0),
    ],
    home_deg=[0, 60, 40, 70, 10, 0, 0],
    tool=(0, 0, 0.09),
    base=(0.0, 0.0, 0.05),
)

EMBODIMENTS: dict[str, SerialArm] = {"S6": S6, "T7": T7}

#: Names that select the MuJoCo OpenArm v2 digital twin.  ``OPENARM`` is the
#: right arm; ``OPENARM_LEFT`` / ``OPENARM_RIGHT`` select a side explicitly.
OPENARM_NAMES = ("OPENARM", "OPENARM_RIGHT", "OPENARM_LEFT")


def make_arm(name: str, openarm_cfg=None):
    """Look up an embodiment by name.

    The analytic arms (``S6``, ``T7``) return a :class:`SerialArm`.  Names in
    :data:`OPENARM_NAMES` return an :class:`~lowrank_vla.sim.openarm.OpenArmModel`
    loaded from the official MuJoCo description files (optional dependency).
    """
    key = name.upper()
    if key in OPENARM_NAMES:
        from dataclasses import replace

        from ..config import OpenArmCfg
        from .openarm import OpenArmModel

        cfg = openarm_cfg or OpenArmCfg()
        side = "left" if "LEFT" in key else "right"
        cfg = replace(cfg, arm_side=side)
        return OpenArmModel(cfg)
    if key not in EMBODIMENTS:
        raise KeyError(
            f"unknown embodiment {name!r}; expected one of "
            f"{sorted(EMBODIMENTS) + list(OPENARM_NAMES)}"
        )
    return EMBODIMENTS[key]
