"""Construction of the OpenArm v2 MJCF scene used by the digital twin.

The official ``enactic/openarm_mujoco`` package ships the MJCF, meshes, inertia
tensors, joint ranges, actuator gains and the OpenArm Cell environment.  We do
**not** copy or edit those files: we load the official XML with :class:`MjSpec`
and programmatically add the four things this project needs on top of it:

1. a tool point site at the grasp centre of the end-effector (the official
   control site sits at the EE base link, not between the fingers);
2. two task objects (target + distractor), each with a box and a cylinder geom
   so the language-conditioned shape can change per episode;
3. the official Cell cameras/lighting (kept untouched);
4. optional removal of the Cell wall/roof collision boxes, matching the
   official ``openarm-mujoco-launch`` default.

The resulting model is compiled once and cached in memory.  The original assets
remain the single source of truth and are pinned by the ``openarm-mujoco``
dependency version.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...config import OpenArmCfg

__all__ = [
    "OpenArmSpecOptions",
    "resolve_xml",
    "build_spec",
    "TASK_SURFACE_Z",
    "TASK_OBJECT_HALF_HEIGHT",
    "WALL_GEOMS",
    "COLORS",
]

#: Top of the white sheet inside the OpenArm Cell (world Z, metres).
TASK_SURFACE_Z = 1.0095
#: Half height of a 4 cm task object.
TASK_OBJECT_HALF_HEIGHT = 0.02
#: Height of the grasp target above the object centre (metres).
TASK_GRASP_OFFSET = 0.05

#: Collision boxes disabled by ``openarm-mujoco-launch`` unless ``--walls``.
WALL_GEOMS = (
    "cell_left_wall_col",
    "cell_right_wall_col",
    "cell_front_wall_col",
    "cell_roof_col",
    "cell_rail_col1",
    "cell_rail_col2",
    "cell_roof_col_camera_bracket",
    "cell_roof_col_camera_body",
    "cell_rail_col1_cable_chain",
    "cell_rail_col1_brace_left",
    "cell_rail_col1_brace_right",
)

COLORS = {
    "red": (0.85, 0.18, 0.13, 1.0),
    "blue": (0.12, 0.30, 0.85, 1.0),
}

_OBJECT_HALF_SIZE = (0.02, 0.02, TASK_OBJECT_HALF_HEIGHT)


@dataclass
class OpenArmSpecOptions:
    """Everything needed to build the task scene."""

    cfg: OpenArmCfg = field(default_factory=OpenArmCfg)
    initial_target_xy: tuple[float, float] = (0.45, -0.15)
    initial_distractor_xy: tuple[float, float] = (0.33, 0.05)

    @classmethod
    def from_config(cls, cfg: OpenArmCfg) -> OpenArmSpecOptions:
        x0, x1, y0, y1 = cfg.crop
        return cls(
            cfg=cfg,
            initial_target_xy=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
            initial_distractor_xy=(x0 + 0.05, y1 - 0.05),
        )


def _openarm_mujoco():
    try:
        import openarm_mujoco.v2 as oa  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on optional dep
        raise ImportError(
            "The OpenArm backend requires the official MuJoCo description files.\n"
            "Install them with:  pip install -e '.[openarm]'\n"
            "(that pulls `openarm-mujoco` and `mujoco`)."
        ) from exc
    return oa


def resolve_xml(cfg: OpenArmCfg) -> str:
    """Return the absolute MJCF path for the configured OpenArm variant."""
    if cfg.xml:
        return str(cfg.xml)
    oa = _openarm_mujoco()
    key = cfg.model.lower()
    mapping = {
        "cell": "cell/cell.xml",
        "bimanual": "bimanual/bimanual.xml",
        "pedestal": "pedestal/pedestal.xml",
    }
    if key not in mapping:
        raise ValueError(f"unknown OpenArm model {cfg.model!r}; expected {sorted(mapping)}")
    return oa.asset_path(mapping[key])


def _set_geom(geom: Any, **kwargs: Any) -> None:
    for key, value in kwargs.items():
        setattr(geom, key, value)


def _disable_walls(spec: Any) -> None:
    for geom in spec.geoms:
        name = geom.name or ""
        if any(name == wall or name.startswith(f"{wall}_") for wall in WALL_GEOMS):
            geom.contype = 0
            geom.conaffinity = 0


def _add_tool_sites(spec: Any, cfg: OpenArmCfg) -> None:
    import mujoco  # noqa: PLC0415

    for side in ("right", "left"):
        try:
            body = spec.body(f"openarm_{side}_ee_base_link")
        except Exception:  # pragma: no cover - model variant without that side
            continue
        body.add_site(
            name=f"openarm_{side}_tool_point",
            pos=(0.0, 0.0, float(cfg.tool_offset)),
            size=(0.004, 0.0, 0.0),
            rgba=(1.0, 0.8, 0.0, 0.6),
            group=4,
        )
    # Silence an unused-import lint when MuJoCo API changes; the import above
    # also validates that the bindings are present before the first compile.
    del mujoco


def _add_task_objects(spec: Any, opts: OpenArmSpecOptions) -> None:
    import mujoco  # noqa: PLC0415

    for slot, xy, color in (
        ("target", opts.initial_target_xy, COLORS["red"]),
        ("distractor", opts.initial_distractor_xy, COLORS["blue"]),
    ):
        body = spec.worldbody.add_body(
            name=f"openarm_task_{slot}",
            pos=(float(xy[0]), float(xy[1]), TASK_SURFACE_Z + TASK_OBJECT_HALF_HEIGHT),
        )
        body.add_freejoint()
        box = body.add_geom(
            name=f"openarm_task_{slot}_box",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(_OBJECT_HALF_SIZE),
            rgba=color,
            mass=0.05,
            friction=(0.9, 0.01, 0.001),
        )
        cyl = body.add_geom(
            name=f"openarm_task_{slot}_cyl",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[_OBJECT_HALF_SIZE[0], TASK_OBJECT_HALF_HEIGHT, 0.0],
            rgba=color,
            mass=0.05,
            friction=(0.9, 0.01, 0.001),
        )
        # Only the box is active at build time; the env toggles them per episode.
        _set_geom(cyl, contype=0, conaffinity=0, rgba=(*color[:3], 0.0))
        _set_geom(box, contype=1, conaffinity=1)


def build_spec(opts: OpenArmSpecOptions | None = None) -> Any:
    """Load the official OpenArm MJCF and add this project's task layer."""
    import mujoco  # noqa: PLC0415

    opts = opts or OpenArmSpecOptions()
    spec = mujoco.MjSpec.from_file(resolve_xml(opts.cfg))
    if not opts.cfg.walls:
        _disable_walls(spec)
    _add_tool_sites(spec, opts.cfg)
    if opts.cfg.add_task_objects:
        _add_task_objects(spec, opts)
    return spec
