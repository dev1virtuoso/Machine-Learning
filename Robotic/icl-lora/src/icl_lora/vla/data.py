"""A compact, deterministic 2-D manipulation task suite for a VLA surrogate.

The suite is deliberately small enough to render with NumPy and train on a CPU,
but it keeps the two properties that make the Phase-2 question meaningful:

* **vision conditioning** -- observations are rendered RGB images of a top-down
  scene (end-effector marker, a target pad, coloured/shaped objects, two slot
  outlines);
* **language conditioning** -- each episode carries an instruction built from
  three templates (``put`` / ``push`` / ``move``) and a deterministic word
  tokenizer.

An analytic scripted expert produces continuous actions ``(dx, dy, gripper)``
over a fixed horizon.  The task is instruction-conditioned *reaching* through a
two-phase path (go to the instructed object, then carry/push it to the target);
it does **not** model grasping dynamics.  See ``docs/vla.md`` for the stated
limitations.

Splits
------
``train``      meta-train behaviour/instruction compositions, base palette.
``meta_val``   held-out colour+target compositions, base palette (composition
               shift only).
``heldout``    held-out compositions **and** a shifted palette/lighting (the
               visual domain shift that adaptation has to undo).

The held-out split is further partitioned deterministically into a *demo pool*
(first ``n_heldout_demo`` episodes, used for few-shot adaptation) and a *test
set* (the remaining episodes, never seen during adaptation).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary and tokenizer
# ---------------------------------------------------------------------------

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>")
COLOR_WORDS: tuple[str, ...] = ("red", "blue", "green", "yellow")
SHAPE_WORDS: tuple[str, ...] = ("cube", "cylinder", "peg")
_OTHER_WORDS: tuple[str, ...] = (
    "left",
    "right",
    "the",
    "put",
    "push",
    "move",
    "on",
    "to",
    "slot",
    "pad",
)
VOCAB: tuple[str, ...] = SPECIAL_TOKENS + tuple(sorted(COLOR_WORDS + SHAPE_WORDS + _OTHER_WORDS))
WORD_TO_ID: dict[str, int] = {w: i for i, w in enumerate(VOCAB)}
PAD_ID = WORD_TO_ID["<pad>"]
BOS_ID = WORD_TO_ID["<bos>"]
EOS_ID = WORD_TO_ID["<eos>"]


class Tokenizer:
    """Deterministic whitespace tokenizer with a fixed small vocabulary."""

    def __init__(self, vocab: Sequence[str] = VOCAB, max_len: int = 16):
        self.vocab = tuple(vocab)
        self.word_to_id = {w: i for i, w in enumerate(self.vocab)}
        self.max_len = int(max_len)
        if self.max_len < 4:
            raise ValueError("max_len must be at least 4")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> np.ndarray:
        """Encode ``text`` to a padded ``int64`` id array of length ``max_len``."""
        words = text.lower().split()
        unknown = [w for w in words if w not in self.word_to_id]
        if unknown:
            raise ValueError(f"out-of-vocabulary words {unknown} in instruction {text!r}")
        ids = [BOS_ID] + [self.word_to_id[w] for w in words] + [EOS_ID]
        if len(ids) > self.max_len:
            raise ValueError(
                f"instruction {text!r} encodes to {len(ids)} tokens > max_len={self.max_len}"
            )
        ids = ids + [PAD_ID] * (self.max_len - len(ids))
        return np.asarray(ids, dtype=np.int64)

    def decode(self, ids: Sequence[int]) -> str:
        """Best-effort detokenisation (drops special tokens and padding)."""
        words = []
        for token in ids:
            word = self.vocab[int(token)]
            if word in ("<pad>", "<bos>", "<eos>"):
                continue
            words.append(word)
        return " ".join(words)


# ---------------------------------------------------------------------------
# Palettes and scene rendering (NumPy only)
# ---------------------------------------------------------------------------

#: RGB colours of the named objects for the two visual domains.
PALETTES: dict[str, dict[str, Any]] = {
    "base": {
        "background": (236, 236, 232),
        "line": (176, 176, 172),
        "slot": (206, 206, 202),
        "ee": (38, 38, 44),
        "ee_ring": (250, 250, 250),
        "colors": {
            "red": (214, 70, 58),
            "blue": (62, 100, 214),
            "green": (74, 174, 90),
            "yellow": (220, 194, 62),
        },
        "light_min": 0.90,
        "light_amp": 0.10,
    },
    "shift": {
        "background": (20, 24, 36),
        "line": (58, 64, 86),
        "slot": (52, 58, 78),
        "ee": (228, 230, 240),
        "ee_ring": (28, 32, 44),
        "colors": {
            "red": (234, 118, 92),
            "blue": (98, 134, 228),
            "green": (114, 212, 138),
            "yellow": (234, 214, 112),
        },
        "light_min": 0.62,
        "light_amp": 0.38,
    },
}
PALETTE_NAMES: tuple[str, ...] = tuple(PALETTES)

_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    if size not in _GRID_CACHE:
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        _GRID_CACHE[size] = (yy, xx)
    return _GRID_CACHE[size]


def _disc_mask(size: int, center: np.ndarray, radius: float) -> np.ndarray:
    yy, xx = _grid(size)
    cx, cy = float(center[0]) * (size - 1), float(center[1]) * (size - 1)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def _rect_mask(
    size: int, center: np.ndarray, half_w: float, half_h: float
) -> np.ndarray:
    yy, xx = _grid(size)
    cx, cy = float(center[0]) * (size - 1), float(center[1]) * (size - 1)
    return (np.abs(xx - cx) <= half_w) & (np.abs(yy - cy) <= half_h)


def _draw(img: np.ndarray, mask: np.ndarray, color: tuple[float, ...]) -> None:
    img[mask] = np.asarray(color, dtype=np.float32)


def render_observation(
    ee_xy: np.ndarray,
    objects: Sequence[dict[str, Any]],
    pad_xy: np.ndarray,
    pad_color: str,
    palette: str,
    image_size: int = 64,
) -> np.ndarray:
    """Render one top-down RGB frame as a ``(image_size, image_size, 3)`` uint8 array.

    Args:
        ee_xy: normalised end-effector position in ``[0, 1]^2``.
        objects: sequence of dicts with ``pos`` (normalised xy), ``color``
            (palette key) and ``shape`` (``cube`` / ``cylinder`` / ``peg``).
        pad_xy: normalised centre of the coloured target pad.
        pad_color: palette key of the pad.
        palette: key into :data:`PALETTES`.
        image_size: square image resolution in pixels.
    """
    pal = PALETTES[palette]
    size = int(image_size)
    yy, xx = _grid(size)
    u = xx / (size - 1)
    v = yy / (size - 1)

    img = np.empty((size, size, 3), dtype=np.float32)
    img[:] = np.asarray(pal["background"], dtype=np.float32)

    # Slot outlines at the left and right border.
    slot_color = np.asarray(pal["slot"], dtype=np.float32)
    for slot_x in (0.16, 0.84):
        outer = _rect_mask(size, np.array([slot_x, 0.5]), 0.075 * (size - 1), 0.11 * (size - 1))
        inner = _rect_mask(size, np.array([slot_x, 0.5]), 0.055 * (size - 1), 0.09 * (size - 1))
        _draw(img, outer, slot_color)
        _draw(img, inner, np.asarray(pal["background"], dtype=np.float32))

    # Coloured target pad: ring + lighter core.
    pad_rgb = np.asarray(pal["colors"][pad_color], dtype=np.float32)
    _draw(img, _disc_mask(size, pad_xy, 0.145 * (size - 1)), pad_rgb * 0.75)
    _draw(img, _disc_mask(size, pad_xy, 0.110 * (size - 1)), np.clip(pad_rgb * 1.08, 0, 255))

    # Objects, each with a thin dark outline for legibility.
    outline = np.asarray(pal["background"], dtype=np.float32) * 0.45
    for obj in objects:
        rgb = np.asarray(pal["colors"][obj["color"]], dtype=np.float32)
        if obj["shape"] == "cube":
            _draw(img, _rect_mask(size, obj["pos"], 0.095 * (size - 1), 0.095 * (size - 1)), outline)
            _draw(img, _rect_mask(size, obj["pos"], 0.070 * (size - 1), 0.070 * (size - 1)), rgb)
        elif obj["shape"] == "cylinder":
            _draw(img, _disc_mask(size, obj["pos"], 0.105 * (size - 1)), outline)
            _draw(img, _disc_mask(size, obj["pos"], 0.078 * (size - 1)), rgb)
        elif obj["shape"] == "peg":
            _draw(img, _rect_mask(size, obj["pos"], 0.050 * (size - 1), 0.105 * (size - 1)), outline)
            _draw(img, _rect_mask(size, obj["pos"], 0.028 * (size - 1), 0.080 * (size - 1)), rgb)
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown shape {obj['shape']!r}")

    # End-effector marker: ring + dark core.
    _draw(img, _disc_mask(size, ee_xy, 0.105 * (size - 1)), np.asarray(pal["ee_ring"], dtype=np.float32))
    _draw(img, _disc_mask(size, ee_xy, 0.062 * (size - 1)), np.asarray(pal["ee"], dtype=np.float32))

    # Lighting field (vignette).  The shifted domain is noticeably darker.
    radius2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
    light = pal["light_min"] + pal["light_amp"] * (1.0 - 2.0 * radius2).clip(0.0, 1.0)
    img *= light[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Instruction compositions
# ---------------------------------------------------------------------------

PAD_COLORS: tuple[str, ...] = ("blue", "green", "yellow")
DIRECTIONS: tuple[str, ...] = ("left", "right")
FAMILIES: tuple[str, ...] = ("put", "push", "move")
SHAPE_OF_FAMILY: dict[str, str] = {"put": "cube", "push": "cylinder", "move": "peg"}

#: Held-out colour+target compositions: unseen pairings whose components all
#: appear in the meta-training split.
HELD_OUT_COMPOSITIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "put": (("red", "green"), ("blue", "yellow"), ("green", "blue")),
    "push": (("red", "left"), ("green", "left"), ("yellow", "right")),
    "move": (("red", "left"), ("green", "right"), ("yellow", "left")),
}


def _all_compositions(family: str) -> tuple[tuple[str, str], ...]:
    targets = PAD_COLORS if family == "put" else DIRECTIONS
    return tuple((c, t) for c in COLOR_WORDS for t in targets)


TRAIN_COMPOSITIONS: dict[str, tuple[tuple[str, str], ...]] = {
    family: tuple(
        combo for combo in _all_compositions(family) if combo not in HELD_OUT_COMPOSITIONS[family]
    )
    for family in FAMILIES
}


def instruction_for(family: str, color: str, target: str) -> str:
    """Render the canonical instruction string for a task instance."""
    if family == "put":
        return f"put the {color} cube on the {target} pad"
    if family == "push":
        return f"push the {color} cylinder {target}"
    if family == "move":
        return f"move the {color} peg to the {target} slot"
    raise ValueError(f"unknown family {family!r}")


def compose_instruction(family: str, item: dict[str, Any]) -> str:
    """Instruction for a generated episode (``item`` carries the sampled combo)."""
    return instruction_for(family, item["color"], item["target"])


# ---------------------------------------------------------------------------
# Configuration and dataset container
# ---------------------------------------------------------------------------


@dataclass
class VLADataConfig:
    """Dataset generation configuration (documented in ``configs/vla_tiny.yaml``)."""

    image_size: int = 64
    horizon: int = 8
    chunk: int = 4
    action_dim: int = 3
    max_text_len: int = 16
    max_step: float = 0.18
    n_train: int = 1500
    n_meta_val: int = 200
    n_heldout: int = 400
    n_heldout_demo: int = 128
    action_noise: float = 0.01
    success_tol: float = 0.09
    seed: int = 0

    def __post_init__(self) -> None:
        if self.image_size < 32:
            raise ValueError("image_size must be >= 32")
        if self.horizon < 2:
            raise ValueError("horizon must be >= 2")
        if not 1 <= self.chunk <= self.horizon:
            raise ValueError("chunk must be in [1, horizon]")
        if self.n_heldout_demo >= self.n_heldout:
            raise ValueError("need at least one held-out test episode")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "VLADataConfig":
        cfg = dict(cfg or {})
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise KeyError(f"unknown VLADataConfig fields: {sorted(unknown)}")
        return cls(**cfg)


@dataclass
class VLADataset:
    """Episodes plus chunk views for one deterministic task suite.

    Episode arrays (``N`` episodes, ``T`` steps, ``H`` action-chunk length)::

        obs      (N, T, S, S, 3) uint8     rendered RGB frames
        tokens   (N, L)          int64     instruction token ids
        actions  (N, T, 3)       float32   expert actions ``(dx, dy, gripper)``
        ee_traj  (N, T+1, 2)     float32   expert end-effector positions
        target   (N, 2)          float32   final goal position of each episode
        task_ids (N,)            int64     family index (put/push/move)
        split    (N,)            <U8       'train' | 'meta_val' | 'heldout'
        domain   (N,)            int64     0 = base palette, 1 = shifted palette
        instructions (N,)        <U...     natural-language instruction
    """

    obs: np.ndarray
    tokens: np.ndarray
    actions: np.ndarray
    ee_traj: np.ndarray
    target: np.ndarray
    task_ids: np.ndarray
    split: np.ndarray
    domain: np.ndarray
    instructions: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    # -- basic accessors ---------------------------------------------------
    @property
    def n_episodes(self) -> int:
        return int(self.obs.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.obs.shape[1])

    @property
    def image_size(self) -> int:
        return int(self.obs.shape[2])

    def indices(self, split: str) -> np.ndarray:
        """Episode indices belonging to ``split``."""
        if split not in ("train", "meta_val", "heldout"):
            raise KeyError(f"unknown split {split!r}")
        return np.flatnonzero(self.split == split)

    def episode(self, index: int) -> dict[str, Any]:
        return {
            "obs": self.obs[index],
            "tokens": self.tokens[index],
            "actions": self.actions[index],
            "ee_traj": self.ee_traj[index],
            "target": self.target[index],
            "task_id": int(self.task_ids[index]),
            "instruction": str(self.instructions[index]),
            "split": str(self.split[index]),
            "domain": int(self.domain[index]),
        }

    def demo_pool_indices(self) -> np.ndarray:
        """Indices of held-out episodes reserved for few-shot adaptation demos."""
        heldout = self.indices("heldout")
        n = int(self.meta.get("n_heldout_demo", 0))
        return heldout[:n]

    def test_indices(self) -> np.ndarray:
        """Indices of held-out episodes reserved for evaluation."""
        heldout = self.indices("heldout")
        n = int(self.meta.get("n_heldout_demo", 0))
        return heldout[n:]

    def chunk_index(self, split: str, episode_indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(episode_ids, start_steps)`` for every valid action chunk."""
        if episode_indices is None:
            episode_indices = self.indices(split)
        else:
            episode_indices = np.asarray(episode_indices, dtype=np.int64)
        chunk = int(self.meta["chunk"])
        starts = np.arange(0, self.horizon - chunk + 1, dtype=np.int64)
        ep = np.repeat(episode_indices, len(starts))
        t0 = np.tile(starts, len(episode_indices))
        return ep, t0

    def summary(self) -> dict[str, Any]:
        """Size and split statistics, JSON serialisable."""
        out: dict[str, Any] = {
            "n_episodes": self.n_episodes,
            "horizon": self.horizon,
            "chunk": int(self.meta["chunk"]),
            "image_size": self.image_size,
            "action_dim": int(self.actions.shape[-1]),
            "text_len": int(self.tokens.shape[1]),
            "vocab_size": len(VOCAB),
            "splits": {},
            "shapes": {
                "obs": list(self.obs.shape),
                "tokens": list(self.tokens.shape),
                "actions": list(self.actions.shape),
            },
            "bytes": int(self.obs.nbytes + self.tokens.nbytes + self.actions.nbytes),
            "config": self.meta.get("config", {}),
        }
        for split in ("train", "meta_val", "heldout"):
            idx = self.indices(split)
            out["splits"][split] = {
                "n_episodes": int(len(idx)),
                "n_chunks": int(len(idx) * (self.horizon - int(self.meta["chunk"]) + 1)),
                "n_domains": sorted({int(self.domain[i]) for i in idx}),
                "families": {
                    FAMILIES[k]: int(np.sum(self.task_ids[idx] == k)) for k in range(len(FAMILIES))
                },
            }
        out["heldout_demo_pool"] = int(len(self.demo_pool_indices()))
        out["heldout_test"] = int(len(self.test_indices()))
        out["expert_success_rate"] = self.meta.get("expert_success_rate", {})
        return out

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Save to a compressed ``.npz`` (deterministic bytes for equal data)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            obs=self.obs,
            tokens=self.tokens,
            actions=self.actions,
            ee_traj=self.ee_traj,
            target=self.target,
            task_ids=self.task_ids,
            split=self.split,
            domain=self.domain,
            instructions=self.instructions,
            meta_json=np.asarray(json.dumps(self.meta, sort_keys=True)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "VLADataset":
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            return cls(
                obs=data["obs"],
                tokens=data["tokens"],
                actions=data["actions"],
                ee_traj=data["ee_traj"],
                target=data["target"],
                task_ids=data["task_ids"],
                split=data["split"],
                domain=data["domain"],
                instructions=data["instructions"],
                meta=meta,
            )


# ---------------------------------------------------------------------------
# Expert policy and episode generation
# ---------------------------------------------------------------------------


def _sample_scene(rng: np.random.Generator) -> dict[str, Any]:
    """Sample scene geometry for one episode."""
    slot = {"left": np.array([0.16, 0.5]), "right": np.array([0.84, 0.5])}
    for _ in range(200):
        ee = rng.uniform([0.12, 0.12], [0.88, 0.88]).astype(np.float32)
        obj = rng.uniform([0.16, 0.16], [0.84, 0.84]).astype(np.float32)
        pad = rng.uniform([0.20, 0.20], [0.80, 0.80]).astype(np.float32)
        distractor = rng.uniform([0.16, 0.16], [0.84, 0.84]).astype(np.float32)
        # Keep the two objects and the end effector from overlapping.
        if np.linalg.norm(obj - ee) < 0.22:
            continue
        if np.linalg.norm(distractor - obj) < 0.18:
            continue
        if np.linalg.norm(distractor - ee) < 0.12:
            continue
        return {"ee": ee, "obj": obj, "pad": pad, "distractor": distractor, "slot": slot}
    raise RuntimeError("failed to sample a reachable scene")  # pragma: no cover


def _expert_actions(
    family: str,
    ee0: np.ndarray,
    obj: np.ndarray,
    target: np.ndarray,
    cfg: VLADataConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Scripted two-phase reaching expert.

    Phase 1 moves to the instructed object (gripper open, ``+1``); phase 2 moves
    to the final target (gripper closed, ``-1``).  Each action is a normalised
    Cartesian delta in ``[-1, 1]`` plus the gripper dimension.

    Returns ``(actions (T, 3), ee_trajectory (T+1, 2))``.
    """
    ee = ee0.astype(np.float32).copy()
    traj = [ee.copy()]
    actions = []
    phase = 1
    for _ in range(cfg.horizon):
        goal = obj if phase == 1 else target
        delta = goal - ee
        step = np.clip(delta / cfg.max_step, -1.0, 1.0)
        ee = ee + step * cfg.max_step
        if phase == 1 and np.linalg.norm(obj - ee) < 0.35 * cfg.max_step:
            phase = 2
        gripper = 1.0 if phase == 1 else -1.0
        actions.append(np.array([step[0], step[1], gripper], dtype=np.float32))
        traj.append(ee.copy())
    return np.asarray(actions, dtype=np.float32), np.asarray(traj, dtype=np.float32)


def _generate_episode(
    rng: np.random.Generator,
    family: str,
    combo: tuple[str, str],
    palette: str,
    cfg: VLADataConfig,
) -> dict[str, Any]:
    color, target_spec = combo
    for _ in range(300):
        scene = _sample_scene(rng)
        if family == "put":
            target_xy = scene["pad"]
        elif family == "push":
            direction = 1.0 if target_spec == "right" else -1.0
            target_xy = np.clip(scene["obj"] + np.array([direction * 0.24, 0.0]), 0.06, 0.94)
        else:
            target_xy = scene["slot"][target_spec]
        path_length = float(
            np.linalg.norm(scene["ee"] - scene["obj"]) + np.linalg.norm(scene["obj"] - target_xy)
        )
        # The expert moves at most ``max_step`` per axis per step, so this is a
        # conservative reachability bound that keeps almost every episode
        # solvable within the horizon.
        if path_length <= 0.9 * cfg.horizon * cfg.max_step:
            break
    else:  # pragma: no cover - rejection sampling has ample headroom
        raise RuntimeError("failed to sample a reachable episode")

    obj_shape = SHAPE_OF_FAMILY[family]
    other_colors = [c for c in COLOR_WORDS if c != color]
    distractor_color = str(rng.choice(other_colors))
    distractor_shape = str(rng.choice([s for s in SHAPE_WORDS if s != obj_shape]))
    objects = [
        {"pos": scene["obj"], "color": color, "shape": obj_shape},
        {"pos": scene["distractor"], "color": distractor_color, "shape": distractor_shape},
    ]
    # The pad is the instructed target for ``put``; for the other families it is
    # a distractor with a fixed colour across the whole episode.
    pad_color = str(combo[1]) if family == "put" else str(rng.choice(PAD_COLORS))
    actions, traj = _expert_actions(family, scene["ee"], scene["obj"], target_xy, cfg)
    if cfg.action_noise > 0:
        noise = rng.normal(0.0, cfg.action_noise, size=actions.shape).astype(np.float32)
        actions = np.clip(actions + noise, -1.0, 1.0)
    obs = np.stack(
        [
            render_observation(
                traj[t], objects, scene["pad"], pad_color, palette, cfg.image_size
            )
            for t in range(cfg.horizon)
        ],
        axis=0,
    )
    instruction = instruction_for(family, color, target_spec)
    final_dist = float(np.linalg.norm(traj[-1] - target_xy))
    return {
        "obs": obs,
        "instruction": instruction,
        "actions": actions,
        "ee_traj": traj,
        "target": target_xy.astype(np.float32),
        "task_id": FAMILIES.index(family),
        "final_dist": final_dist,
        "family": family,
        "combo": combo,
    }


_SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "train": {"combos": TRAIN_COMPOSITIONS, "palette": "base", "domain": 0},
    "meta_val": {"combos": HELD_OUT_COMPOSITIONS, "palette": "base", "domain": 0},
    "heldout": {"combos": HELD_OUT_COMPOSITIONS, "palette": "shift", "domain": 1},
}


def generate_dataset(cfg: VLADataConfig | dict[str, Any] | None = None) -> VLADataset:
    """Generate the full suite deterministically from ``cfg.seed``."""
    if not isinstance(cfg, VLADataConfig):
        cfg = VLADataConfig.from_dict(cfg)
    tokenizer = Tokenizer(max_len=cfg.max_text_len)
    episodes: dict[str, list[dict[str, Any]]] = {}
    sizes = {"train": cfg.n_train, "meta_val": cfg.n_meta_val, "heldout": cfg.n_heldout}
    for split_id, split_name in enumerate(("train", "meta_val", "heldout")):
        spec = _SPLIT_SPECS[split_name]
        rng = np.random.default_rng([cfg.seed, split_id])
        family_ids = np.arange(len(FAMILIES))
        pool: list[dict[str, Any]] = []
        for _ in range(sizes[split_name]):
            family = FAMILIES[int(rng.choice(family_ids))]
            combos = spec["combos"][family]
            combo = combos[int(rng.integers(len(combos)))]
            episode = _generate_episode(rng, family, combo, spec["palette"], cfg)
            episode["split"] = split_name
            episode["domain"] = spec["domain"]
            pool.append(episode)
        episodes[split_name] = pool

    def pack(pool: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        return {
            "obs": np.stack([e["obs"] for e in pool], axis=0).astype(np.uint8),
            "tokens": np.stack([tokenizer.encode(e["instruction"]) for e in pool], axis=0),
            "actions": np.stack([e["actions"] for e in pool], axis=0).astype(np.float32),
            "ee_traj": np.stack([e["ee_traj"] for e in pool], axis=0).astype(np.float32),
            "target": np.stack([e["target"] for e in pool], axis=0).astype(np.float32),
            "task_ids": np.asarray([e["task_id"] for e in pool], dtype=np.int64),
            "split": np.asarray([e["split"] for e in pool], dtype="<U8"),
            "domain": np.asarray([e["domain"] for e in pool], dtype=np.int64),
            "instructions": np.asarray([e["instruction"] for e in pool]),
        }

    packed = {name: pack(pool) for name, pool in episodes.items()}
    all_parts = {
        key: np.concatenate([packed[s][key] for s in ("train", "meta_val", "heldout")], axis=0)
        for key in packed["train"]
    }
    expert_success: dict[str, float] = {}
    for split_name, pool in episodes.items():
        expert_success[split_name] = float(
            np.mean([e["final_dist"] <= cfg.success_tol for e in pool])
        )
    meta = {
        "config": asdict(cfg),
        "chunk": cfg.chunk,
        "n_heldout_demo": cfg.n_heldout_demo,
        "seed": cfg.seed,
        "families": list(FAMILIES),
        "vocab": list(VOCAB),
        "held_out_compositions": {k: [list(c) for c in v] for k, v in HELD_OUT_COMPOSITIONS.items()},
        "train_compositions": {k: [list(c) for c in v] for k, v in TRAIN_COMPOSITIONS.items()},
        "expert_success_rate": expert_success,
        "success_tol": cfg.success_tol,
        "max_step": cfg.max_step,
        "version": 1,
    }
    dataset = VLADataset(meta=meta, **all_parts)
    dataset.meta["summary"] = dataset.summary()
    return dataset


def build_or_load_dataset(
    path: str | Path, cfg: VLADataConfig | dict[str, Any] | None = None
) -> VLADataset:
    """Load a cached dataset from ``path`` or regenerate and save it.

    The cache is only reused when its stored configuration matches ``cfg``
    exactly; otherwise it is regenerated (so changing the config cannot silently
    reuse stale data).
    """
    cfg = cfg if isinstance(cfg, VLADataConfig) else VLADataConfig.from_dict(cfg)
    path = Path(path)
    if path.exists():
        dataset = VLADataset.load(path)
        if dataset.meta.get("config") == asdict(cfg):
            return dataset
    dataset = generate_dataset(cfg)
    dataset.save(path)
    return dataset


# ---------------------------------------------------------------------------
# Chunk datasets (NumPy; Torch wrappers live in ``model.py``/``adapt.py``)
# ---------------------------------------------------------------------------


class ChunkDataset:
    """Map-style NumPy dataset of ``(observation, tokens, action chunk)`` samples."""

    def __init__(
        self,
        dataset: VLADataset,
        split: str,
        episode_indices: np.ndarray | None = None,
    ):
        self.dataset = dataset
        self.split = split
        self.ep, self.t0 = dataset.chunk_index(split, episode_indices)

    def __len__(self) -> int:
        return int(len(self.ep))

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        ds = self.dataset
        ep = int(self.ep[index])
        t0 = int(self.t0[index])
        chunk = int(ds.meta["chunk"])
        return {
            "obs": ds.obs[ep, t0],
            "tokens": ds.tokens[ep],
            "action": ds.actions[ep, t0 : t0 + chunk],
            "ee": ds.ee_traj[ep, t0],
            "target": ds.target[ep],
            "episode": np.int64(ep),
        }

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        for i in range(len(self)):
            yield self[i]

    def episode_ids(self) -> np.ndarray:
        return np.unique(self.ep)


def sample_episode_indices(
    pool: np.ndarray, n: int, rng: np.random.Generator, *, replacement: bool = False
) -> np.ndarray:
    """Sample ``n`` episode indices from ``pool`` deterministically given ``rng``."""
    pool = np.asarray(pool, dtype=np.int64)
    if n <= 0:
        return pool[:0]
    replace = replacement or n > len(pool)
    return rng.choice(pool, size=n, replace=replace).astype(np.int64)
