"""Episode logging and replay metrics for hardware deployments.

Every deployment run writes one directory containing

* ``episode.npz`` -- the per-cycle arrays (positions, velocities, efforts,
  commands, reference, safety level, safety flags), and
* ``run.json`` -- metadata (configuration, checkpoint digest, safety
  statistics, timing statistics, tracking metrics).

The format is deliberately NumPy-only and pickle-free: ``np.load`` with
``allow_pickle=False`` is enough to inspect a run on the robot controller or on
a laptop, and a truncated file fails loudly instead of being guessed at.  The
same module recomputes tracking metrics from a log, which is what the
``icl-lora deploy replay`` subcommand does and what the test suite checks
against the live values.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..openarm.kinematics import ee_position
from ..openarm.spec import ARM_SPECS, ArmSpec
from ..openarm.tasks import wrap_angle

SCHEMA_VERSION = 1
EPISODE_FILE = "episode.npz"
RUN_FILE = "run.json"

#: Per-cycle arrays stored in ``episode.npz``.  All except ``t`` are ``(T, n)``.
ARRAY_FIELDS = (
    "t",
    "q",
    "qd",
    "tau",
    "q_cmd",
    "qd_cmd",
    "tau_cmd",
    "ref_q",
    "ref_qd",
    "ref_p",
)


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays so ``json.dump`` accepts them."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


class EpisodeLogger:
    """Accumulates one deployment episode and writes it to a run directory."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        spec: ArmSpec,
        config: dict | None = None,
        checkpoint: dict | None = None,
        metadata: dict | None = None,
        run_name: str = "",
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec
        self.config = _json_safe(config or {})
        self.checkpoint = _json_safe(checkpoint or {})
        self.metadata = _json_safe(metadata or {})
        self.run_name = run_name or self.run_dir.name
        self._rows: dict[str, list[np.ndarray]] = {name: [] for name in ARRAY_FIELDS}
        self._levels: list[str] = []
        self._flags: list[str] = []
        self._closed = False
        self._started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        log_dir: str | Path,
        *,
        spec: ArmSpec,
        config: dict | None = None,
        checkpoint: dict | None = None,
        metadata: dict | None = None,
        run_name: str | None = None,
    ) -> "EpisodeLogger":
        """Create a uniquely named run directory under ``log_dir``."""
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        stamp = f"{stamp}_{int(time.time() * 1000) % 1000:03d}"
        name = f"{run_name + '_' if run_name else ''}run_{stamp}"
        run_dir = log_dir / name
        suffix = 1
        while run_dir.exists():
            run_dir = log_dir / f"{name}_{suffix:02d}"
            suffix += 1
        return cls(
            run_dir,
            spec=spec,
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            run_name=run_name or "",
        )

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    @property
    def n_cycles(self) -> int:
        return len(self._rows["t"])

    @property
    def closed(self) -> bool:
        return self._closed

    def record(
        self,
        *,
        t: float,
        q: np.ndarray,
        qd: np.ndarray,
        q_cmd: np.ndarray,
        qd_cmd: np.ndarray | None = None,
        tau: np.ndarray | None = None,
        tau_cmd: np.ndarray | None = None,
        ref_q: np.ndarray,
        ref_qd: np.ndarray | None = None,
        ref_p: np.ndarray | None = None,
        safety_level: Any = "ok",
        flags: Sequence[str] = (),
    ) -> None:
        """Append one control cycle.

        Missing effort/velocity/reference samples are stored as ``NaN`` rows so
        the array shapes stay rectangular; the summary code ignores NaNs.
        """
        if self._closed:
            raise RuntimeError("cannot record into a closed episode logger")
        n = self.spec.n_joints
        self._rows["t"].append(np.array(float(t)))
        self._rows["q"].append(np.asarray(q, dtype=float).reshape(-1))
        self._rows["qd"].append(np.asarray(qd, dtype=float).reshape(-1))
        self._rows["tau"].append(
            np.full(n, np.nan) if tau is None else np.asarray(tau, dtype=float).reshape(-1)
        )
        self._rows["q_cmd"].append(np.asarray(q_cmd, dtype=float).reshape(-1))
        self._rows["qd_cmd"].append(
            np.zeros(n) if qd_cmd is None else np.asarray(qd_cmd, dtype=float).reshape(-1)
        )
        self._rows["tau_cmd"].append(
            np.full(n, np.nan) if tau_cmd is None else np.asarray(tau_cmd, dtype=float).reshape(-1)
        )
        self._rows["ref_q"].append(np.asarray(ref_q, dtype=float).reshape(-1))
        self._rows["ref_qd"].append(
            np.zeros(n) if ref_qd is None else np.asarray(ref_qd, dtype=float).reshape(-1)
        )
        self._rows["ref_p"].append(
            np.full(3, np.nan) if ref_p is None else np.asarray(ref_p, dtype=float).reshape(3)
        )
        level = getattr(safety_level, "value", safety_level)
        self._levels.append(str(level))
        self._flags.append("|".join(str(flag) for flag in flags))

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def arrays(self) -> dict[str, np.ndarray]:
        """The recorded arrays, right-padded to ``(T, width)``."""
        out: dict[str, np.ndarray] = {}
        for name in ARRAY_FIELDS:
            rows = self._rows[name]
            if not rows:
                width = 1 if name == "t" else (3 if name == "ref_p" else self.spec.n_joints)
                out[name] = np.zeros((0, width))
                continue
            out[name] = np.stack(rows)
        out["safety_level"] = np.array(self._levels, dtype="<U24")
        out["flags"] = np.array(self._flags, dtype="<U256")
        return out

    def metadata_block(
        self,
        *,
        status: str = "ok",
        reason: str = "",
        timing: dict | None = None,
        safety: dict | None = None,
        metrics: dict | None = None,
        extra: dict | None = None,
    ) -> dict:
        block: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": self._started_utc,
            "run_name": self.run_name,
            "status": status,
            "reason": reason,
            "robot": {
                "spec_key": self.spec.key,
                "version": self.spec.version,
                "side": self.spec.side,
                "joint_names": list(self.spec.joint_names),
                "n_joints": self.spec.n_joints,
            },
            "config": self.config,
            "checkpoint": self.checkpoint,
            "timing": _json_safe(timing or {}),
            "safety": _json_safe(safety or {}),
            "metrics": _json_safe(metrics or {}),
            "array_fields": list(ARRAY_FIELDS) + ["safety_level", "flags"],
            "metadata": self.metadata,
        }
        if extra:
            block["extra"] = _json_safe(extra)
        return block

    def close(
        self,
        *,
        status: str = "ok",
        reason: str = "",
        timing: dict | None = None,
        safety: dict | None = None,
        metrics: dict | None = None,
        extra: dict | None = None,
    ) -> Path:
        """Write ``episode.npz`` and ``run.json``; return the run directory."""
        if self._closed:
            return self.run_dir
        arrays = self.arrays()
        if metrics is None:
            # Recompute from the arrays we are about to persist; this keeps the
            # live RunResult and a later `deploy replay` numerically identical.
            metrics = summarize(Episode(arrays=arrays, meta=self.metadata_block(status=status)))
        meta = self.metadata_block(
            status=status,
            reason=reason,
            timing=timing,
            safety=safety,
            metrics=metrics,
            extra=extra,
        )
        payload = {name: arrays[name] for name in arrays}
        payload["meta"] = np.array(json.dumps(_json_safe(meta), sort_keys=True))
        np.savez_compressed(self.run_dir / EPISODE_FILE, **payload)
        with (self.run_dir / RUN_FILE).open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(meta), handle, indent=2, sort_keys=True)
            handle.write("\n")
        self._closed = True
        return self.run_dir


# ---------------------------------------------------------------------------
# Loading and replay
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    """A loaded deployment episode (arrays plus decoded metadata)."""

    arrays: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)
    path: Path = Path(".")

    @property
    def n_cycles(self) -> int:
        return int(self.arrays["t"].size)

    @property
    def run_dir(self) -> Path:
        return self.path.parent if self.path.is_file() else self.path

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            raise KeyError(f"{name!r} is not recorded in this episode; have {sorted(self.arrays)}")
        return self.arrays[name]

    def __contains__(self, name: str) -> bool:
        return name in self.arrays


def _resolve_episode_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        return path / EPISODE_FILE
    return path


def load_episode(path: str | Path) -> Episode:
    """Load an episode written by :class:`EpisodeLogger`.

    ``path`` may be the run directory or the ``episode.npz`` file itself.
    ``run.json`` is preferred for metadata; a bare ``.npz`` still carries its
    metadata in the ``meta`` string array.
    """
    episode_path = _resolve_episode_path(path)
    if not episode_path.exists():
        raise FileNotFoundError(
            f"{episode_path} does not exist; pass a run directory or an episode.npz file"
        )
    with np.load(episode_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files if name != "meta"}
        meta: dict[str, Any] = {}
        if "meta" in archive.files:
            try:
                meta = json.loads(str(archive["meta"].item()))
            except (TypeError, ValueError):
                meta = {}
    run_json = episode_path.parent / RUN_FILE
    if run_json.exists():
        try:
            with run_json.open("r", encoding="utf-8") as handle:
                meta.update(json.load(handle))
        except (OSError, ValueError):
            pass
    return Episode(arrays=arrays, meta=meta, path=episode_path)


def _spec_from_meta(meta: dict[str, Any]) -> ArmSpec | None:
    robot = meta.get("robot") or {}
    key = robot.get("spec_key")
    if key in ARM_SPECS:
        return ARM_SPECS[str(key)]
    version, side = robot.get("version"), robot.get("side")
    if version is not None and side is not None:
        return ARM_SPECS.get(f"{version}_{side}")
    return None


def _nanmean(value: np.ndarray) -> float:
    value = np.asarray(value, dtype=float)
    if value.size == 0 or np.all(np.isnan(value)):
        return float("nan")
    return float(np.nanmean(value))


def _nanmax(value: np.ndarray) -> float:
    value = np.asarray(value, dtype=float)
    if value.size == 0 or np.all(np.isnan(value)):
        return float("nan")
    return float(np.nanmax(value))


def summarize(episode: Episode) -> dict:
    """Recompute tracking, jitter, and duration metrics from an episode.

    Definitions (all in the arm's joint order, radians unless noted):

    * ``joint_rmse`` -- root-mean-square joint error over every cycle and joint.
    * ``joint_ade`` -- mean over cycles of the Euclidean joint error norm
      (average displacement error).  Errors are angle-wrapped to ``[-pi, pi)``.
    * ``ee_ade`` / ``ee_final_error`` -- end-effector position metrics (metres),
      computed by forward kinematics from the recorded ``q`` against the
      recorded reference ``ref_p``.  Absent when the reference has no EE image.
    * ``jitter_rad`` -- mean absolute second difference of ``q`` (a proxy for
      command jitter that does not depend on a sampling rate).
    * ``duration_s``/``mean_dt_s``/``max_dt_s`` -- from the logged ``t`` array.
    """
    arrays = episode.arrays
    t = np.asarray(arrays.get("t", np.zeros(0)), dtype=float).reshape(-1)
    q = np.asarray(arrays.get("q", np.zeros((0, 0))), dtype=float)
    ref_q = np.asarray(arrays.get("ref_q", np.zeros_like(q)), dtype=float)
    if q.ndim != 2 or q.shape[0] == 0:
        return {
            "cycles": 0,
            "duration_s": 0.0,
            "mean_dt_s": float("nan"),
            "max_dt_s": float("nan"),
            "joint_rmse": float("nan"),
            "joint_ade": float("nan"),
            "joint_final_error": float("nan"),
            "joint_max_error": float("nan"),
            "ee_ade": float("nan"),
            "ee_final_error": float("nan"),
            "jitter_rad": float("nan"),
            "mean_abs_tau": float("nan"),
            "peak_abs_tau": float("nan"),
            "safety": {"levels": {}, "flags": {}, "non_ok_cycles": 0},
        }
    n_cycles = int(q.shape[0])
    error = wrap_angle(q - ref_q)
    error_norm = np.linalg.norm(error, axis=1)
    metrics: dict[str, Any] = {
        "cycles": n_cycles,
        "duration_s": float(t[-1] - t[0]) if n_cycles > 1 else 0.0,
        "mean_dt_s": float(np.mean(np.diff(t))) if n_cycles > 1 else float("nan"),
        "max_dt_s": float(np.max(np.diff(t))) if n_cycles > 1 else float("nan"),
        "joint_rmse": float(np.sqrt(np.mean(error**2))),
        "joint_ade": float(np.mean(error_norm)),
        "joint_final_error": float(error_norm[-1]),
        "joint_max_error": float(np.max(error_norm)),
        "jitter_rad": float(np.mean(np.abs(np.diff(q, n=2, axis=0)))) if n_cycles > 2 else 0.0,
    }
    tau = arrays.get("tau")
    if tau is not None and np.asarray(tau).size:
        metrics["mean_abs_tau"] = _nanmean(np.abs(tau))
        metrics["peak_abs_tau"] = _nanmax(np.abs(tau))
    else:
        metrics["mean_abs_tau"] = float("nan")
        metrics["peak_abs_tau"] = float("nan")

    ref_p = arrays.get("ref_p")
    spec = _spec_from_meta(episode.meta)
    if ref_p is not None and spec is not None:
        ref_p = np.asarray(ref_p, dtype=float)
        if ref_p.shape == (n_cycles, 3) and np.all(np.isfinite(ref_p)):
            p_actual = np.stack([ee_position(spec, row) for row in q])
            ee_error = np.linalg.norm(p_actual - ref_p, axis=1)
            metrics["ee_ade"] = float(np.mean(ee_error))
            metrics["ee_final_error"] = float(ee_error[-1])
            metrics["ee_max_error"] = float(np.max(ee_error))
        else:
            metrics["ee_ade"] = float("nan")
            metrics["ee_final_error"] = float("nan")
    else:
        metrics["ee_ade"] = float("nan")
        metrics["ee_final_error"] = float("nan")

    levels = arrays.get("safety_level")
    level_counts: dict[str, int] = {}
    non_ok = 0
    if levels is not None:
        for level in np.asarray(levels).astype(str).reshape(-1):
            level_counts[level] = level_counts.get(level, 0) + 1
            if level not in ("ok", "clipped"):
                non_ok += 1
    flag_counts: dict[str, int] = {}
    flags = arrays.get("flags")
    if flags is not None:
        for raw in np.asarray(flags).astype(str).reshape(-1):
            for flag in str(raw).split("|"):
                if flag:
                    flag_counts[flag] = flag_counts.get(flag, 0) + 1
    metrics["safety"] = {
        "levels": level_counts,
        "flags": flag_counts,
        "non_ok_cycles": non_ok,
    }
    return metrics


def format_report(metrics: dict, meta: dict | None = None) -> str:
    """Compact human-readable replay report (used by the CLI)."""
    meta = meta or {}
    lines = [
        f"status       : {meta.get('status', '?')}"
        + (f"  ({meta['reason']})" if meta.get("reason") else ""),
        f"backend      : {meta.get('backend', meta.get('metadata', {}).get('backend', '?'))}",
        f"cycles       : {metrics.get('cycles', 0)}"
        f"  duration {metrics.get('duration_s', 0.0):.3f} s"
        f"  mean dt {metrics.get('mean_dt_s', float('nan')) * 1e3:.3f} ms",
        f"joint rmse   : {metrics.get('joint_rmse', float('nan')):.5f} rad"
        f"   ade {metrics.get('joint_ade', float('nan')):.5f} rad"
        f"   final {metrics.get('joint_final_error', float('nan')):.5f} rad",
    ]
    ee = metrics.get("ee_ade", float("nan"))
    if np.isfinite(ee):
        lines.append(f"ee ade       : {ee * 1e3:.3f} mm   final {metrics.get('ee_final_error', float('nan')) * 1e3:.3f} mm")
    lines.append(
        f"jitter       : {metrics.get('jitter_rad', float('nan')):.6f} rad (mean |d2q|)"
        f"   |tau| mean {metrics.get('mean_abs_tau', float('nan')):.3f} N m"
        f" peak {metrics.get('peak_abs_tau', float('nan')):.3f} N m"
    )
    safety = metrics.get("safety", {})
    flags = safety.get("flags", {})
    lines.append(
        f"safety       : non-ok cycles {safety.get('non_ok_cycles', 0)}"
        + (f"  flags {flags}" if flags else "")
    )
    return "\n".join(lines)


def load_run_metadata(path: str | Path) -> dict:
    """Load only ``run.json`` from a run directory (or the episode's parent)."""
    episode_path = _resolve_episode_path(path)
    run_json = episode_path.parent / RUN_FILE
    if not run_json.exists():
        return {}
    with run_json.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: dict) -> Path:
    """Write a JSON document with stable formatting (used by calibration)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


__all__ = [
    "ARRAY_FIELDS",
    "Episode",
    "EpisodeLogger",
    "format_report",
    "load_episode",
    "load_run_metadata",
    "summarize",
    "write_json",
]
