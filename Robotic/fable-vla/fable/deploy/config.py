"""Typed configuration for an on-robot deployment.

A deployment is described by one :class:`DeployConfig`, loaded from YAML and
optionally patched with dotted CLI overrides (``--set gate.budget_frac=0.5``).
Every field has a safe default: ``DeployConfig()`` is a complete, runnable
configuration against the mock robot, so ``fable deploy`` works on a laptop with
no hardware and no checkpoint.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, get_type_hints

import yaml

__all__ = [
    "MockRobotConfig",
    "RobotConfig",
    "PolicyConfig",
    "RuntimeConfig",
    "SafetyConfig",
    "GateConfig",
    "DriftConfig",
    "ConformalConfig",
    "CertificateConfig",
    "AdaptationConfig",
    "TelemetryConfig",
    "DeployConfig",
]


# --------------------------------------------------------------------------------------
# Robot
# --------------------------------------------------------------------------------------
@dataclass
class MockRobotConfig:
    """Digital twin: the NumPy tabletop environment dressed as a robot backend."""

    task: str = "grasp_red_cube"
    image_size: int = 96
    seed: int = 7
    n_objects: int = 2
    servo_hz: float = 100.0
    state_noise_std: float = 0.0
    action_noise_std: float = 0.0
    latency_ms: float = 0.0          # injectable command latency (for control tests)
    dropout_prob: float = 0.0        # injectable packet loss (for watchdog tests)
    fail_after_ticks: int = -1       # injectable backend failure (for fail-closed tests)


@dataclass
class RobotConfig:
    """Which backend, and how to talk to it."""

    backend: str = "mock"                 # mock | openarm | ros2
    arm_model: str = "openarm_v2"         # kinematics model: openarm_v2 | openarm_v1 | generic7
    side: str = "right"                   # right | left
    can_interface: str = "can0"
    joint_prefix: str = "openarm_right_"
    state_topic: str = "/joint_states"
    controller_topic: str = "/right_arm_controller/joint_trajectory"
    command_topic: str = ""               # non-empty -> forward_position_controller Float64MultiArray
    gripper_topic: str = "/right_gripper_controller/joint_trajectory"
    gripper_open_m: float = 0.044
    camera_topics: Dict[str, str] = field(
        default_factory=lambda: {"wrist": "/camera/wrist/image_raw", "scene": "/camera/scene/image_raw"}
    )
    image_size: int = 128
    control_mode: str = "eef_delta"       # eef_delta | joint_position
    connect_timeout_s: float = 10.0
    read_timeout_ms: float = 250.0
    command_frame: str = "world"
    tf_tool_frame: str = "arm_end_link"
    mock: MockRobotConfig = field(default_factory=MockRobotConfig)


# --------------------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------------------
@dataclass
class PolicyConfig:
    """The VLA backbone and where the adapter lives."""

    kind: str = "sim"                 # sim | toy | hf | openvla | smolvla | lerobot
    checkpoint: str = ""              # local path or hub id
    device: str = "auto"
    dtype: str = "float32"            # float32 | float16 | bfloat16
    action_dim: int = 4               # dx, dy, dz, gripper
    chunk_size: int = 8
    feature_dim: int = 0              # 0 = infer from the model
    action_space: str = "eef_delta"   # eef_delta | joint_position
    action_scale: List[float] = field(default_factory=lambda: [0.02, 0.02, 0.02, 1.0])
    adapter_scope: str = "last"       # last | head  (last = theory-exact single layer)
    adapter_layers: List[str] = field(default_factory=list)   # explicit override of layer names
    lora_rank: int = 16
    max_action_step: float = 0.05      # metres per chunk step, policy-space clamp
    image_key: str = "wrist"
    task_instruction: str = ""
    # HF / OpenVLA specifics
    model_id: str = ""
    processor_id: str = ""
    attn_implementation: str = ""
    trust_remote_code: bool = False
    # LeRobot specifics
    lerobot_policy: str = "smolvla"
    lerobot_dataset: str = ""


# --------------------------------------------------------------------------------------
# Runtime / control loop
# --------------------------------------------------------------------------------------
@dataclass
class RuntimeConfig:
    """Control-path timing.  The defaults are a 10 Hz policy on a 100 Hz servo."""

    control_hz: float = 10.0
    servo_hz: float = 100.0
    deadline_ms: float = 0.0            # 0 -> auto: 1.5 * (1000 / control_hz)
    max_overruns: int = 5                # consecutive misses before DEGRADED
    watchdog_ms: float = 700.0           # stale chunk -> safe hold
    stop_ms: float = 2000.0              # stale chunk -> latched stop
    warmup_ticks: int = 2
    max_episode_steps: int = 600          # servo ticks
    telemetry_every: int = 1
    estop_file: str = ""                  # touch this file to trigger e-stop
    spin_thread: bool = True
    nice: int = 0
    cpu_affinity: List[int] = field(default_factory=list)
    sync_gate: bool = False               # research mode: gate inside the tick (measured)
    abort_on_certificate_violation: bool = False


@dataclass
class SafetyConfig:
    """Declared safe envelope.  Every command is clamped to it; violations are logged."""

    enabled: bool = True
    max_eef_speed: float = 0.20          # m/s
    max_eef_step: float = 0.02           # m per servo tick
    max_joint_step: float = 0.04         # rad per servo tick
    max_joint_velocity_scale: float = 0.50
    max_gripper_rate: float = 3.0        # 1/s
    workspace_min: List[float] = field(default_factory=lambda: [-0.55, -0.55, -0.05])
    workspace_max: List[float] = field(default_factory=lambda: [0.55, 0.55, 0.75])
    table_z: float = -0.02
    state_freshness_ms: float = 300.0
    max_tracking_error_rad: float = 0.60
    require_eef_inside_workspace: bool = True
    estop_latched: bool = True
    allow_gripper_while_moving: bool = True
    joint_margin_rad: float = 0.02


# --------------------------------------------------------------------------------------
# Certificate stack
# --------------------------------------------------------------------------------------
@dataclass
class DriftConfig:
    """Feature-distribution drift monitor for the action head's input."""

    enabled: bool = True
    window: int = 256                    # samples in the live window
    projection_rank: int = 128           # random projection for drift statistics
    mean_shift_warn: float = 0.25        # ||mu' - mu_t|| / ||mu_t||
    mean_shift_alarm: float = 0.50
    cov_shift_warn: float = 0.20         # projected Frobenius shift, relative
    cov_shift_alarm: float = 0.50
    cusum_slack: float = 0.5             # in units of the baseline statistic
    cusum_threshold: float = 8.0
    staleness_ms: float = 30000.0        # no labels for this long -> STALE
    inflate_per_stale: float = 0.10      # bound inflation per stale interval


@dataclass
class ConformalConfig:
    """Adaptive conformal correction: finite-sample coverage on the deployment stream."""

    enabled: bool = True
    alpha: float = 0.10                  # target miscoverage
    gamma: float = 0.005                 # ACI learning rate
    window: int = 200                    # residuals kept
    min_residuals: int = 30              # below this, the certificate is UNCALIBRATED
    initial_quantile: float = 0.0
    staleness_ms: float = 60000.0
    max_quantile_frac: float = 1.0       # q <= max_quantile_frac * budget; else refuse


@dataclass
class GateConfig:
    """Per-step admission control over adapter updates."""

    enabled: bool = True
    mode: str = "conformal"              # analytic | bound | conformal | off
    budget_frac: float = 1.0             # eps_t = budget_frac * L_t(W_ref)
    budget_floor: float = 1e-4
    rank_ladder: List[int] = field(default_factory=lambda: [16, 8, 4, 2, 1])
    step_scales: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25, 0.125])
    safe_projection: bool = True
    safe_dims: int = 8
    max_gate_ms: float = 50.0            # latency governor target (async path)
    prune_tasks: bool = True             # safe pruning via the per-step growth bound
    record_decisions: bool = True


@dataclass
class CertificateConfig:
    """What is stored per task, and how the certificate is audited."""

    sketch_rank: int = 64                # top-k spectral sketch of Sigma_t
    projection_rank: int = 128           # randomized range finder / drift projection
    storage_dtype: str = "float16"       # certificate storage precision
    seed: int = 0
    drift: DriftConfig = field(default_factory=DriftConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    audit_every_n_episodes: int = 5
    audit_min_samples: int = 64
    rollback_on_violation: bool = True
    max_violations: int = 3
    path: str = ""                       # certificate store; default under output_dir


# --------------------------------------------------------------------------------------
# Adaptation
# --------------------------------------------------------------------------------------
@dataclass
class AdaptationConfig:
    """Background adaptation worker (never on the control path)."""

    enabled: bool = True
    mode: str = "gated"                  # gated | plain | auto | off
    task_index: int = 0
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 16
    max_grad_norm: float = 1.0
    min_samples: int = 32                # before the first update
    buffer_size: int = 4096              # labelled (h, y) samples, features only
    buffer_ttl_s: float = 900.0
    update_every: int = 16               # samples between gate queries
    update_passes: int = 4               # gated passes attempted after each episode (inline mode)
    warmup_passes: int = 0               # gated task-level adaptation passes after registration
    label_delay_ms: float = 500.0        # human/HITL label latency
    calibration_episodes: int = 10
    calibration_alpha: float = 0.10
    auto_min_improvement: float = 0.05   # needed to prefer the gated mode
    auto_max_forgetting: float = 0.10
    publish_timeout_ms: float = 1000.0
    seed: int = 0


@dataclass
class TelemetryConfig:
    enabled: bool = True
    dir: str = ""
    jsonl: bool = True
    prometheus: bool = False
    prometheus_port: int = 9464
    decision_log: bool = True
    heartbeat_s: float = 5.0


# --------------------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------------------
@dataclass
class DeployConfig:
    """Everything needed to run one deployment."""

    name: str = "fable-deploy"
    seed: int = 0
    output_dir: str = "runs"
    robot: RobotConfig = field(default_factory=RobotConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    certificate: CertificateConfig = field(default_factory=CertificateConfig)
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    # -- serialisation -----------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    def clone(self) -> "DeployConfig":
        return copy.deepcopy(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "DeployConfig":
        return _build(cls, copy.deepcopy(raw or {}))

    @classmethod
    def load(cls, path: str | Path) -> "DeployConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"deployment config not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
        return cls.from_dict(raw or {})

    def apply_overrides(self, overrides: List[str]) -> "DeployConfig":
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"override must be key=value, got {item!r}")
            dotted, raw = item.split("=", 1)
            value = yaml.safe_load(raw)
            node: Any = self
            parts = dotted.split(".")
            for part in parts[:-1]:
                if not hasattr(node, part):
                    raise AttributeError(f"unknown config key: {dotted}")
                node = getattr(node, part)
            if not hasattr(node, parts[-1]):
                raise AttributeError(f"unknown config key: {dotted}")
            current = getattr(node, parts[-1])
            if isinstance(current, bool) and not isinstance(value, bool):
                value = str(value).lower() in {"1", "true", "yes", "on"}
            elif isinstance(current, int) and isinstance(value, str):
                value = int(value)
            elif isinstance(current, float) and isinstance(value, str):
                value = float(value)
            setattr(node, parts[-1], value)
        return self

    # -- validation --------------------------------------------------------------------
    def validate(self) -> "DeployConfig":
        r = self.robot
        r.backend = r.backend.lower()
        if r.backend not in {"mock", "openarm", "ros2"}:
            raise ValueError(f"unknown robot backend {r.backend!r}")
        if r.control_mode not in {"eef_delta", "joint_position"}:
            raise ValueError(f"unknown control mode {r.control_mode!r}")
        p = self.policy
        if p.kind not in {"sim", "toy", "hf", "openvla", "smolvla", "lerobot"}:
            raise ValueError(f"unknown policy kind {p.kind!r}")
        if p.action_space != r.control_mode:
            raise ValueError(
                f"policy.action_space ({p.action_space!r}) must match robot.control_mode "
                f"({r.control_mode!r}); retrain the policy in the deployed action space"
            )
        if p.chunk_size < 1:
            raise ValueError("policy.chunk_size must be >= 1")
        if int(r.image_size) > 0:
            p.image_key = p.image_key or "wrist"
        rt = self.runtime
        rt.control_hz = float(rt.control_hz)
        rt.servo_hz = float(rt.servo_hz)
        if rt.control_hz <= 0 or rt.servo_hz <= 0:
            raise ValueError("control_hz and servo_hz must be positive")
        if rt.servo_hz < rt.control_hz:
            raise ValueError("servo_hz must be >= control_hz")
        if rt.servo_hz % rt.control_hz > 1e-9:
            raise ValueError("servo_hz must be an integer multiple of control_hz")
        if rt.deadline_ms <= 0:
            rt.deadline_ms = 1.5 * (1000.0 / rt.control_hz)
        self.gate.rank_ladder = sorted({int(float(v)) for v in self.gate.rank_ladder}, reverse=True)
        self.gate.rank_ladder = [v for v in self.gate.rank_ladder if 1 <= v <= p.lora_rank] or [p.lora_rank]
        self.gate.step_scales = sorted({float(v) for v in self.gate.step_scales}, reverse=True)
        self.gate.step_scales = [v for v in self.gate.step_scales if 0.0 < v <= 1.0] or [1.0]
        if self.gate.mode not in {"analytic", "bound", "conformal", "off"}:
            raise ValueError(f"unknown gate.mode {self.gate.mode!r}")
        if self.adaptation.mode not in {"gated", "plain", "auto", "off"}:
            raise ValueError(f"unknown adaptation.mode {self.adaptation.mode!r}")
        if not 0.0 < self.certificate.conformal.alpha < 1.0:
            raise ValueError("certificate.conformal.alpha must be in (0, 1)")
        if self.certificate.sketch_rank < 1:
            raise ValueError("certificate.sketch_rank must be >= 1")
        if self.safety.max_eef_step <= 0 or self.safety.max_joint_step <= 0:
            raise ValueError("safety step limits must be positive")
        if self.safety.table_z > self.safety.workspace_min[2]:
            self.safety.table_z = float(self.safety.workspace_min[2])
        self.telemetry.dir = self.telemetry.dir or str(Path(self.output_dir) / self.name)
        if not self.certificate.path:
            self.certificate.path = str(Path(self.telemetry.dir) / "certificate.json")
        if self.adaptation.enabled and self.adaptation.mode == "off":
            self.adaptation.enabled = False
        if not self.gate.enabled or self.gate.mode == "off":
            self.adaptation.mode = "plain" if self.adaptation.mode != "off" else "off"
        return self

    # -- reports -----------------------------------------------------------------------
    def fingerprint(self) -> str:
        import hashlib

        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Generic dataclass construction from YAML
# --------------------------------------------------------------------------------------
def _build(cls: Any, raw: Dict[str, Any]) -> Any:
    if not isinstance(raw, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(raw).__name__}")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError(f"{cls.__name__} got unknown keys: {sorted(unknown)}")
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        hint = hints.get(f.name)
        value = raw[f.name]
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[f.name] = _build(hint, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)
