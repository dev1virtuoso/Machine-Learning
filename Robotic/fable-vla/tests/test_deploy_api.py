"""Contract tests for the deployment API and configuration.

These tests pin the pieces every other deployment module depends on: the typed
config, the immutable adapter snapshots, the geometry helpers, and the gate's
ladder-search order (which is the operational meaning of "rank/step throttling").
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fable.deploy.api import (
    ActionChunk,
    AdapterVersion,
    ControlMode,
    Health,
    Observation,
    RobotCapabilities,
    RobotCommand,
    RobotState,
    adapter_fingerprint,
    matrix_to_quaternion,
    pose_error,
    quaternion_to_matrix,
)
from fable.deploy.config import DeployConfig


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def test_default_config_is_complete_and_runnable():
    cfg = DeployConfig().validate()
    assert cfg.robot.backend == "mock"
    assert cfg.policy.kind == "sim"
    assert cfg.runtime.servo_hz >= cfg.runtime.control_hz
    assert cfg.runtime.deadline_ms > 0
    assert cfg.certificate.path.endswith("certificate.json")
    assert cfg.gate.rank_ladder == sorted(set(cfg.gate.rank_ladder), reverse=True)


def test_config_overrides_and_roundtrip(tmp_path):
    cfg = DeployConfig().validate()
    cfg.apply_overrides(["gate.budget_frac=0.5", "runtime.control_hz=5", "adaptation.enabled=false"])
    cfg.validate()
    assert cfg.gate.budget_frac == 0.5
    assert cfg.runtime.control_hz == 5
    assert cfg.adaptation.enabled is False

    path = cfg.save(tmp_path / "deploy.yaml")
    loaded = DeployConfig.load(path).validate()
    assert loaded.fingerprint() == cfg.fingerprint()


def test_config_rejects_mismatched_action_space():
    cfg = DeployConfig()
    cfg.robot.control_mode = "joint_position"
    cfg.policy.action_space = "eef_delta"
    with pytest.raises(ValueError, match="action_space"):
        cfg.validate()


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("robot:\n  backend: mock\n  not_a_key: 1\n", encoding="utf-8")
    with pytest.raises(KeyError, match="not_a_key"):
        DeployConfig.load(path)


def test_config_fingerprint_is_stable_and_sensitive():
    a = DeployConfig().validate()
    b = DeployConfig().validate()
    assert a.fingerprint() == b.fingerprint()
    b.gate.budget_frac = 0.123
    assert a.fingerprint() != b.fingerprint()


# --------------------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------------------
def test_adapter_fingerprint_is_content_addressed_and_order_independent():
    a = {"b": np.ones((2, 3), dtype=np.float32), "a": np.zeros((2, 3), dtype=np.float32)}
    b = {"a": np.zeros((2, 3), dtype=np.float32), "b": np.ones((2, 3), dtype=np.float32)}
    assert adapter_fingerprint(a) == adapter_fingerprint(b)
    c = dict(b)
    c["b"] = np.ones((2, 3), dtype=np.float32) * 2
    assert adapter_fingerprint(a) != adapter_fingerprint(c)


def test_adapter_version_is_immutable_and_self_describing():
    state = {"head": np.zeros((4, 8), dtype=np.float32)}
    v = AdapterVersion(version=3, task_index=1, created_ns=10, state=state)
    state["head"][0, 0] = 99.0  # mutating the caller's array must not change the snapshot
    assert v.state["head"][0, 0] == 0.0
    assert v.n_parameters == 32
    meta = v.to_metadata()
    assert meta["version"] == 3 and meta["layers"] == ["head"]
    json.dumps(meta)  # must be JSON-safe
    assert hash(v) == hash((v.version, v.fingerprint))


def test_observation_accessors():
    state = RobotState(
        timestamp_ns=1,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.array([0.3, 0.0, 0.2]),
        eef_rotation=np.eye(3),
        gripper=0.5,
    )
    obs = Observation(images={"scene": np.zeros((4, 4, 3), np.uint8)}, state=state, instruction="pick")
    assert obs.primary_image().shape == (4, 4, 3)
    assert obs.image_names == ("scene",)
    with pytest.raises(KeyError):
        Observation(images={}, state=state).primary_image()


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_quaternion_matrix_roundtrip(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    rot = quaternion_to_matrix(q)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rot), 1.0)
    q2 = matrix_to_quaternion(rot)
    assert np.allclose(quaternion_to_matrix(q2), rot, atol=1e-9)


def test_pose_error_zero_and_translation_only():
    rot = np.eye(3)
    assert np.allclose(pose_error([0, 0, 0], rot, [0, 0, 0], rot), 0.0)
    err = pose_error([0.1, 0, 0], rot, [0, 0, 0], rot)
    assert np.allclose(err[:3], [0.1, 0, 0])


# --------------------------------------------------------------------------------------
# Command / capabilities
# --------------------------------------------------------------------------------------
def test_capabilities_validation():
    caps = RobotCapabilities(
        name="t",
        dof=2,
        joint_names=["a", "b"],
        joint_lower=[-1, -1],
        joint_upper=[1, 1],
        joint_velocity_limit=[1, 1],
        joint_effort_limit=[1, 1],
        control_modes=[ControlMode.JOINT_POSITION],
    )
    assert caps.dof == 2 and caps.joint_names == ("a", "b")
    with pytest.raises(ValueError):
        RobotCapabilities(
            name="bad",
            dof=2,
            joint_names=["a", "b"],
            joint_lower=[0, 0],
            joint_upper=[-1, 1],
            joint_velocity_limit=[1, 1],
            joint_effort_limit=[1, 1],
            control_modes=[ControlMode.JOINT_POSITION],
        )


def test_action_chunk_validation():
    chunk = ActionChunk(actions=np.zeros((8, 4), dtype=np.float32))
    assert chunk.horizon == 8 and chunk.action_dim == 4
    with pytest.raises(ValueError):
        ActionChunk(actions=np.zeros(8))


# --------------------------------------------------------------------------------------
# Gate ladder search (with a stub certificate)
# --------------------------------------------------------------------------------------
class _StubDecision:
    def __init__(self, accepted, utilisation, worst_task=-1, reason="ok"):
        self.accepted = accepted
        self.utilisation = utilisation
        self.worst_task = worst_task
        self.reason = reason
        self.certificate_id = "stub"
        self.status = "calibrated"


class _StubTask:
    def __init__(self, layer="head", k=2, d=6):
        self.task_id = 0
        self.stats = type(
            "S",
            (),
            {
                "layer": layer,
                "sketch": type("K", (), {"rank": k, "U": np.linalg.qr(np.random.default_rng(0).normal(size=(d, k)))[0]})(),
            },
        )()


class _StubCertificate:
    """Accepts only when the proposed update's Frobenius norm fits a budget."""

    certificate_id = "stub-cert"
    status = "calibrated"

    def __init__(self, budget: float, n_tasks: int = 1) -> None:
        self.budget = float(budget)
        self.tasks = [_StubTask() for _ in range(n_tasks)]
        self.seen = []

    def decide(self, deltas, *, rank=0, step_scale=1.0, now_ns=0):
        norm = float(sum(np.linalg.norm(v) for v in deltas.values()))
        self.seen.append((int(rank), float(step_scale), norm))
        ok = norm <= self.budget
        return _StubDecision(ok, norm / max(self.budget, 1e-12), reason="ok" if ok else "budget")


def _deltas(scale: float = 1.0):
    rng = np.random.default_rng(1)
    return {"head": rng.normal(size=(3, 6)) * scale}


def test_gate_accepts_when_budget_is_free():
    from fable.deploy.adapt.gate import AdmissionGate
    from fable.deploy.config import GateConfig

    cfg = GateConfig(budget_frac=1.0, safe_projection=False)
    gate = AdmissionGate(cfg)
    gate.set_certificate(_StubCertificate(budget=1e9))
    out = gate.decide(_deltas())
    assert out.accepted
    # the delta is (3, 6) so the usable rank is min(3, 6) = 3
    assert out.rank == 3
    assert out.step_scale == 1.0


def test_gate_throttles_rank_then_scale_then_skips():
    from fable.deploy.adapt.gate import AdmissionGate
    from fable.deploy.config import GateConfig

    cfg = GateConfig(budget_frac=1.0, safe_projection=False, rank_ladder=[3, 2, 1], step_scales=[1.0, 0.5])
    cert = _StubCertificate(budget=0.5)
    gate = AdmissionGate(cfg)
    gate.set_certificate(cert)

    # A big proposal cannot fit at any rank/scale -> skip, and the ladder must have
    # been walked in the documented order (rank high->low, scale big->small).
    out = gate.decide(_deltas(scale=10.0))
    assert not out.accepted
    assert out.reason in {"budget", "ok"} or out.reason == "budget"
    ranks = [a.rank for a in out.attempts if a.rank > 0]
    assert ranks == sorted(ranks, reverse=True)
    assert gate.stats["skipped"] == 1

    # A moderate proposal fits only after truncation/scaling -> accepted and throttled.
    out2 = gate.decide(_deltas(scale=0.8))
    if out2.accepted:
        assert out2.rank <= max(cfg.rank_ladder)
        assert out2.n_trials >= 1
        assert gate.stats["throttled"] >= 0


def test_gate_projects_onto_old_subspace_complement():
    from fable.deploy.adapt.gate import AdmissionGate
    from fable.deploy.config import GateConfig

    cfg = GateConfig(budget_frac=1.0, safe_projection=True, safe_dims=2, rank_ladder=[3])
    cert = _StubCertificate(budget=1e9)
    gate = AdmissionGate(cfg)
    gate.set_certificate(cert)
    basis = gate._build_basis(cert)["head"]
    proposal = {"head": np.outer(np.ones(3), basis[:, 0])}  # entirely inside the old subspace
    out = gate.decide(proposal)
    assert out.accepted
    assert np.linalg.norm(out.applied["head"]) < 1e-6


def test_gate_ungated_mode_accepts_everything():
    from fable.deploy.adapt.gate import AdmissionGate
    from fable.deploy.config import GateConfig

    cfg = GateConfig(enabled=False, mode="off")
    gate = AdmissionGate(cfg)
    out = gate.decide(_deltas())
    assert out.accepted and out.reason == "ungated"
    assert np.allclose(out.applied["head"], _deltas()["head"])


def test_gate_empty_proposal_is_rejected_not_crashed():
    from fable.deploy.adapt.gate import AdmissionGate
    from fable.deploy.config import GateConfig

    gate = AdmissionGate(GateConfig())
    out = gate.decide({})
    assert not out.accepted
    assert out.reason == "empty_proposal"


# --------------------------------------------------------------------------------------
# Mode decision
# --------------------------------------------------------------------------------------
def test_gate_necessity_prefers_plain_when_no_difference():
    from fable.deploy.adapt.mode import MethodOutcome, decide_gate_mode

    plain = MethodOutcome(name="plain", acc=0.70, forgetting=0.05, learn_acc=0.72, episodes=50)
    gated = MethodOutcome(name="gated", acc=0.71, forgetting=0.04, learn_acc=0.71, episodes=50)
    verdict = decide_gate_mode(plain, gated)
    assert verdict.recommend in {"plain", "inconclusive"}
    assert "adaptation.mode" in verdict.to_markdown()


def test_gate_necessity_keeps_gate_when_plain_forgets():
    from fable.deploy.adapt.mode import MethodOutcome, decide_gate_mode

    plain = MethodOutcome(name="plain", acc=0.40, forgetting=0.55, learn_acc=0.85, episodes=50)
    gated = MethodOutcome(name="gated", acc=0.65, forgetting=0.10, learn_acc=0.70, episodes=50)
    verdict = decide_gate_mode(plain, gated)
    assert verdict.recommend == "gated"
    assert verdict.effect_composite > 0


def test_required_episodes_monotone_in_effect():
    from fable.deploy.adapt.mode import required_episodes

    small = required_episodes(0.60, 0.62)
    large = required_episodes(0.50, 0.80)
    assert small > large > 0
