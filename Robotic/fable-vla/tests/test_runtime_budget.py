"""Tests for the latency governor: cost model, degradation order, hysteresis."""

from __future__ import annotations

import pytest

from fable.deploy.config import GateConfig, RuntimeConfig
from fable.deploy.runtime.budget import GatePlan, LatencyGovernor, plan_units


def make_governor(sync_gate: bool = False, max_gate_ms: float = 50.0, **kwargs) -> LatencyGovernor:
    gate = GateConfig(
        rank_ladder=[16, 8, 4, 2, 1],
        step_scales=[1.0, 0.5, 0.25, 0.125],
        max_gate_ms=max_gate_ms,
    )
    runtime = RuntimeConfig(control_hz=10.0, servo_hz=100.0, sync_gate=sync_gate)
    return LatencyGovernor(gate, runtime, **kwargs)


# --------------------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------------------
def test_plan_units_is_monotone_in_each_degradation_direction():
    ladder = [16, 8, 4, 2, 1]
    scales = [1.0, 0.5, 0.25, 0.125]
    full = plan_units(64, ladder, scales)
    assert full == 64 + 8 * 5 + 4 * 4
    assert plan_units(64, ladder[:3], scales) < full  # fewer rungs
    assert plan_units(64, ladder[:1], scales[:2]) < plan_units(64, ladder[:1], scales)  # fewer scales
    assert plan_units(32, ladder[:1], scales[:1]) < plan_units(64, ladder[:1], scales[:1])  # smaller sketch


# --------------------------------------------------------------------------------------
# Full plan and the degradation ladder
# --------------------------------------------------------------------------------------
def test_full_plan_when_cheap():
    governor = make_governor()
    plan = governor.plan(gate_cost_estimate_ms=5.0)
    assert isinstance(plan, GatePlan)
    assert plan.sync is False
    assert plan.rank_ladder == [16, 8, 4, 2, 1]
    assert plan.step_scales == [1.0, 0.5, 0.25, 0.125]
    assert plan.sketch_rank == 64
    assert plan.budget_ms == 50.0
    assert plan.reason == "full"
    assert governor.control_period_ms == pytest.approx(100.0)


def test_degrade_ladder_before_scales_and_rank():
    governor = make_governor()
    plan = governor.plan(gate_cost_estimate_ms=60.0)  # full=60ms > 50ms budget
    assert plan.sync is False
    assert plan.rank_ladder == [16, 8]  # two rungs fit at 48 ms
    assert plan.step_scales == [1.0, 0.5, 0.25, 0.125]
    assert plan.sketch_rank == 64
    assert "ladder" in plan.reason


def test_degrade_scales_after_ladder_exhausted():
    governor = make_governor()
    plan = governor.plan(gate_cost_estimate_ms=70.0)  # ladder=1 still too slow; scales shrink
    assert plan.rank_ladder == [16]
    assert plan.step_scales == [1.0, 0.5, 0.25]
    assert plan.sketch_rank == 64
    assert "scales" in plan.reason


def test_degrade_sketch_rank_after_scales():
    governor = make_governor()
    plan = governor.plan(gate_cost_estimate_ms=150.0)
    assert plan.rank_ladder == [16]
    assert plan.step_scales == [1.0]
    assert plan.sketch_rank == 16
    assert "sketch_rank" in plan.reason


def test_over_budget_falls_back_to_minimal_async_plan():
    governor = make_governor()
    plan = governor.plan(gate_cost_estimate_ms=2_000.0)
    assert plan.sync is False
    assert plan.reason == "over_budget"
    assert plan.sketch_rank == 1
    assert plan.rank_ladder == [16]
    assert plan.step_scales == [1.0]


# --------------------------------------------------------------------------------------
# Sync mode: control-period budget, then async
# --------------------------------------------------------------------------------------
def test_sync_mode_fits_inside_control_period():
    governor = make_governor(sync_gate=True, max_gate_ms=500.0)
    assert governor.sync_budget_ms == pytest.approx(100.0)  # min(control period, max_gate)
    plan = governor.plan(gate_cost_estimate_ms=80.0)
    assert plan.sync is True
    assert plan.budget_ms == pytest.approx(100.0)
    assert plan.reason == "full"


def test_sync_mode_degrades_then_goes_async_when_control_period_too_short():
    governor = make_governor(sync_gate=True, max_gate_ms=500.0)
    sync_plan = governor.plan(gate_cost_estimate_ms=300.0)  # 300 ms cannot fit 100 ms
    assert sync_plan.sync is True  # degraded but still synchronous
    assert sync_plan.sketch_rank == 16
    async_plan = governor.plan(gate_cost_estimate_ms=1_000.0)  # even minimal sync cannot fit
    assert async_plan.sync is False
    assert async_plan.budget_ms == pytest.approx(500.0)
    assert async_plan.sketch_rank == 32


# --------------------------------------------------------------------------------------
# Hysteresis
# --------------------------------------------------------------------------------------
def test_hysteresis_prevents_flapping_near_the_budget():
    governor = make_governor()
    degraded = governor.plan(gate_cost_estimate_ms=60.0)
    assert degraded.rank_ladder == [16, 8]
    level = governor.level

    # 45 ms technically fits the 50 ms budget, but it is inside the 25 % recovery
    # margin: the governor refuses to flap back up immediately.
    for _ in range(5):
        hold = governor.plan(gate_cost_estimate_ms=45.0)
        assert hold.rank_ladder == degraded.rank_ladder
        assert "hysteresis" in hold.reason
        assert governor.level == level

    # Sustained comfortable headroom upgrades only after hysteresis_plans plans.
    assert governor.plan(gate_cost_estimate_ms=30.0).rank_ladder == [16, 8]
    assert governor.plan(gate_cost_estimate_ms=30.0).rank_ladder == [16, 8]
    recovered = governor.plan(gate_cost_estimate_ms=30.0)
    assert recovered.rank_ladder == [16, 8, 4, 2, 1]
    assert recovered.reason == "full"
    assert governor.level == 0


def test_downgrade_is_immediate():
    governor = make_governor()
    governor.plan(gate_cost_estimate_ms=5.0)  # full
    plan = governor.plan(gate_cost_estimate_ms=500.0)  # suddenly expensive
    assert plan.rank_ladder == [16]
    assert plan.sketch_rank == 1
    assert governor.level > 0


# --------------------------------------------------------------------------------------
# observe() calibration
# --------------------------------------------------------------------------------------
def test_observe_calibrates_the_cost_model():
    governor = make_governor()
    assert governor.full_cost_ms is None
    governor.observe(40.0)  # first observation, no active plan: attributed to full
    assert governor.ewma_gate_ms == pytest.approx(40.0)
    assert governor.full_cost_ms == pytest.approx(40.0)
    full = governor.plan()  # no explicit estimate: uses the calibrated model
    assert full.reason == "full"

    governor.observe(120.0)
    # EWMA(alpha=0.25): 0.75*40 + 0.25*120 = 60 ms
    assert governor.ewma_gate_ms == pytest.approx(60.0)
    assert governor.headroom_ms == pytest.approx(100.0 - 60.0)
    plan = governor.plan()
    assert plan.reason != "full"
    assert plan.rank_ladder == [16, 8]
    stats = governor.stats()
    assert stats["observations"] == 2
    assert stats["level"] > 0


def test_reset_forgets_calibration():
    governor = make_governor()
    governor.observe(200.0)
    governor.plan()
    governor.reset()
    assert governor.ewma_gate_ms is None
    assert governor.last_plan is None
    assert governor.plan(gate_cost_estimate_ms=5.0).reason == "full"


def test_negative_estimate_rejected():
    governor = make_governor()
    with pytest.raises(ValueError):
        governor.plan(gate_cost_estimate_ms=-1.0)
