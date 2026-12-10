"""FABLE on-robot runtime: control loop, adapter hot-swap, latency accounting.

Layout (bottom-up, one direction only):

``clock``    Clock protocol, MonotonicClock, FakeClock, PeriodicTimer, DeadlineTracker
``latency``  ring-buffer latency series, stage timers, reports, deadline accounts
``swap``     AdapterBank: immutable versioned adapters, atomic publish, pin, rollback
``budget``   LatencyGovernor: which gate plan fits the time budget, with hysteresis
``loop``     ControlLoop: the servo/policy state machine, interpolation, watchdog

The **control path** is ``loop`` + ``clock`` + the servo side of ``swap``.  Everything
involved in adaptation (gate, certificate, trainer) is off that path and meets it only
through :class:`~fable.deploy.runtime.swap.AdapterBank`.  ``budget`` runs in the
adaptation worker thread, chosen by the deployment engine — never on the servo path.

Honest timing statement
-----------------------
This is a *soft* real-time stack.  Python cannot guarantee hard deadlines; what these
modules guarantee is deterministic scheduling arithmetic, explicit deadline/lateness
accounting, and a fail-closed watchdog path (decelerate -> safe hold -> latched stop)
when the state or the cached action chunk goes stale.  Read each module docstring for
its exact contract and its explicit non-guarantees.
"""

from __future__ import annotations

from .budget import GatePlan, LatencyGovernor, plan_units
from .clock import (
    NS_PER_MS,
    NS_PER_S,
    SPIN_NS,
    Clock,
    DeadlineTracker,
    FakeClock,
    MonotonicClock,
    PeriodicTimer,
)
from .latency import DeadlineAccount, LatencyReport, LatencySeries, StageTimer, summarize
from .loop import ControlLoop, LoopEvent, LoopResult, LoopState
from .swap import AdapterBank, SwapStats

__all__ = [
    # clock
    "Clock",
    "MonotonicClock",
    "FakeClock",
    "PeriodicTimer",
    "DeadlineTracker",
    "NS_PER_S",
    "NS_PER_MS",
    "SPIN_NS",
    # latency
    "LatencySeries",
    "StageTimer",
    "LatencyReport",
    "DeadlineAccount",
    "summarize",
    # swap
    "AdapterBank",
    "SwapStats",
    # budget
    "GatePlan",
    "LatencyGovernor",
    "plan_units",
    # loop
    "ControlLoop",
    "LoopState",
    "LoopEvent",
    "LoopResult",
]
