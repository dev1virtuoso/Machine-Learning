"""Live MuJoCo demo of a PDL model on OpenArm (see ``pdl-openarm demo``).

Public surface::

    from pdl_openarm.demo import DemoOptions, run_demo
    run_demo(DemoOptions(mode="trained", episodes=3, window=False))

Modules:
    estimator  checkpoint -> calibrated camera-to-force predictor
    trainer    background training that publishes live snapshots
    session    real-time MuJoCo loop, inference cadence, scoring
    viewer     composited HUD (live Tk window / recorder)
    runner     mode resolution and wiring
"""
from __future__ import annotations

from pdl_openarm.demo.estimator import ForceEstimator, ModelState, Prediction
from pdl_openarm.demo.runner import DemoOptions, run_demo
from pdl_openarm.demo.session import DemoResult, DemoSession

__all__ = [
    "DemoOptions",
    "DemoResult",
    "DemoSession",
    "ForceEstimator",
    "ModelState",
    "Prediction",
    "run_demo",
]
