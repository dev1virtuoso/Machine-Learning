"""Deployable policy bundles and the OpenArm hardware loop.

This package is import-safe without hardware dependencies: ``openarm_driver``,
``cv2`` and ``pyrealsense2`` are imported lazily only when the corresponding
backend is selected.
"""

from .bundle import BUNDLE_FORMAT, export_bundle, load_bundle
from .camera import make_camera, preprocess_frame
from .robot import MockOpenArm, OpenArmCAN, make_robot
from .runner import LowRankVLAClient, run_deploy, run_selftest
from .safety import SafetyLimiter, SafetyLimits

__all__ = [
    "BUNDLE_FORMAT",
    "export_bundle",
    "load_bundle",
    "make_camera",
    "preprocess_frame",
    "MockOpenArm",
    "OpenArmCAN",
    "make_robot",
    "LowRankVLAClient",
    "run_deploy",
    "run_selftest",
    "SafetyLimiter",
    "SafetyLimits",
]
