#!/usr/bin/env python3
"""Read-only OpenArm CAN check: confirm the driver sees the arm.

This does **not** move the arm. It imports the official Enactic driver, loads
the bundled configuration, reads the current joint state and prints it next to
the limits from the MuJoCo model. Use it before `lvla deploy --dry-run`.

    python scripts/openarm_can_check.py --side right --config openarm_cell

Exit codes: 0 = communication OK, 1 = import/communication failure.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", default="right", choices=["right", "left"])
    parser.add_argument("--config", default="openarm_cell")
    parser.add_argument("--can-interface", default=None)
    args = parser.parse_args()

    try:
        import openarm_driver
    except ImportError:
        print("openarm_driver is not installed: pip install -e '.[deploy]'", file=sys.stderr)
        return 1
    print("bundled configs:", openarm_driver.available_configs())
    config = openarm_driver.Config(args.config)
    kwargs = {"can_interface": args.can_interface} if args.can_interface else {}
    arm = openarm_driver.SingleArmDriver(f"{args.side}_arm", config, **kwargs)
    try:
        q = np.asarray(arm.fetch_position(), dtype=float)
        qvel = np.asarray(arm.fetch_velocity(), dtype=float)
        temp = np.maximum(arm.fetch_mos_temperature(), arm.fetch_rotor_temperature())
    finally:
        arm.stop()
    limits = config.get_joint_limits(f"{args.side}_arm")
    print(json.dumps({
        "side": args.side,
        "position_8d": q.round(4).tolist(),
        "velocity_8d": qvel.round(4).tolist(),
        "temperature_c": np.asarray(temp).round(1).tolist(),
        "joint_limits": np.asarray(limits).round(4).tolist(),
        "safety_stop_reason": arm.safety_stop_reason,
        "in_limits": bool(np.all(q[:7] >= limits[:7, 0] - 1e-3)
                          and np.all(q[:7] <= limits[:7, 1] + 1e-3)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
