# Docker

A CPU-only image: NumPy, PyTorch (CPU wheels), MuJoCo (headless via OSMesa), and
the package installed with the `dev,sim` extras. It is used for

- reproducing the test suite and the two experiment scripts on a machine without
  a Python environment,
- replaying a deployment log (`deploy replay`) on any laptop,
- dry-running the mock and MuJoCo deployments.

```bash
docker build -f docker/Dockerfile -t icl-lora-control .
docker run --rm icl-lora-control pytest -q
docker run --rm icl-lora-control python experiments/run_phase1_openarm.py --quick --out /tmp/out
docker run --rm icl-lora-control icl-lora deploy run --config configs/runtime_mujoco.yaml --out /tmp/logs
```

The image does **not** contain ROS 2. For the real arm, run the package inside
the robot's ROS 2 environment (`docs/openarm-setup.md`) or extend this image
from an `ros:<distro>` base and source the ROS setup before installing.

Notes:

- Rendering in MuJoCo uses `MUJOCO_GL=osmesa` inside the container; the control
  and calibration paths run headless without rendering.
- The build runs the smoke tests, so a broken image fails the build rather than
  failing on the robot.
