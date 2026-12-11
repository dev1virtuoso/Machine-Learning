# Third-party notices

This repository is MIT-licensed (see `LICENSE`).  It includes numerical
parameters and derivative geometry descriptions from the OpenArm open-source
project, which is licensed under the Apache License 2.0.  The Apache-2.0
notices are reproduced below as required.

---

## OpenArm robot description (`enactic/openarm_mujoco`)

- Upstream repository: <https://github.com/enactic/openarm_mujoco>
- Upstream commit used for parameter extraction:
  `e7deadedb4efab16f7ae9dae0261bcefc726ae6e` (master, 2026-12-08)
- License: Apache License 2.0
- Copyright: Copyright 2026 Enactic, Inc.

Files read by `tools/extract_openarm_params.py` (SHA-256 recorded in
`src/icl_lora/openarm/openarm_params.json` under `provenance.files`):

```
v2/components/nominal_left_arm.xml
v2/components/shared_left_arm.xml
v2/components/nominal_right_arm.xml
v2/components/shared_right_arm.xml
v2/bimanual/assembly.xml
v2/components/bimanual_common.xml
v1/components/left_arm.xml
v1/components/right_arm.xml
v1/pedestal/assembly.xml
```

What is derived from them:

- `src/icl_lora/openarm/openarm_params.json` — body tree offsets, joint axes,
  joint ranges, link masses, centres of mass, inertia tensors, motor torque
  limits, joint damping/armature/friction, and the vendor position-loop gains.
- `src/icl_lora/openarm/model.py` — a MJCF generated from those parameters using
  primitive (capsule/cylinder/box/sphere) visual and collision proxies.  It is
  **not** a copy of the upstream mesh assets, which are not redistributed here.

What is *not* included: the upstream STL/OBJ meshes, textures, and the upstream
MJCF files themselves.  To use the official meshes, install the upstream
`openarm-mujoco` package or clone the upstream repository and pass
`--official-model path/to/scene.xml` to the simulation commands.

## OpenArm ROS 2 packages (`enactic/openarm_ros2`)

- Upstream repository: <https://github.com/enactic/openarm_ros2>
- Upstream commit used for the joint-velocity and acceleration limits:
  `57576b7cfad25b0038eb0c3fdac97e1b20720688` (main, 2026-12-08)
- License: Apache License 2.0
- Copyright: Copyright 2025 Enactic, Inc.

Derived data: the per-joint velocity limits
(`openarm_bimanual_moveit_config/config/openarm_v2.0/joint_limits.yaml`) and the
ros2_control controller/joint names
(`openarm_bringup/config/controllers/openarm_bimanual_controllers.yaml`), both
recorded in `openarm_params.json` and the deployment configurations.

## Runtime dependencies

| Package | License | Use |
|---|---|---|
| MuJoCo (`mujoco`) | Apache-2.0 | physics simulation, `mj_rne` cross-checks, rendering |
| PyTorch (`torch`) | BSD-3-Clause | analytic translator, VLA study |
| NumPy | BSD-3-Clause | all numerical code, deployment runtime |
| Matplotlib | PSF-based (matplotlib license) | figures |
| PyYAML | MIT | configuration files |
| pytest | MIT | test suite |

All dependencies are installed separately by the user through the package
extras (`pip install "icl-lora-control[all]"`) and are not vendored here.

---

## Apache License 2.0 (excerpt)

The full license text is available at <https://www.apache.org/licenses/LICENSE-2.0>.

```
Copyright 2026 Enactic, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
