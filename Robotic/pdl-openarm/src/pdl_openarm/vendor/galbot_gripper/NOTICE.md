# Galbot gripper (vendored)

`gripper.xml` and `meshes/` are the right-hand **Galbot parallel-jaw gripper**
extracted from the public robot description of Galbot One Golf:

- Repository: <https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description>
- Source file: `mjcf/galbot_one_golf.xml` (subtree `right_gripper_flange_link`)
- License: Apache-2.0 (see `LICENSE` in this directory)

Extraction is mechanical: the subtree, its meshes/materials, the driven hinge
`right_gripper_joint`, the five coupling equalities and the position actuator
(kp 200, kv 0.35, torque limit ±3.825 N·m) are unchanged. The root body was
renamed to `galbot_gripper_flange_link` and a site `galbot_tcp` was added to the
existing `right_gripper_tcp_link`. Regenerate with
`python scripts/vendor_galbot_gripper.py <path-to-cloned-description-repo>`.

Known modelled facts (used by the PDL scene):

| Quantity | Source |
|---|---|
| Drive joint | `right_gripper_joint`, hinge 0 … 1.703 rad |
| TCP | `right_gripper_tcp_link`, 0.13996 m along +x from `right_gripper_base_link` |
| Opening | 0 … 0.12 m (SDK spec, Galbot G1) |
| Actuator | position, kp = 200, kv = 0.35, forcerange ±3.825 N·m |
| Fingers | `right_gripper_r_finger_link` (+z side), `right_gripper_l_finger_link` (−z side) |
