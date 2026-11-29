# Vendored third-party assets

## `openarm_v2/` — OpenArm MuJoCo description files

Source: <https://github.com/enactic/openarm_mujoco> (package `openarm-mujoco` 2.3.0).
Copyright 2026 Enactic, Inc. Licensed under the Apache License, Version 2.0
(see `openarm_v2/LICENSE`).

These files are vendored verbatim so that this project is self-contained and
bit-reproducible: the MuJoCo cell used for every experiment is the official
OpenArm v2 cell (`cell/cell.xml`) plus the scene additions made in
`pdl_openarm.sim.scene` (compliance pad, series-elastic tool, cameras). The
vendored tree is **not modified**; all additions are applied at load time via
the MuJoCo `MjSpec` API and the composed scene can be dumped with
`pdl-openarm scene --dump`.
