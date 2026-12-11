#!/usr/bin/env bash
set -euo pipefail

# Optional: fetch the official OpenArm MJCF + meshes from upstream (Apache-2.0).
#
# The simulator in this repository builds its own MJCF from the numerically
# extracted parameters and needs no network.  Fetch the upstream scene if you
# want the official meshes for figures, or to compare against the vendor model:
#
#   scripts/fetch_openarm_mujoco.sh
#   icl-lora sim model --version v1 --variant effort --out /tmp/x.xml  # generated
#   python - <<'PY'
#   from icl_lora.openarm.env import OpenArmSim
#   from icl_lora.openarm.spec import load_arm
#   sim = OpenArmSim(load_arm("v1", "left"), xml_path="third_party/openarm_mujoco/v1/single/single_effort.xml")
#   PY
#
# The upstream commit is pinned to the one recorded in THIRD_PARTY_NOTICES.md.
cd "$(dirname "$0")/.."

UPSTREAM_COMMIT="e7deadedb4efab16f7ae9dae0261bcefc726ae6e"
DEST="third_party/openarm_mujoco"

if [ -d "$DEST/.git" ]; then
    echo "$DEST already exists"
    exit 0
fi

mkdir -p third_party
git clone --filter=blob:none https://github.com/enactic/openarm_mujoco.git "$DEST"
git -C "$DEST" checkout "$UPSTREAM_COMMIT"
echo "checked out $UPSTREAM_COMMIT into $DEST"
echo "license: Apache-2.0, Copyright 2026 Enactic, Inc. (see THIRD_PARTY_NOTICES.md)"
