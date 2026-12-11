#!/usr/bin/env bash
# Full pose-path + vision-path reproduction on the OpenArm digital twin.
# Every stage is resumable; existing data caches and metrics are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/openarm_cell.yaml}
VISION=${VISION:-configs/openarm_cell_vision.yaml}
POSE_CKPT=${POSE_CKPT:-runs/openarm_pose/pretrain/best.pt}
VIS_CKPT=${VIS_CKPT:-runs/openarm_vision/pretrain2/best.pt}

echo "== OpenArm check =="
lvla openarm-check --config "$CONFIG" --out results/openarm_check --episodes 8

echo "== pose path =="
lvla pretrain   --config "$CONFIG" --out runs/openarm_pose/pretrain
lvla diagnose   --config "$CONFIG" --ckpt "$POSE_CKPT" --out results
lvla baseline   --config "$CONFIG" --out results/baseline.json --arms S6,OPENARM
lvla sweep      --config "$CONFIG" --ckpt "$POSE_CKPT" --out runs/openarm_pose/sweep
lvla analyze    --config "$CONFIG" --sweep runs/openarm_pose/sweep --ckpt "$POSE_CKPT" --out results

echo "== vision path =="
lvla pretrain   --config "$VISION" --out runs/openarm_vision/pretrain2
lvla diagnose   --config "$VISION" --ckpt "$VIS_CKPT" --out results/vision
lvla sweep      --config "$VISION" --ckpt "$VIS_CKPT" --out runs/openarm_vision/sweep
lvla adapt      --config "$VISION" --ckpt "$VIS_CKPT" --rp 6 --rl 8 --scope full \
                --out runs/openarm_vision/full
lvla analyze    --config "$VISION" --sweep runs/openarm_vision/sweep --ckpt "$VIS_CKPT" --out results/vision

echo "== deployment =="
lvla export --config "$CONFIG" --ckpt runs/openarm_pose/adapt_full40/best.pt --rp 6 --rl 8 --scope full --out runs/openarm_pose/bundle
lvla deploy-selftest --config "$CONFIG" --bundle runs/openarm_pose/bundle --steps 250
echo "done"
