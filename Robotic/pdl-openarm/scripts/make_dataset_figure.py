"""Dataset overview figure: force tracking, force-compression law, sample frames."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdl_openarm.data.schema import EpisodeStore
from pdl_openarm.sim.env import PHASE_ID

store = EpisodeStore.open(ROOT / "artifacts/data/tier1")
t = store.template(0)
hold = t["phase"] == PHASE_ID["hold"]
mean_force = np.array([t["force_n"][k][hold[k]][int(0.4 * hold[k].sum()):].mean() for k in range(8)])
comp = np.array([t["compression"][k][hold[k]].max() * 1000 for k in range(8)])
sp = t["force_sp"]

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), dpi=160)
ax = axes[0]
ax.plot([0, 50], [0, 50], "k--", lw=0.8)
ax.scatter(sp, mean_force, s=28)
ax.set_xlabel("force setpoint (N)")
ax.set_ylabel("measured hold force (N)")
ax.set_title("Compliance loop accuracy")
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(mean_force, comp, "o-", color="#2b7cd3")
ax.set_xlabel("measured force (N)")
ax.set_ylabel("tool compression (mm)")
ax.set_title("Force <-> deformation (k = 2.5 kN/m)")
ax.grid(alpha=0.25)

ax = axes[2]
frames = np.where(t["frame_phase"][0] == PHASE_ID["hold"])[0]
ax.imshow(t["images"][0, frames[len(frames) // 2]])
ax.set_title("hold frame, 4 N")
ax.axis("off")

fig.tight_layout()
out = ROOT / "artifacts/figures/fig_dataset.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print(f"wrote {out}")
print("mean force", np.round(mean_force, 2))
print("compression mm", np.round(comp, 1))
