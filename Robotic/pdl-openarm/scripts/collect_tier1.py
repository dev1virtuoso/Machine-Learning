"""Collect the Tier-1 dataset (24 templates x 8 force setpoints)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdl_openarm.config import DataConfig, EnvConfig
from pdl_openarm.data.collect import collect_dataset

if __name__ == "__main__":
    cfg = DataConfig()
    collect_dataset(cfg, env_cfg=EnvConfig(), out_dir="artifacts/data/tier1")
