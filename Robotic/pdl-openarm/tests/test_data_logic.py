"""Pair construction and dataset array plumbing (no MuJoCo needed)."""
import numpy as np

from pdl_openarm.data.pairs import build_pairs, rank_pairs
from pdl_openarm.sim.env import PHASE_ID


def _fake_template(forces=(4.0, 8.0, 16.0), n_hold=3):
    k = len(forces)
    frames = k * n_hold
    return {
        "force_sp": np.asarray(forces, dtype=np.float32),
        "valid": np.ones(k, dtype=bool),
        "frame_phase": np.full((k, frames // k), PHASE_ID["hold"], dtype=np.int8),
        "frame_log_idx": np.arange(frames // k, dtype=np.int32)[None, :].repeat(k, axis=0),
    }


def test_pairs_are_ordered_and_cover_all_combinations():
    t = _fake_template()
    pairs = build_pairs(t, frame_kind="hold")
    assert len(pairs["log_alpha"]) == 3 * 3            # 3 ordered pairs x 3 frames
    assert np.all(pairs["force_b"] > pairs["force_a"])
    a4 = pairs["log_alpha"][pairs["force_a"] == 4.0]
    assert np.allclose(np.unique(np.round(a4, 6)), np.round([np.log(2.0), np.log(4.0)], 6))


def test_invalid_episodes_are_dropped():
    t = _fake_template()
    t["valid"] = np.array([True, False, True])
    pairs = build_pairs(t, frame_kind="hold")
    # only ordered pairs survive, so the invalid middle episode appears in neither slot
    assert set(np.unique(pairs["episode_a"])) == {0}
    assert set(np.unique(pairs["episode_b"])) == {2}


def test_rank_pairs_keep_only_the_sign():
    t = _fake_template()
    pairs = rank_pairs(t, frame_kind="hold")
    assert np.all(np.abs(pairs["log_alpha"]) > 0)
    assert np.all(pairs["rank_only"])
