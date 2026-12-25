"""Acceptance tests for the L.E.P.A.U.T.E. pipeline integration layer.

Run from ``main/``::

    ../.venv/bin/python -m unittest test_integration.py

Everything here is fast and synthetic: 64x64 mock images, tiny Sim(3)
datasets and (for the pipeline smoke test) ``run_pipeline(mock=True)``.  All
temporary files (``data_store``, checkpoints) live under ``tempfile``.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import geometry as geo
import real_geometry as rg
from models import SE3ResidualRefiner
from pipeline_and_config import (
    LepauteConfig,
    DisplayMode,
    build_sim3_training_datasets,
    train_sequence_loop,
)
from vision_tracking import MonocularDirectTracker, ManifoldKinematicForecaster
from main import run_pipeline


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_config(tmpdir: str, **overrides) -> LepauteConfig:
    """Small CPU-only test config (64x64, no ORB fallback, no workers)."""
    kwargs = dict(
        device="cpu",
        data_store=os.path.join(tmpdir, "test_store.db"),
        orig_h=64,
        orig_w=64,
        fx=50.0,
        fy=50.0,
        cx=32.0,
        cy=32.0,
        pyramid_levels=2,
        enable_orb_fallback=False,
        use_compiler=False,
        num_workers=0,
    )
    kwargs.update(overrides)
    return LepauteConfig(**kwargs)


def _mock_pair(size: int = 64, shift: int = 2):
    """Deterministic textured RGB pair (smooth gradients + blobs)."""
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    base = np.clip(
        128.0 + 55.0 * np.sin(x / 7.0) + 40.0 * np.cos(y / 9.0), 0.0, 255.0
    ).astype(np.uint8)
    cv2.circle(base, (size // 3, size // 3), size // 8, 235, -1)
    cv2.rectangle(base, (size // 2, size // 2), (size // 2 + 10, size // 2 + 10), 20, -1)
    moved = np.roll(base, shift, axis=1)
    return (
        cv2.cvtColor(base, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(moved, cv2.COLOR_GRAY2RGB),
    )


class _SevenElementSim3Dataset(Dataset):
    """Tiny 7-element batch dataset: 7th target is ``log_scale_gt``."""

    def __init__(self, length: int = 4, size: int = 64, seed: int = 0):
        self.length = int(length)
        self.size = int(size)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        g = torch.Generator().manual_seed(self.seed * 100003 + int(idx))
        t_a = torch.rand(3, self.size, self.size, generator=g)
        t_b = torch.rand(3, self.size, self.size, generator=g)
        xi_gt = 0.1 * torch.randn(6, generator=g)
        xi_noisy = xi_gt + 0.01 * torch.randn(6, generator=g)
        log_scale_gt = float(0.1 * torch.randn((), generator=g).item())
        return (t_a, t_b, xi_gt, xi_noisy, 0, 0.4, log_scale_gt)


# ---------------------------------------------------------------------------
# MonocularDirectTracker: equivariance extensions
# ---------------------------------------------------------------------------

class TestTrackerRealGeometry(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.config = _make_config(self.test_dir.name)
        self.tracker = MonocularDirectTracker(self.config)
        self.img_a, self.img_b = _mock_pair()

    def tearDown(self):
        self.test_dir.cleanup()

    # -- track_sim3 ----------------------------------------------------
    def test_track_sim3_native_or_fallback(self):
        xi, log_scale, score = self.tracker.track_sim3(
            self.img_a, self.img_b, scale_prior=0.4
        )
        self.assertEqual(xi.shape, (6,))
        self.assertEqual(xi.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(xi)))
        self.assertIsInstance(log_scale, float)
        self.assertTrue(np.isfinite(log_scale))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 0.95)
        if geo.has_c_sim3_optimization():
            # The native LM preserves the supplied (identity) scale: the Sim(3)
            # scale direction is an exact gauge of the photometric model.
            self.assertAlmostEqual(log_scale, 0.0, places=6)
            self.assertGreater(score, 0.02)

    def test_track_sim3_fallback_never_raises(self):
        with patch(
            "vision_tracking.lm_refine_sim3_pose_pyramid",
            side_effect=RuntimeError("simulated native failure"),
        ), patch("vision_tracking.has_c_sim3_optimization", return_value=True):
            xi, log_scale, score = self.tracker.track_sim3(
                self.img_a, self.img_b, scale_prior=0.4
            )
        self.assertEqual(xi.shape, (6,))
        self.assertTrue(np.all(np.isfinite(xi)))
        self.assertEqual(log_scale, 0.0)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 0.95)

        # None / degenerate inputs never raise.
        xi_none, ls_none, score_none = self.tracker.track_sim3(None, None)
        self.assertEqual(xi_none.shape, (6,))
        self.assertEqual(ls_none, 0.0)
        self.assertEqual(score_none, 0.0)

    # -- build_partition_groupoid --------------------------------------
    def test_build_partition_groupoid_structure(self):
        gray = cv2.cvtColor(self.img_a, cv2.COLOR_RGB2GRAY)
        groupoid = self.tracker.build_partition_groupoid(gray)
        self.assertIsNotNone(groupoid)
        self.assertGreaterEqual(len(groupoid.objects), 1)
        self.assertLessEqual(len(groupoid.objects), 4)
        for obj in groupoid.objects:
            self.assertEqual(np.asarray(obj.anchor).shape, (4, 4))
            self.assertTrue(0.0 <= float(obj.weight) <= 1.0)
        self.assertEqual(len(groupoid.arrows), 8)  # 2x2 grid, both directions
        for arrow in groupoid.arrows:
            self.assertEqual(np.asarray(arrow.g).shape, (4, 4))
            self.assertTrue(0.0 <= float(arrow.admissibility) <= 1.0)
        gain = groupoid.partial_gain()
        leak = groupoid.global_leak()
        self.assertTrue(0.0 <= gain <= 1.0)
        self.assertTrue(0.0 <= leak <= 1.0)
        self.assertAlmostEqual(gain + leak, 1.0, places=6)

        # Capped by config.groupoid_max_objects.
        self.config.groupoid_max_objects = 1
        capped = self.tracker.build_partition_groupoid(gray)
        self.assertEqual(len(capped.objects), 1)
        self.assertEqual(len(capped.arrows), 0)

    # -- track_groupoid -------------------------------------------------
    def test_track_groupoid_info_and_ranges(self):
        xi, score, info = self.tracker.track_groupoid(
            self.img_a, self.img_b, groupoid=None, scale_prior=0.4
        )
        self.assertEqual(xi.shape, (6,))
        self.assertTrue(np.all(np.isfinite(xi)))
        self.assertTrue(0.0 <= score <= 0.95)
        for key in ("partial_gain", "global_leak", "per_object", "n_objects"):
            self.assertIn(key, info)
        self.assertTrue(0.0 <= info["partial_gain"] <= 1.0)
        self.assertTrue(0.0 <= info["global_leak"] <= 1.0)
        self.assertEqual(info["n_objects"], len(info["per_object"]))
        self.assertGreaterEqual(info["n_objects"], 1)
        for entry in info["per_object"]:
            self.assertEqual(len(entry["xi"]), 6)
            self.assertTrue(all(np.isfinite(entry["xi"])))
            self.assertTrue(0.0 <= entry["score"] <= 0.95)
            self.assertTrue(0.0 <= entry["admissibility"] <= 1.0)
            self.assertTrue(0.0 <= entry["weight"] <= 1.0)

        # Never raises on unusable input.
        xi_bad, score_bad, info_bad = self.tracker.track_groupoid(None, None)
        self.assertEqual(xi_bad.shape, (6,))
        self.assertEqual(score_bad, 0.0)
        self.assertEqual(info_bad["n_objects"], 0)

    def test_track_groupoid_partial_vs_full_gain(self):
        poses = np.repeat(np.eye(4, dtype=np.float64)[None], 4, axis=0)
        weights = [1.0, 1.0, 1.0, 1.0]
        full_adjacency = [(0, 1, 1.0), (1, 0, 1.0), (2, 3, 1.0), (3, 2, 1.0)]
        partial_adjacency = [(0, 1, 1.0), (1, 0, 1.0), (2, 3, 0.0), (3, 2, 0.0)]

        full = rg.build_groupoid_from_partitions(poses, weights, full_adjacency)
        xi_f, score_f, info_f = self.tracker.track_groupoid(
            self.img_a, self.img_b, groupoid=full, scale_prior=0.4
        )
        self.assertTrue(np.all(np.isfinite(xi_f)))
        self.assertAlmostEqual(info_f["partial_gain"], 1.0, places=6)
        self.assertAlmostEqual(info_f["global_leak"], 0.0, places=6)
        self.assertEqual(info_f["n_objects"], 4)

        partial = rg.build_groupoid_from_partitions(poses, weights, partial_adjacency)
        xi_p, score_p, info_p = self.tracker.track_groupoid(
            self.img_a, self.img_b, groupoid=partial, scale_prior=0.4
        )
        self.assertTrue(np.all(np.isfinite(xi_p)))
        self.assertAlmostEqual(info_p["partial_gain"], 0.5, places=6)
        self.assertGreater(info_p["global_leak"], 0.0)
        self.assertLess(info_p["partial_gain"], info_f["partial_gain"])

    # -- apply_soft_equivariance ---------------------------------------
    def test_apply_soft_equivariance_endpoints(self):
        tracker = self.tracker
        raw = np.array([1.0, -2.0, 0.5, 0.1, -0.2, 0.3], dtype=np.float32)
        xi = np.array([0.2, 0.3, -0.1, 0.02, 0.01, -0.03], dtype=np.float32)
        tracker.last_raw_estimate = raw.copy()

        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 1.0), xi, atol=0.0
        )
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 0.0), raw, atol=0.0
        )
        blended = tracker.apply_soft_equivariance(xi, 0.5)
        np.testing.assert_allclose(blended, 0.5 * (raw + xi), atol=1e-6)
        # alpha clipped to [0, 1].
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 3.0), xi, atol=0.0
        )
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, -2.0), raw, atol=0.0
        )

        # No raw estimate: deterministic, zeros are the raw estimate.
        tracker.last_raw_estimate = None
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 0.0), np.zeros(6), atol=0.0
        )
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 0.5), 0.5 * xi, atol=1e-6
        )
        np.testing.assert_allclose(
            tracker.apply_soft_equivariance(xi, 1.0), xi, atol=0.0
        )


# ---------------------------------------------------------------------------
# ManifoldKinematicForecaster: flow-equivariant path + legacy contract
# ---------------------------------------------------------------------------

class TestForecasterFlowEquivariance(unittest.TestCase):
    def test_flow_helpers_and_legacy_behaviour(self):
        forecaster = ManifoldKinematicForecaster()
        # Nothing propagated yet -> exact 0.0 residual.
        self.assertEqual(forecaster.flow_equivariance_residual(), 0.0)

        twist = np.array([0.1, 0.0, -0.05, 0.02, 0.01, 0.03], dtype=np.float64)
        pose = forecaster.propagate(twist, 0.1)
        self.assertEqual(pose.shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(pose)))
        np.testing.assert_allclose(pose[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6)
        self.assertLess(forecaster.flow_equivariance_residual(), 1e-3)
        # A group action (left multiplication) leaves the body flow invariant.
        g = geo.se3_exp_map(
            torch.tensor([[0.1, 0.2, -0.1, 0.05, 0.02, 0.03]], dtype=torch.float32)
        )[0].numpy().astype(np.float64)
        self.assertLess(forecaster.flow_equivariance_residual(g=g), 1e-2)

        # Legacy update/predict contract is preserved.
        legacy = ManifoldKinematicForecaster()
        legacy.update_state(
            np.eye(4), np.zeros(6, dtype=np.float32), 1.05, timestamp=1.0
        )
        predicted_pose, predicted_scale = legacy.predict(2.0)
        self.assertEqual(predicted_pose.shape, (4, 4))
        self.assertIsInstance(predicted_scale, float)
        self.assertGreater(predicted_scale, 1.0)
        self.assertAlmostEqual(legacy.get_scale(), 1.05, places=2)
        # Zero twist velocity -> the prediction is the current pose.
        np.testing.assert_allclose(predicted_pose, np.eye(4), atol=1e-6)

        # predict_flow mirrors predict (both are the same left-invariant flow).
        flow_pose, flow_scale = legacy.predict_flow(2.0)
        self.assertEqual(flow_pose.shape, (4, 4))
        self.assertIsInstance(flow_scale, float)
        np.testing.assert_allclose(flow_pose, predicted_pose, atol=1e-9)
        self.assertAlmostEqual(flow_scale, predicted_scale, places=6)


# ---------------------------------------------------------------------------
# LepauteConfig + training integration
# ---------------------------------------------------------------------------

class TestConfigAndTrainingIntegration(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.config = _make_config(self.test_dir.name)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_lepaute_config_equivariance_defaults(self):
        # Constructing a config with default camera intrinsics populates the
        # module-level camera-calibration cache; snapshot/restore it so this
        # test stays independent of (and does not pollute) test_module.py's
        # dynamic-config-loader test.
        import pipeline_and_config as config_module

        cache_backup = config_module._camera_calib_cache
        env_backup = os.environ.get("LEPAUTE_CAMERA_CONFIG_PATH")
        try:
            config = LepauteConfig(
                device="cpu", data_store=os.path.join(self.test_dir.name, "cfg.db")
            )
            self.assertIs(config.enable_real_geometry, True)
            self.assertEqual(config.soft_equivariance_alpha, 0.5)
            self.assertEqual(config.soft_equivariance_threshold, 0.1)
            self.assertEqual(config.liebn_momentum, 0.1)
            self.assertEqual(config.groupoid_max_objects, 32)
            self.assertAlmostEqual(config.flow_dt, 1.0 / 30.0, places=12)
            self.assertIs(config.enable_sim3_tracking, False)
            self.assertEqual(config.sim3_consistency_weight, 0.0)
            self.assertEqual(config.equivariant_prune_ratio, 0.0)
            self.assertIs(config.synthetic_sim3, False)
            # Existing constructor kwargs still construct fine.
            self.assertEqual(config.orig_h, 240)
            self.assertEqual(config.pyramid_levels, 3)
        finally:
            config_module._camera_calib_cache = cache_backup
            if env_backup is None:
                os.environ.pop("LEPAUTE_CAMERA_CONFIG_PATH", None)
            else:
                os.environ["LEPAUTE_CAMERA_CONFIG_PATH"] = env_backup

    def test_build_sim3_training_datasets(self):
        self.assertIs(self.config.synthetic_sim3, False)
        train_ds, val_ds = build_sim3_training_datasets(self.config, length=4, seed=0)
        self.assertIsInstance(train_ds, rg.Sim3SyntheticDataset)
        self.assertIsInstance(val_ds, rg.Sim3SyntheticDataset)
        self.assertEqual(len(train_ds), 4)
        self.assertGreaterEqual(len(val_ds), 1)
        self.assertIs(self.config.synthetic_sim3, True)
        sample = train_ds[0]
        for key in (
            "t_a",
            "t_b",
            "xi_gt",
            "xi_noisy",
            "scale_prior",
            "log_scale_gt",
            "sim3_gt",
        ):
            self.assertIn(key, sample)
        self.assertEqual(sample["t_a"].shape, (3, 64, 64))
        self.assertEqual(sample["sim3_gt"].shape, (4, 4))
        self.assertTrue(np.isfinite(float(sample["log_scale_gt"])))

    def test_train_sequence_loop_7element_sim3(self):
        self.config.sim3_consistency_weight = 0.2
        train_ds = _SevenElementSim3Dataset(length=4, seed=0)
        val_ds = _SevenElementSim3Dataset(length=2, seed=1)
        model = SE3ResidualRefiner(config=self.config)
        with tempfile.TemporaryDirectory() as ckpt_dir:
            train_loss, val_loss = train_sequence_loop(
                model=model,
                train_dataset=train_ds,
                val_dataset=val_ds,
                config=self.config,
                epochs=2,
                checkpoint_dir=ckpt_dir,
            )
        self.assertIsInstance(train_loss, float)
        self.assertIsInstance(val_loss, float)
        self.assertTrue(np.isfinite(train_loss))
        self.assertTrue(np.isfinite(val_loss))
        self.assertGreater(train_loss, 0.0)

    def test_train_sequence_loop_dict_sim3_dataset(self):
        self.config.sim3_consistency_weight = 0.1
        train_ds, val_ds = build_sim3_training_datasets(self.config, length=4, seed=1)
        model = SE3ResidualRefiner(config=self.config)
        with tempfile.TemporaryDirectory() as ckpt_dir:
            train_loss, val_loss = train_sequence_loop(
                model=model,
                train_dataset=train_ds,
                val_dataset=val_ds,
                config=self.config,
                epochs=1,
                checkpoint_dir=ckpt_dir,
            )
        self.assertTrue(np.isfinite(train_loss))
        self.assertTrue(np.isfinite(val_loss))

    def test_equivariant_pruning_hook_keeps_forward_working(self):
        self.config.equivariant_prune_ratio = 0.5
        train_ds = _SevenElementSim3Dataset(length=4, seed=2)
        model = SE3ResidualRefiner(config=self.config)
        with tempfile.TemporaryDirectory() as ckpt_dir:
            train_loss, val_loss = train_sequence_loop(
                model=model,
                train_dataset=train_ds,
                val_dataset=None,
                config=self.config,
                epochs=1,
                checkpoint_dir=ckpt_dir,
            )
        self.assertTrue(np.isfinite(train_loss))
        report = getattr(model, "last_prune_report", None)
        self.assertIsInstance(report, dict)
        self.assertGreater(float(report.get("reduction", 0.0)), 0.0)
        self.assertTrue(bool(report.get("forward_ok", False)))

        model.eval()
        with torch.no_grad():
            outputs = model(
                torch.zeros(1, 3, 64, 64),
                torch.zeros(1, 3, 64, 64),
                torch.zeros(1, 6),
            )
        self.assertEqual(outputs[0].shape, (1, 6))
        self.assertEqual(outputs[1].shape, (1, 1))
        self.assertEqual(outputs[2].shape, (1, 6))
        self.assertEqual(outputs[3].shape, (1, 1))


# ---------------------------------------------------------------------------
# run_pipeline smoke tests with the real-geometry switches
# ---------------------------------------------------------------------------

class TestPipelineSmokeRealGeometry(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.test_dir.cleanup()

    def test_run_pipeline_mock_real_geometry_and_sim3(self):
        config = _make_config(self.test_dir.name)
        config.enable_real_geometry = True
        config.enable_sim3_tracking = True
        payloads = run_pipeline(
            config,
            display_mode=DisplayMode.HEADLESS,
            unlimited=False,
            save_json=False,
            mock=True,
        )
        self.assertGreater(len(payloads), 0)
        first, last = payloads[0], payloads[-1]
        for key in (
            "frame_id",
            "category",
            "xi",
            "tracking_score",
            "fusion_mode",
            "real_geometry",
        ):
            self.assertIn(key, first)
        for key in ("real_geometry", "sim3"):
            self.assertIn(key, last)
        self.assertEqual(len(last["xi"]), 6)
        real_geometry_info = last["real_geometry"]
        for key in (
            "enabled",
            "soft_equivariance_alpha",
            "sim3_tracking",
            "log_scale",
        ):
            self.assertIn(key, real_geometry_info)
        self.assertIs(real_geometry_info["enabled"], True)
        self.assertIs(real_geometry_info["sim3_tracking"], True)
        self.assertAlmostEqual(
            real_geometry_info["soft_equivariance_alpha"], 0.5, places=6
        )
        self.assertIn("log_scale", last["sim3"])
        self.assertIsInstance(last["sim3"]["log_scale"], float)

    def test_run_pipeline_mock_no_real_geometry_is_baseline_path(self):
        config = _make_config(self.test_dir.name)
        config.enable_real_geometry = False
        config.enable_sim3_tracking = False
        payloads = run_pipeline(
            config,
            display_mode=DisplayMode.HEADLESS,
            unlimited=False,
            save_json=False,
            mock=True,
        )
        self.assertGreater(len(payloads), 0)
        last = payloads[-1]
        self.assertIn("real_geometry", last)
        self.assertIs(last["real_geometry"]["enabled"], False)
        self.assertIs(last["real_geometry"]["sim3_tracking"], False)
        self.assertNotIn("sim3", last)
        # baseline payload keys are untouched.
        for key in ("frame_id", "category", "xi", "tracking_score", "fusion_mode"):
            self.assertIn(key, last)


if __name__ == "__main__":
    unittest.main()
