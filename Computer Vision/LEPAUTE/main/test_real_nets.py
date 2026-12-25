"""Unit tests for the L.E.P.A.U.T.E. real-geometry ``nn.Module`` layer.

Run with ``cd main && ../.venv/bin/python -m unittest test_real_nets.py``.
The suite covers every module of ``main/real_nets.py`` (invariance /
equivariance / stability properties) plus the integration contract of
``main/models.py::SE3ResidualRefiner``: four-tensor output,
``real_geometry_report``, equivariant pruning and a finite-gradient training step.
"""

import copy
import math
import unittest

import numpy as np
import torch
import torch.nn as nn

import real_geometry as rg
import real_nets as rn
from models import SE3ResidualRefiner
from pipeline_and_config import LepauteConfig


# ---------------------------------------------------------------------------
# local helpers
# ---------------------------------------------------------------------------

def _se3(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """Assemble a single ``(4, 4)`` SE(3) pose from (3,3) / (3,) tensors."""
    dtype = rotation.dtype
    pose = torch.eye(4, dtype=dtype)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def _random_poses(generator, count: int = 1) -> torch.Tensor:
    rotations = rg.so3_exp(0.4 * torch.randn(count, 3, generator=generator))
    translations = 0.3 * torch.randn(count, 3, generator=generator)
    poses = torch.eye(4).repeat(count, 1, 1)
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = translations
    return poses


def _groupoid(
    rotations=None,
    transforms=None,
    admissibility: float = 1.0,
    n_objects: int = 4,
) -> rg.LieGroupoid:
    """Build a complete directed groupoid over ``n_objects`` identity anchors."""
    groupoid = rg.LieGroupoid(max_objects=n_objects)
    for _ in range(n_objects):
        groupoid.add_object(np.eye(4, dtype=np.float64), weight=1.0)
    index = 0
    for src in range(n_objects):
        for dst in range(n_objects):
            if src == dst:
                continue
            transform = np.eye(4, dtype=np.float64)
            if transforms is not None:
                transform = np.asarray(transforms[index], dtype=np.float64)
            elif rotations is not None:
                transform[:3, :3] = np.asarray(rotations[index], dtype=np.float64)
            groupoid.add_arrow(src, dst, transform, admissibility)
            index += 1
    return groupoid


class RealGeometryModulesTest(unittest.TestCase):
    """Properties of the twelve ``nn.Module`` building blocks."""

    # -- Clifford -------------------------------------------------------
    def test_clifford_pool_is_rotation_invariant(self):
        generator = torch.Generator().manual_seed(1)
        multivectors = torch.randn(8, 8, generator=generator, dtype=torch.float64)
        multivectors[..., 7] = 0.4 * torch.randn(
            8, generator=generator, dtype=torch.float64
        )
        rotation = rg.so3_exp(
            0.7 * torch.randn(1, 3, generator=generator, dtype=torch.float64)
        )
        pool = rn.CliffordPool()
        invariants = pool(multivectors)
        rotated = rg.clifford_rotate(rotation, multivectors, native=False)
        invariants_rotated = pool(rotated)
        self.assertEqual(tuple(invariants.shape), (5,))
        self.assertTrue(
            torch.allclose(invariants, invariants_rotated, atol=1e-10)
        )

    def test_clifford_pool_preserves_chirality(self):
        handed = torch.zeros(6, 8)
        handed[:, 1:4] = torch.randn(6, 3)
        handed[:, 7] = 0.5  # pseudoscalar => handedness signature
        mirrored = handed.clone()
        # reflection through the e1 plane: e1, e12, e13, e123 flip sign
        for channel in (1, 4, 5, 7):
            mirrored[:, channel] = -mirrored[:, channel]
        pooled = rn.CliffordPool()

        handed_chirality = pooled.chirality(handed)
        self.assertGreater(float(handed_chirality.abs()), 0.1)
        batch_chirality = pooled.chirality(torch.cat([handed, mirrored], dim=0))
        self.assertAlmostEqual(float(batch_chirality), 0.0, places=6)
        invariants = pooled(torch.cat([handed, mirrored], dim=0))
        self.assertAlmostEqual(float(invariants[4]), 0.0, places=6)

    def test_clifford_lift_block_and_net_shapes(self):
        lift = rn.CliffordFeatureLift(4, 3)
        multivectors = lift(torch.randn(2, 4, 8, 8))
        self.assertEqual(tuple(multivectors.shape), (2, 3, 8, 8, 8))
        self.assertEqual(tuple(rn.CliffordPool()(multivectors).shape), (2, 15))

        block = rn.CliffordEquivariantBlock(4, 12, hidden_channels=2)
        self.assertEqual(tuple(block(torch.randn(2, 4, 8, 8)).shape), (2, 12))

        net = rn.CliffordEquivariantNet(
            in_channels=3, num_classes=7, width=32, hidden=16
        )
        output = net(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (2, 7))

    def test_clifford_net_pruning_keeps_output_shape(self):
        torch.manual_seed(11)
        net = rn.CliffordEquivariantNet(
            in_channels=3, num_classes=10, width=32, hidden=16
        )
        inputs = torch.randn(2, 3, 32, 32)
        before = rg.count_parameters(net)
        reference = net(inputs)
        report = rg.structured_prune_equivariant(net, 0.5, group_size=4)
        after = rg.count_parameters(net)
        self.assertGreaterEqual(report["reduction"], 0.25)
        self.assertGreater(report["groups_pruned"], 0)
        self.assertLess(after, before)
        pruned_output = net(inputs)
        self.assertEqual(tuple(pruned_output.shape), tuple(reference.shape))

    # -- LieBN ----------------------------------------------------------
    def test_lie_batch_norm_train_statistics(self):
        generator = torch.Generator().manual_seed(7)
        mean_rotation = rg.so3_exp(
            0.4 * torch.randn(1, 3, generator=generator)
        )
        phi = 0.02 * torch.randn(16, 3, generator=generator)
        rotations = mean_rotation @ rg.so3_exp(phi)

        batch_norm = rn.LieBatchNorm(momentum=0.5)
        batch_norm.train()
        normalised = batch_norm(rotations)
        self.assertEqual(int(batch_norm.num_batches_tracked), 1)

        # First batch initialises the running mean with the batch Karcher mean.
        batch_mean = batch_norm.running_mean.clone()
        self.assertFalse(
            torch.allclose(batch_mean, torch.eye(3), atol=1e-6)
        )
        tangent = rg.so3_log(batch_mean.transpose(-1, -2) @ rotations)
        centered = tangent - tangent.mean(dim=0, keepdim=True)
        variance = (centered ** 2).mean(dim=0)
        expected = centered / torch.sqrt(variance + 1e-6)
        self.assertTrue(
            torch.allclose(
                normalised, batch_mean @ rg.so3_exp(expected), atol=1e-5
            )
        )
        residual = rg.so3_log(batch_mean.transpose(-1, -2) @ normalised)
        self.assertLess(float(residual.mean(dim=0).abs().max()), 1e-4)
        residual_var = residual.var(dim=0, unbiased=False)
        self.assertTrue(
            torch.allclose(
                residual_var, variance / (variance + 1e-6), atol=1e-5
            )
        )
        self.assertTrue(bool((residual_var > 0.99).all()))

        # A second training batch keeps updating the running statistics.
        var_before = batch_norm.running_var.clone()
        batch_norm.train()
        batch_norm(rotations @ rg.so3_exp(0.02 * torch.randn(16, 3)))
        self.assertEqual(int(batch_norm.num_batches_tracked), 2)
        self.assertFalse(torch.allclose(var_before, batch_norm.running_var))

    def test_lie_batch_norm_eval_uses_frozen_stats(self):
        generator = torch.Generator().manual_seed(8)
        rotations = rg.so3_exp(0.3 * torch.randn(12, 3, generator=generator))
        batch_norm = rn.LieBatchNorm(momentum=0.4)
        batch_norm.train()
        batch_norm(rotations)

        running_mean = batch_norm.running_mean.clone()
        running_var = batch_norm.running_var.clone()
        batch_norm.eval()
        probe = rotations @ rg.so3_exp(0.01 * torch.randn(12, 3))
        output = batch_norm(probe)
        expected = rg.liebn_apply_so3(probe, running_mean, running_var)
        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.equal(batch_norm.running_mean, running_mean))
        self.assertTrue(torch.equal(batch_norm.running_var, running_var))
        self.assertEqual(int(batch_norm.num_batches_tracked), 1)

    # -- soft equivariance ---------------------------------------------
    def test_soft_equivariance_gate_properties(self):
        gate = rn.SoftEquivarianceGate(8, init_alpha=0.5)
        raw = torch.randn(2, 8, 4, 4)
        equivariant = torch.randn(2, 8, 4, 4)
        output = gate(raw, equivariant)
        self.assertEqual(tuple(output.shape), tuple(raw.shape))

        alpha = gate.alpha_map(raw)
        self.assertEqual(tuple(alpha.shape), (2, 1, 4, 4))
        self.assertTrue(bool((alpha >= 0.0).all() and (alpha <= 1.0).all()))

        gate.set_fixed_alpha(0.0)
        self.assertTrue(torch.allclose(gate(raw, equivariant), raw, atol=1e-4))
        gate.set_fixed_alpha(1.0)
        self.assertTrue(
            torch.allclose(gate(raw, equivariant), equivariant, atol=1e-4)
        )

    def test_tunable_soft_equivariance_monotone_alpha(self):
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False), nn.GELU(), nn.Linear(8, 8, bias=False)
        )
        raw_weights = [p.detach().clone() for p in model.parameters()]

        soft = rn.TunableSoftEquivariance(alpha=0.0, threshold=0.1)
        report = soft.apply_to(model)
        self.assertEqual(report["projected"], 2)
        self.assertEqual(int(soft.alpha * 100), 0)
        errors = []
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            soft.set_alpha(alpha)
            errors.append(soft.measure_commutation_error(model))
        for previous, current in zip(errors, errors[1:]):
            self.assertLessEqual(current, previous + 1e-9)
        self.assertLess(errors[-1], 0.5 * errors[0])
        self.assertLess(errors[-1], 1e-5)  # alpha = 1 is strict equivariance

        soft.set_alpha(0.0)
        for parameter, original in zip(model.parameters(), raw_weights):
            self.assertTrue(torch.allclose(parameter, original, atol=1e-7))

    # -- mixture of geometric experts -----------------------------------
    def test_mo_lie_group_gate_fusion(self):
        gate = rn.MoLieGroupGate(8)
        inputs = torch.randn(2, 8, 4, 4)
        output, gates = gate(inputs, return_gates=True)
        self.assertEqual(tuple(output.shape), tuple(inputs.shape))
        self.assertEqual(tuple(gates.shape), (2, 3, 4, 4))
        self.assertTrue(
            torch.allclose(
                gates.sum(dim=1), torch.ones(2, 4, 4), atol=1e-5
            )
        )
        # Per-position gating: the gate field is not spatially constant.
        self.assertGreater(float(gates.std()), 1e-3)
        self.assertTrue(bool(torch.isfinite(output).all()))

    # -- Lie groupoid ---------------------------------------------------
    def test_lie_groupoid_conv_inadmissible_is_pointwise(self):
        convolution = rn.LieGroupoidConv2d(8, vec_dim=3)
        inadmissible = _groupoid(admissibility=0.0)
        inputs = torch.randn(2, 4, 8)

        output = convolution(inputs, inadmissible)
        # Zero admissibility => pure pointwise transform: no cross-object leak.
        perturbed = inputs.clone()
        perturbed[:, 1] += 1.0
        output_perturbed = convolution(perturbed, inadmissible)
        self.assertTrue(
            torch.allclose(output[:, 0], output_perturbed[:, 0], atol=1e-7)
        )
        # Equivariance to a permutation of the object axis.
        permutation = torch.tensor([2, 0, 3, 1])
        permuted = convolution(inputs[:, permutation], inadmissible)
        self.assertTrue(
            torch.allclose(permuted, output[:, permutation], atol=1e-7)
        )

    def test_lie_groupoid_conv_transfers_messages(self):
        convolution = rn.LieGroupoidConv2d(8, vec_dim=3)
        inputs = torch.randn(2, 4, 8)
        pointwise = convolution(inputs, _groupoid(admissibility=0.0))
        complete = convolution(inputs, _groupoid(admissibility=1.0))
        self.assertFalse(torch.allclose(pointwise, complete, atol=1e-6))

        # Explicit message-passing expectation (identity arrow rotations).
        vector_scale = float(convolution.vec_scale.detach())
        message_scale = float(convolution.msg_vec_scale.detach())
        expected_vector = vector_scale * inputs[..., :3].clone()
        scalar_messages = torch.zeros_like(inputs[..., 3:])
        for dst in range(4):
            for src in range(4):
                if src == dst:
                    continue
                expected_vector[:, dst, :] += message_scale * inputs[:, src, :3]
                scalar_messages[:, dst, :] += inputs[:, src, 3:]
        self.assertTrue(
            torch.allclose(complete[..., :3], expected_vector, atol=1e-6)
        )
        expected_scalar = convolution.scalar_local(
            inputs[..., 3:]
        ) + convolution.scalar_msg(scalar_messages)
        self.assertTrue(
            torch.allclose(complete[..., 3:], expected_scalar, atol=1e-6)
        )

    def test_lie_groupoid_conv_rotation_consistency(self):
        generator = torch.Generator().manual_seed(21)
        convolution = rn.LieGroupoidConv2d(8, vec_dim=3)
        inputs = torch.randn(2, 4, 8, generator=generator)
        arrow_rotations = [
            rg.so3_exp(0.4 * torch.randn(3, generator=generator)).numpy()
            for _ in range(12)
        ]
        frames = _groupoid(rotations=arrow_rotations, admissibility=0.7)
        output = convolution(inputs, frames)

        global_rotation = rg.so3_exp(
            0.6 * torch.randn(3, generator=generator)
        )
        rotation_np = global_rotation.numpy()
        rotated_rotations = [
            rotation_np @ rotation @ rotation_np.T
            for rotation in arrow_rotations
        ]
        rotated_frames = _groupoid(
            rotations=rotated_rotations, admissibility=0.7
        )
        rotated_inputs = inputs.clone()
        rotated_inputs[..., :3] = torch.einsum(
            "ij,...j->...i", global_rotation, inputs[..., :3]
        )
        rotated_output = convolution(rotated_inputs, rotated_frames)

        expected_vector = torch.einsum(
            "ij,...j->...i", global_rotation, output[..., :3]
        )
        self.assertTrue(
            torch.allclose(rotated_output[..., :3], expected_vector, atol=1e-5)
        )
        # Scalars are gauge invariant.
        self.assertTrue(
            torch.allclose(rotated_output[..., 3:], output[..., 3:], atol=1e-6)
        )

    # -- flow equivariance ----------------------------------------------
    def test_flow_equivariant_rnn_equivariance(self):
        generator = torch.Generator().manual_seed(31)
        batch = 2
        initial = _random_poses(generator, batch)
        global_transform = _random_poses(generator, batch)
        features = torch.randn(batch, 5, 8, generator=generator)

        rnn = rn.FlowEquivariantRNN(8, hidden_dim=16, dt=0.02)
        trajectory = rnn(initial, features)
        transformed_trajectory = rnn(
            torch.bmm(global_transform, initial), features
        )
        expected = torch.matmul(global_transform.unsqueeze(1), trajectory)
        self.assertEqual(tuple(trajectory.shape), (batch, 5, 4, 4))
        self.assertLess(
            float((transformed_trajectory - expected).abs().max().detach()), 1e-5
        )

    def test_flow_equivariant_rnn_dt_scaling(self):
        generator = torch.Generator().manual_seed(32)
        initial = _random_poses(generator, 2)
        features = torch.randn(2, 1, 8, generator=generator)
        rnn = rn.FlowEquivariantRNN(8, hidden_dim=16)

        first = rnn(initial, features, dt=0.05)
        second = rnn(first[:, 0], features, dt=0.05)
        single_big_step = rnn(initial, features, dt=0.10)
        self.assertLess(
            float((second[:, 0] - single_big_step[:, 0]).abs().max().detach()), 1e-5
        )

    def test_steerable_neural_ode_zero_time_and_equivariance(self):
        generator = torch.Generator().manual_seed(41)
        batch = 2
        initial = _random_poses(generator, batch)
        global_transform = _random_poses(generator, batch)
        features = torch.randn(batch, 8, generator=generator)
        ode = rn.SteerableNeuralODE(8, hidden_dim=16)

        trajectory = ode.integrate(initial, features, t0=0.0, t1=1.0, steps=6)
        self.assertEqual(tuple(trajectory.shape), (batch, 7, 4, 4))
        self.assertLess(float((trajectory[:, 0] - initial).abs().max().detach()), 1e-7)

        zero_time = ode.integrate(initial, features, t0=0.7, t1=0.7)
        self.assertEqual(tuple(zero_time.shape), (batch, 1, 4, 4))
        self.assertLess(float((zero_time[:, 0] - initial).abs().max().detach()), 1e-7)

        transformed = ode.integrate(
            torch.bmm(global_transform, initial), features, 0.0, 1.0, 6
        )
        expected = torch.matmul(global_transform.unsqueeze(1), trajectory)
        self.assertLess(float((transformed - expected).abs().max().detach()), 1e-5)

    def test_motion_equivariant_convlstm_stability_and_rotation(self):
        generator = torch.Generator().manual_seed(51)
        lstm = rn.MotionEquivariantConvLSTM(
            in_channels=6, hidden_channels=8, vec_dim=3
        )
        frame = 0.1 * torch.randn(2, 1, 6, 5, 5, generator=generator)
        sequence = frame.repeat(1, 12, 1, 1, 1)  # constant motion input
        twists = lstm(sequence)
        self.assertEqual(tuple(twists.shape), (2, 12, 6, 5, 5))
        self.assertTrue(bool(torch.isfinite(twists).all()))
        self.assertLess(float(twists.abs().max().detach()), 50.0)

        rotation = rg.so3_exp(0.7 * torch.randn(3, generator=generator))
        rotated_sequence = sequence.clone()
        rotated_sequence[..., :3, :, :] = torch.einsum(
            "ij,btjhw->btihw", rotation, sequence[..., :3, :, :]
        )
        rotated_twists = lstm(rotated_sequence)
        expected = torch.cat(
            [
                torch.einsum("ij,btjhw->btihw", rotation, twists[..., :3, :, :]),
                torch.einsum("ij,btjhw->btihw", rotation, twists[..., 3:, :, :]),
            ],
            dim=2,
        )
        self.assertLess(float((rotated_twists - expected).abs().max().detach()), 1e-5)


class RefinerIntegrationTest(unittest.TestCase):
    """Contract of ``SE3ResidualRefiner`` after the real-geometry integration."""

    @classmethod
    def setUpClass(cls):
        cls.config = LepauteConfig(
            device="cpu",
            orig_h=64,
            orig_w=64,
            fx=50.0,
            fy=50.0,
            cx=32.0,
            cy=32.0,
            pyramid_levels=2,
            enable_orb_fallback=False,
            use_compiler=False,
        )

    def _build_refiner(self) -> SE3ResidualRefiner:
        return SE3ResidualRefiner(
            config=self.config, feature_dim=256, max_resolution=64
        )

    def test_refiner_contract_and_real_geometry_report(self):
        torch.manual_seed(61)
        refiner = self._build_refiner()
        images_a = torch.rand(2, 3, 64, 64)
        images_b = torch.rand(2, 3, 64, 64)
        xi_prior = torch.randn(2, 6)

        delta_xi, delta_scale, uncertainty_pose, uncertainty_scale = refiner(
            images_a, images_b, xi_prior
        )
        self.assertEqual(tuple(delta_xi.shape), (2, 6))
        self.assertEqual(tuple(delta_scale.shape), (2, 1))
        self.assertEqual(tuple(uncertainty_pose.shape), (2, 6))
        self.assertEqual(tuple(uncertainty_scale.shape), (2, 1))
        self.assertGreaterEqual(float(delta_scale.min()), 0.0)
        self.assertGreaterEqual(float(uncertainty_scale.min()), 0.0)
        # Sim(3)-style output: exp(clamp(log_scale, -3, 3)).
        self.assertLessEqual(float(delta_scale.max()), math.exp(3.0) + 1e-5)

        # batch size 1 and the unbatched (3-D) contract must both work on CPU.
        single = refiner(
            torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), torch.randn(1, 6)
        )
        self.assertEqual(tuple(single[0].shape), (1, 6))
        unbatched = refiner(
            torch.rand(3, 64, 64), torch.rand(3, 64, 64), torch.randn(6)
        )
        self.assertEqual(tuple(unbatched[0].shape), (6,))
        self.assertEqual(tuple(unbatched[1].shape), (1,))

        report = refiner.real_geometry_report()
        for key in (
            "sim3",
            "groupoid",
            "soft_equivariance",
            "clifford",
            "liebn",
            "flow",
            "pruning",
        ):
            self.assertIn(key, report)
            self.assertIsInstance(report[key], bool)
            self.assertTrue(report[key])
        self.assertAlmostEqual(
            report["soft_equivariance_alpha"], 0.5, places=6
        )
        self.assertAlmostEqual(
            report["soft_equivariance_threshold"], 0.1, places=6
        )
        self.assertGreaterEqual(report["prune_chains"], 1)

        # state_dict round-trip semantics unchanged (compiled-prefix stripping).
        state_dict = refiner.state_dict()
        compiled = {f"_orig_mod.{key}": value for key, value in state_dict.items()}
        refiner.load_compiled_state_dict(compiled)
        self.assertTrue(isinstance(refiner.state_dict(), dict))

    def test_refiner_equivariant_pruning(self):
        torch.manual_seed(62)
        refiner = self._build_refiner()
        before = rg.count_parameters(refiner)
        report = refiner.apply_equivariant_pruning(0.5)
        after = rg.count_parameters(refiner)

        self.assertGreater(float(report["reduction"]), 0.05)
        self.assertGreater(report["groups_pruned"], 0)
        self.assertLess(after, before)
        self.assertTrue(report["forward_ok"])
        self.assertGreater(
            float(refiner.real_geometry_report()["last_prune_reduction"]), 0.05
        )

        outputs = refiner(
            torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64), torch.randn(2, 6)
        )
        self.assertEqual(len(outputs), 4)
        self.assertEqual(tuple(outputs[0].shape), (2, 6))
        self.assertEqual(tuple(outputs[1].shape), (2, 1))
        self.assertEqual(tuple(outputs[2].shape), (2, 6))
        self.assertEqual(tuple(outputs[3].shape), (2, 1))
        self.assertTrue(bool(torch.isfinite(outputs[0]).all()))

    def test_refiner_training_step_finite_gradients(self):
        torch.manual_seed(63)
        refiner = self._build_refiner()
        # Break the zero-initialised output head so upstream gradients flow.
        with torch.no_grad():
            refiner.head[-1].weight.normal_(0.0, 0.01)
        images_a = torch.rand(2, 3, 64, 64)
        images_b = torch.rand(2, 3, 64, 64)
        xi_prior = torch.randn(2, 6)

        delta_xi, delta_scale, uncertainty_pose, uncertainty_scale = refiner(
            images_a, images_b, xi_prior
        )
        target_xi = 0.01 * torch.randn(2, 6)
        target_scale = 1.0 + 0.1 * torch.randn(2, 1)
        loss = (
            (delta_xi - target_xi).pow(2).mean()
            + (delta_scale - target_scale).pow(2).mean()
            + uncertainty_pose.pow(2).mean()
            + uncertainty_scale.mean()
        )
        loss.backward()

        gradients = dict(refiner.named_parameters())
        for name in (
            "pose_embed_equiv.weight",
            "clifford_proj.weight",
            "groupoid_gate",
            "liebn_gate",
            "soft_gate.gate.2.bias",
        ):
            gradient = gradients[name].grad
            self.assertIsNotNone(gradient, msg=f"missing gradient for {name}")
            self.assertTrue(
                bool(torch.isfinite(gradient).all()),
                msg=f"non-finite gradient for {name}",
            )
        non_finite = [
            name
            for name, parameter in refiner.named_parameters()
            if parameter.grad is not None
            and not bool(torch.isfinite(parameter.grad).all())
        ]
        self.assertEqual(non_finite, [])

    def test_refiner_optional_config_knobs(self):
        # Missing real-geometry config fields must fall back to the documented defaults,
        # and enable_real_geometry=False must restore the baseline path.
        minimal = type(
            "MinimalConfig",
            (),
            {"device": "cpu", "orig_h": 64, "orig_w": 64},
        )()
        refiner = SE3ResidualRefiner(config=minimal, feature_dim=256)
        report = refiner.real_geometry_report()
        self.assertTrue(report["clifford"])
        self.assertTrue(report["liebn"])
        self.assertAlmostEqual(report["liebn_momentum"], 0.1, places=6)

        disabled_config = copy.copy(minimal)
        disabled_config.enable_real_geometry = False
        disabled_config.soft_equivariance_alpha = 0.25
        disabled_config.soft_equivariance_threshold = 0.05
        disabled = SE3ResidualRefiner(config=disabled_config, feature_dim=256)
        disabled_report = disabled.real_geometry_report()
        self.assertFalse(disabled_report["clifford"])
        self.assertFalse(disabled_report["liebn"])
        self.assertFalse(disabled_report["soft_equivariance"])
        outputs = disabled(
            torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64), torch.randn(2, 6)
        )
        self.assertEqual(len(outputs), 4)
        self.assertEqual(tuple(outputs[0].shape), (2, 6))


if __name__ == "__main__":
    unittest.main()
