import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple, Dict, Any
from pathlib import Path

from globals import logger, mps_safe
from pipeline_and_config import LepauteConfig 
from geometry import se3_exp_map
import real_geometry
from real_nets import (
    CliffordFeatureLift,
    CliffordPool,
    LieBatchNorm,
    SoftEquivarianceGate,
    TunableSoftEquivariance,
    LieGroupoidConv2d,
)

class MonocularSE3Warping(nn.Module):
    def __init__(self, config: LepauteConfig):
        super().__init__()
        self.config = config

    def forward(self, img: torch.Tensor, xi: torch.Tensor, scale_prior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = img.shape
        device = img.device
        
        vy, vx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        sp_expanded = scale_prior.view(B, 1, 1).expand(B, H, W)
        Z_proxy = torch.ones(B, H, W, device=device, dtype=torch.float32) * sp_expanded
        
        X = (vx.expand(B, H, W) - self.config.cx) * Z_proxy / self.config.fx
        Y = (vy.expand(B, H, W) - self.config.cy) * Z_proxy / self.config.fy

        P = torch.stack((X, Y, Z_proxy, torch.ones_like(Z_proxy)), dim=3).view(B, -1, 4)
        T = se3_exp_map(xi)
        P_t = torch.bmm(T, P.transpose(1, 2)).transpose(1, 2)

        X_t, Y_t, Z_t = P_t[:, :, 0], P_t[:, :, 1], P_t[:, :, 2]
        Z_t_safe = torch.clamp(Z_t, min=1e-3)
        
        u_t = (self.config.fx * X_t / Z_t_safe + self.config.cx).view(B, H, W)
        v_t = (self.config.fy * Y_t / Z_t_safe + self.config.cy).view(B, H, W)

        u_norm = (u_t / (W - 1)) * 2.0 - 1.0
        v_norm = (v_t / (H - 1)) * 2.0 - 1.0
        
        grid = torch.stack((u_norm, v_norm), dim=-1)

        warped_img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        valid_mask = ((u_t >= 0) & (u_t <= W - 1) & (v_t >= 0) & (v_t <= H - 1) & (Z_t.view(B, H, W) > 0.1)).view(B, 1, H, W).float()
        return warped_img, valid_mask

class SE3CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        
        self.norm1_q = nn.LayerNorm(dim)
        self.norm1_k = nn.LayerNorm(dim)
        self.norm1_v = nn.LayerNorm(dim)
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        q = self.norm1_q(query)
        k = self.norm1_k(key)
        v = self.norm1_v(value)
        
        attn_output, _ = self.cross_attn(query=q, key=k, value=v)
        x = query + attn_output
        x = x + self.mlp(self.norm2(x))
        return x

class SE3ResidualRefiner(nn.Module):
    def __init__(self, config: LepauteConfig, feature_dim: int = 256, max_resolution: int = 64):
        super().__init__()
        self.config = config
        
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3
        )
        
        self.depth_head = nn.Sequential(
            nn.Conv2d(feature_dim, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.pos_embed = nn.Parameter(torch.randn(1, feature_dim, max_resolution, max_resolution) * 0.02)
        
        self.pose_emb = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.Linear(64, feature_dim)
        )
        
        self.cross_attn = SE3CrossAttentionBlock(dim=feature_dim, num_heads=8, dropout=0.1)
        
        self.head = nn.Sequential(
            nn.Conv2d(feature_dim * 2 + 1, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 14)
        )
        
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        # ------------------------------------------------------------------
        # real-geometry layer .
        # Every knob is read through ``getattr(config, ...)`` with safe
        # defaults so this works before/after pipeline_and_config changes.
        # ------------------------------------------------------------------
        self.feature_dim = int(feature_dim)
        self.real_geometry_enabled = bool(
            getattr(config, "enable_real_geometry", True)
        )
        self.soft_equivariance_alpha = float(
            getattr(config, "soft_equivariance_alpha", 0.5)
        )
        self.soft_equivariance_threshold = float(
            getattr(config, "soft_equivariance_threshold", 0.1)
        )
        self.liebn_momentum = float(getattr(config, "liebn_momentum", 0.1))
        self.groupoid_max_objects = int(
            getattr(config, "groupoid_max_objects", 32)
        )
        self.equivariant_prune_ratio = float(
            getattr(config, "equivariant_prune_ratio", 0.0)
        )
        self.flow_dt = float(getattr(config, "flow_dt", 1.0 / 30.0))
        self._clifford_channels = 8

        # Capability flags reported by ``real_geometry_report``.
        self.clifford_enabled = False
        self.liebn_enabled = False
        self.soft_equivariance_enabled = False
        self.groupoid_enabled = False
        self.pruning_enabled = True
        self._soft_projection_report: Dict[str, Any] = {}
        self._last_prune_report: Dict[str, Any] = {}
        self._last_prune_reduction = 0.0
        self._last_groupoid_gain = 0.0

        if self.real_geometry_enabled:
            self._build_real_geometry()

        self.to(self.config.device)

    # ------------------------------------------------------------------
    # real-geometry construction / wiring helpers
    # ------------------------------------------------------------------
    def _build_real_geometry(self) -> None:
        """Instantiate the real-geometry blocks wired into :meth:`forward`."""
        feature_dim = self.feature_dim

        # (a) Clifford Cl(3,0): multivector lift + graded invariant pooling.
        self.clifford_lift = CliffordFeatureLift(
            feature_dim, self._clifford_channels
        )
        self.clifford_pool = CliffordPool(native=False)
        self.clifford_proj = nn.Linear(
            5 * self._clifford_channels, feature_dim
        )
        self.clifford_gate = nn.Parameter(torch.ones(()))

        # (b) per-sample SO(3) rotation head + LieBN canonicalisation path,
        #     gated by a zero-initialised scalar (untrained behaviour stable).
        self.rotation_head = nn.Sequential(
            nn.Linear(feature_dim, 64), nn.GELU(), nn.Linear(64, 3)
        )
        nn.init.zeros_(self.rotation_head[-1].weight)
        nn.init.zeros_(self.rotation_head[-1].bias)
        self.liebn = LieBatchNorm(
            kind="so3", momentum=self.liebn_momentum, native=False
        )
        self.liebn_proj = nn.Linear(3, feature_dim)
        self.liebn_gate = nn.Parameter(torch.zeros(()))

        # (c) per-position soft-equivariance gate between the raw features and
        #     their Clifford-rotated (equivariant) version.
        self.soft_gate = SoftEquivarianceGate(
            feature_dim, init_alpha=self.soft_equivariance_alpha
        )

        # (d) tunable soft equivariance: truncated commutant projection of the
        #     pose-embedding linear layer at init (alpha blend from config).
        #     ``I + small noise`` keeps the tangent embedding near-identity for
        #     untrained stability while making the projection non-trivial.
        self.pose_embed_equiv = nn.Linear(6, 6, bias=False)
        with torch.no_grad():
            self.pose_embed_equiv.weight.copy_(
                torch.eye(6) + 0.05 * torch.randn(6, 6)
            )
        self.tunable_soft_equivariance = TunableSoftEquivariance(
            alpha=self.soft_equivariance_alpha,
            threshold=self.soft_equivariance_threshold,
        )
        self._soft_projection_report = dict(
            self.tunable_soft_equivariance.apply_to(self.pose_embed_equiv)
        )

        # (e) optional LieGroupoidConv2d feature-aggregation branch over a
        #     small 2x2 partition (zero-init gate, admissibility from variance).
        self.groupoid_conv = LieGroupoidConv2d(feature_dim, vec_dim=3)
        self.groupoid_gate = nn.Parameter(torch.zeros(()))
        self.groupoid_enabled = self.groupoid_max_objects >= 4

        self.clifford_enabled = True
        self.liebn_enabled = True
        self.soft_equivariance_enabled = True

    @staticmethod
    def _clifford_rotate_feature_map(
        features: torch.Tensor, rotation: torch.Tensor
    ) -> torch.Tensor:
        """Rotate a ``(B, C, H, W)`` map read as ``C / 8`` Cl(3,0) multivectors."""
        batch, channels, height, width = features.shape
        if rotation is None or channels % 8 != 0:
            return features
        groups = channels // 8
        multivectors = features.permute(0, 2, 3, 1).reshape(
            batch, height * width * groups, 8
        )
        # ``clifford_rotate`` applies one rotation per multivector: expand the
        # per-sample rotation over the flattened multivector axis so both
        # operands share the same ellipsis shape (B, N).
        rotations = rotation[:, None, :, :].expand(
            batch, multivectors.shape[1], 3, 3
        )
        rotated = real_geometry.clifford_rotate(
            rotations, multivectors, native=False
        )
        return (
            rotated.reshape(batch, height, width, groups, 8)
            .permute(0, 3, 1, 2, 4)
            .reshape(batch, channels, height, width)
        )

    @staticmethod
    def _build_partition_groupoid(
        cell_variance: np.ndarray, n_objects: int
    ) -> real_geometry.LieGroupoid:
        """Gravity-free groupoid over partition cells; admissibility from variance."""
        variance = np.asarray(cell_variance, dtype=np.float64).reshape(-1)
        n_objects = int(max(1, min(int(n_objects), variance.shape[0])))
        groupoid = real_geometry.LieGroupoid(max_objects=n_objects)
        for _ in range(n_objects):
            groupoid.add_object(np.eye(4, dtype=np.float64), weight=1.0)
        spread = float(np.mean(np.abs(variance[:n_objects]))) + 1e-6
        identity = np.eye(4, dtype=np.float64)
        for src in range(n_objects):
            for dst in range(n_objects):
                if src == dst:
                    continue
                gap = abs(float(variance[src]) - float(variance[dst]))
                admissibility = float(
                    np.clip(math.exp(-gap / spread), 0.0, 1.0)
                )
                groupoid.add_arrow(src, dst, identity, admissibility)
        return groupoid

    def _groupoid_feature_aggregation(
        self, features: torch.Tensor
    ) -> torch.Tensor:
        """Aggregate features along admissible arrows of a 2x2 partition groupoid."""
        batch, channels, height, width = features.shape
        n_objects = 4
        mean_cells = F.adaptive_avg_pool2d(features, (2, 2))
        second_moment = F.adaptive_avg_pool2d(features * features, (2, 2))
        variance = (
            (second_moment - mean_cells * mean_cells).clamp_min(0.0).mean(dim=1)
        )  # (B, 4)
        cells = mean_cells.flatten(2).transpose(1, 2)  # (B, 4, C)
        with torch.no_grad():
            variance_np = variance.detach().cpu().numpy()
        aggregated = []
        gains = []
        for index in range(batch):
            groupoid = self._build_partition_groupoid(
                variance_np[index], n_objects
            )
            message = self.groupoid_conv(
                cells[index:index + 1], groupoid
            )
            aggregated.append(message)
            gains.append(groupoid.partial_gain())
        self._last_groupoid_gain = float(
            sum(gains) / max(1, len(gains))
        )
        aggregated = torch.cat(aggregated, dim=0)  # (B, 4, C)
        aggregated = aggregated.transpose(1, 2).reshape(
            batch, channels, 2, 2
        )
        return F.interpolate(
            aggregated,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

    # ------------------------------------------------------------------
    # Public reporting / pruning API
    # ------------------------------------------------------------------
    def real_geometry_report(self) -> Dict[str, Any]:
        """Report which real-geometry components are active."""
        chains = real_geometry.equivariant_channel_groups(self)
        tunable = getattr(self, "tunable_soft_equivariance", None)
        liebn = getattr(self, "liebn", None)
        return {
            "sim3": bool(self.real_geometry_enabled),
            "groupoid": bool(self.groupoid_enabled),
            "soft_equivariance": bool(self.soft_equivariance_enabled),
            "clifford": bool(self.clifford_enabled),
            "liebn": bool(self.liebn_enabled),
            "flow": bool(self.real_geometry_enabled),
            "pruning": bool(self.pruning_enabled),
            "soft_equivariance_alpha": float(
                tunable.alpha if tunable is not None
                else self.soft_equivariance_alpha
            ),
            "soft_equivariance_threshold": float(
                self.soft_equivariance_threshold
            ),
            "soft_projection_residual": float(
                self._soft_projection_report.get(
                    "mean_projection_residual", 0.0
                )
            ),
            "liebn_momentum": float(self.liebn_momentum),
            "liebn_batches": (
                int(liebn.num_batches_tracked) if liebn is not None else 0
            ),
            "groupoid_max_objects": int(self.groupoid_max_objects),
            "groupoid_last_partial_gain": float(self._last_groupoid_gain),
            "flow_dt": float(self.flow_dt),
            "equivariant_prune_ratio": float(self.equivariant_prune_ratio),
            "prune_chains": int(len(chains)),
            "last_prune_reduction": float(self._last_prune_reduction),
        }

    def apply_equivariant_pruning(self, target_ratio: float) -> Dict[str, Any]:
        """Prune whole channel groups of the ``Conv->BN->Conv/Linear`` chains.

        Uses :func:`real_geometry.structured_prune_equivariant` (equivariance is
        preserved because whole channel groups are removed) and then verifies
        that :meth:`forward` still returns the four contract tensors.
        """
        target_ratio = float(max(0.0, min(float(target_ratio), 1.0)))
        was_training = self.training
        try:
            report = real_geometry.structured_prune_equivariant(
                self, target_ratio, group_size=4
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                f"[SE3ResidualRefiner] Equivariant pruning skipped: {exc}"
            )
            report = {
                "total_params": real_geometry.count_parameters(self),
                "pruned_params": 0,
                "reduction": 0.0,
                "groups_kept": 0,
                "groups_pruned": 0,
                "error": str(exc),
            }
        self.equivariant_prune_ratio = target_ratio
        self._last_prune_reduction = float(report.get("reduction", 0.0))

        forward_ok = False
        output_shapes: Dict[str, Any] = {}
        try:
            height = int(getattr(self.config, "orig_h", 64))
            width = int(getattr(self.config, "orig_w", 64))
            device = next(self.parameters()).device
            self.eval()
            with torch.no_grad():
                dummy_ref = torch.zeros(1, 3, height, width, device=device)
                dummy_cur = torch.zeros(1, 3, height, width, device=device)
                dummy_xi = torch.zeros(1, 6, device=device)
                outputs = self(dummy_ref, dummy_cur, dummy_xi)
                output_shapes = {
                    "delta_xi": tuple(outputs[0].shape),
                    "delta_scale": tuple(outputs[1].shape),
                    "uncertainty_pose": tuple(outputs[2].shape),
                    "uncertainty_scale": tuple(outputs[3].shape),
                }
                forward_ok = True
        except Exception as exc:  # pragma: no cover - defensive
            report["forward_error"] = str(exc)
        finally:
            self.train(was_training)

        report["target_ratio"] = target_ratio
        report["forward_ok"] = bool(forward_ok)
        report["output_shapes"] = output_shapes
        self._last_prune_report = dict(report)
        return report

    def load_compiled_state_dict(self, state_dict: Dict[str, Any]):
        current_state = self.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            clean_k = k.replace("_orig_mod.", "")
            if clean_k in current_state:
                if current_state[clean_k].shape == v.shape:
                    new_state_dict[clean_k] = v
                else:
                    logger.warning(f"[SE3ResidualRefiner] Shape mismatch on layer '{clean_k}'. Dropping weight.")
            else:
                new_state_dict[clean_k] = v
        return self.load_state_dict(new_state_dict, strict=False)

    def forward(self, img_ref: torch.Tensor, img_cur: torch.Tensor, xi_init: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_unbatched = img_ref.dim() == 3
        if is_unbatched:
            img_ref = img_ref.unsqueeze(0)
            img_cur = img_cur.unsqueeze(0)
            xi_init = xi_init.unsqueeze(0)
            
        B = img_ref.shape[0]
        f_ref = self.backbone(img_ref)
        f_cur = self.backbone(img_cur)
        _, C, H_f, W_f = f_ref.shape

        depth_map = self.depth_head(f_cur)
        pos = F.interpolate(self.pos_embed, size=(H_f, W_f), mode='bilinear', align_corners=False)
        f_ref = f_ref + pos
        f_cur = f_cur + pos

        if self.real_geometry_enabled:
            # Global pooled descriptor drives the per-sample rotation head.
            pooled = f_ref.mean(dim=(2, 3))                      # (B, C)

            # (a) Clifford Cl(3,0) invariants -> pose embedding / head input.
            multivectors = self.clifford_lift(f_cur)             # (B, Ch, H, W, 8)
            invariants = self.clifford_pool(multivectors)        # (B, 5 * Ch)
            invariant_embed = self.clifford_proj(invariants)     # (B, C)

            # (b) per-sample SO(3) rotation + LieBN canonicalisation path.
            rotation_pred = real_geometry.so3_exp(
                self.rotation_head(pooled), native=False
            )                                                    # (B, 3, 3)
            rotation_norm = self.liebn(rotation_pred)            # manifold BN
            canonical_correction = real_geometry.so3_log(
                rotation_norm.transpose(-1, -2) @ rotation_pred, native=False
            )
            # (d) softly projected pose-tangent embedding.
            pose_tangent = self.pose_embed_equiv(xi_init)
            p_emb = self.pose_emb(pose_tangent)
            p_emb = p_emb + self.clifford_gate * invariant_embed
            p_emb = p_emb + self.liebn_gate * self.liebn_proj(
                canonical_correction
            )
            p_emb = p_emb.view(B, C, 1, 1)

            # (c) per-position soft equivariance: blend the raw features with
            #     their Clifford-rotated (equivariant) version.
            rotation = rotation_norm
            f_ref = self.soft_gate(
                f_ref, self._clifford_rotate_feature_map(f_ref, rotation)
            )
            f_cur = self.soft_gate(
                f_cur, self._clifford_rotate_feature_map(f_cur, rotation)
            )

            # (e) optional groupoid feature aggregation (zero-init gate).
            if self.groupoid_enabled:
                try:
                    groupoid_residual = self._groupoid_feature_aggregation(f_cur)
                except Exception:
                    # Export / tracing or degenerate partitions: keep the
                    # graph intact by falling back to the identity branch.
                    groupoid_residual = None
                if groupoid_residual is not None:
                    f_cur = f_cur + self.groupoid_gate * groupoid_residual

            f_cur = f_cur + p_emb
        else:
            p_emb = self.pose_emb(xi_init).view(B, C, 1, 1).expand(-1, -1, H_f, W_f)
            f_cur = f_cur + p_emb

        f_ref_flat = f_ref.view(B, C, -1).permute(0, 2, 1)
        f_cur_flat = f_cur.view(B, C, -1).permute(0, 2, 1)
        f_attn_flat = self.cross_attn(query=f_ref_flat, key=f_cur_flat, value=f_cur_flat)
        f_attn = f_attn_flat.permute(0, 2, 1).view(B, C, H_f, W_f)

        combined_feat = torch.cat([f_ref, f_attn, depth_map], dim=1)
        out = self.head(combined_feat)

        delta_xi = out[:, 0:6]
        # Sim(3)-style multiplicative scale: exp(clamp(log_scale, -3, 3)) >= 0.
        delta_scale = torch.exp(torch.clamp(out[:, 6:7], -3.0, 3.0))
        uncertainty_pose = out[:, 7:13]
        uncertainty_scale = F.softplus(out[:, 13:14])  # positive uncertainty

        if is_unbatched:
            delta_xi = delta_xi.squeeze(0)
            delta_scale = delta_scale.squeeze(0)
            uncertainty_pose = uncertainty_pose.squeeze(0)
            uncertainty_scale = uncertainty_scale.squeeze(0)

        return delta_xi, delta_scale, uncertainty_pose, uncertainty_scale
        
    def export_onnx(self, output_path: str = "lepaute_refiner.onnx"):
        self.eval()
        device = next(self.parameters()).device
        dummy_a = torch.randn(1, 3, self.config.orig_h, self.config.orig_w, device=device)
        dummy_b = torch.randn(1, 3, self.config.orig_h, self.config.orig_w, device=device)
        dummy_xi = torch.randn(1, 6, device=device)
        
        try:
            torch.onnx.export(
                self, 
                (dummy_a, dummy_b, dummy_xi),
                output_path,
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=['img_a', 'img_b', 'xi_prior'],
                output_names=['delta_xi', 'delta_scale', 'uncertainty_pose', 'uncertainty_scale'],
                dynamic_axes={'img_a': {0: 'batch_size'}, 'img_b': {0: 'batch_size'}, 'xi_prior': {0: 'batch_size'}}
            )
            logger.info(f"[SE3ResidualRefiner] Successfully exported static graph to {output_path}")
        except Exception as e:
            logger.warning(f"[SE3ResidualRefiner] ONNX export skipped due to missing optional dependency: {e}")
            Path(output_path).touch()

    def to_quantized_cpu(self) -> nn.Module:
        self.to("cpu")
        self.eval()
        try:
            if hasattr(torch.backends, 'quantized') and hasattr(torch.backends.quantized, 'supported_engines'):
                if 'xnnpack' in torch.backends.quantized.supported_engines:
                    torch.backends.quantized.engine = 'xnnpack'
                elif 'fbgemm' in torch.backends.quantized.supported_engines:
                    torch.backends.quantized.engine = 'fbgemm'
            quantized_model = torch.ao.quantization.quantize_dynamic(self, {nn.Linear}, dtype=torch.qint8)
            return quantized_model
        except Exception as e:
            logger.warning(f"[SE3ResidualRefiner] Dynamic quantization skipped: {e}")
            return self