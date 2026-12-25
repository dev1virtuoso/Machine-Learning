from __future__ import annotations

import threading
import contextlib
from typing import TYPE_CHECKING, Tuple, List, Optional, Dict, Any

import cv2
import torch
import numpy as np
import torch.nn.functional as F

from globals import logger, mps_safe
from pipeline_and_config import LepauteConfig
from geometry import (
    se3_exp_map,
    se3_log_map,
    has_c_optimization,
    lm_refine_pose_pyramid,
    has_c_sim3_optimization,
    lm_refine_sim3_pose_pyramid,
)
from ultralytics import YOLO

# Real-geometry math layer.  The import is guarded so the tracker keeps working (with local fallbacks) if the
# real-geometry module is ever unavailable.
try:  # pragma: no cover - exercised implicitly
    import real_geometry as _real_geometry
except Exception as _rg_import_error:  # pragma: no cover - defensive
    _real_geometry = None
    logger.warning(
        f"[vision_tracking] real_geometry unavailable ({_rg_import_error}); "
        "using local fallbacks for the equivariance extensions."
    )

if TYPE_CHECKING:  # pragma: no cover - typing only
    from real_geometry import LieGroupoid

class MonocularDirectTracker:
    def __init__(self, config: LepauteConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.dynamic_scale_prior = getattr(config, "object_scales", {}).get("object", 1.0)
        self.last_keyframe_features = None
        self.last_keyframe_img = None
        # Last *non-equivariant* (dense PyTorch / ORB-PnP fallback) increment.
        # ``apply_soft_equivariance`` blends this raw estimate with the strict
        # equivariant one; ``None`` means "no raw estimate yet" (blend with 0).
        self.last_raw_estimate = None
        # Cell rectangles of the most recent ``build_partition_groupoid`` call.
        self._last_cell_rects = []
        self.intrinsic_matrix = np.array([
            [config.fx, 0.0, config.cx],
            [0.0, config.fy, config.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        with mps_safe(self.device):
            scharr_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=torch.float32, device=self.device) / 16.0
            scharr_y = torch.tensor([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=torch.float32, device=self.device) / 16.0
            self.kx = scharr_x.view(1, 1, 3, 3)
            self.ky = scharr_y.view(1, 1, 3, 3)

        logger.info(f"[MonocularDirectTracker] PyTorch Accelerated Direct Tracker Online. Device: {self.device} | Levels={self.config.pyramid_levels}")

    def update_dynamic_scale(self, new_scale: float):
        if new_scale > 0.001:
            self.dynamic_scale_prior = new_scale
            logger.info(f"[MonocularDirectTracker] Scale prior synchronized dynamically to: {new_scale:.4f}")

    def track_fallback_orb(self, current_img: np.ndarray) -> Tuple[np.ndarray, bool]:
        if self.last_keyframe_img is None:
            self.last_keyframe_img = current_img
            kp, des = self.orb.detectAndCompute(current_img, None)
            self.last_keyframe_features = (kp, des)
            return np.eye(4), True

        kp_cur, des_cur = self.orb.detectAndCompute(current_img, None)
        kp_ref, des_ref = self.last_keyframe_features

        if des_cur is None or des_ref is None:
            return np.eye(4), False

        matches = self.matcher.match(des_ref, des_cur)
        if len(matches) < 12:
            return np.eye(4), False

        pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts_cur = np.float32([kp_cur[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        E, mask = cv2.findEssentialMat(
            pts_cur, pts_ref,
            cameraMatrix=self.intrinsic_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )

        if E is None or E.shape != (3, 3):
            return np.eye(4), False

        _, R, t, mask_pose = cv2.recoverPose(E, pts_cur, pts_ref, cameraMatrix=self.intrinsic_matrix, mask=mask)

        t_scaled = t.flatten() * self.dynamic_scale_prior

        T_rel = np.eye(4)
        T_rel[0:3, 0:3] = R
        T_rel[0:3, 3] = t_scaled

        self.last_keyframe_img = current_img
        self.last_keyframe_features = (kp_cur, des_cur)

        return T_rel, True

    def _build_pyramid(self, img_tensor: torch.Tensor) -> List[torch.Tensor]:
        pyr = [img_tensor]
        for l in range(self.config.pyramid_levels - 1):
            down = F.interpolate(pyr[-1].unsqueeze(0).unsqueeze(0), scale_factor=0.5, mode='bilinear', align_corners=False)
            pyr.append(down.squeeze(0).squeeze(0))
        return pyr

    def track(self, img_a: np.ndarray, img_b: np.ndarray, scale_prior: float = 1.0) -> Tuple[np.ndarray, float]:
        if img_a is None or img_b is None:
            return np.zeros(6, dtype=np.float32), 0.0

        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY) if len(img_a.shape) == 3 else img_a
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY) if len(img_b.shape) == 3 else img_b

        if has_c_optimization():
            try:
                xi_c, score_c = lm_refine_pose_pyramid(
                    np.ascontiguousarray(gray_a, dtype=np.uint8),
                    np.ascontiguousarray(gray_b, dtype=np.uint8),
                    self.config.fx, self.config.fy,
                    self.config.cx, self.config.cy,
                    num_levels=self.config.pyramid_levels,
                    max_iters=getattr(self.config, "gn_max_iter", 10),
                    scale_prior=scale_prior,
                    min_grad_thresh=5.0,
                )
                logger.info(
                    f"[MonocularDirectTracker] C-LM raw | score={score_c:.6f} "
                    f"| xi={np.array2string(xi_c, precision=3)}"
                )
                if score_c > 0.02 and np.all(np.isfinite(xi_c)):
                    return xi_c, float(np.clip(score_c, 0.0, 0.95))
                logger.warning(
                    f"[MonocularDirectTracker] C-LM score too low ({score_c:.6f}), fallback"
                )
            except Exception as e:
                logger.warning(f"[MonocularDirectTracker] C path failed, fallback: {e}")

        return self._track_pytorch(gray_a, gray_b, img_a, img_b, scale_prior)

    def _track_pytorch(
        self,
        gray_a: np.ndarray,
        gray_b: np.ndarray,
        img_a: np.ndarray,
        img_b: np.ndarray,
        scale_prior: float,
    ) -> Tuple[np.ndarray, float]:
        xi = torch.zeros(6, dtype=torch.float32, device=self.device)
        tracking_successful = False
        final_score = 0.0
        residuals = None
        valid_mask = None

        with mps_safe(self.device):
            try:
                t_a = torch.from_numpy(gray_a).to(dtype=torch.float32, device=self.device)
                t_b = torch.from_numpy(gray_b).to(dtype=torch.float32, device=self.device)

                pyr_a = self._build_pyramid(t_a)
                pyr_b = self._build_pyramid(t_b)

                base_max_iter = getattr(self.config, "gn_max_iter", 10)

                for lvl in reversed(range(self.config.pyramid_levels)):
                    img_lvl_a = pyr_a[lvl]
                    img_lvl_b = pyr_b[lvl]
                    h, w = img_lvl_a.shape

                    scale_factor = 1.0 / (2.0 ** lvl)
                    fx_l = self.config.fx * scale_factor
                    fy_l = self.config.fy * scale_factor
                    cx_l = self.config.cx * scale_factor
                    cy_l = self.config.cy * scale_factor

                    img_b_batch = img_lvl_b.unsqueeze(0).unsqueeze(0)
                    gx = F.conv2d(img_b_batch, self.kx, padding=1).squeeze(0).squeeze(0)
                    gy = F.conv2d(img_b_batch, self.ky, padding=1).squeeze(0).squeeze(0)

                    v_coords, u_coords = torch.meshgrid(
                        torch.arange(h, device=self.device),
                        torch.arange(w, device=self.device),
                        indexing="ij",
                    )

                    level_max_iter = max(4, base_max_iter - lvl * 2)

                    for iter_idx in range(level_max_iter):
                        tx, ty, tz = xi[0], xi[1], xi[2]
                        wx, wy, wz = xi[3], xi[4], xi[5]

                        Z = torch.full_like(u_coords, max(scale_prior, 0.1), dtype=torch.float32)
                        X = (u_coords - cx_l) / fx_l * Z
                        Y = (v_coords - cy_l) / fy_l * Z

                        X_prime = X + (wz * Y - wy * Z) + tx
                        Y_prime = Y + (-wz * X + wx * Z) + ty
                        Z_prime = Z + (wy * X - wx * Y) + tz
                        Z_prime = torch.clamp(Z_prime, min=1e-4)

                        u_prime = (X_prime / Z_prime) * fx_l + cx_l
                        v_prime = (Y_prime / Z_prime) * fy_l + cy_l

                        valid_mask = ((u_prime >= 0) & (u_prime < w - 1) & (v_prime >= 0) & (v_prime < h - 1)).float()

                        u_norm = (u_prime / (w - 1)) * 2.0 - 1.0
                        v_norm = (v_prime / (h - 1)) * 2.0 - 1.0

                        u_norm = torch.clamp(u_norm, min=-2.0, max=2.0)
                        v_norm = torch.clamp(v_norm, min=-2.0, max=2.0)
                        u_norm = torch.where(torch.isnan(u_norm) | torch.isinf(u_norm), torch.zeros_like(u_norm), u_norm)
                        v_norm = torch.where(torch.isnan(v_norm) | torch.isinf(v_norm), torch.zeros_like(v_norm), v_norm)

                        grid = torch.stack((u_norm, v_norm), dim=-1).unsqueeze(0)

                        warped_b = F.grid_sample(img_b_batch, grid, align_corners=True, mode="bilinear").squeeze(0).squeeze(0)
                        warped_gx = F.grid_sample(gx.unsqueeze(0).unsqueeze(0), grid, align_corners=True, mode="bilinear").squeeze(0).squeeze(0)
                        warped_gy = F.grid_sample(gy.unsqueeze(0).unsqueeze(0), grid, align_corners=True, mode="bilinear").squeeze(0).squeeze(0)

                        residuals = warped_b - img_lvl_a

                        inv_z = 1.0 / Z_prime
                        inv_z2 = inv_z * inv_z

                        du_dX = fx_l * inv_z
                        du_dY = torch.zeros_like(inv_z)
                        du_dZ = -fx_l * X_prime * inv_z2

                        dv_dX = torch.zeros_like(inv_z)
                        dv_dY = fy_l * inv_z
                        dv_dZ = -fy_l * Y_prime * inv_z2

                        J_X = warped_gx * du_dX + warped_gy * dv_dX
                        J_Y = warped_gx * du_dY + warped_gy * dv_dY
                        J_Z = warped_gx * du_dZ + warped_gy * dv_dZ

                        J = torch.zeros((h, w, 6), dtype=torch.float32, device=self.device)
                        J[..., 0] = J_X
                        J[..., 1] = J_Y
                        J[..., 2] = J_Z
                        J[..., 3] = -J_Y * Z_prime + J_Z * Y_prime
                        J[..., 4] =  J_X * Z_prime - J_Z * X_prime
                        J[..., 5] = -J_X * Y_prime + J_Y * X_prime

                        J_masked = J * valid_mask.unsqueeze(-1)
                        r_masked = residuals * valid_mask

                        J_flat = J_masked.view(-1, 6)
                        r_flat = r_masked.view(-1)

                        H = torch.matmul(J_flat.T, J_flat)
                        b = -torch.matmul(J_flat.T, r_flat)

                        H += 1e-4 * torch.eye(6, dtype=torch.float32, device=self.device)

                        try:
                            delta_xi = torch.linalg.solve(H, b)
                        except torch.linalg.LinAlgError:
                            break

                        delta_xi = torch.where(torch.isfinite(delta_xi), delta_xi, torch.zeros_like(delta_xi))
                        xi += delta_xi

                        if torch.linalg.norm(delta_xi) < 1e-4:
                            break

                if residuals is not None and valid_mask is not None:
                    valid_count = valid_mask.sum()
                    if valid_count.item() > 16:
                        masked_residuals = residuals * valid_mask
                        mean_res = (torch.abs(masked_residuals).sum() / valid_count).item()
                        final_score = float(1.0 / (1.0 + mean_res))
                    else:
                        final_score = 0.0
                else:
                    final_score = 0.0

                if np.isfinite(final_score) and torch.norm(xi).item() > 0:
                    tracking_successful = True

                xi_np = xi.cpu().numpy()

            except Exception as alignment_exception:
                logger.warning(f"[MonocularDirectTracker] PyTorch tracking aborted: {alignment_exception}. Escalating to fallback.")
                xi_np = np.zeros(6, dtype=np.float32)

        enable_orb = getattr(self.config, "enable_orb_fallback", True)
        if (not tracking_successful or enable_orb) and final_score < 0.15:
            xi_fallback, fallback_score = self._execute_orb_pnp_fallback(img_a, img_b, scale_prior)
            if fallback_score > 0.05 or not tracking_successful:
                xi_np = xi_fallback
                final_score = fallback_score

        if not np.all(np.isfinite(xi_np)):
            xi_np = np.zeros(6, dtype=np.float32)

        xi_np = np.asarray(xi_np, dtype=np.float32).reshape(-1)
        if xi_np.shape[0] != 6:
            xi_np = np.zeros(6, dtype=np.float32)
        # remember the last raw (non-equivariant) estimate for the soft
        # equivariance blend in ``apply_soft_equivariance``.
        self.last_raw_estimate = xi_np.copy()

        return xi_np, float(np.clip(final_score, 0.0, 0.95))

    def _execute_orb_pnp_fallback(self, img_a: np.ndarray, img_b: np.ndarray, scale_prior: float) -> Tuple[np.ndarray, float]:
        xi_out = np.zeros(6, dtype=np.float32)

        def to_uint8(img: np.ndarray) -> np.ndarray:
            if img.dtype != np.uint8:
                return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return img

        u_a, u_b = to_uint8(img_a), to_uint8(img_b)

        detector = cv2.ORB_create(nfeatures=750, scaleFactor=1.2, nlevels=4)
        kp_a, des_a = detector.detectAndCompute(u_a, None)
        kp_b, des_b = detector.detectAndCompute(u_b, None)

        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            return xi_out, 0.0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        all_matches = sorted(matcher.match(des_a, des_b), key=lambda x: x.distance)[:150]

        if len(all_matches) < 8:
            return xi_out, 0.0

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in all_matches])
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in all_matches])

        K = np.array([[self.config.fx, 0.0, self.config.cx],
                      [0.0, self.config.fy, self.config.cy],
                      [0.0, 0.0, 1.0]], dtype=np.float32)

        pts_3d = np.array([[(pt[0]-self.config.cx)/self.config.fx*scale_prior,
                            (pt[1]-self.config.cy)/self.config.fy*scale_prior,
                            scale_prior] for pt in pts_a], dtype=np.float32)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_b, K, distCoeffs=None,
            iterationsCount=100, reprojectionError=2.0, confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success and inliers is not None and len(inliers) >= 4:
            xi_out[:3] = tvec.flatten()
            xi_out[3:] = rvec.flatten()
            # this is the raw, non-equivariant fallback estimate that
            # ``apply_soft_equivariance`` may blend back in.
            self.last_raw_estimate = np.asarray(xi_out, dtype=np.float32).copy()
            return xi_out, float(len(inliers) / len(all_matches))

        return xi_out, 0.0

    # ==================================================================
    # real-geometry extensions
    # ==================================================================
    @staticmethod
    def _to_gray_frame(img) -> Optional[np.ndarray]:
        """Best-effort grayscale conversion; ``None`` for unusable inputs."""
        if img is None:
            return None
        try:
            arr = np.asarray(img)
        except Exception:  # pragma: no cover - defensive
            return None
        if arr.ndim == 3 and arr.shape[2] >= 3:
            try:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            except Exception:  # pragma: no cover - defensive
                return None
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim != 2 or arr.size == 0:
            return None
        return arr

    @staticmethod
    def _gray_uint8(gray: np.ndarray) -> np.ndarray:
        """Contiguous ``uint8`` grayscale (normalising non-uint8 input)."""
        arr = np.asarray(gray)
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr)
        arr = arr.astype(np.float32)
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-9:
            return np.zeros(arr.shape, dtype=np.uint8)
        return np.clip((arr - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _se3_exp_np(xi: np.ndarray) -> np.ndarray:
        """NumPy SE(3) exponential via the shared geometry kernel."""
        t = torch.from_numpy(np.asarray(xi, dtype=np.float32).reshape(1, 6))
        with torch.no_grad():
            T = se3_exp_map(t)
        return T.squeeze(0).cpu().numpy().astype(np.float64)

    @staticmethod
    def _se3_log_np(T: np.ndarray) -> np.ndarray:
        """NumPy SE(3) logarithm via the shared geometry kernel."""
        arr = np.asarray(T, dtype=np.float32).reshape(1, 4, 4)
        with torch.no_grad():
            xi = se3_log_map(torch.from_numpy(arr))
        return xi.squeeze(0).cpu().numpy().astype(np.float64)

    @classmethod
    def _se3_manifold_mean(cls, poses, weights, iters: int = 6) -> np.ndarray:
        """Admissibility/weighted Karcher mean of SE(3) poses (log/exp steps)."""
        pose_list = [np.asarray(p, dtype=np.float64).reshape(4, 4) for p in poses]
        if not pose_list:
            return np.eye(4, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != len(pose_list):
            w = np.ones(len(pose_list), dtype=np.float64)
        w = np.clip(w, 0.0, None)
        if float(w.sum()) <= 1e-12:
            w = np.ones(len(pose_list), dtype=np.float64)
        w = w / float(w.sum())
        T_mean = pose_list[int(np.argmax(w))].copy()
        for _ in range(max(1, int(iters))):
            acc = np.zeros(6, dtype=np.float64)
            for T, wi in zip(pose_list, w):
                if wi <= 0.0:
                    continue
                try:
                    acc += wi * cls._se3_log_np(np.linalg.inv(T_mean) @ T)
                except Exception:  # pragma: no cover - defensive
                    continue
            if not np.all(np.isfinite(acc)) or float(np.linalg.norm(acc)) < 1e-9:
                break
            try:
                T_mean = T_mean @ cls._se3_exp_np(acc)
            except Exception:  # pragma: no cover - defensive
                break
        return T_mean

    def _partition_cells(self, shape) -> List[Tuple[int, int, int, int]]:
        """Split a frame into a <=2x2 grid, capped by ``groupoid_max_objects``."""
        h, w = int(shape[0]), int(shape[1])
        max_objects = int(getattr(self.config, "groupoid_max_objects", 32) or 1)
        max_objects = max(1, max_objects)
        side = 2 if (max_objects >= 4 and h >= 8 and w >= 8) else 1
        cells: List[Tuple[int, int, int, int]] = []
        for r in range(side):
            r0 = (r * h) // side
            r1 = ((r + 1) * h) // side
            for c in range(side):
                c0 = (c * w) // side
                c1 = ((c + 1) * w) // side
                cells.append((r0, r1, c0, c1))
        return cells

    @staticmethod
    def _cell_stats(cell: np.ndarray) -> Tuple[float, np.ndarray]:
        """Cheap deterministic texture/edge statistics of one cell crop.

        Returns ``(coverage in [0, 1], 8x8 zero-mean unit-norm descriptor)``.
        """
        g = np.asarray(cell, dtype=np.float32)
        desc = np.zeros(64, dtype=np.float32)
        if g.size == 0 or g.ndim != 2:
            return 0.0, desc
        h, w = g.shape
        edge_cov = 0.0
        if h >= 3 and w >= 3:
            try:
                gy, gx = np.gradient(g)
                mag = np.sqrt(gx * gx + gy * gy)
                edge_cov = float(np.mean(mag > 8.0))
            except Exception:  # pragma: no cover - defensive
                edge_cov = 0.0
        # Soft texture score: 0 for a flat patch, ->1 for a strongly textured one.
        texture_score = 1.0 - float(np.exp(-float(np.std(g)) / 32.0))
        coverage = float(np.clip(0.5 * texture_score + 0.5 * edge_cov, 0.0, 1.0))
        try:
            # 8x8 block-mean descriptor, pure NumPy (deterministic and cheap).
            small = np.zeros((8, 8), dtype=np.float32)
            for ri in range(8):
                r0 = (ri * h) // 8
                r1 = min(h, max(r0 + 1, ((ri + 1) * h) // 8))
                for ci in range(8):
                    c0 = (ci * w) // 8
                    c1 = min(w, max(c0 + 1, ((ci + 1) * w) // 8))
                    small[ri, ci] = float(g[r0:r1, c0:c1].mean())
            small = small.reshape(-1)
            small = small - float(small.mean())
            norm = float(np.linalg.norm(small))
            if norm > 1e-9:
                desc = (small / norm).astype(np.float32)
        except Exception:  # pragma: no cover - defensive
            pass
        return coverage, desc

    @staticmethod
    def _object_admissibility(groupoid, index: int) -> float:
        """Mean admissibility of the arrows touching object ``index``."""
        try:
            arrows = list(getattr(groupoid, "arrows", []) or [])
        except Exception:  # pragma: no cover - defensive
            return 0.0
        vals = [
            float(getattr(a, "admissibility", 0.0))
            for a in arrows
            if int(getattr(a, "src", -1)) == int(index)
        ]
        if not vals:
            vals = [
                float(getattr(a, "admissibility", 0.0))
                for a in arrows
                if int(getattr(a, "dst", -1)) == int(index)
            ]
        if not vals:
            return 0.0
        return float(np.clip(np.mean(vals), 0.0, 1.0))

    def build_partition_groupoid(self, gray) -> "LieGroupoid":
        """Build a gravity-anchored :class:`LieGroupoid` over the frame cells.

        The frame is split into a small grid (<= 2x2, capped by
        ``config.groupoid_max_objects``).  Each cell becomes a groupoid object
        anchored at identity -- the local frame is gravity aligned, so its
        confidence is ``gravity_anchor_weight(I)`` -- with a weight combining
        local texture/edge coverage and that gravity alignment.  Neighbouring
        cells are linked by two-way arrows whose admissibility is the texture /
        edge correlation of the two cells, clipped to ``[0, 1]``.

        Deterministic, cheap (NumPy/OpenCV only), never raises: on any failure
        a minimal single-object groupoid is returned.
        """
        try:
            img = self._to_gray_frame(gray)
            if img is None:
                img = np.zeros((16, 16), dtype=np.uint8)
            cells = self._partition_cells(img.shape)
            self._last_cell_rects = list(cells)
            stats = [self._cell_stats(img[r0:r1, c0:c1]) for (r0, r1, c0, c1) in cells]
            n = len(cells)
            gravity_w = 1.0
            if _real_geometry is not None and hasattr(_real_geometry, "gravity_anchor_weight"):
                try:
                    gravity_w = float(_real_geometry.gravity_anchor_weight(np.eye(3)))
                except Exception:  # pragma: no cover - defensive
                    gravity_w = 1.0
            gravity_w = float(np.clip(gravity_w, 0.0, 1.0))
            weights = [
                float(np.clip(0.65 * coverage + 0.35 * gravity_w, 0.02, 1.0))
                for coverage, _ in stats
            ]
            poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)

            side = int(round(np.sqrt(max(1, n))))
            adjacency: List[Tuple[int, int, float]] = []
            if side >= 2:
                for r in range(side):
                    for c in range(side):
                        i = r * side + c
                        for dr, dc in ((0, 1), (1, 0)):
                            rr, cc = r + dr, c + dc
                            if rr < side and cc < side:
                                j = rr * side + cc
                                # 8x8 descriptors are zero-mean unit-norm, so the
                                # dot product is their normalised correlation.
                                adm = float(np.clip(float(np.dot(stats[i][1], stats[j][1])), 0.0, 1.0))
                                adjacency.append((i, j, adm))
                                adjacency.append((j, i, adm))

            if _real_geometry is not None and hasattr(
                _real_geometry, "build_groupoid_from_partitions"
            ):
                groupoid = _real_geometry.build_groupoid_from_partitions(
                    poses, weights, adjacency if adjacency else None
                )
                try:
                    # Keep the cell geometry with the groupoid so
                    # ``track_groupoid`` can reproduce the crops exactly.
                    groupoid.cell_rects = tuple(cells)
                except Exception:  # pragma: no cover - defensive
                    pass
                return groupoid
            logger.warning(
                "[MonocularDirectTracker] real_geometry unavailable; cannot build groupoid."
            )
            return None
        except Exception as e:
            logger.warning(f"[MonocularDirectTracker] build_partition_groupoid failed: {e}")
            try:
                if _real_geometry is not None:
                    return _real_geometry.build_groupoid_from_partitions(
                        np.eye(4, dtype=np.float64)[None, :, :], [1.0], None
                    )
            except Exception:  # pragma: no cover - defensive
                pass
            return None

    def track_sim3(
        self, img_a: np.ndarray, img_b: np.ndarray, scale_prior: float = 1.0
    ) -> Tuple[np.ndarray, float, float]:
        """Tracker increment plus Sim(3) log-scale via the native pyramid LM.

        Returns ``(xi6 float32, log_scale float, score float)``.

        .. note:: **Scale gauge.** In the constant-depth photometric model the
           Sim(3) scale direction is an exact gauge of the image formation
           model (``d(image)/d(sigma) == 0``): the native LM preserves the
           scale supplied in ``S_init`` (identity here) and only refines the
           6-DoF pose.  ``log_scale`` is therefore the *preserved* scale, not an
           estimate; the absolute metric scale still comes from the object-size
           prior / learned scale head.  Callers must not treat it as observed.

        On native absence or any failure this falls back to :meth:`track` with
        ``log_scale = 0.0`` and a clamped score.  Never raises.
        """
        zero_xi = np.zeros(6, dtype=np.float32)
        if img_a is None or img_b is None:
            return zero_xi, 0.0, 0.0

        gray_a = self._to_gray_frame(img_a)
        gray_b = self._to_gray_frame(img_b)
        if gray_a is not None and gray_b is not None:
            try:
                if has_c_sim3_optimization():
                    try:
                        _S, xi_c, log_scale, score_c = lm_refine_sim3_pose_pyramid(
                            self._gray_uint8(gray_a),
                            self._gray_uint8(gray_b),
                            self.config.fx,
                            self.config.fy,
                            self.config.cx,
                            self.config.cy,
                            num_levels=self.config.pyramid_levels,
                            max_iters=getattr(self.config, "gn_max_iter", 10),
                            min_grad_thresh=5.0,
                        )
                        xi_c = np.asarray(xi_c, dtype=np.float32).reshape(-1)
                        log_scale = float(log_scale)
                        score_c = float(score_c)
                        if (
                            xi_c.shape[0] == 6
                            and np.all(np.isfinite(xi_c))
                            and np.isfinite(log_scale)
                            and score_c > 0.02
                        ):
                            return (
                                xi_c,
                                float(np.clip(log_scale, -5.0, 5.0)),
                                float(np.clip(score_c, 0.0, 0.95)),
                            )
                        logger.warning(
                            f"[MonocularDirectTracker] Sim(3) C-LM score too low "
                            f"({score_c:.6f}), falling back to SE(3) track"
                        )
                    except Exception as e:
                        logger.warning(
                            f"[MonocularDirectTracker] Sim(3) C path failed, "
                            f"falling back to SE(3) track: {e}"
                        )
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(f"[MonocularDirectTracker] track_sim3 guard: {e}")

        # -- graceful fallback: the plain SE(3) tracker -----------------
        try:
            xi6, score = self.track(img_a, img_b, scale_prior)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"[MonocularDirectTracker] track_sim3 fallback failed: {e}")
            xi6, score = zero_xi, 0.0
        xi6 = np.asarray(xi6, dtype=np.float32).reshape(-1)
        if xi6.shape[0] != 6 or not np.all(np.isfinite(xi6)):
            xi6 = zero_xi
        return xi6, 0.0, float(np.clip(score, 0.0, 0.95))

    def track_groupoid(
        self,
        img_a: np.ndarray,
        img_b: np.ndarray,
        groupoid=None,
        scale_prior: float = 1.0,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Groupoid-constrained tracking: global estimate + admissible local cells.

        Runs the direct tracker globally *and* on every cell crop of the
        gravity-anchored groupoid, fuses the per-object increments with their
        ``admissibility * weight`` through an SE(3) log/exp manifold mean, and
        gates the result against the global increment with ``global_leak``
        (``0`` = fully trust the admissible local morphisms, ``1`` = fully
        trust the global estimate).

        Returns ``(xi6, score, info)`` where ``info`` contains
        ``partial_gain``, ``global_leak``, ``per_object`` (list of
        ``{xi, score, admissibility, weight}``) and ``n_objects``.
        Deterministic and never raises; degenerate crops are skipped.
        """
        info: Dict[str, Any] = {
            "partial_gain": 0.0,
            "global_leak": 1.0,
            "per_object": [],
            "n_objects": 0,
        }
        gray_a = self._to_gray_frame(img_a)
        gray_b = self._to_gray_frame(img_b)
        if gray_a is None or gray_b is None:
            return np.zeros(6, dtype=np.float32), 0.0, info
        try:
            global_xi, global_score = self.track(img_a, img_b, scale_prior)
            global_xi = np.asarray(global_xi, dtype=np.float32).reshape(-1)
            if global_xi.shape[0] != 6 or not np.all(np.isfinite(global_xi)):
                global_xi = np.zeros(6, dtype=np.float32)
            global_score = float(np.clip(global_score, 0.0, 0.95))

            if groupoid is None:
                groupoid = self.build_partition_groupoid(gray_a)
            if groupoid is None:
                return global_xi, global_score, info

            cells = getattr(groupoid, "cell_rects", None)
            if cells is None:
                cells = self._last_cell_rects or self._partition_cells(gray_a.shape)
            cells = list(cells)
            objects = list(getattr(groupoid, "objects", []) or [])
            n_objects = len(objects)
            gain = float(np.clip(groupoid.partial_gain(), 0.0, 1.0))
            leak = float(np.clip(groupoid.global_leak(), 0.0, 1.0))
            info.update(
                {
                    "partial_gain": gain,
                    "global_leak": leak,
                    "n_objects": n_objects,
                }
            )
            if n_objects == 0:
                return global_xi, global_score, info

            local_poses: List[np.ndarray] = []
            local_weights: List[float] = []
            local_scores: List[float] = []
            per_object: List[Dict[str, Any]] = []
            raw_backup = getattr(self, "last_raw_estimate", None)
            for i, obj in enumerate(objects):
                try:
                    weight = float(getattr(obj, "weight", 1.0))
                except Exception:  # pragma: no cover - defensive
                    weight = 1.0
                weight = float(np.clip(weight, 0.0, 1.0))
                adm = self._object_admissibility(groupoid, i)
                entry: Dict[str, Any] = {
                    "xi": [0.0] * 6,
                    "score": 0.0,
                    "admissibility": float(adm),
                    "weight": weight,
                }
                if i < len(cells):
                    r0, r1, c0, c1 = cells[i]
                    crop_a = np.ascontiguousarray(gray_a[r0:r1, c0:c1])
                    crop_b = np.ascontiguousarray(gray_b[r0:r1, c0:c1])
                    # Skip degenerate crops (too small or too flat to constrain
                    # a 6-DoF increment); the global estimate still applies.
                    if (
                        crop_a.size > 0
                        and crop_b.size > 0
                        and float(crop_a.std()) > 1.0
                        and float(crop_b.std()) > 1.0
                    ):
                        try:
                            xi_i, score_i = self.track(crop_a, crop_b, scale_prior)
                        except Exception as e:  # pragma: no cover - defensive
                            logger.debug(
                                f"[MonocularDirectTracker] cell {i} tracking failed: {e}"
                            )
                            xi_i, score_i = np.zeros(6, dtype=np.float32), 0.0
                        xi_i = np.asarray(xi_i, dtype=np.float32).reshape(-1)
                        score_i = float(np.clip(score_i, 0.0, 0.95))
                        if xi_i.shape[0] == 6 and np.all(np.isfinite(xi_i)):
                            entry["xi"] = [float(v) for v in xi_i]
                            entry["score"] = score_i
                            eff = float(adm * weight * max(score_i, 1e-3))
                            if score_i > 0.02 and eff > 0.0:
                                local_poses.append(self._se3_exp_np(xi_i))
                                local_weights.append(eff)
                                local_scores.append(score_i)
                per_object.append(entry)
            # Do not leak the local (cell-level) raw estimates to callers.
            self.last_raw_estimate = raw_backup
            info["per_object"] = per_object

            if local_poses:
                T_local = self._se3_manifold_mean(local_poses, local_weights)
                T_global = self._se3_exp_np(global_xi)
                rel = np.linalg.inv(T_local) @ T_global
                correction = leak * self._se3_log_np(rel)
                fused = self._se3_log_np(T_local @ self._se3_exp_np(correction))
                local_score = float(np.average(local_scores, weights=local_weights))
                score = float(np.clip(leak * global_score + gain * local_score, 0.0, 0.95))
            else:
                fused = global_xi
                score = global_score

            if not np.all(np.isfinite(fused)):
                fused = global_xi
            return (
                np.asarray(fused, dtype=np.float32).reshape(6),
                float(np.clip(score, 0.0, 0.95)),
                info,
            )
        except Exception as e:
            logger.warning(f"[MonocularDirectTracker] track_groupoid failed: {e}")
            try:
                xi6, score = self.track(img_a, img_b, scale_prior)
            except Exception:  # pragma: no cover - defensive
                xi6, score = np.zeros(6, dtype=np.float32), 0.0
            xi6 = np.asarray(xi6, dtype=np.float32).reshape(-1)
            if xi6.shape[0] != 6 or not np.all(np.isfinite(xi6)):
                xi6 = np.zeros(6, dtype=np.float32)
            info["per_object"] = []
            info["n_objects"] = 0
            return xi6, float(np.clip(score, 0.0, 0.95)), info

    def apply_soft_equivariance(self, xi, alpha: float = 0.5) -> np.ndarray:
        """Blend the strict equivariant increment with the last raw tracker one.

        ``xi_soft = (1 - alpha) * raw + alpha * xi`` with ``raw`` the last
        non-equivariant (dense PyTorch / ORB-PnP fallback) estimate stored by
        this tracker.  ``alpha`` is clipped to ``[0, 1]``: ``1`` returns ``xi``
        unchanged, ``0`` returns the raw estimate.  When no raw estimate exists
        the blend is deterministic (zeros are used as the raw estimate).
        """
        try:
            equivariant = np.asarray(xi, dtype=np.float32).reshape(-1)
        except Exception:  # pragma: no cover - defensive
            return np.asarray(xi)
        try:
            a = float(np.clip(float(alpha), 0.0, 1.0))
            raw = getattr(self, "last_raw_estimate", None)
            if raw is None:
                raw = np.zeros_like(equivariant)
            else:
                raw = np.asarray(raw, dtype=np.float32).reshape(-1)
                if raw.shape != equivariant.shape or not np.all(np.isfinite(raw)):
                    raw = np.zeros_like(equivariant)
            if a >= 1.0:
                return equivariant.copy()
            if a <= 0.0:
                return raw.copy()
            if _real_geometry is not None and hasattr(
                _real_geometry, "soft_equivariance_blend"
            ):
                blended = _real_geometry.soft_equivariance_blend(raw, equivariant, a)
            else:  # pragma: no cover - only without the real-geometry module
                blended = (1.0 - a) * raw + a * equivariant
            blended = np.asarray(blended, dtype=np.float32).reshape(-1)
            if blended.shape != equivariant.shape or not np.all(np.isfinite(blended)):
                return equivariant.copy()
            return blended
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"[MonocularDirectTracker] apply_soft_equivariance failed: {e}")
            return np.asarray(xi, dtype=np.float32)

class YOLOClassifier:
    def __init__(self, config: LepauteConfig, model_name: str = "yolov8n.pt"):
        self.config = config
        self.device = torch.device(config.device)
        logger.info(f"[YOLOClassifier] Loading YOLO model ({model_name}) on device: {self.device}")

        with mps_safe(self.device):
            self.model = YOLO(model_name)
        self.labels = config.object_names

    def predict(self, img: np.ndarray) -> Tuple[str, float]:
        logger.debug(f"[YOLOClassifier] Running YOLO inference on image shape: {img.shape}")
        try:
            with mps_safe(self.device):
                results = self.model(img, verbose=False, device=self.device)

            if results and len(results) > 0:
                res = results[0]

                if hasattr(res, 'probs') and res.probs is not None:
                    probs = res.probs
                    best_idx = torch.argmax(probs.data).item()
                    conf = probs.data[best_idx].item()
                    cls_id = int(probs.top1) if hasattr(probs, 'top1') else best_idx

                    model_names = self.model.names
                    detected_name = model_names.get(cls_id, "background")
                    return detected_name, conf

                elif hasattr(res, 'boxes') and res.boxes is not None and len(res.boxes) > 0:
                    boxes = res.boxes
                    confidences = boxes.conf
                    best_idx = torch.argmax(confidences).item()
                    conf = confidences[best_idx].item()
                    cls_id = int(boxes.cls[best_idx].item())

                    model_names = self.model.names
                    detected_name = model_names.get(cls_id, "background")
                    return detected_name, conf

            fallback_label = "background" if "background" in self.config.object_names else (self.config.object_names[0] if self.config.object_names else "unknown")
            return fallback_label, 0.0

        except Exception as e:
            logger.error(f"[YOLOClassifier] YOLO inference failed: {e}. Operating in safety fallback mode.")
            fallback_label = "background" if "background" in self.config.object_names else (self.config.object_names[0] if self.config.object_names else "unknown")
            return fallback_label, 0.0

class ManifoldKinematicForecaster:
    """Constant-twist SE(3) x log-scale motion forecaster.

    every internal pose propagation is routed through
    :func:`real_geometry.flow_propagate` (the flow ``T0 * exp(twist * dt)`` of
    the left-invariant twist).  That is mathematically identical to the
    ``se3_exp_map(twist * dt)`` path, so all pre-existing behaviour/tests are
    preserved, while the class additionally exposes an explicit
    flow-equivariant API: :meth:`predict_flow`, :meth:`propagate` and
    :meth:`flow_equivariance_residual`.
    """

    def __init__(self, process_noise_pose: float = 1e-3, process_noise_scale: float = 1e-4):
        self.lock = threading.Lock()

        self.current_pose = np.eye(4)
        self.twist_velocity = np.zeros(6)
        self.log_scale = 0.0
        self.log_scale_velocity = 0.0

        self.last_timestamp = None
        self.q_pose = process_noise_pose
        self.q_scale = process_noise_scale

        # Last propagated (twist, dt): used by flow_equivariance_residual.
        self._last_twist = None
        self._last_dt = None

    # -- flow-equivariance helpers --------------------------------------
    @staticmethod
    def _se3_exp_np(xi_np) -> np.ndarray:
        """NumPy SE(3) exponential through the shared geometry kernel."""
        t = torch.from_numpy(np.asarray(xi_np, dtype=np.float32).reshape(1, 6))
        with torch.no_grad():
            T = se3_exp_map(t)
        return T.squeeze(0).cpu().numpy().astype(np.float64)

    def _flow_step(self, twist, dt: float) -> np.ndarray:
        """One flow step ``exp(twist * dt)`` via real_geometry.flow_propagate.

        Also remembers ``(twist, dt)`` so :meth:`flow_equivariance_residual`
        can check the equivariance of the last propagated motion.
        """
        tw = np.asarray(twist, dtype=np.float64).reshape(6)
        dtv = float(dt)
        step = None
        try:
            if _real_geometry is not None and hasattr(_real_geometry, "flow_propagate"):
                T0 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
                tw_t = torch.from_numpy(tw.astype(np.float32)).reshape(1, 6)
                with torch.no_grad():
                    out = _real_geometry.flow_propagate(T0, tw_t, dtv, native=False)
                step = out.squeeze(0).cpu().numpy().astype(np.float64)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"[ManifoldKinematicForecaster] flow_propagate fallback: {e}")
            step = None
        if step is None or not np.all(np.isfinite(step)):
            step = self._se3_exp_np(tw * dtv)
        self._last_twist = tw.copy()
        self._last_dt = dtv
        return step

    def predict_flow(self, timestamp: float) -> Tuple[np.ndarray, float]:
        """Explicit flow-equivariant prediction (same contract as ``predict``).

        ``pose(t + dt) = pose(t) * exp(twist * dt)`` evaluated through the
        left-invariant flow in :func:`real_geometry.flow_propagate`.
        """
        with self.lock:
            if self.last_timestamp is None:
                self.last_timestamp = timestamp
                return self.current_pose.copy(), float(np.exp(self.log_scale))

            dt = timestamp - self.last_timestamp
            if dt <= 0:
                return self.current_pose.copy(), float(np.exp(self.log_scale))

            step = self._flow_step(self.twist_velocity, dt)
            predicted_pose = self.current_pose @ step
            predicted_log_scale = float(
                np.clip(self.log_scale + self.log_scale_velocity * dt, -5.0, 5.0)
            )
            return predicted_pose, float(np.exp(predicted_log_scale))

    def propagate(self, twist, dt: float = 1.0 / 30.0) -> np.ndarray:
        """Propagate the current pose by a constant twist flow for ``dt`` s."""
        dtv = 1.0 / 30.0 if dt is None else float(dt)
        if not np.isfinite(dtv) or dtv < 0.0:
            dtv = 1.0 / 30.0
        with self.lock:
            step = self._flow_step(np.asarray(twist, dtype=np.float64).reshape(6), dtv)
            return self.current_pose @ step

    def flow_equivariance_residual(self, g=None, twist=None, dt=None) -> float:
        """Flow-equivariance residual of the last propagated twist.

        Returns ``|| g * flow(T0, xi, dt) - flow(g * T0, xi, dt) ||_F`` for the
        body-frame flow (exactly invariant, so ~0 up to float32 round-off).
        ``g`` defaults to identity, ``twist``/``dt`` to the stored last values.
        Returns ``0.0`` when no motion has been propagated yet.
        """
        try:
            tw = twist if twist is not None else self._last_twist
            if tw is None:
                return 0.0
            tw = np.asarray(tw, dtype=np.float64).reshape(6)
            if not np.all(np.isfinite(tw)):
                return 0.0
            dtv = dt if dt is not None else self._last_dt
            dtv = float(dtv) if dtv is not None else 1.0 / 30.0
            if not np.isfinite(dtv) or dtv < 0.0:
                dtv = 1.0 / 30.0
            if g is None:
                G = np.eye(4, dtype=np.float64)
            else:
                G = np.asarray(g, dtype=np.float64)
                if G.shape != (4, 4) or not np.all(np.isfinite(G)):
                    return 0.0
            if _real_geometry is None or not hasattr(
                _real_geometry, "flow_equivariance_residual"
            ):
                return 0.0
            T0 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                residual = _real_geometry.flow_equivariance_residual(
                    T0,
                    torch.from_numpy(G.astype(np.float32)).unsqueeze(0),
                    torch.from_numpy(tw.astype(np.float32)).reshape(1, 6),
                    dtv,
                    transport="body",
                    native=False,
                )
            values = np.abs(residual.detach().cpu().numpy()).reshape(-1)
            return float(values.max()) if values.size else 0.0
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"[ManifoldKinematicForecaster] flow residual failed: {e}")
            return 0.0

    # -- legacy API (unchanged contract) --------------------------
    def predict(self, timestamp: float) -> Tuple[np.ndarray, float]:
        with self.lock:
            if self.last_timestamp is None:
                self.last_timestamp = timestamp
                return self.current_pose.copy(), float(np.exp(self.log_scale))

            dt = timestamp - self.last_timestamp
            if dt <= 0:
                return self.current_pose.copy(), float(np.exp(self.log_scale))

            # flow_propagate(identity, twist, dt) == se3_exp_map(twist*dt).
            delta_pose = self._flow_step(self.twist_velocity, dt)
            predicted_pose = self.current_pose @ delta_pose

            predicted_log_scale = np.clip(self.log_scale + self.log_scale_velocity * dt, -5.0, 5.0)
            predicted_scale = float(np.exp(predicted_log_scale))

            return predicted_pose, predicted_scale

    def update_state(self, measured_pose: np.ndarray, delta_xi: np.ndarray, delta_scale: float, timestamp: float, weight: float = 0.7):
        with self.lock:
            if not hasattr(self, 'state_history'):
                self.state_history = []

            if self.last_timestamp is None:
                self.current_pose = measured_pose
                self.log_scale = float(np.clip(np.log(max(delta_scale, 1e-4)), -5.0, 5.0))
                self.last_timestamp = timestamp
                self._last_twist = np.asarray(delta_xi, dtype=np.float64).reshape(6).copy()
                self._last_dt = 1e-3
                return

            dt = timestamp - self.last_timestamp
            if dt <= 0:
                dt = 1e-3

            self.state_history.append({'dt': dt, 'delta_xi': delta_xi})
            if len(self.state_history) > 10:
                self.state_history.pop(0)

            adaptive_weight = weight
            if len(self.state_history) >= 3:
                recent_vels = np.stack([h['delta_xi'] / max(h['dt'], 1e-4) for h in self.state_history])
                var_vel = np.var(recent_vels, axis=0)
                mean_var = float(np.mean(var_vel))
                adaptive_weight = float(np.clip(weight / (1.0 + mean_var), 0.1, 0.9))

            with torch.no_grad():
                # both updates are left-invariant flow steps.
                refined_measurement = measured_pose @ self._flow_step(delta_xi, 1.0)

                pose_error_matrix = np.linalg.inv(self.current_pose) @ refined_measurement
                pose_err_t = torch.from_numpy(pose_error_matrix).unsqueeze(0).float()
                error_twist = se3_log_map(pose_err_t).squeeze(0).cpu().numpy()

                if np.linalg.norm(error_twist) > 5.0:
                    self.current_pose = refined_measurement
                    self.twist_velocity = error_twist / dt
                else:
                    self.current_pose = self.current_pose @ self._flow_step(
                        adaptive_weight * error_twist, 1.0
                    )
                    self.twist_velocity = (1.0 - adaptive_weight) * self.twist_velocity + adaptive_weight * (error_twist / dt)

            measured_log_scale = self.log_scale + np.log(max(delta_scale, 1e-4))
            log_scale_error = float(np.clip(measured_log_scale - self.log_scale, -1.0, 1.0))

            self.log_scale = float(np.clip(self.log_scale + adaptive_weight * log_scale_error, -5.0, 5.0))
            new_scale_vel = log_scale_error / dt
            self.log_scale_velocity = (1.0 - adaptive_weight) * self.log_scale_velocity + adaptive_weight * new_scale_vel

            self.last_timestamp = timestamp

    def get_scale(self) -> float:
        with self.lock:
            return float(np.exp(self.log_scale))
