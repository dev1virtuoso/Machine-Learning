"""Turn L.E.P.A.U.T.E. pose increments into visible geometry.

The tracker itself is the project's real :class:`MonocularDirectTracker` (the
native C Levenberg–Marquardt solver when the core library is built).  This
module adds an observation layer on top:

* ORB descriptors matched between the current keyframe and the live frame;
* a geometric inlier test using the pose L.E.P.A.U.T.E. just estimated;
* two-view triangulation of accepted matches into a sparse world-frame cloud.

No synthetic matches, fake depths, or pre-recorded output are used: every line
and point in the dashboard comes from the two input frames and the estimated
SE(3) motion.  L.E.P.A.U.T.E. is a monocular *tracker*, so its trajectory and
depth are relative (up to the supplied metric prior) and can drift over time.
"""

from __future__ import annotations

import math
import sys
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

_MAIN_DIR = Path(__file__).resolve().parents[1] / "main"
if str(_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIN_DIR))

from geometry import se3_exp_map  # noqa: E402
from pipeline_and_config import LepauteConfig  # noqa: E402
from vision_tracking import MonocularDirectTracker  # noqa: E402

from .theme import depth_color  # noqa: E402


@dataclass(frozen=True)
class MatchLine:
    """One keyframe→live-frame correspondence (pixels in tracker space)."""

    key: Tuple[float, float]
    current: Tuple[float, float]
    inlier: bool
    color: Tuple[int, int, int]
    depth: float = float("nan")
    error: float = float("nan")
    parallax: float = float("nan")
    xyz: Optional[Tuple[float, float, float]] = None


@dataclass(frozen=True)
class Landmark:
    """A sparse world-frame point triangulated from a verified match."""

    xyz: Tuple[float, float, float]
    color: Tuple[int, int, int]
    depth: float
    last_seen: int


@dataclass
class Snapshot:
    """Everything the dashboard needs for one rendered frame."""

    frame_index: int
    keyframe_index: int
    keyframe_bgr: np.ndarray
    current_bgr: np.ndarray
    status: str  # ACQUIRING | TRACKING | LOST | REACQUIRING
    aligned: bool
    score: float
    xi: np.ndarray
    camera_pose: np.ndarray  # T_world_camera, camera coords: +X right, +Y down, +Z forward
    motion_xyz: Tuple[float, float, float]
    motion_rpy_deg: Tuple[float, float, float]
    lines: List[MatchLine]
    inliers: int
    total_matches: int
    landmarks: List[Landmark]
    path: List[Tuple[float, float, float]]
    history: List[Tuple[float, float, int]]
    depth_lo: float
    depth_hi: float
    median_depth: float
    path_length: float
    fps: float
    elapsed: float
    accepted_frames: int


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """SE(3) exponential using the project's shared geometry kernel."""
    tensor = torch.from_numpy(np.asarray(xi, dtype=np.float32).reshape(1, 6))
    with torch.no_grad():
        return se3_exp_map(tensor).squeeze(0).cpu().numpy().astype(np.float64)


def _invert_rigid(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def _rotation_vector_deg(R: np.ndarray) -> Tuple[float, float, float]:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return tuple(float(v) for v in np.degrees(rvec.reshape(3)))


class LiveGeometry:
    """Realtime observation layer around ``MonocularDirectTracker``."""

    def __init__(
        self,
        width: int = 360,
        height: int = 270,
        *,
        fx: Optional[float] = None,
        scale_prior: float = 2.0,
        device: str = "cpu",
        max_features: int = 800,
        max_matches: int = 140,
        min_score: float = 0.045,
        keyframe_interval: int = 36,
        max_landmarks: int = 2400,
        pyramid_levels: int = 2,
        gn_max_iter: int = 10,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx if fx is not None else 0.78 * self.width)
        self.fy = self.fx
        self.cx = (self.width - 1) / 2.0
        self.cy = (self.height - 1) / 2.0
        self.scale_prior = float(scale_prior)
        self.device = device
        self.max_features = int(max_features)
        self.max_matches = int(max_matches)
        self.min_score = float(min_score)
        self.keyframe_interval = int(keyframe_interval)
        self.max_landmarks = int(max_landmarks)

        cfg = LepauteConfig()
        cfg.device = device
        cfg.orig_w = self.width
        cfg.orig_h = self.height
        cfg.fx = self.fx
        cfg.fy = self.fy
        cfg.cx = self.cx
        cfg.cy = self.cy
        cfg.pyramid_levels = int(pyramid_levels)
        cfg.gn_max_iter = int(gn_max_iter)

        self.config = cfg
        self.tracker = MonocularDirectTracker(cfg)
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.orb = cv2.ORB_create(
            nfeatures=self.max_features,
            scaleFactor=1.2,
            nlevels=7,
            edgeThreshold=17,
            patchSize=31,
            fastThreshold=10,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget the path, map and anchor, but keep the loaded tracker."""
        self.pose = np.eye(4, dtype=np.float64)
        self._initialized = False
        self.frame_count = 0
        self.accepted_frames = 0
        self.keyframe_index = 0
        self.keyframe_bgr: Optional[np.ndarray] = None
        self.keyframe_gray: Optional[np.ndarray] = None
        self.keyframe_features = (None, None)
        self.keyframe_pose = np.eye(4, dtype=np.float64)
        self.prev_bgr: Optional[np.ndarray] = None
        self.prev_pose = np.eye(4, dtype=np.float64)
        self.since_keyframe = 0
        self.lost_count = 0

        self.path: Deque[Tuple[float, float, float]] = deque(maxlen=1800)
        self.landmarks: "OrderedDict[Tuple[int, int, int], Landmark]" = OrderedDict()
        self.history: Deque[Tuple[float, float, int]] = deque(maxlen=180)
        self._depth_lo = 0.6
        self._depth_hi = 8.0
        self._start_time: Optional[float] = None
        self._last_time: Optional[float] = None
        self._fps = 0.0
        self._last_xi = np.zeros(6, dtype=np.float32)
        self._last_motion_xyz = (0.0, 0.0, 0.0)
        self._last_motion_rpy = (0.0, 0.0, 0.0)
        self._last_status = "ACQUIRING"
        self._last_score = 0.0
        self._last_lines: List[MatchLine] = []
        self._last_inliers = 0
        self._last_total = 0

    def _anchor(self, frame_bgr: np.ndarray, gray: np.ndarray) -> None:
        """Make ``frame_bgr`` the new keyframe without moving the camera."""
        self.keyframe_bgr = frame_bgr.copy()
        self.keyframe_gray = gray.copy()
        self.keyframe_features = self.orb.detectAndCompute(gray, None)
        self.keyframe_pose = self.pose.copy()
        self.keyframe_index = self.frame_count
        self.prev_bgr = frame_bgr.copy()
        self.prev_pose = self.pose.copy()
        self.since_keyframe = 0

    # -------------------------------------------------------------- observation
    def _descriptor_matches(self, frame_gray: np.ndarray):
        kp_k, des_k = self.keyframe_features
        kp_c, des_c = self.orb.detectAndCompute(frame_gray, None)
        if des_k is None or des_c is None or len(kp_k) < 8 or len(kp_c) < 8:
            return kp_c, des_c, []

        pairs = self.matcher.knnMatch(des_k, des_c, k=2)
        good = []
        for pair in pairs:
            if len(pair) < 2:
                continue
            m, n = pair
            # Lowe's ratio test keeps ambiguous descriptors out of the drawing;
            # the pose test below is what decides which are geometric inliers.
            if m.distance < 0.78 * n.distance:
                good.append(m)
        good.sort(key=lambda m: m.distance)
        return kp_c, des_c, good[: self.max_matches]

    def _project(self, pose: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world points with a camera-to-world pose.

        Returns pixel coordinates, camera-space depths, and homogeneous clip
        coordinates.  Points behind the camera are kept but should be filtered
        by the caller using the depth sign.
        """
        R = pose[:3, :3]
        t = pose[:3, 3]
        cam = (points - t) @ R  # = R^T (points - t), row-vector form
        z = cam[:, 2]
        safe_z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        uvw = np.column_stack((cam[:, 0], cam[:, 1], safe_z))
        pix = (uvw @ self.K.T)[:, :2] / uvw[:, 2:3]
        return pix, z, uvw

    def _triangulate(
        self,
        matches: Sequence[cv2.DMatch],
        kp_k,
        kp_c,
        pose_now: np.ndarray,
    ) -> List[MatchLine]:
        if not matches:
            return []

        pts1 = np.float32([kp_k[m.queryIdx].pt for m in matches]).reshape(-1, 2)
        pts2 = np.float32([kp_c[m.trainIdx].pt for m in matches]).reshape(-1, 2)

        T_kf_cw = _invert_rigid(self.keyframe_pose)
        T_now_cw = _invert_rigid(pose_now)
        P1 = self.K @ T_kf_cw[:3, :]
        P2 = self.K @ T_now_cw[:3, :]

        homogeneous = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T).T
        homogeneous = np.asarray(homogeneous, dtype=np.float64)
        w = homogeneous[:, 3]
        valid_h = np.abs(w) > 1e-9
        world = np.zeros((len(matches), 3), dtype=np.float64)
        world[valid_h] = homogeneous[valid_h, :3] / w[valid_h, None]

        proj1, depth1, _ = self._project(self.keyframe_pose, world)
        proj2, depth2, _ = self._project(pose_now, world)
        err1 = np.linalg.norm(proj1 - pts1, axis=1)
        err2 = np.linalg.norm(proj2 - pts2, axis=1)
        error = err1 + err2

        # Parallax in the keyframe is the other half of a trustworthy
        # triangulation: a point with a tiny baseline would otherwise get an
        # arbitrary depth even if its reprojection error happened to be small.
        rays1 = world - self.keyframe_pose[:3, 3]
        rays2 = world - pose_now[:3, 3]
        n1 = np.linalg.norm(rays1, axis=1)
        n2 = np.linalg.norm(rays2, axis=1)
        cosang = np.sum(rays1 * rays2, axis=1) / np.maximum(n1 * n2, 1e-9)
        parallax = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

        finite = np.all(np.isfinite(world), axis=1) & valid_h
        good = (
            finite
            & (depth1 > 0.12)
            & (depth2 > 0.12)
            & (depth1 < 25.0)
            & (depth2 < 25.0)
            & (error < 2.4)
            & (parallax > 0.08)
        )

        depths = (depth1 + depth2) * 0.5
        lines: List[MatchLine] = []
        for i, m in enumerate(matches):
            p1 = kp_k[m.queryIdx].pt
            p2 = kp_c[m.trainIdx].pt
            if good[i]:
                d = float(depths[i])
                color = depth_color(self._depth_norm(d))
                lines.append(
                    MatchLine(
                        key=(float(p1[0]), float(p1[1])),
                        current=(float(p2[0]), float(p2[1])),
                        inlier=True,
                        color=color,
                        depth=d,
                        error=float(error[i]),
                        parallax=float(parallax[i]),
                        xyz=tuple(float(v) for v in world[i]),
                    )
                )
            else:
                lines.append(
                    MatchLine(
                        key=(float(p1[0]), float(p1[1])),
                        current=(float(p2[0]), float(p2[1])),
                        inlier=False,
                        color=(91, 108, 132),
                        depth=float(depths[i]) if finite[i] else float("nan"),
                        error=float(error[i]) if finite[i] else float("nan"),
                        parallax=float(parallax[i]) if finite[i] else float("nan"),
                    )
                )
        return lines

    def _depth_norm(self, depth: float) -> float:
        return float(np.clip((depth - self._depth_lo) / max(self._depth_hi - self._depth_lo, 1e-6), 0.0, 1.0))

    def _remember_landmarks(self, lines: Sequence[MatchLine]) -> None:
        added = 0
        for line in lines:
            # Plotting only needs a ray intersection, but a landmark deserves
            # a sturdier baseline: below ~0.45 degrees the depth is dominated
            # by pixel noise, so keep those lines out of the persistent cloud.
            if not line.inlier or line.xyz is None or not math.isfinite(line.parallax) or line.parallax < 0.45:
                continue
            if added >= 80:
                break
            x, y, z = line.xyz
            cell = (int(round(x / 0.06)), int(round(y / 0.06)), int(round(z / 0.06)))
            self.landmarks[cell] = Landmark(
                xyz=line.xyz,
                color=line.color,
                depth=float(line.depth),
                last_seen=self.frame_count,
            )
            self.landmarks.move_to_end(cell)
            added += 1
        while len(self.landmarks) > self.max_landmarks:
            self.landmarks.popitem(last=False)

    # -------------------------------------------------------------------- entry
    def update(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> Snapshot:
        """Consume one live BGR frame and return a render-ready snapshot."""
        timestamp = time.monotonic() if timestamp is None else float(timestamp)
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("LiveGeometry.update received an empty frame")
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        frame_bgr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self._start_time is None:
            self._start_time = timestamp
        else:
            dt = timestamp - self._last_time if self._last_time is not None else 0.0
            if dt > 1e-5:
                inst = 1.0 / dt
                self._fps = inst if self._fps <= 0.0 else 0.9 * self._fps + 0.1 * inst
        self._last_time = timestamp

        if not self._initialized:
            self._initialized = True
            self.frame_count = 0
            self._anchor(frame_bgr, gray)
            self.path.append(tuple(float(v) for v in self.pose[:3, 3]))
            self.history.append((0.0, 0.0, 0))
            self._last_status = "ACQUIRING"
            return self._snapshot(frame_bgr, [], 0, 0)

        self.frame_count += 1
        prev_rgb = cv2.cvtColor(self.prev_bgr, cv2.COLOR_BGR2RGB)
        cur_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        xi, score = self.tracker.track(prev_rgb, cur_rgb, scale_prior=self.scale_prior)
        xi = np.asarray(xi, dtype=np.float32).reshape(6)
        score = float(score)

        aligned = bool(score >= self.min_score and np.all(np.isfinite(xi)))
        pose_before = self.pose.copy()
        status = self._last_status
        motion_xyz = (0.0, 0.0, 0.0)
        motion_rpy = (0.0, 0.0, 0.0)
        if aligned:
            T_c2p = se3_exp(xi)
            pose_now = self.pose @ _invert_rigid(T_c2p)
            # Motion expressed in the previous camera frame (the intuitive
            # "which way did the camera move?" readout).
            delta = _invert_rigid(pose_before) @ pose_now
            motion_xyz = tuple(float(v) for v in delta[:3, 3])
            motion_rpy = _rotation_vector_deg(delta[:3, :3])
            self.lost_count = 0
            self.accepted_frames += 1
            status = "TRACKING"
        else:
            self.lost_count += 1
            pose_now = self.pose.copy()
            status = "LOST" if self.lost_count < 6 else "REACQUIRING"

        # Match always against the last good keyframe so the view has a healthy
        # baseline.  Verify every correspondence with the pose estimate above.
        kp_c, _, matches = self._descriptor_matches(gray)
        kp_k, _ = self.keyframe_features
        lines = self._triangulate(matches, kp_k, kp_c, pose_now) if aligned else [
            MatchLine(
                key=tuple(float(v) for v in kp_k[m.queryIdx].pt),
                current=tuple(float(v) for v in kp_c[m.trainIdx].pt),
                inlier=False,
                color=(91, 108, 132),
            )
            for m in matches
        ]
        inliers = sum(1 for line in lines if line.inlier)
        total = len(lines)

        if aligned and inliers >= 4:
            stable = [line for line in lines if line.inlier and math.isfinite(line.parallax) and line.parallax >= 0.35]
            if len(stable) >= 4:
                depths = np.array([line.depth for line in stable], dtype=np.float64)
                lo = max(0.15, float(np.percentile(depths, 10)))
                hi = max(lo + 0.5, float(np.percentile(depths, 90)))
                self._depth_lo = 0.90 * self._depth_lo + 0.10 * lo
                self._depth_hi = 0.90 * self._depth_hi + 0.10 * hi
                if self._depth_hi <= self._depth_lo + 0.25:
                    self._depth_hi = self._depth_lo + 0.5
            self._remember_landmarks(lines)

        self.pose = pose_now
        self.path.append(tuple(float(v) for v in pose_now[:3, 3]))
        ratio = inliers / total if total else 0.0
        self.history.append((score, ratio, inliers))

        self._last_xi = xi.copy()
        self._last_motion_xyz = motion_xyz
        self._last_motion_rpy = motion_rpy
        self._last_status = status
        self._last_score = score
        self._last_lines = lines
        self._last_inliers = inliers
        self._last_total = total

        snapshot = self._snapshot(frame_bgr, lines, inliers, total, score=score, xi=xi,
                                  motion_xyz=motion_xyz, motion_rpy=motion_rpy,
                                  status=status, aligned=aligned)

        # Advance the running anchor.  A fresh keyframe is chosen periodically,
        # after enough translation, or when too few observations still fit.
        moved = float(np.linalg.norm(pose_now[:3, 3] - self.keyframe_pose[:3, 3]))
        should_refresh = (
            aligned
            and (
                self.since_keyframe >= self.keyframe_interval
                or moved > 0.28
                or (
                    self.since_keyframe >= 12
                    and total > 0
                    and inliers < max(8, int(0.18 * total))
                )
            )
        )
        if self.lost_count >= 6:
            # Do not drag the keyframe while lost; start a clean anchor at the
            # current frame, retaining the last known camera pose and cloud.
            self._anchor(frame_bgr, gray)
            status = "REACQUIRING"
        elif should_refresh:
            self._anchor(frame_bgr, gray)
        else:
            self.prev_bgr = frame_bgr.copy()
            self.prev_pose = pose_now.copy()
            self.since_keyframe += 1
        return snapshot

    def _snapshot(
        self,
        current_bgr: np.ndarray,
        lines: List[MatchLine],
        inliers: int,
        total: int,
        *,
        score: Optional[float] = None,
        xi: Optional[np.ndarray] = None,
        motion_xyz: Optional[Tuple[float, float, float]] = None,
        motion_rpy: Optional[Tuple[float, float, float]] = None,
        status: Optional[str] = None,
        aligned: Optional[bool] = None,
    ) -> Snapshot:
        depths = [line.depth for line in lines if line.inlier and math.isfinite(line.depth)]
        median_depth = float(np.median(depths)) if depths else 0.0
        path = list(self.path)
        path_length = 0.0
        for i in range(1, len(path)):
            path_length += float(np.linalg.norm(np.asarray(path[i]) - np.asarray(path[i - 1])))
        return Snapshot(
            frame_index=self.frame_count,
            keyframe_index=self.keyframe_index,
            keyframe_bgr=self.keyframe_bgr.copy() if self.keyframe_bgr is not None else current_bgr.copy(),
            current_bgr=current_bgr.copy(),
            status=status if status is not None else self._last_status,
            aligned=bool(aligned) if aligned is not None else self._last_status == "TRACKING",
            score=float(self._last_score if score is None else score),
            xi=(self._last_xi.copy() if xi is None else np.asarray(xi, dtype=np.float32).copy()),
            camera_pose=self.pose.copy(),
            motion_xyz=motion_xyz if motion_xyz is not None else self._last_motion_xyz,
            motion_rpy_deg=motion_rpy if motion_rpy is not None else self._last_motion_rpy,
            lines=list(lines),
            inliers=int(inliers),
            total_matches=int(total),
            landmarks=list(self.landmarks.values()),
            path=path,
            history=list(self.history),
            depth_lo=float(self._depth_lo),
            depth_hi=float(self._depth_hi),
            median_depth=median_depth,
            path_length=path_length,
            fps=float(self._fps),
            elapsed=float((self._last_time or 0.0) - (self._start_time or 0.0)),
            accepted_frames=self.accepted_frames,
        )
