import os
import csv
import time
import logging
import threading
import queue
from collections import deque
from typing import Dict, List, Tuple, Any, Optional

import cv2
import numpy as np
import torch

from geometry import (
    skew_symmetric, se3_exp_map, se3_log_map, compose_poses,
)
from vision_tracking import (
    MonocularDirectTracker, YOLOClassifier, ManifoldKinematicForecaster,
)
from models import (
    SE3ResidualRefiner, MonocularSE3Warping, SE3CrossAttentionBlock,
)
from globals import logger, mps_safe
from pipeline_and_config import (
    LepauteConfig, DisplayMode, PerformanceMode, EquivariantDataset, SequenceDataCollector, train_sequence_loop, load_data, CameraIOStream
)

import argparse
import sys
import signal
import contextlib
import multiprocessing as mp

logger = logging.getLogger("LEPAUTE.Pipeline")

# Maximum number of frames an asynchronous refinement result may lag behind
# the current frame and still be considered "fresh" enough to apply. Results
# older than this are treated as stale and the tracker increment is used as-is.
ASYNC_MAX_LAG = 2

# Fusion-mode colours used to mark the current position on the trajectory map.
MODE_COLORS = {
    "Refined": (0, 255, 0),    # green
    "Tracker": (255, 255, 0),  # cyan
    "Recovery": (0, 0, 255),   # red
}


def fit_trajectory_view(pts, map_size, margin, origin=None, scale=0.0):
    """Compute a stable world->screen transform for the trajectory map.

    The transform is *fixed* across frames (origin never moves, ``scale`` only
    grows) and uses one equal scale for both X and Z, so history never jumps or
    gets re-scaled frame-to-frame and the aspect ratio is preserved.

    Returns ``(origin, scale, screen_pts)`` where ``screen_pts`` are integer
    pixel coordinates and ``origin``/``scale`` are updated state to feed back in.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if origin is None:
        origin = pts[0].copy() if len(pts) else np.zeros(2, dtype=np.float64)

    half = (map_size - 2.0 * margin) / 2.0
    if half <= 0.0:
        half = 1.0

    screen = np.zeros((0, 2), dtype=np.int32)
    if len(pts) > 0:
        rel = pts - origin
        needed = float(np.max(np.abs(rel))) / half
        if needed <= 0.0:
            # No measurable extent yet (e.g. a single point): keep a tiny,
            # non-degenerate floor so the transform stays invertible. The scale
            # is otherwise driven by the actual data extent and only grows.
            scale = max(scale, 1e-6)
        else:
            scale = max(scale, needed)
        center = (map_size - 1) / 2.0
        screen = (rel / scale + center).astype(np.int32)

    return origin, scale, screen


def draw_trajectory_map(trajectory, map_size, origin, scale, mode):
    """Render the camera trajectory as a top-down X-Z map.

    ``trajectory`` is an iterable of (x, z) world translations. The view uses a
    fixed origin and monotonic scale (see :func:`fit_trajectory_view`), a light
    grid, axis labels, and colour-coded start/current markers.
    """
    margin = 12
    map_img = np.zeros((map_size, map_size, 3), dtype=np.uint8)

    # Grid.
    for g in range(margin, map_size - margin, (map_size - 2 * margin) // 4):
        cv2.line(map_img, (g, margin), (g, map_size - margin - 1), (30, 30, 30), 1)
        cv2.line(map_img, (margin, g), (map_size - margin - 1, g), (30, 30, 30), 1)

    pts = np.asarray(list(trajectory), dtype=np.float64)
    origin, scale, screen = fit_trajectory_view(pts, map_size, margin, origin, scale)

    if len(screen) > 0:
        for i in range(1, len(screen)):
            cv2.line(map_img, tuple(screen[i - 1]), tuple(screen[i]), (0, 255, 0), 1)
        # Start / origin marker.
        cv2.circle(map_img, tuple(screen[0]), 3, (255, 0, 0), -1)
        # Current position, colour-coded by fusion mode.
        color = MODE_COLORS.get(mode, (0, 0, 255))
        cv2.circle(map_img, tuple(screen[-1]), 5, color, -1)

    # Border, axis labels and a scale bar.
    cv2.rectangle(map_img, (0, 0), (map_size - 1, map_size - 1), (255, 255, 255), 1)
    cv2.putText(map_img, "X", (map_size - 14, map_size - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(map_img, "Z", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    bar_px = max(10, (map_size - 2 * margin) // 4)
    bar_m = scale * bar_px
    cv2.line(map_img, (map_size - margin - bar_px, margin - 4), (map_size - margin, margin - 4), (180, 180, 180), 2)
    cv2.putText(map_img, f"{bar_m:.2f}m", (map_size - margin - bar_px, margin - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

    return map_img, origin, scale


class GracefulShutdownHandler:
    def __init__(self):
        self.shutdown_requested = False
        self.sigint_count = 0
        try:
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)
        except ValueError:
            pass

    def _signal_handler(self, sig, frame):
        self.sigint_count += 1

        if self.sigint_count == 1:
            logger.info(f"[Shutdown] Received termination signal ({sig}). Initiating graceful shutdown sequence...")
            self.shutdown_requested = True
            raise KeyboardInterrupt

        elif self.sigint_count == 2:
            logger.warning("[Shutdown] Graceful shutdown already in progress. The process might be blocked inside a C++ extension (e.g., PyTorch Compilation). Press Ctrl+C again to force abort.")

        else:
            logger.critical("[Shutdown] Multiple termination signals received. Process is deadlocked. Hard aborting via os._exit(130).")
            os._exit(130)

class InferenceWorker:
    def __init__(self, config, model_path: str):
        self.config = config
        self.model_path = model_path

        self.ctx = mp.get_context('spawn')
        self.job_queue = self.ctx.Queue(maxsize=5)
        self.result_queue = self.ctx.Queue()

        self.running_event = self.ctx.Event()
        self.running_event.set()
        self.heartbeat_value = self.ctx.Value('d', time.time())
        self.drop_count = 0

        self.process = self.ctx.Process(
            target=self._run_process,
            args=(
                self.config,
                self.model_path,
                self.job_queue,
                self.result_queue,
                self.running_event,
                self.heartbeat_value
            ),
            daemon=True
        )

        self.history_buffer: Dict[int, Tuple[Tuple[str, float], np.ndarray, float, np.ndarray, float, np.ndarray]] = {}
        self.state_lock = threading.Lock()

    def start(self):
        self.process.start()

    def is_alive(self):
        return self.process.is_alive()

    def is_healthy(self, timeout_sec: float = 15.0) -> bool:
        if not self.is_alive():
            return False
        return (time.time() - self.heartbeat_value.value) < timeout_sec

    def enqueue_job(self, frame_id: int, img_ref: np.ndarray, img_cur: np.ndarray, tracker_xi_rel: np.ndarray):
        try:
            self.job_queue.put_nowait((frame_id, img_ref.copy(), img_cur.copy(), tracker_xi_rel.copy()))
        except queue.Full:
            self.drop_count += 1
            if self.drop_count % 10 == 0:
                logger.warning(f"[InferenceWorker] Job queue full. Silently dropped {self.drop_count} frames so far to maintain system real-time throughput.")

    def get_latest_resolved_state(self, current_time: float) -> Optional[Tuple[int, Tuple[str, float], np.ndarray, float, np.ndarray, np.ndarray]]:
        with self.state_lock:
            while not self.result_queue.empty():
                try:
                    res = self.result_queue.get_nowait()
                    frame_id, state = res
                    self.history_buffer[frame_id] = state
                except queue.Empty:
                    break

            current_keys = list(self.history_buffer.keys())
            for k in current_keys:
                if current_time - self.history_buffer[k][4] > 5.0:
                    del self.history_buffer[k]

            if not self.history_buffer:
                return None

            latest_resolved_id = max(self.history_buffer.keys())
            state = self.history_buffer.pop(latest_resolved_id)

            obsolete_keys = [k for k in list(self.history_buffer.keys()) if k <= latest_resolved_id]
            for k in obsolete_keys:
                self.history_buffer.pop(k, None)

            return latest_resolved_id, state[0], state[1], state[2], state[3], state[5]

    def stop(self):
            logger.info("[InferenceWorker] Stop command received. Halting background process...")
            self.running_event.clear()

            while not self.job_queue.empty():
                try:
                    self.job_queue.get_nowait()
                except queue.Empty:
                    break

            logger.info("[InferenceWorker] Waiting for process to cleanly join (timeout=2.0s)...")
            self.process.join(timeout=2.0)

            if self.process.is_alive():
                logger.warning("[InferenceWorker] Process join timed out. Force terminating zombie process...")
                self.process.terminate()
                self.process.join(timeout=1.0)

            logger.info("[InferenceWorker] Process successfully terminated.")

    @staticmethod
    def _run_process(config, model_path, job_queue, result_queue, running_event, heartbeat_value):

        import os, time, queue, torch
        from vision_tracking import YOLOClassifier
        from models import SE3ResidualRefiner
        from globals import logger, mps_safe

        device = torch.device(config.device)

        try:
            classifier = YOLOClassifier(config=config, model_name="yolov8n.pt")
            refiner = SE3ResidualRefiner(config=config, feature_dim=256, max_resolution=64).to(device)

            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                if 'model_state_dict' in checkpoint:
                    refiner.load_compiled_state_dict(checkpoint['model_state_dict'])
                else:
                    refiner.load_compiled_state_dict(checkpoint)
                logger.info(f"[InferenceWorker] Loaded trained SE(3) refiner weights from: {model_path}")
            else:
                logger.warning(f"[InferenceWorker] Model {model_path} not found, utilizing random init fallback.")

            # Structured equivariance-aware pruning before
            # serving, driven by the same config knob as training.  This only
            # rewrites the refiner's weights/parameters -- the queue payload
            # format below is untouched.
            prune_ratio = float(getattr(config, "equivariant_prune_ratio", 0.0) or 0.0)
            if prune_ratio > 0.0:
                try:
                    apply_fn = getattr(refiner, "apply_equivariant_pruning", None)
                    if callable(apply_fn):
                        prune_report = apply_fn(prune_ratio)
                    else:
                        import real_geometry
                        prune_report = real_geometry.structured_prune_equivariant(
                            refiner, prune_ratio
                        )
                    logger.info(
                        f"[InferenceWorker] Equivariant pruning (target ratio={prune_ratio:.3f}) "
                        f"applied: {prune_report}"
                    )
                except Exception as prune_err:
                    logger.warning(
                        f"[InferenceWorker] Equivariant pruning skipped: {prune_err}"
                    )

            report_fn = getattr(refiner, "real_geometry_report", None)
            if callable(report_fn):
                try:
                    logger.info(
                        f"[InferenceWorker] real_geometry_report: {report_fn()}"
                    )
                except Exception as report_err:  # pragma: no cover - defensive
                    logger.warning(
                        f"[InferenceWorker] real_geometry_report failed: {report_err}"
                    )

            refiner.eval()
        except Exception as e:
            logger.error(f"[InferenceWorker] CRITICAL: Initialization fault in worker process: {e}")
            return

        while running_event.is_set():
            heartbeat_value.value = time.time()

            try:
                task = job_queue.get(timeout=0.1)
                frame_id, img_ref, img_cur, tracker_xi_rel = task

                obj_name, conf = classifier.predict(img_cur)

                t_ref = torch.from_numpy(img_ref).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                t_cur = torch.from_numpy(img_cur).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                t_xi = torch.from_numpy(tracker_xi_rel).float().unsqueeze(0)

                with torch.no_grad():
                    with mps_safe(device):
                        t_ref = t_ref.to(device)
                        t_cur = t_cur.to(device)
                        t_xi = t_xi.to(device)

                        delta_xi, delta_scale, unc_pose, unc_scale = refiner(t_ref, t_cur, t_xi)

                        refined_xi_rel = delta_xi.squeeze(0).cpu().numpy()
                        delta_scale_val = delta_scale.squeeze(0).cpu().item()
                        uncertainty = unc_pose.squeeze(0).cpu().numpy()

                completion_time = time.time()

                try:
                    result_queue.put_nowait((
                        frame_id,
                        ((obj_name, conf), refined_xi_rel, delta_scale_val, uncertainty, completion_time, tracker_xi_rel)
                    ))
                except queue.Full:
                    pass

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"[InferenceWorker] Inference Subsystem Crash/Exception captured: {e}")
                continue

def init_components(config, display_mode, save_json, mock):
    shutdown_handler = GracefulShutdownHandler()

    min_frame_time = 0.0
    if config.performance_mode == PerformanceMode.LOW:
        config.pyramid_levels = max(1, config.pyramid_levels - 1)
        config.gn_max_iter = max(4, config.gn_max_iter // 2)
        min_frame_time = 0.066
    elif config.performance_mode == PerformanceMode.HIGH:
        config.pyramid_levels = config.pyramid_levels + 1
        config.gn_max_iter = int(config.gn_max_iter * 1.5)
        min_frame_time = 0.0

    stream = CameraIOStream(config=config, mock=mock)
    tracker = MonocularDirectTracker(config=config)
    collector = SequenceDataCollector(config=config)
    if save_json: collector.start()

    forecaster = ManifoldKinematicForecaster()

    model_path = "./checkpoints/best_model.pth"
    worker = InferenceWorker(config=config, model_path=model_path)
    worker.start()

    return shutdown_handler, min_frame_time, stream, tracker, collector, forecaster, worker

def process_frame(
    config, current_id, current_stamp, prev_rgb, frame_rgb,
    worker, tracker, forecaster, T_global,
    current_obj_name, latest_conf, latest_unc
):
    logger.debug(f"[Pipeline] Frame ID {current_id} routed to main thread. Evaluating asynchronous inference state...")

    async_state = worker.get_latest_resolved_state(current_stamp)
    if async_state is not None:
        async_frame_id, (obj_name, conf), refined_xi_rel, delta_scale_val, unc, _async_tracker_xi_rel = async_state
        current_obj_name = obj_name
        latest_conf = conf
        latest_unc = unc
        has_async = True
        logger.debug(f"[Pipeline] Async state resolved for Frame ID {async_frame_id} (current {current_id}): Target='{obj_name}' (Confidence: {conf:.2f}).")
    else:
        has_async = False
        async_frame_id = -1
        delta_scale_val = 1.0
        refined_xi_rel = np.zeros(6, dtype=np.float32)

    scale_prior = config.object_scales.get(current_obj_name, 1.0)
    logger.debug(f"[Pipeline] Dispatching Dense Direct Tracker for Frame ID {current_id} | Scale Prior: {scale_prior:.3f}m")

    # Optional Sim(3) tracking path.  The native Sim(3)
    # solver's scale direction is an exact gauge in the constant-depth
    # photometric model, so ``log_scale`` is recorded but the metric scale is
    # still driven by the object-size prior / learned head.
    sim3_log_scale = 0.0
    if bool(getattr(config, "enable_sim3_tracking", False)):
        tracker_xi_rel, sim3_log_scale, track_score = tracker.track_sim3(prev_rgb, frame_rgb, scale_prior)
        logger.debug(
            f"[Pipeline] Sim(3) Direct Tracker completed. Alignment Score: {track_score:.4f} "
            f"| log_scale (gauge-pinned): {sim3_log_scale:+.4f}"
        )
    else:
        tracker_xi_rel, track_score = tracker.track(prev_rgb, frame_rgb, scale_prior)
        logger.debug(f"[Pipeline] Direct Tracker completed. Alignment Score: {track_score:.4f}")

    if track_score > 0.1 and (current_id % 10 == 0 or track_score < 0.4):
        worker.enqueue_job(current_id, prev_rgb, frame_rgb, tracker_xi_rel)

    # Only trust the asynchronous refinement if its result is recent. Otherwise
    # the current frame's tracker increment is used, avoiding double-applying a
    # lagging frame's motion (which made the global trajectory jump around).
    async_fresh = has_async and (current_id - async_frame_id) <= ASYNC_MAX_LAG

    if async_fresh:
        with mps_safe(config.device):
            T_tracker = se3_exp_map(torch.from_numpy(tracker_xi_rel).float().unsqueeze(0).to(config.device))
            T_delta = se3_exp_map(torch.from_numpy(refined_xi_rel).float().unsqueeze(0).to(config.device))
            T_fused = compose_poses(T_tracker, T_delta)
            best_rel_xi = se3_log_map(T_fused).squeeze(0).cpu().numpy()

        mode = "Refined"
        applied_scale = max(scale_prior * delta_scale_val, 1e-4)
    elif track_score >= 0.05:
        best_rel_xi = tracker_xi_rel
        mode = "Tracker"
        applied_scale = scale_prior
    else:
        logger.warning(f"[Pipeline] Tracking alignment failed for Frame ID {current_id} (Score < 0.1). Engaging Manifold Kinematic Forecaster.")
        pred_pose, pred_scale = forecaster.predict(current_stamp)

        with mps_safe(config.device):
            T_curr_global = torch.from_numpy(pred_pose).float().to(config.device).unsqueeze(0)
            T_rel_mat = torch.inverse(T_global) @ T_curr_global
            t_log = se3_log_map(T_rel_mat)
            best_rel_xi = t_log.squeeze(0).cpu().numpy()

        mode = "Recovery"
        applied_scale = pred_scale

    # Tunable soft equivariance on the tracker/refined
    # increment only -- the recovery path is a pure motion-model prediction and
    # must not be blended against the tracker's raw estimate.
    if bool(getattr(config, "enable_real_geometry", True)) and mode != "Recovery":
        # Only blend when a genuine non-equivariant observation exists: the
        # tracker method's zero fallback is a *unit-level* behaviour for
        # deterministic testing, not something the serving path should apply
        # (it would silently halve every increment on the native C path).
        try:
            raw_est = getattr(tracker, "last_raw_estimate", None)
            has_raw = (
                raw_est is not None
                and np.all(np.isfinite(raw_est))
                and bool(np.any(np.abs(raw_est) > 0.0))
            )
            if has_raw:
                soft_alpha = float(getattr(config, "soft_equivariance_alpha", 0.5))
                best_rel_xi = tracker.apply_soft_equivariance(best_rel_xi, soft_alpha)
        except Exception as soft_err:  # pragma: no cover - defensive
            logger.warning(f"[Pipeline] apply_soft_equivariance skipped: {soft_err}")
    best_rel_xi = np.asarray(best_rel_xi, dtype=np.float32).reshape(-1)
    if best_rel_xi.shape[0] != 6 or not np.all(np.isfinite(best_rel_xi)):
        best_rel_xi = np.zeros(6, dtype=np.float32)

    logger.debug(f"[Pipeline] Fusing state (Fusion Mode: {mode}). Updating SE(3) global trajectory...")

    with mps_safe(config.device):
        t_rel_tensor = torch.from_numpy(best_rel_xi).float().unsqueeze(0).to(config.device)
        T_rel = se3_exp_map(t_rel_tensor)
        T_global_clone = T_global.clone()
        T_global = compose_poses(T_global_clone, T_rel)
        T_global_log = se3_log_map(T_global)

        xi_global = T_global_log.squeeze(0).cpu().numpy()
        T_global_cpu = T_global.squeeze(0).cpu().numpy()

    forecaster.update_state(T_global_cpu, best_rel_xi, applied_scale, current_stamp, weight=0.5)

    return (
        T_global, current_obj_name, latest_conf, latest_unc,
        best_rel_xi, applied_scale, track_score, mode, xi_global, sim3_log_scale
    )

def teardown(worker, collector, stream, display_mode, save_json):
    logger.info("[Teardown] === STARTING TEARDOWN SEQUENCE ===")
    logger.info("[Teardown] Halting InferenceWorker...")
    worker.stop()

    if save_json:
        logger.info("[Teardown] Halting SequenceDataCollector...")
        collector.stop()

    logger.info("[Teardown] Releasing CameraIOStream hardware locks...")
    stream.release()

    if display_mode in (DisplayMode.REALTIME, DisplayMode.DETAILEDGUI):
        logger.info("[Teardown] Destroying OpenCV windows...")
        cv2.destroyAllWindows()

    logger.info("[Teardown] === PIPELINE SUBSYSTEM TORN DOWN SECURELY ===")


def run_pipeline(
    config,
    display_mode: DisplayMode = DisplayMode.HEADLESS,
    unlimited: bool = False,
    save_json: bool = True,
    mock: bool = False
) -> List[Dict[str, Any]]:

    logger.info(f"[Pipeline] Initializing Hardened Monocular LEPAUTE Subsystem under [{config.performance_mode.value.upper()}] profile.")

    (shutdown_handler, min_frame_time, stream, tracker,
     collector, forecaster, worker) = init_components(config, display_mode, save_json, mock)

    success, prev_rgb, prev_meta = stream.read()
    if not success:
        logger.error("[Pipeline] Camera acquisition failed permanently. Terminating.")
        return []

    processed_payloads = []
    max_frames = 50 if not unlimited else 999999

    with mps_safe(config.device):
        T_global = torch.eye(4, dtype=torch.float32, device=config.device).unsqueeze(0)

    last_stamp = prev_meta["timestamp"]
    last_heartbeat_check = time.time()
    last_wall_time = time.time()

    current_obj_name = "background"
    trajectory_2d = deque(maxlen=2000)   # (x, z) world translations for the map
    trajectory_full = []                 # (frame_id, x, z) kept for CSV export
    map_origin = None                    # fixed world anchor of the map view
    map_scale = 0.0                      # meters-per-pixel; grows monotonically
    paused = False                       # 'p' toggles live update pause
    latest_conf = 0.0
    latest_unc = np.zeros(6, dtype=np.float32)

    if display_mode in (DisplayMode.REALTIME, DisplayMode.DETAILEDGUI):
        cv2.namedWindow("LEPAUTE SE(3) Subsystem", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("LEPAUTE SE(3) Subsystem", 960, 720)

    try:
        for frame_idx in range(max_frames):
            if shutdown_handler.shutdown_requested:
                logger.info("[Pipeline] Main loop broken by graceful shutdown protocol.")
                break

            current_time = time.time()
            if current_time - last_heartbeat_check > 5.0:
                if not worker.is_healthy():
                    logger.error("[Pipeline] SYSTEM HALT: InferenceWorker failed health check. Preventing zombie lock.")
                    break
                last_heartbeat_check = current_time

            # Pause mode: freeze frame processing but keep the window responsive.
            if paused and display_mode in (DisplayMode.REALTIME, DisplayMode.DETAILEDGUI):
                while paused:
                    k = cv2.waitKey(30) & 0xFF
                    if k == ord('p'):
                        paused = False
                        logger.info("[Pipeline] GUI pause released. Resuming.")
                    elif k == ord('q'):
                        paused = False
                        shutdown_handler.shutdown_requested = True
                    elif k == ord('r'):
                        trajectory_2d.clear()
                        trajectory_full.clear()
                        map_origin = None
                        map_scale = 0.0
                        logger.info("[Pipeline] Trajectory map reset while paused.")
                if shutdown_handler.shutdown_requested:
                    break

            loop_start_wall = time.time()
            success, frame_rgb, metadata = stream.read()
            if not success: continue

            current_stamp = metadata["timestamp"]
            current_id = metadata["frame_id"]
            dt = current_stamp - last_stamp

            (T_global, current_obj_name, latest_conf, latest_unc,
             best_rel_xi, applied_scale, track_score, mode, xi_global,
             sim3_log_scale) = process_frame(
                config, current_id, current_stamp, prev_rgb, frame_rgb,
                worker, tracker, forecaster, T_global,
                current_obj_name, latest_conf, latest_unc
            )

            with mps_safe(config.device):
                euclidean_trans = T_global[0, :3, 3].cpu().numpy()

            trajectory_2d.append((euclidean_trans[0], euclidean_trans[2]))
            trajectory_full.append((current_id, float(euclidean_trans[0]), float(euclidean_trans[2])))

            real_geometry_summary = {
                "enabled": bool(getattr(config, "enable_real_geometry", True)),
                "soft_equivariance_alpha": float(
                    getattr(config, "soft_equivariance_alpha", 0.5)
                ),
                "sim3_tracking": bool(getattr(config, "enable_sim3_tracking", False)),
                "log_scale": float(sim3_log_scale),
            }
            summary = {
                "frame_id": current_id,
                "category": current_obj_name,
                "xi": xi_global.tolist(),
                "tracking_score": track_score,
                "fusion_mode": mode,
                "real_geometry": real_geometry_summary,
            }
            # Expose the Sim(3) log-scale when the option is
            # on.  It is the gauge-pinned value preserved by the native LM (see
            # MonocularDirectTracker.track_sim3), i.e. ~0 for an identity init.
            if real_geometry_summary["sim3_tracking"]:
                summary["sim3"] = {"log_scale": float(sim3_log_scale)}
            processed_payloads.append(summary)

            if save_json:
                collector.append_transition(prev_rgb, frame_rgb, best_rel_xi, current_obj_name)

            if display_mode == DisplayMode.JSON:
                print(f"[METRIC] Frame={summary['frame_id']:03d} | Perf={config.performance_mode.value.upper()} | Target={summary['category']:<12} | Mode={summary['fusion_mode']:<10} | Score={track_score:.2f}")

            elif display_mode in (DisplayMode.REALTIME, DisplayMode.DETAILEDGUI):
                gui_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                gui_frame_large = cv2.resize(gui_frame, (800, 600), interpolation=cv2.INTER_LINEAR)
                h_large, w_large = gui_frame_large.shape[:2]

                fps = 1.0 / dt if dt > 0 else 0.0
                current_wall_time = time.time()
                real_dt = current_wall_time - last_wall_time
                last_wall_time = current_wall_time
                actual_fps = 1.0 / real_dt if real_dt > 0 else 0.0
                fps_text = f"{fps:.1f}" if dt > 0 else "--"

                cv2.putText(gui_frame_large, f"Frame ID: {current_id:03d} | FPS: {fps_text} | Actual FPS: {actual_fps:.1f} | Mode: {mode}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if display_mode == DisplayMode.DETAILEDGUI:
                    cv2.putText(gui_frame_large, f"Obj: {current_obj_name} (Conf: {latest_conf:.2f})", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    cv2.putText(gui_frame_large, f"Active Scale: {applied_scale:.3f}m", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    cv2.putText(gui_frame_large, f"Tracking Score: {track_score:.2f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if track_score > 0.1 else (0, 0, 255), 2)

                    unc_norm = float(np.linalg.norm(latest_unc)) if np.any(np.isfinite(latest_unc)) else 0.0
                    cv2.putText(gui_frame_large, f"Uncertainty |u|: {unc_norm:.3f}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 160, 255), 2)
                    cv2.putText(gui_frame_large, f"xi: [{xi_global[0]:+.2f}, {xi_global[1]:+.2f}, {xi_global[2]:+.2f}]", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
                    cv2.putText(gui_frame_large, f"w:  [{xi_global[3]:+.2f}, {xi_global[4]:+.2f}, {xi_global[5]:+.2f}]", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

                    map_size = 150
                    map_img, map_origin, map_scale = draw_trajectory_map(
                        trajectory_2d, map_size, map_origin, map_scale, mode
                    )

                    if h_large >= map_size + 20 and w_large >= map_size + 20:
                        gui_frame_large[15:15+map_size, w_large-map_size-15:w_large-15] = map_img

                cv2.imshow("LEPAUTE SE(3) Subsystem", gui_frame_large)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("[Pipeline] Pipeline terminated by user inside GUI window.")
                    break
                elif key == ord('p'):
                    paused = True
                    logger.info("[Pipeline] GUI pause engaged. Press 'p' to resume.")
                elif key == ord('r'):
                    trajectory_2d.clear()
                    trajectory_full.clear()
                    map_origin = None
                    map_scale = 0.0
                    logger.info("[Pipeline] Trajectory map reset by user.")
                elif key == ord('s'):
                    screenshot_path = f"lepaute_frame_{current_id:05d}.png"
                    cv2.imwrite(screenshot_path, gui_frame_large)
                    logger.info(f"[Pipeline] Screenshot saved to {screenshot_path}")

            prev_rgb = frame_rgb
            last_stamp = current_stamp

            if min_frame_time > 0.0:
                loop_elapsed = time.time() - loop_start_wall
                if loop_elapsed < min_frame_time:
                    time.sleep(min_frame_time - loop_elapsed)

    except KeyboardInterrupt:
        logger.warning("[Pipeline] Pipeline Interrupted by Host (KeyboardInterrupt caught natively in main loop).")
    except Exception as e:
        logger.error(f"[Pipeline] Pipeline crashed due to unexpected runtime fault: {e}")
    finally:
        teardown(worker, collector, stream, display_mode, save_json)

    if trajectory_full:
        try:
            with open("trajectory.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["frame_id", "x", "z"])
                writer.writerows(trajectory_full)
            logger.info(f"[Pipeline] Trajectory exported to trajectory.csv ({len(trajectory_full)} points).")
        except Exception as e:
            logger.error(f"[Pipeline] Failed to export trajectory CSV: {e}")

    return processed_payloads

def validate_display_mode(value: str) -> DisplayMode:
    mapping = {
        "headless": DisplayMode.HEADLESS,
        "gui": DisplayMode.REALTIME,
        "realtime": DisplayMode.REALTIME,
        "json": DisplayMode.JSON,
        "detailedgui": DisplayMode.DETAILEDGUI
    }
    val = value.lower()
    if val in mapping:
        return mapping[val]
    raise argparse.ArgumentTypeError(f"Invalid mode: '{value}'. Allowed values are: {list(mapping.keys())}")

def validate_performance_mode(value: str) -> PerformanceMode:
    try:
        return PerformanceMode(value.lower())
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid perf profile: '{value}'. Allowed values are: {[e.value for e in PerformanceMode]}")

def validate_device(value: str) -> str:
    val = value.lower()
    if val not in ("auto", "cpu", "cuda", "mps"):
        raise argparse.ArgumentTypeError(
            f"Invalid device: '{value}'. Allowed values are: auto, cpu, cuda, mps"
        )
    return val

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LEPAUTE SE(3) Monocular Subsystem Execution Pipeline Control"
    )

    parser.add_argument(
        "--mode",
        type=validate_display_mode,
        default=DisplayMode.REALTIME,
        help="Select running mode: headless, gui (real-time window mode), json (data output mode), detailedgui (HUD + Trajectory map)"
    )

    parser.add_argument(
        "--perf",
        type=validate_performance_mode,
        default=PerformanceMode.MEDIUM,
        choices=["low", "medium", "high"],
        help="Select performance profile: low (slower update frequency/conserves resource), medium (default standard parameters), high (maximum update frequency/unthrottled accuracy)"
    )

    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Specify the SQLite database path (optional)"
    )

    parser.add_argument(
        "--limit",
        action="store_true",
        help="Limit execution to 50 frames for testing purposes."
    )

    parser.add_argument(
        "--log_level",
        type=str,
        default="general",
        choices=["general", "detailed"],
        help="Display log detail levels: general (displays INFO) or detailed (displays DEBUG)."
    )

    parser.add_argument(
        "--no_save",
        action="store_true",
        help="Disable JSON database saving to reduce disk I/O bottleneck."
    )

    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic frames instead of a physical camera (useful for GUI testing without hardware)."
    )

    parser.add_argument(
        "--device",
        type=validate_device,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Compute device: auto (default, detects CUDA -> MPS -> CPU), cpu, cuda (NVIDIA GPU), mps (Apple Silicon GPU)"
    )

    # ------------------------------------------------------------------
    # real-geometry layer
    # ------------------------------------------------------------------
    parser.add_argument(
        "--real-geometry",
        dest="real_geometry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the real-geometry layer (soft equivariance, pruning hooks, Sim(3) summary). "
             "Use --no-real-geometry to restore exactly the original behaviour."
    )
    parser.add_argument(
        "--prune-ratio",
        type=float,
        default=0.0,
        help="Structured equivariance-aware pruning target ratio in [0, 1] (0 disables)."
    )
    parser.add_argument(
        "--sim3-consistency",
        type=float,
        default=0.0,
        help="Weight of the Flow6D Sim(3) consistency loss during training (0 disables)."
    )
    parser.add_argument(
        "--sim3-tracking",
        action="store_true",
        help="Use the Sim(3) pyramid LM tracker (MonocularDirectTracker.track_sim3) instead of the SE(3) tracker."
    )

    args = parser.parse_args()

    selected_mode = args.mode

    config_kwargs = {}
    if args.db:
        config_kwargs["data_store"] = args.db

    config = LepauteConfig(**config_kwargs)

    config.performance_mode = args.perf

    # real-geometry CLI switches (all default to the backwards-compatible path).
    config.enable_real_geometry = bool(args.real_geometry)
    config.equivariant_prune_ratio = float(max(0.0, min(args.prune_ratio, 1.0)))
    config.sim3_consistency_weight = float(max(0.0, args.sim3_consistency))
    config.enable_sim3_tracking = bool(args.sim3_tracking)
    logger.info(
        f"[System] Real-geometry layer: enabled={config.enable_real_geometry}, "
        f"sim3_tracking={config.enable_sim3_tracking}, "
        f"prune_ratio={config.equivariant_prune_ratio:.3f}, "
        f"sim3_consistency={config.sim3_consistency_weight:.3f}"
    )

    if args.device != "auto":
        config.device = args.device
        if args.device == "cuda" and not torch.cuda.is_available():
            logger.warning("[System] CUDA requested but not available. Falling back to CPU.")
            config.device = "cpu"
        elif args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("[System] MPS requested but not available. Falling back to CPU.")
            config.device = "cpu"
    # else: keep the auto-detected device chosen by LepauteConfig.

    selected_log_level = logging.DEBUG if args.log_level == "detailed" else logging.INFO

    logging.basicConfig(level=selected_log_level, format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s')
    logger.info(f"[System] System booting in mode: {selected_mode.name} with performance profile: {config.performance_mode.name}")
    logger.info(f"[System] Log level set to: {args.log_level.upper()}")
    run_unlimited = not args.limit

    run_pipeline(
        config,
        display_mode=selected_mode,
        unlimited=run_unlimited,
        save_json=not args.no_save,
        mock=args.mock
    )
