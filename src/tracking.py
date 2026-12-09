"""Optical flow and object tracking utilities for VisionMaster Module 06.

Provides dense optical flow (Farneback), HSV flow visualization, sparse
pyramidal Lucas-Kanade point tracking, a 2D constant-velocity Kalman filter,
bounding-box IoU calculation, and greedy IoU multi-object tracking.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "compute_optical_flow_farneback",
    "visualize_optical_flow_hsv",
    "track_points_lucas_kanade",
    "KalmanTracker2D",
    "compute_box_iou",
    "SimpleIoUTracker",
]


def _to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Validate and convert an input frame (2D or 3/4-channel) to 2D uint8 grayscale."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty NumPy array.")

    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3:
        channels = frame.shape[2]
        if channels == 1:
            gray = frame[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D frame array, got shape {frame.shape}")

    if gray.dtype == np.uint8:
        return gray
    if np.issubdtype(gray.dtype, np.floating) and gray.max() <= 1.0 and gray.min() >= 0.0:
        return np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return np.clip(gray, 0, 255).astype(np.uint8)


def _validate_frame_pair(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert two frames to matching-shape 2D uint8 grayscale arrays."""
    prev_gray = _to_gray_uint8(prev_frame)
    next_gray = _to_gray_uint8(next_frame)
    if prev_gray.shape != next_gray.shape:
        raise ValueError(
            f"Frame spatial dimensions must match, got {prev_gray.shape} and {next_gray.shape}."
        )
    return prev_gray, next_gray


def compute_optical_flow_farneback(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> np.ndarray:
    """Compute dense optical flow between two frames using Gunnar Farneback's algorithm.

    Args:
        prev_frame: Previous frame (grayscale or BGR/BGRA).
        next_frame: Next frame (grayscale or BGR/BGRA) with the same spatial size.
        pyr_scale: Image scale (<1) to build pyramids for each frame.
        levels: Number of pyramid layers.
        winsize: Averaging window size in pixels.
        iterations: Number of iterations at each pyramid level.
        poly_n: Size of the pixel neighborhood used for polynomial expansion.
        poly_sigma: Standard deviation of the Gaussian used to smooth derivatives.

    Returns:
        Dense optical flow field of shape ``(H, W, 2)`` and dtype ``float32``,
        storing horizontal ``(dx)`` and vertical ``(dy)`` displacements.
    """
    prev_gray, next_gray = _validate_frame_pair(prev_frame, next_frame)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        0,
    )
    return flow.astype(np.float32, copy=False)


def visualize_optical_flow_hsv(flow: np.ndarray) -> np.ndarray:
    """Encode a dense ``(H, W, 2)`` optical flow field as a BGR color image via HSV.

    Hue encodes motion direction (``angle / 2`` in OpenCV ``[0, 179]`` range),
    Saturation is fixed at ``255``, and Value encodes normalized flow magnitude.

    Args:
        flow: Dense optical flow array of shape ``(H, W, 2)``.

    Returns:
        Color visualization image of shape ``(H, W, 3)`` and dtype ``uint8`` in BGR order.
    """
    if flow is None or not isinstance(flow, np.ndarray) or flow.ndim != 3 or flow.shape[2] != 2:
        shape_str = getattr(flow, "shape", None)
        raise ValueError(f"Expected flow array with shape (H, W, 2), got {shape_str}.")
    if flow.size == 0:
        raise ValueError("Input flow array must be non-empty.")

    height, width = flow.shape[:2]
    hsv = np.zeros((height, width, 3), dtype=np.uint8)
    hsv[..., 1] = 255

    u = flow[..., 0].astype(np.float32, copy=False)
    v = flow[..., 1].astype(np.float32, copy=False)
    mag, ang = cv2.cartToPolar(u, v, angleInDegrees=True)

    hsv[..., 0] = np.mod(ang / 2.0, 180.0).astype(np.uint8)
    if np.any(mag > 0.0):
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def track_points_lucas_kanade(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    prev_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Track sparse keypoints between two frames using Pyramidal Lucas-Kanade optical flow.

    Args:
        prev_frame: Previous frame (grayscale or BGR/BGRA).
        next_frame: Next frame (grayscale or BGR/BGRA) with the same spatial size.
        prev_points: Keypoint coordinates of shape ``(N, 2)`` or ``(N, 1, 2)``.

    Returns:
        Tuple ``(good_next, good_prev)`` of matched ``float32`` arrays with shape
        ``(M, 2)`` where ``status == 1``. Empty inputs return two ``(0, 2)`` arrays.
    """
    prev_gray, next_gray = _validate_frame_pair(prev_frame, next_frame)

    empty_next = np.empty((0, 2), dtype=np.float32)
    empty_prev = np.empty((0, 2), dtype=np.float32)

    if prev_points is None:
        return empty_next, empty_prev

    pts = np.asarray(prev_points, dtype=np.float32)
    if pts.size == 0:
        return empty_next, empty_prev

    if pts.ndim == 2 and pts.shape[1] == 2:
        pts_lk = pts.reshape(-1, 1, 2)
    elif pts.ndim == 3 and pts.shape[1] == 1 and pts.shape[2] == 2:
        pts_lk = pts
    else:
        raise ValueError(
            f"prev_points must have shape (N, 2) or (N, 1, 2), got {pts.shape}."
        )

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        next_gray,
        pts_lk,
        None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )
    if next_pts is None or status is None:
        return empty_next, empty_prev

    valid_mask = status.reshape(-1) == 1
    good_next = next_pts.reshape(-1, 2)[valid_mask].astype(np.float32, copy=False)
    good_prev = pts_lk.reshape(-1, 2)[valid_mask].astype(np.float32, copy=False)
    return good_next, good_prev


class KalmanTracker2D:
    """Four-state constant-velocity 2D Kalman filter tracking ``[x, y, vx, vy]``."""

    def __init__(
        self,
        initial_x: float = 0.0,
        initial_y: float = 0.0,
        dt: float = 1.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1.0,
    ) -> None:
        """Initialize the 2D Kalman tracker.

        Args:
            initial_x: Initial horizontal position.
            initial_y: Initial vertical position.
            dt: Time step between predictions (must be positive).
            process_noise: Isotropic process noise variance scale (must be >= 0).
            measurement_noise: Isotropic measurement noise variance (must be > 0).
        """
        if dt <= 0.0:
            raise ValueError("dt must be positive.")
        if process_noise < 0.0:
            raise ValueError("process_noise must be non-negative.")
        if measurement_noise <= 0.0:
            raise ValueError("measurement_noise must be positive.")

        self._dt = float(dt)
        self._x = np.array(
            [float(initial_x), float(initial_y), 0.0, 0.0],
            dtype=np.float64,
        )

        # Moderate initial velocity uncertainty lets velocity converge in a few steps
        # while keeping initial position variance anchored at 1.0.
        self._P = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float64)

        self._F = np.array(
            [
                [1.0, 0.0, self._dt, 0.0],
                [0.0, 1.0, 0.0, self._dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self._Q = float(process_noise) * np.eye(4, dtype=np.float64)
        self._R = float(measurement_noise) * np.eye(2, dtype=np.float64)
        self._I = np.eye(4, dtype=np.float64)

    def predict(self) -> tuple[float, float]:
        """Advance state and covariance by one time step and return predicted ``(x, y)``."""
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        return (float(self._x[0]), float(self._x[1]))

    def update(self, x: float, y: float) -> tuple[float, float]:
        """Correct state and covariance using a 2D measurement ``(x, y)``."""
        z = np.array([float(x), float(y)], dtype=np.float64)
        innovation = z - (self._H @ self._x)
        S = self._H @ self._P @ self._H.T + self._R
        K = np.linalg.solve(S.T, (self._P @ self._H.T).T).T

        self._x = self._x + K @ innovation
        # Joseph form preserves symmetry and positive semi-definiteness.
        I_KH = self._I - K @ self._H
        self._P = I_KH @ self._P @ I_KH.T + K @ self._R @ K.T
        return (float(self._x[0]), float(self._x[1]))

    def state(self) -> np.ndarray:
        """Return a copy of the current 1D ``float64`` state vector ``[x, y, vx, vy]``."""
        return self._x.copy()


def compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union (IoU) for two ``(x, y, w, h)`` bounding boxes."""
    ax, ay, aw, ah = (float(v) for v in box_a)
    bx, by, bw, bh = (float(v) for v in box_b)

    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    union = aw * ah + bw * bh - inter
    if union <= 0.0:
        return 0.0

    return float(min(1.0, max(0.0, inter / union)))


class SimpleIoUTracker:
    """Greedy IoU-based multi-object tracker for ``(x, y, w, h)`` detections."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 5) -> None:
        """Initialize the IoU tracker.

        Args:
            iou_threshold: Minimum IoU required to associate a detection with a track.
            max_missed: Maximum consecutive missed updates before retiring a track.
        """
        if not (0.0 <= iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be in [0.0, 1.0].")
        if max_missed < 0:
            raise ValueError("max_missed must be non-negative.")

        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: list[dict] = []

    def _spawn_track(self, box: tuple[int, int, int, int]) -> dict:
        track = {
            "track_id": self._next_id,
            "box": box,
            "age": 1,
            "missed": 0,
        }
        self._next_id += 1
        return track

    def update(self, detections: list[tuple[int, int, int, int]]) -> list[dict]:
        """Associate new detections with active tracks via greedy IoU matching.

        Args:
            detections: List of ``(x, y, w, h)`` bounding boxes for the current frame.

        Returns:
            List of active track dictionaries ``{"track_id": int, "box": (int, int, int, int), "age": int}``.
        """
        norm_dets = [(int(x), int(y), int(w), int(h)) for x, y, w, h in detections]

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if self._tracks and norm_dets:
            candidates: list[tuple[float, int, int]] = []
            for t_idx, track in enumerate(self._tracks):
                for d_idx, det_box in enumerate(norm_dets):
                    iou = compute_box_iou(track["box"], det_box)
                    if iou >= self.iou_threshold:
                        candidates.append((iou, t_idx, d_idx))

            # Sort descending by IoU, breaking ties deterministically by index.
            candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

            for _, t_idx, d_idx in candidates:
                if t_idx in matched_tracks or d_idx in matched_dets:
                    continue
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)
                self._tracks[t_idx]["box"] = norm_dets[d_idx]
                self._tracks[t_idx]["age"] += 1
                self._tracks[t_idx]["missed"] = 0

        surviving_tracks: list[dict] = []
        for t_idx, track in enumerate(self._tracks):
            if t_idx in matched_tracks:
                surviving_tracks.append(track)
            else:
                track["age"] += 1
                track["missed"] += 1
                if track["missed"] <= self.max_missed:
                    surviving_tracks.append(track)

        for d_idx, det_box in enumerate(norm_dets):
            if d_idx not in matched_dets:
                surviving_tracks.append(self._spawn_track(det_box))

        self._tracks = surviving_tracks
        return [
            {
                "track_id": int(t["track_id"]),
                "box": tuple(t["box"]),
                "age": int(t["age"]),
            }
            for t in self._tracks
        ]
