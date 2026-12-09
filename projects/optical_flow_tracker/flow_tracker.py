"""Optical Flow Tracker — Farneback Dense Flow, Lucas-Kanade Sparse Tracking & 2D Kalman Smoothing.

Analyzes an ordered sequence of frames using:
1. Farneback dense optical flow with HSV color-wheel encoding,
2. Lucas-Kanade (PyrLK) sparse corner tracking across frames,
3. 2D constant-velocity Kalman filter smoothing of the moving object centroid.
"""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Ensure repository root is importable when invoked from any working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import src.tracking as _src_tracking  # type: ignore[import-not-found]
except ImportError:
    _src_tracking = None

try:
    from src.preprocessing import load_image as _src_load_image  # type: ignore[import-not-found]
except ImportError:
    _src_load_image = None

try:
    from src.utils import save_image as _src_save_image  # type: ignore[import-not-found]
except ImportError:
    _src_save_image = None


def _load_image_unicode(path: str | Path) -> np.ndarray:
    """Load an image from a potentially Unicode path using np.fromfile + cv2.imdecode."""
    if _src_load_image is not None:
        return _src_load_image(str(path))
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {p}")
    return img


def _save_image_unicode(image: np.ndarray, path: str | Path) -> Path:
    """Save an image to a potentially Unicode path using cv2.imencode + .tofile."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if _src_save_image is not None:
        try:
            sig = inspect.signature(_src_save_image)
            params = list(sig.parameters.keys())
            if params and params[0] in ("path", "file_path", "filepath", "output_path"):
                _src_save_image(str(p), image)
            else:
                _src_save_image(image, str(p))
            return p
        except Exception:
            pass
    ext = p.suffix if p.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for path: {p}")
    buf.tofile(str(p))
    return p


def _ensure_bgr_uint8(frame: np.ndarray) -> np.ndarray:
    """Normalize input frame to 3-channel BGR uint8."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty numpy array.")
    arr = frame
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.copy()
    raise ValueError(f"Unsupported frame shape: {arr.shape}")


class _ConstantVelocityKalman2D:
    """2D constant-velocity Kalman filter with state [x, y, vx, vy]^T."""

    def __init__(
        self,
        init_x: float,
        init_y: float,
        dt: float = 1.0,
        process_noise: float = 0.25,
        measurement_noise: float = 18.0,
    ) -> None:
        self.x = np.array([[init_x], [init_y], [0.0], [0.0]], dtype=np.float64)
        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.P = np.diag([25.0, 25.0, 100.0, 100.0]).astype(np.float64)
        self.Q = np.eye(4, dtype=np.float64) * process_noise
        self.R = np.eye(2, dtype=np.float64) * measurement_noise

    def predict(self) -> tuple[float, float]:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0, 0]), float(self.x[1, 0])

    def update(self, meas_x: float, meas_y: float) -> tuple[float, float, float, float]:
        z = np.array([[meas_x], [meas_y]], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        identity = np.eye(4, dtype=np.float64)
        self.P = (identity - K @ self.H) @ self.P
        return (
            float(self.x[0, 0]),
            float(self.x[1, 0]),
            float(self.x[2, 0]),
            float(self.x[3, 0]),
        )


def _compute_farneback_flow(prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
    """Compute dense optical flow via Farneback (delegating to src.tracking if compatible)."""
    if _src_tracking is not None and hasattr(_src_tracking, "compute_dense_flow"):
        try:
            flow = _src_tracking.compute_dense_flow(prev_gray, curr_gray)
            if isinstance(flow, np.ndarray) and flow.shape[:2] == prev_gray.shape and flow.shape[2] == 2:
                return flow.astype(np.float32)
        except Exception:
            pass

    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def _flow_to_hsv_bgr(flow: np.ndarray) -> np.ndarray:
    """Visualize a 2-channel optical flow field as a BGR HSV color-wheel image."""
    if _src_tracking is not None and hasattr(_src_tracking, "flow_to_bgr"):
        try:
            vis = _src_tracking.flow_to_bgr(flow)
            if isinstance(vis, np.ndarray) and vis.ndim == 3 and vis.shape[2] == 3:
                return vis.astype(np.uint8)
        except Exception:
            pass

    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    max_mag = float(np.percentile(mag, 99.5)) if mag.size else 1.0
    if max_mag < 1e-3:
        hsv[..., 2] = 0
    else:
        scaled = np.clip(mag / max_mag, 0.0, 1.0)
        hsv[..., 2] = (scaled * 255.0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _extract_motion_centroid(
    flow: np.ndarray,
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    predicted_pos: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Estimate the tracked moving object's centroid from dense flow magnitude and frame diff."""
    mag = np.hypot(flow[..., 0], flow[..., 1])
    max_mag = float(mag.max()) if mag.size else 0.0
    if max_mag > 0.6:
        thresh = max(0.65, float(np.percentile(mag, 96)) * 0.45)
        mask = (mag >= thresh).astype(np.uint8) * 255
    else:
        diff = cv2.absdiff(prev_gray, curr_gray)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None

    valid_ids = [idx for idx in range(1, num_labels) if stats[idx, cv2.CC_STAT_AREA] >= 25]
    if not valid_ids:
        return None

    if predicted_pos is not None:
        px, py = predicted_pos
        # Gate to the component nearest the Kalman prediction to prevent target switching
        best_idx = min(
            valid_ids,
            key=lambda idx: float(np.hypot(centroids[idx][0] - px, centroids[idx][1] - py)),
        )
        dist = float(np.hypot(centroids[best_idx][0] - px, centroids[best_idx][1] - py))
        if dist <= max(flow.shape[0], flow.shape[1]) * 0.25:
            cx, cy = centroids[best_idx]
            return float(cx), float(cy)

    best_idx = max(valid_ids, key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))
    cx, cy = centroids[best_idx]
    return float(cx), float(cy)


def _track_lucas_kanade(grays: list[np.ndarray]) -> list[list[tuple[float, float]]]:
    """Track sparse corners across all frames using pyramidal Lucas-Kanade optical flow."""
    p0 = cv2.goodFeaturesToTrack(
        grays[0],
        maxCorners=140,
        qualityLevel=0.05,
        minDistance=8,
        blockSize=7,
    )
    if p0 is None or len(p0) == 0:
        return []

    tracks: list[list[tuple[float, float]]] = [
        [(float(pt[0][0]), float(pt[0][1]))] for pt in p0
    ]
    active_ids = list(range(len(tracks)))
    prev_pts = p0.astype(np.float32)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    for t in range(1, len(grays)):
        if len(prev_pts) == 0:
            break
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            grays[t - 1], grays[t], prev_pts, None, **lk_params
        )
        if next_pts is None or status is None:
            break

        good_mask = status.ravel() == 1
        new_active_ids: list[int] = []
        kept_pts: list[np.ndarray] = []

        for idx, ok in enumerate(good_mask):
            if not ok:
                continue
            tid = active_ids[idx]
            nx, ny = float(next_pts[idx, 0, 0]), float(next_pts[idx, 0, 1])
            tracks[tid].append((nx, ny))
            new_active_ids.append(tid)
            kept_pts.append(next_pts[idx : idx + 1])

        active_ids = new_active_ids
        prev_pts = np.concatenate(kept_pts, axis=0) if kept_pts else np.empty((0, 1, 2), dtype=np.float32)

    return tracks


def _draw_labeled_tile(
    image: np.ndarray,
    label: str,
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Attach a crisp dark header banner onto a montage panel."""
    h, w = image.shape[:2]
    header_h = 34
    tile = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    tile[:header_h, :] = (28, 30, 36)
    tile[header_h - 3 : header_h, :] = accent_bgr
    tile[header_h:, :] = image
    cv2.putText(
        tile,
        label,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return tile


def analyze_optical_flow_sequence(frames: list[np.ndarray]) -> dict:
    """Run Farneback dense flow, LK sparse tracking, and 2D Kalman centroid smoothing.

    Args:
        frames: Ordered sequence of at least 2 video frames (BGR or grayscale).

    Returns:
        Dictionary with keys:
            - ``"flow_hsv"``: BGR visualization of Farneback dense optical flow.
            - ``"kalman_trajectory"``: List of ``(x, y)`` Kalman-smoothed centroids.
            - ``"annotated"``: Final frame overlaid with LK trails and Kalman trajectory.
            - ``"montage"``: 2x2 summary grid of LK tracks, HSV flow, trajectory, and final frame.
    """
    if not frames or len(frames) < 2:
        raise ValueError("analyze_optical_flow_sequence requires at least 2 frames.")

    bgr_frames = [_ensure_bgr_uint8(f) for f in frames]
    h, w = bgr_frames[0].shape[:2]
    bgr_frames = [
        f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
        for f in bgr_frames
    ]
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bgr_frames]

    # 1. Farneback dense optical flow + online 2D constant-velocity Kalman tracking
    raw_centroids: list[tuple[float, float] | None] = [None] * len(gray_frames)
    best_flow_vis = np.zeros((h, w, 3), dtype=np.uint8)
    best_flow_energy = -1.0
    last_flow_vis = best_flow_vis

    kf: _ConstantVelocityKalman2D | None = None
    kalman_trajectory: list[tuple[float, float]] = []
    last_vx, last_vy = 0.0, 0.0

    for t in range(1, len(gray_frames)):
        flow = _compute_farneback_flow(gray_frames[t - 1], gray_frames[t])
        flow_vis = _flow_to_hsv_bgr(flow)
        last_flow_vis = flow_vis

        energy = float(np.hypot(flow[..., 0], flow[..., 1]).mean())
        if energy > best_flow_energy:
            best_flow_energy = energy
            best_flow_vis = flow_vis

        pred_pos = kf.predict() if kf is not None else None
        meas = _extract_motion_centroid(
            flow, gray_frames[t - 1], gray_frames[t], predicted_pos=pred_pos
        )
        raw_centroids[t] = meas

        if kf is None:
            init_pt = meas if meas is not None else (w / 2.0, h / 2.0)
            kf = _ConstantVelocityKalman2D(init_x=init_pt[0], init_y=init_pt[1])
            raw_centroids[0] = init_pt
            # Seed frame 0 and frame 1 consistently
            kalman_trajectory.append((float(init_pt[0]), float(init_pt[1])))
            kalman_trajectory.append((float(init_pt[0]), float(init_pt[1])))
        else:
            if meas is not None:
                kx, ky, last_vx, last_vy = kf.update(meas[0], meas[1])
            else:
                kx, ky = pred_pos if pred_pos is not None else (w / 2.0, h / 2.0)
            kalman_trajectory.append((float(kx), float(ky)))

    # Choose last frame flow visualization if active, otherwise peak-energy frame
    flow_hsv = last_flow_vis if float(last_flow_vis.mean()) > 1.5 else best_flow_vis

    # 3. Lucas-Kanade sparse corner tracking
    lk_tracks = _track_lucas_kanade(gray_frames)
    moving_tracks = [
        tr for tr in lk_tracks
        if len(tr) >= 2 and np.hypot(tr[-1][0] - tr[0][0], tr[-1][1] - tr[0][1]) >= 4.0
    ]

    # 4. Build final annotated frame
    annotated = bgr_frames[-1].copy()
    for tr in lk_tracks:
        is_moving = np.hypot(tr[-1][0] - tr[0][0], tr[-1][1] - tr[0][1]) >= 4.0
        if is_moving:
            pts = np.round(np.array(tr)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(annotated, [pts], False, (255, 220, 60), 2, cv2.LINE_AA)
            cv2.circle(annotated, (int(round(tr[-1][0])), int(round(tr[-1][1]))), 4, (80, 245, 160), -1)
        else:
            cv2.circle(annotated, (int(round(tr[-1][0])), int(round(tr[-1][1]))), 2, (135, 145, 160), -1)

    for meas in raw_centroids:
        if meas is not None:
            cv2.circle(annotated, (int(round(meas[0])), int(round(meas[1]))), 4, (60, 195, 255), 1, cv2.LINE_AA)

    k_pts = np.round(np.array(kalman_trajectory)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(annotated, [k_pts], False, (235, 95, 255), 3, cv2.LINE_AA)
    end_x, end_y = int(round(kalman_trajectory[-1][0])), int(round(kalman_trajectory[-1][1]))
    cv2.circle(annotated, (end_x, end_y), 9, (235, 95, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(
        annotated,
        (end_x, end_y),
        (int(round(end_x + last_vx * 3.0)), int(round(end_y + last_vy * 3.0))),
        (90, 240, 120),
        2,
        cv2.LINE_AA,
        tipLength=0.35,
    )

    hud = (
        f"Frames: {len(bgr_frames)} | LK Moving: {len(moving_tracks)}/{len(lk_tracks)} "
        f"| Kalman: ({end_x},{end_y}) v=({last_vx:.1f},{last_vy:.1f})"
    )
    cv2.rectangle(annotated, (0, 0), (w, 28), (20, 22, 26), -1)
    cv2.putText(annotated, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    # 5. Build 2x2 montage
    lk_panel = bgr_frames[0].copy()
    for tr in moving_tracks:
        pts = np.round(np.array(tr)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(lk_panel, [pts], False, (255, 215, 60), 2, cv2.LINE_AA)
        cv2.circle(lk_panel, (int(round(tr[-1][0])), int(round(tr[-1][1]))), 3, (80, 245, 160), -1)

    traj_panel = cv2.addWeighted(bgr_frames[-1], 0.35, np.full_like(bgr_frames[-1], (18, 20, 26)), 0.65, 0)
    for meas in raw_centroids:
        if meas is not None:
            cv2.drawMarker(
                traj_panel,
                (int(round(meas[0])), int(round(meas[1]))),
                (70, 205, 255),
                cv2.MARKER_CROSS,
                9,
                1,
                cv2.LINE_AA,
            )
    cv2.polylines(traj_panel, [k_pts], False, (235, 95, 255), 3, cv2.LINE_AA)
    cv2.putText(traj_panel, "Yellow + : Raw Centroid", (12, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 205, 255), 1, cv2.LINE_AA)
    cv2.putText(traj_panel, "Magenta : Kalman Smoothed", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 95, 255), 1, cv2.LINE_AA)

    tl = _draw_labeled_tile(lk_panel, f"1. Lucas-Kanade Sparse Tracks ({len(moving_tracks)})", (255, 195, 70))
    tr_tile = _draw_labeled_tile(flow_hsv, "2. Farneback Dense Flow (HSV)", (80, 185, 255))
    bl = _draw_labeled_tile(traj_panel, "3. 2D Kalman Trajectory Smoothing", (215, 110, 255))
    br = _draw_labeled_tile(annotated, "4. Final Annotated Tracker", (90, 225, 130))

    pad = 8
    th, tw = tl.shape[:2]
    montage = np.full((th * 2 + pad * 3, tw * 2 + pad * 3, 3), (16, 18, 22), dtype=np.uint8)
    montage[pad : pad + th, pad : pad + tw] = tl
    montage[pad : pad + th, pad * 2 + tw : pad * 2 + tw * 2] = tr_tile
    montage[pad * 2 + th : pad * 2 + th * 2, pad : pad + tw] = bl
    montage[pad * 2 + th : pad * 2 + th * 2, pad * 2 + tw : pad * 2 + tw * 2] = br

    return {
        "flow_hsv": flow_hsv,
        "kalman_trajectory": kalman_trajectory,
        "annotated": annotated,
        "montage": montage,
    }


def generate_synthetic_optical_flow_sequence(
    num_frames: int = 16,
    width: int = 480,
    height: int = 360,
) -> list[np.ndarray]:
    """Synthesize a textured background sequence with a moving textured target."""
    rng = np.random.default_rng(21)
    bg = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    for x in range(0, width, 40):
        cv2.line(bg, (x, 0), (x, height - 1), (56, 62, 70), 1)
    for y in range(0, height, 40):
        cv2.line(bg, (0, y), (width - 1, y), (56, 62, 70), 1)

    frames: list[np.ndarray] = []
    for i in range(num_frames):
        frame = bg.copy()
        t = i / max(1, num_frames - 1)
        # Smooth curved motion + slight jitter to highlight Kalman smoothing
        cx = int(round(70 + t * (width - 140) + rng.normal(0.0, 1.8)))
        cy = int(round(height * 0.52 - 55.0 * np.sin(t * np.pi) + rng.normal(0.0, 1.8)))

        # Richly textured circular/polygonal target so LK + Farneback lock strongly
        cv2.circle(frame, (cx, cy), 34, (70, 155, 235), -1)
        cv2.circle(frame, (cx, cy), 34, (230, 240, 250), 2)
        cv2.rectangle(frame, (cx - 18, cy - 18), (cx + 18, cy + 18), (45, 70, 130), -1)
        cv2.line(frame, (cx - 24, cy), (cx + 24, cy), (240, 230, 120), 2)
        cv2.line(frame, (cx, cy - 24), (cx, cy + 24), (240, 230, 120), 2)
        cv2.circle(frame, (cx - 10, cy - 10), 4, (255, 255, 255), -1)
        cv2.circle(frame, (cx + 10, cy + 10), 4, (255, 255, 255), -1)
        frames.append(frame)
    return frames


def _load_frames_from_dir(frames_dir: Path) -> list[np.ndarray]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if len(paths) < 2:
        raise FileNotFoundError(f"Need at least 2 image frames in directory: {frames_dir}")
    return [_load_image_unicode(p) for p in paths]


def _resolve_demo_frames() -> list[np.ndarray]:
    """Load data/samples/motion_frames/ if present and valid, else synthesize a sequence."""
    sample_dir = _REPO_ROOT / "data" / "samples" / "motion_frames"
    if sample_dir.is_dir():
        try:
            return _load_frames_from_dir(sample_dir)
        except Exception:
            pass
    return generate_synthetic_optical_flow_sequence()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionMaster Optical Flow Tracker (Farneback + Lucas-Kanade + Kalman)"
    )
    parser.add_argument("--demo", action="store_true", help="Run headless demo with sample/synthetic frames")
    parser.add_argument("--frames-dir", type=str, default=None, help="Directory of ordered image frames")
    parser.add_argument("--output", type=str, default=None, help="Output montage image path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.frames_dir:
        frames = _load_frames_from_dir(Path(args.frames_dir))
    else:
        frames = _resolve_demo_frames()

    results = analyze_optical_flow_sequence(frames)

    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_optical_flow_tracker.png"
    )
    saved = _save_image_unicode(results["montage"], output_path)
    print(
        f"[optical_flow_tracker] Saved 2x2 montage to: {saved} "
        f"(frames={len(frames)}, trajectory_pts={len(results['kalman_trajectory'])}, shape={results['montage'].shape})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
