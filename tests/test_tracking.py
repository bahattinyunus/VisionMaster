"""Unit tests for src.tracking."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import tracking


def _make_textured_frame_pair(dx: float = 4.0, dy: float = -2.0) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic textured frame and a shifted follow-up frame."""
    rng = np.random.default_rng(31)
    base = rng.integers(40, 215, size=(128, 128), dtype=np.uint8)
    prev_gray = cv2.GaussianBlur(base, (5, 5), 1.0)
    cv2.rectangle(prev_gray, (30, 30), (70, 70), 250, -1)
    cv2.circle(prev_gray, (88, 84), 16, 20, -1)

    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    next_gray = cv2.warpAffine(prev_gray, M, (128, 128), borderMode=cv2.BORDER_REFLECT_101)
    return prev_gray, next_gray


class TestOpticalFlow:
    def test_farneback_and_hsv_visualization(self) -> None:
        prev_gray, next_gray = _make_textured_frame_pair(dx=5.0, dy=0.0)
        flow = tracking.compute_optical_flow_farneback(prev_gray, next_gray)
        assert flow.shape == (128, 128, 2)
        assert flow.dtype == np.float32

        interior = flow[24:-24, 24:-24]
        assert float(np.median(interior[..., 0])) > 2.0
        assert abs(float(np.median(interior[..., 1]))) < 1.0

        hsv_bgr = tracking.visualize_optical_flow_hsv(flow)
        assert hsv_bgr.shape == (128, 128, 3)
        assert hsv_bgr.dtype == np.uint8
        assert np.count_nonzero(hsv_bgr) > 0

        # Zero flow produces black image
        zero_vis = tracking.visualize_optical_flow_hsv(np.zeros((32, 32, 2), dtype=np.float32))
        assert zero_vis.shape == (32, 32, 3)
        assert np.count_nonzero(zero_vis) == 0

        with pytest.raises(ValueError):
            tracking.visualize_optical_flow_hsv(np.zeros((32, 32), dtype=np.float32))

    def test_lucas_kanade_sparse_tracking(self) -> None:
        prev_gray, next_gray = _make_textured_frame_pair(dx=4.0, dy=-3.0)
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=20, qualityLevel=0.01, minDistance=8)
        assert pts is not None and len(pts) >= 4

        good_next, good_prev = tracking.track_points_lucas_kanade(
            prev_gray, next_gray, pts.reshape(-1, 2)
        )
        assert good_next.ndim == 2 and good_next.shape[1] == 2
        assert good_prev.shape == good_next.shape
        assert good_next.dtype == np.float32
        assert len(good_next) >= 4

        delta = np.median(good_next - good_prev, axis=0)
        assert delta[0] == pytest.approx(4.0, abs=1.2)
        assert delta[1] == pytest.approx(-3.0, abs=1.2)

        # Empty points input returns empty (0, 2) arrays
        e_next, e_prev = tracking.track_points_lucas_kanade(
            prev_gray, next_gray, np.empty((0, 2), dtype=np.float32)
        )
        assert e_next.shape == (0, 2) and e_prev.shape == (0, 2)


class TestKalmanAndIoUTracking:
    def test_kalman_tracker_2d_constant_velocity(self) -> None:
        kf = tracking.KalmanTracker2D(
            initial_x=0.0, initial_y=0.0, dt=1.0, process_noise=1e-2, measurement_noise=0.5
        )
        vx_true, vy_true = 3.0, -1.5
        for step in range(1, 15):
            px, py = kf.predict()
            assert isinstance(px, float) and isinstance(py, float)
            ux, uy = kf.update(vx_true * step, vy_true * step)
            assert isinstance(ux, float) and isinstance(uy, float)

        state = kf.state()
        assert state.shape == (4,) and state.dtype == np.float64
        assert state[0] == pytest.approx(vx_true * 14, abs=1.5)
        assert state[1] == pytest.approx(vy_true * 14, abs=1.5)
        assert state[2] == pytest.approx(vx_true, abs=0.5)
        assert state[3] == pytest.approx(vy_true, abs=0.5)

        with pytest.raises(ValueError):
            tracking.KalmanTracker2D(dt=0.0)
        with pytest.raises(ValueError):
            tracking.KalmanTracker2D(process_noise=-1.0)
        with pytest.raises(ValueError):
            tracking.KalmanTracker2D(measurement_noise=0.0)

    def test_compute_box_iou(self) -> None:
        assert tracking.compute_box_iou((10, 10, 20, 20), (10, 10, 20, 20)) == pytest.approx(1.0)
        assert tracking.compute_box_iou((0, 0, 10, 10), (20, 20, 10, 10)) == pytest.approx(0.0)
        assert tracking.compute_box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50.0 / 150.0)
        assert tracking.compute_box_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0

    def test_simple_iou_tracker_lifecycle(self) -> None:
        tracker = tracking.SimpleIoUTracker(iou_threshold=0.3, max_missed=1)

        t1 = tracker.update([(10, 10, 40, 40), (100, 100, 40, 40)])
        assert len(t1) == 2
        ids_frame1 = {t["track_id"]: t["box"] for t in t1}
        assert len(ids_frame1) == 2

        # Slight movement preserves track IDs and increments age
        t2 = tracker.update([(14, 12, 40, 40), (104, 98, 40, 40)])
        assert len(t2) == 2
        assert {t["track_id"] for t in t2} == set(ids_frame1.keys())
        assert all(t["age"] == 2 for t in t2)

        # Second object misses 1 frame -> kept (missed == 1 <= max_missed)
        t3 = tracker.update([(18, 14, 40, 40)])
        assert len(t3) == 2

        # Second object misses 2nd consecutive frame -> retired (missed == 2 > max_missed)
        t4 = tracker.update([(22, 16, 40, 40)])
        assert len(t4) == 1
        assert t4[0]["age"] == 4

        with pytest.raises(ValueError):
            tracking.SimpleIoUTracker(iou_threshold=1.5)
        with pytest.raises(ValueError):
            tracking.SimpleIoUTracker(max_missed=-1)
