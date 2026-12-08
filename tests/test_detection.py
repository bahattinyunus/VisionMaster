"""Unit tests for src.detection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import detection


def _make_square_image(size: int = 128) -> np.ndarray:
    """Create a BGR image containing a bright crisp white square on black."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.rectangle(img, (32, 32), (96, 96), (255, 255, 255), thickness=-1)
    return img


def _make_checkerboard(size: int = 160, tile: int = 20) -> np.ndarray:
    """Create a high-contrast checkerboard BGR image rich in corners/keypoints."""
    yy, xx = np.indices((size, size))
    board = (((yy // tile) + (xx // tile)) % 2) * 230 + 10
    gray = board.astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class TestEdgesCornersContours:
    def test_detect_edges_canny(self) -> None:
        sq = _make_square_image(100)
        edges_bgr = detection.detect_edges_canny(sq, 50, 150)
        edges_gray = detection.detect_edges_canny(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), 50, 150)

        assert edges_bgr.shape == (100, 100)
        assert edges_bgr.dtype == np.uint8
        assert set(np.unique(edges_bgr)).issubset({0, 255})
        assert np.count_nonzero(edges_bgr) > 100
        assert np.array_equal(edges_bgr, edges_gray)

    def test_detect_corners_harris_bgr_and_gray(self) -> None:
        sq_bgr = _make_square_image(128)
        sq_gray = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2GRAY)

        out_bgr = detection.detect_corners_harris(sq_bgr)
        out_gray = detection.detect_corners_harris(sq_gray)

        for out in (out_bgr, out_gray):
            assert out.shape == (128, 128, 3)
            assert out.dtype == np.uint8
            red_mask = (out[:, :, 0] == 0) & (out[:, :, 1] == 0) & (out[:, :, 2] == 255)
            assert np.count_nonzero(red_mask) >= 4
            # Check that a corner near (32, 32) is marked
            assert np.any(red_mask[28:37, 28:37])

    def test_find_contours(self) -> None:
        canvas = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(canvas, (15, 20), (55, 80), 255, thickness=-1)
        cv2.rectangle(canvas, (90, 30), (140, 95), 255, thickness=-1)

        contours_bin = detection.find_contours(canvas)
        contours_01 = detection.find_contours((canvas > 0).astype(np.uint8))
        contours_bgr = detection.find_contours(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))

        assert len(contours_bin) == 2
        assert len(contours_01) == 2
        assert len(contours_bgr) == 2

    def test_sobel_and_scharr_gradients(self) -> None:
        # Pure vertical edge at x = 40
        img = np.zeros((80, 80), dtype=np.uint8)
        img[:, 40:] = 200

        for fn in (detection.sobel_gradients, detection.scharr_gradients):
            gx, gy, mag = fn(img)
            assert gx.shape == (80, 80) and gx.dtype == np.float64
            assert gy.shape == (80, 80) and gy.dtype == np.float64
            assert mag.shape == (80, 80) and mag.dtype == np.uint8
            assert np.max(np.abs(gx[:, 38:43])) > 0
            assert np.max(np.abs(gy[10:70, :])) == pytest.approx(0.0)
            assert mag[:, 40].max() == 255


class TestKeypointsAndHough:
    def test_orb_sift_and_matching(self) -> None:
        board1 = _make_checkerboard(160, 20)
        # Slightly translated version
        M = np.float32([[1, 0, 6], [0, 1, 4]])
        board2 = cv2.warpAffine(board1, M, (160, 160))

        kp1, desc1 = detection.detect_and_describe_orb(board1, n_features=200)
        kp2, desc2 = detection.detect_and_describe_orb(board2, n_features=200)
        assert len(kp1) > 0 and desc1 is not None
        assert desc1.dtype == np.uint8

        orb_matches = detection.match_features(desc1, desc2, norm_type="hamming", ratio_thresh=0.8)
        assert len(orb_matches) > 0
        assert all(isinstance(m, cv2.DMatch) for m in orb_matches)

        skp1, sdesc1 = detection.detect_and_describe_sift(board1, n_features=150)
        skp2, sdesc2 = detection.detect_and_describe_sift(board2, n_features=150)
        assert len(skp1) > 0 and sdesc1 is not None
        assert sdesc1.dtype == np.float32
        assert sdesc1.shape[1] == 128

        sift_matches = detection.match_features(sdesc1, sdesc2, norm_type="l2", ratio_thresh=0.8)
        assert len(sift_matches) > 0

        assert detection.match_features(None, desc2) == []
        with pytest.raises(ValueError):
            detection.match_features(desc1, desc2, norm_type="cosine")

    def test_detect_lines_hough(self) -> None:
        canvas = np.zeros((160, 160), dtype=np.uint8)
        cv2.line(canvas, (20, 40), (140, 40), 255, thickness=2)
        cv2.line(canvas, (30, 120), (130, 60), 255, thickness=2)

        lines = detection.detect_lines_hough(
            canvas, threshold=25, min_line_length=30, max_line_gap=10
        )
        assert len(lines) >= 2
        assert all(len(seg) == 4 and all(isinstance(v, int) for v in seg) for seg in lines)

    def test_detect_circles_hough(self) -> None:
        canvas = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(canvas, (100, 100), 40, 255, thickness=3)

        circles = detection.detect_circles_hough(
            canvas, dp=1.2, min_dist=30, param1=80, param2=20, min_radius=25, max_radius=55
        )
        assert len(circles) >= 1
        cx, cy, r = circles[0]
        assert abs(cx - 100) <= 5
        assert abs(cy - 100) <= 5
        assert abs(r - 40) <= 5
