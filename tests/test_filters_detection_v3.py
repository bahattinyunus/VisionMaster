"""Unit tests for VisionMaster v3.0 additions in src.filters and src.detection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import detection, filters


class TestFiltersV3:
    def test_gabor_filter_bank_orientations(self) -> None:
        # Vertical stripes should respond strongly to horizontal-frequency Gabor orientation
        yy, xx = np.indices((64, 64))
        stripes = (128.0 + 100.0 * np.sin(2.0 * np.pi * xx / 10.0)).astype(np.uint8)

        responses = filters.gabor_filter_bank(
            stripes, orientations=4, ksize=15, sigma=3.0, lambd=10.0, gamma=0.5
        )
        assert len(responses) == 4
        for resp in responses:
            assert resp.shape == (64, 64)
            assert resp.dtype == np.uint8

        # theta=0 (index 0) aligns with vertical bars, yielding stronger energy than theta=pi/2 (index 2)
        assert float(responses[0].mean()) > float(responses[2].mean())

        with pytest.raises(ValueError):
            filters.gabor_filter_bank(stripes, orientations=0)

    def test_apply_laplacian_sharpen(self) -> None:
        step = np.full((48, 48, 3), 50, dtype=np.uint8)
        step[:, 24:] = 200
        soft = filters.apply_gaussian_blur(step, ksize=5, sigma=1.2)

        sharp = filters.apply_laplacian_sharpen(soft, alpha=0.8)
        assert sharp.shape == soft.shape
        assert sharp.dtype == np.uint8

        grad_soft = np.abs(np.diff(soft[:, :, 0].astype(np.float64), axis=1)).max()
        grad_sharp = np.abs(np.diff(sharp[:, :, 0].astype(np.float64), axis=1)).max()
        assert grad_sharp > grad_soft

        noop = filters.apply_laplacian_sharpen(soft, alpha=0.0)
        assert np.array_equal(noop, soft)

        with pytest.raises(ValueError):
            filters.apply_laplacian_sharpen(soft, alpha=-0.2)

    def test_notch_reject_filter_removes_periodic_interference(self) -> None:
        h, w = 64, 64
        yy, xx = np.indices((h, w)).astype(np.float64)
        clean = np.full((h, w), 140.0, dtype=np.float64)
        # Periodic frequency at (dx=8, dy=0) cycles across 64 pixels -> freq = 8/64
        sine_wave = 50.0 * np.cos(2.0 * np.pi * (8.0 * xx / w))
        corrupted = np.clip(clean + sine_wave, 0, 255).astype(np.uint8)

        filtered = filters.notch_reject_filter(corrupted, centers=[(8, 0)], radius=4.0)
        assert filtered.shape == (h, w)
        assert filtered.dtype == np.uint8
        assert float(filtered.std()) < float(corrupted.std()) * 0.5

    def test_gaussian_and_laplacian_pyramids(self) -> None:
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.circle(img, (32, 32), 18, (40, 180, 240), -1)

        g_pyr = filters.build_gaussian_pyramid(img, levels=4)
        assert len(g_pyr) == 4
        assert [lvl.shape[:2] for lvl in g_pyr] == [(64, 64), (32, 32), (16, 16), (8, 8)]

        l_pyr = filters.build_laplacian_pyramid(img, levels=4)
        assert len(l_pyr) == 4
        assert all(lvl.dtype == np.float32 for lvl in l_pyr)
        assert [lvl.shape[:2] for lvl in l_pyr] == [(64, 64), (32, 32), (16, 16), (8, 8)]

        # Reconstruct level 0 from Laplacian pyramid
        recon = l_pyr[-1]
        for lvl in reversed(l_pyr[:-1]):
            recon = cv2.pyrUp(recon, dstsize=(lvl.shape[1], lvl.shape[0])) + lvl
        assert np.allclose(recon, img.astype(np.float32), atol=1.0)


class TestDetectionV3:
    def test_detect_corners_shi_tomasi(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (25, 25), (75, 75), (255, 255, 255), -1)

        corners = detection.detect_corners_shi_tomasi(
            img, max_corners=20, quality_level=0.05, min_distance=10.0
        )
        assert corners.ndim == 2 and corners.shape[1] == 2
        assert corners.dtype == np.float32
        assert len(corners) >= 4

        # Uniform image returns empty (0, 2) array
        empty = detection.detect_corners_shi_tomasi(np.full((40, 40), 128, dtype=np.uint8))
        assert empty.shape == (0, 2) and empty.dtype == np.float32

    def test_estimate_homography_ransac(self) -> None:
        yy, xx = np.indices((160, 160))
        board1 = ((((yy // 20) + (xx // 20)) % 2) * 230 + 10).astype(np.uint8)
        M = np.float32([[1.0, 0.05, 8.0], [-0.03, 1.0, 5.0]])
        board2 = cv2.warpAffine(board1, M, (160, 160))

        kp1, des1 = detection.detect_and_describe_orb(board1, n_features=200)
        kp2, des2 = detection.detect_and_describe_orb(board2, n_features=200)
        matches = detection.match_features(des1, des2, norm_type="hamming", ratio_thresh=0.8)

        H, mask = detection.estimate_homography_ransac(kp1, kp2, matches, ransac_thresh=5.0)
        assert H is not None and H.shape == (3, 3)
        assert mask is not None and int(mask.sum()) >= 4

        # Too few matches returns (None, None)
        assert detection.estimate_homography_ransac(kp1, kp2, matches[:3]) == (None, None)

    def test_match_template_normalized(self) -> None:
        rng = np.random.default_rng(88)
        scene = rng.integers(20, 100, size=(120, 160, 3), dtype=np.uint8)
        cv2.circle(scene, (95, 65), 14, (240, 220, 30), -1)
        cv2.rectangle(scene, (82, 52), (108, 78), (20, 200, 240), 2)

        template = scene[48:82, 78:112].copy()
        res = detection.match_template_normalized(scene, template)

        assert set(res.keys()) == {"score", "top_left", "bottom_right", "response_map"}
        assert res["score"] > 0.99
        assert res["top_left"] == (78, 48)
        assert res["bottom_right"] == (112, 82)
        assert res["response_map"].ndim == 2

        with pytest.raises(ValueError):
            detection.match_template_normalized(template, scene)

    def test_describe_contour_moments(self) -> None:
        canvas = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(canvas, (60, 60), 30, 255, -1)
        contours = detection.find_contours(canvas)
        assert len(contours) == 1

        desc = detection.describe_contour_moments(contours[0])
        assert set(desc.keys()) == {
            "moments",
            "area",
            "perimeter",
            "centroid",
            "circularity",
            "hu_moments",
        }
        assert desc["area"] > 2500.0
        assert desc["perimeter"] > 150.0
        assert desc["centroid"][0] == pytest.approx(60.0, abs=1.5)
        assert desc["centroid"][1] == pytest.approx(60.0, abs=1.5)
        assert 0.8 <= desc["circularity"] <= 1.05
        assert desc["hu_moments"].shape == (7,)
        assert desc["hu_moments"].dtype == np.float64
