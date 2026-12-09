"""Unit tests for src.metrics."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src import metrics


def _make_sample_pattern(height: int = 64, width: int = 64) -> np.ndarray:
    """Create a deterministic patterned BGR image for quality/compression metrics."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    b = 128.0 + 80.0 * np.sin(xx * 0.15) * np.cos(yy * 0.15)
    g = 128.0 + 70.0 * np.cos((xx + yy) * 0.12)
    r = 128.0 + 90.0 * np.sin(xx * 0.1 - yy * 0.1)
    img = np.clip(np.stack([b, g, r], axis=-1), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (12, 12), (36, 36), (245, 245, 245), -1)
    return img


class TestImageQualityMetrics:
    def test_mse_psnr_and_ssim_identical_and_noisy(self) -> None:
        img = _make_sample_pattern(64, 64)

        assert metrics.compute_mse(img, img) == 0.0
        assert math.isinf(metrics.compute_psnr(img, img))

        ssim_id, ssim_map_id = metrics.compute_ssim(img, img)
        assert ssim_id == pytest.approx(1.0)
        assert ssim_map_id.shape == (64, 64)

        # Noisy image degrades PSNR and SSIM relative to slight blur vs heavy blur
        rng = np.random.default_rng(11)
        noisy = np.clip(img.astype(np.int16) + rng.integers(-25, 26, size=img.shape), 0, 255).astype(np.uint8)
        mse_val = metrics.compute_mse(img, noisy)
        psnr_val = metrics.compute_psnr(img, noisy)
        ssim_val, ssim_map = metrics.compute_ssim(img, noisy)

        assert mse_val > 0.0
        assert 10.0 < psnr_val < 40.0
        assert -1.0 <= ssim_val < 1.0
        assert ssim_map.shape == (64, 64)

        # Grayscale SSIM also works
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2.5)
        ssim_gray, ssim_gray_map = metrics.compute_ssim(gray, blurred)
        assert ssim_gray_map.shape == gray.shape
        assert 0.0 < ssim_gray < 1.0

        with pytest.raises(ValueError):
            metrics.compute_mse(img, img[:32, :])
        with pytest.raises(ValueError):
            metrics.compute_psnr(img, noisy, max_val=0.0)
        with pytest.raises(ValueError):
            metrics.compute_ssim(img, img, ksize=4)

    def test_compute_blur_score_laplacian(self) -> None:
        sharp = _make_sample_pattern(64, 64)
        blurred = cv2.GaussianBlur(sharp, (11, 11), 3.0)

        score_sharp = metrics.compute_blur_score_laplacian(sharp)
        score_blur = metrics.compute_blur_score_laplacian(blurred)
        assert score_sharp > score_blur > 0.0


class TestSegmentationAndDetectionMetrics:
    def test_mask_iou_and_dice(self) -> None:
        gt = np.zeros((20, 20), dtype=np.uint8)
        gt[4:14, 4:14] = 255  # 10x10 = 100 px

        perfect = metrics.compute_mask_iou_and_dice(gt, gt)
        assert perfect["iou"] == pytest.approx(1.0)
        assert perfect["dice"] == pytest.approx(1.0)
        assert perfect["precision"] == pytest.approx(1.0)
        assert perfect["recall"] == pytest.approx(1.0)
        assert perfect["pixel_accuracy"] == pytest.approx(1.0)

        pred = np.zeros((20, 20), dtype=np.uint8)
        pred[4:14, 9:19] = 1  # 10x10 = 100 px, overlap 10x5 = 50 px
        partial = metrics.compute_mask_iou_and_dice(pred, gt)
        assert partial["iou"] == pytest.approx(50.0 / 150.0)
        assert partial["dice"] == pytest.approx(100.0 / 200.0)
        assert partial["precision"] == pytest.approx(0.5)
        assert partial["recall"] == pytest.approx(0.5)
        assert partial["pixel_accuracy"] == pytest.approx(300.0 / 400.0)

        # Both empty masks return 1.0 across all metrics
        empty = np.zeros((10, 10), dtype=np.uint8)
        empty_res = metrics.compute_mask_iou_and_dice(empty, empty)
        assert all(v == pytest.approx(1.0) for v in empty_res.values())

    def test_compute_average_precision(self) -> None:
        gt_boxes = [(10, 10, 30, 30), (100, 100, 40, 40)]

        # Perfect predictions -> AP = 1.0
        res_perfect = metrics.compute_average_precision(
            pred_boxes=[(10, 10, 30, 30), (100, 100, 40, 40)],
            pred_scores=[0.95, 0.85],
            gt_boxes=gt_boxes,
            iou_threshold=0.5,
        )
        assert res_perfect["ap"] == pytest.approx(1.0)
        assert res_perfect["precisions"] == pytest.approx([1.0, 1.0])
        assert res_perfect["recalls"] == pytest.approx([0.5, 1.0])

        # Mixed TP + FP ordering -> intermediate AP
        res_mixed = metrics.compute_average_precision(
            pred_boxes=[(10, 10, 30, 30), (200, 200, 20, 20), (100, 100, 40, 40)],
            pred_scores=[0.9, 0.8, 0.7],
            gt_boxes=gt_boxes,
            iou_threshold=0.5,
        )
        assert 0.5 < res_mixed["ap"] < 1.0
        assert len(res_mixed["precisions"]) == 3
        assert len(res_mixed["recalls"]) == 3

        # Empty predictions -> AP = 0.0
        res_empty = metrics.compute_average_precision([], [], gt_boxes)
        assert res_empty["ap"] == 0.0

        with pytest.raises(ValueError):
            metrics.compute_average_precision([(0, 0, 10, 10)], [], gt_boxes)


class TestBlockDCTCompression:
    def test_block_dct_compress_quality_tradeoff(self) -> None:
        img = _make_sample_pattern(60, 62)  # Intentionally non-multiple of 8 to test padding
        low_q = metrics.block_dct_compress(img, quality=10)
        high_q = metrics.block_dct_compress(img, quality=90)

        for res in (low_q, high_q):
            assert set(res.keys()) == {"reconstructed", "nonzero_ratio", "psnr", "ssim"}
            assert res["reconstructed"].shape == img.shape
            assert res["reconstructed"].dtype == np.uint8
            assert 0.0 <= res["nonzero_ratio"] <= 1.0

        assert high_q["psnr"] > low_q["psnr"]
        assert high_q["ssim"] > low_q["ssim"]
        assert high_q["nonzero_ratio"] >= low_q["nonzero_ratio"]

        # Grayscale input works too
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_res = metrics.block_dct_compress(gray, quality=50)
        assert gray_res["reconstructed"].shape == gray.shape

        with pytest.raises(ValueError):
            metrics.block_dct_compress(img, quality=0)
        with pytest.raises(ValueError):
            metrics.block_dct_compress(img, quality=101)
