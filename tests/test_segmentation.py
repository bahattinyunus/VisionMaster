"""Unit tests for src.segmentation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import segmentation as seg


class TestMorphology:
    def test_make_kernel_shapes_and_validation(self) -> None:
        for shape in ("rect", "ellipse", "cross"):
            k = seg.make_kernel(shape=shape, ksize=5)
            assert k.shape == (5, 5)
            assert k.dtype == np.uint8
            assert k.max() == 1

        cross = seg.make_kernel("cross", 3)
        assert np.array_equal(cross, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8))

        with pytest.raises(ValueError):
            seg.make_kernel("diamond", 5)
        with pytest.raises(ValueError):
            seg.make_kernel("rect", 0)

    def test_erode_dilate_open_close_gradient(self) -> None:
        img = np.zeros((64, 64), dtype=np.uint8)
        img[16:48, 16:48] = 255

        eroded = seg.erode(img, ksize=5, iterations=1)
        dilated = seg.dilate(img, ksize=5, iterations=1)
        assert np.count_nonzero(eroded) < np.count_nonzero(img)
        assert np.count_nonzero(dilated) > np.count_nonzero(img)

        # Opening removes isolated small specks while keeping main block
        speckled = img.copy()
        speckled[4:6, 4:6] = 255
        opened = seg.morph_open(speckled, ksize=5)
        assert np.all(opened[4:6, 4:6] == 0)
        assert np.count_nonzero(opened[20:44, 20:44]) == 24 * 24

        # Closing fills a small interior hole
        holed = img.copy()
        holed[30:32, 30:32] = 0
        closed = seg.morph_close(holed, ksize=5)
        assert np.all(closed[30:32, 30:32] == 255)

        # Morphological gradient extracts the square perimeter
        grad = seg.morph_gradient(img, ksize=3)
        assert np.all(grad[22:42, 22:42] == 0)
        assert np.count_nonzero(grad) > 0

    def test_hit_or_miss(self) -> None:
        binary = np.zeros((15, 15), dtype=np.uint8)
        # Draw a 3x3 cross centered at (7, 7)
        binary[7, 6:9] = 255
        binary[6:9, 7] = 255

        pattern = np.array(
            [
                [-1, 1, -1],
                [1, 1, 1],
                [-1, 1, -1],
            ],
            dtype=np.int32,
        )
        hit = seg.hit_or_miss(binary, pattern)
        assert hit.shape == binary.shape
        assert hit[7, 7] == 255
        assert np.count_nonzero(hit) == 1


class TestThresholdingAndSegmentation:
    def test_threshold_otsu(self) -> None:
        bimodal = np.full((64, 64), 40, dtype=np.uint8)
        bimodal[:, 32:] = 210

        thresh, mask = seg.threshold_otsu(bimodal)
        assert 40.0 <= thresh < 210.0
        assert mask.shape == (64, 64)
        assert set(np.unique(mask)).issubset({0, 255})
        assert np.all(mask[:, :32] == 0)
        assert np.all(mask[:, 32:] == 255)

        # Also works on 3-channel BGR input
        thresh_bgr, mask_bgr = seg.threshold_otsu(cv2.cvtColor(bimodal, cv2.COLOR_GRAY2BGR))
        assert thresh_bgr == pytest.approx(thresh)
        assert np.array_equal(mask_bgr, mask)

    def test_threshold_adaptive_and_niblack(self) -> None:
        # Uneven illumination ramp with a bright stripe
        ramp = np.tile(np.linspace(30, 150, 80, dtype=np.uint8), (80, 1))
        ramp[35:45, 10:70] = np.clip(ramp[35:45, 10:70].astype(np.int16) + 70, 0, 255).astype(np.uint8)

        adapt_g = seg.threshold_adaptive(ramp, block_size=15, c=-5, method="gaussian")
        adapt_m = seg.threshold_adaptive(ramp, block_size=15, c=-5, method="mean")
        niblack = seg.threshold_niblack(ramp, window_size=15, k=-0.2)

        for out in (adapt_g, adapt_m, niblack):
            assert out.shape == ramp.shape
            assert out.dtype == np.uint8
            assert set(np.unique(out)).issubset({0, 255})
            assert np.count_nonzero(out[37:43, 15:65]) > 0

        with pytest.raises(ValueError):
            seg.threshold_adaptive(ramp, block_size=10)
        with pytest.raises(ValueError):
            seg.threshold_adaptive(ramp, method="median")

    def test_segment_watershed(self) -> None:
        canvas = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.circle(canvas, (45, 64), 26, (230, 230, 230), -1)
        cv2.circle(canvas, (83, 64), 26, (230, 230, 230), -1)

        markers, vis = seg.segment_watershed(canvas)
        assert markers.shape == (128, 128)
        assert markers.dtype == np.int32
        assert vis.shape == canvas.shape
        assert -1 in markers
        assert np.any(markers >= 2)

    def test_segment_grabcut(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :] = (30, 30, 30)
        cv2.rectangle(img, (25, 25), (75, 75), (20, 220, 220), -1)

        mask, fg = seg.segment_grabcut(img, rect=(15, 15, 70, 70), iter_count=3)
        assert mask.shape == (100, 100)
        assert mask.dtype == np.uint8
        assert set(np.unique(mask)).issubset({0, 255})
        assert fg.shape == img.shape
        # Foreground center is retained, far corner background is masked out
        assert mask[50, 50] == 255
        assert mask[5, 5] == 0
