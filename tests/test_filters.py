"""Unit tests for src.filters."""

from __future__ import annotations

import numpy as np
import pytest

from src import filters


def _make_step_image(height: int = 48, width: int = 48) -> np.ndarray:
    """Create a deterministic grayscale image with a sharp vertical step edge."""
    img = np.full((height, width), 40, dtype=np.uint8)
    img[:, width // 2 :] = 210
    return img


class TestSpatialFilters:
    def test_convolve2d_manual_identity_and_flip(self) -> None:
        gray = np.arange(36, dtype=np.uint8).reshape(6, 6) * 5
        identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float64)
        out_gray = filters.convolve2d_manual(gray, identity, padding="reflect")
        assert out_gray.dtype == np.uint8
        assert np.array_equal(out_gray, gray)

        bgr = np.stack([gray, gray // 2, np.clip(gray + 10, 0, 255)], axis=-1)
        out_bgr = filters.convolve2d_manual(bgr, identity, padding="edge")
        assert out_bgr.shape == bgr.shape
        assert np.array_equal(out_bgr, bgr)

        # Verify true 2D convolution (kernel flip) using an asymmetric impulse kernel
        impulse = np.zeros((7, 7), dtype=np.uint8)
        impulse[3, 3] = 100
        asym = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float64)
        conv_res = filters.convolve2d_manual(impulse, asym, padding="zero", return_float=True)
        assert conv_res.dtype == np.float64
        # Flipping top-left kernel weight puts I[3,3] * K[-1,-1] response at (2, 2)
        assert conv_res[2, 2] == pytest.approx(100.0)
        assert conv_res[4, 4] == pytest.approx(0.0)

    def test_convolve2d_manual_return_float_and_errors(self) -> None:
        step = _make_step_image(16, 16)
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        grad = filters.convolve2d_manual(step, sobel_x, padding="reflect", return_float=True)
        assert grad.dtype == np.float64
        # True convolution flips Sobel X, so an upward step yields negative values
        assert grad.min() < 0

        # Reversed step produces positive float values
        rev_step = step[:, ::-1]
        grad_pos = filters.convolve2d_manual(rev_step, sobel_x, padding="reflect", return_float=True)
        assert grad_pos.max() > 0

        with pytest.raises(ValueError):
            filters.convolve2d_manual(step, np.ones((3, 3)), padding="invalid")

    def test_gaussian_kernel_2d(self) -> None:
        kernel = filters.gaussian_kernel_2d(ksize=5, sigma=1.2)
        assert kernel.shape == (5, 5)
        assert kernel.dtype == np.float64
        assert np.sum(kernel) == pytest.approx(1.0, abs=1e-9)
        assert kernel[2, 2] == kernel.max()
        assert np.allclose(kernel, kernel.T)

        with pytest.raises(ValueError):
            filters.gaussian_kernel_2d(ksize=4, sigma=1.0)
        with pytest.raises(ValueError):
            filters.gaussian_kernel_2d(ksize=5, sigma=0.0)

    def test_blur_filters_and_salt_pepper(self) -> None:
        step = _make_step_image(48, 48)
        box = filters.apply_box_blur(step, ksize=5)
        gauss = filters.apply_gaussian_blur(step, ksize=5, sigma=1.5)
        assert box.shape == step.shape
        assert gauss.shape == step.shape
        # Smoothing softens the sharp transition around column 24
        assert box[24, 24] < 210 and box[24, 23] > 40
        assert gauss[24, 24] < 210 and gauss[24, 23] > 40

        # Median blur removes isolated salt-and-pepper impulses cleanly
        noisy = np.full((32, 32), 120, dtype=np.uint8)
        noisy[8, 8] = 255
        noisy[20, 20] = 0
        med = filters.apply_median_blur(noisy, ksize=3)
        assert med[8, 8] == 120
        assert med[20, 20] == 120

        # Bilateral filter reduces small texture noise while keeping step edge sharper than wide box blur
        rng = np.random.default_rng(42)
        noisy_step = np.clip(
            step.astype(np.int16) + rng.integers(-8, 9, size=step.shape),
            0,
            255,
        ).astype(np.uint8)
        bilat = filters.apply_bilateral_filter(noisy_step, d=9, sigma_color=40, sigma_space=40)
        assert bilat.shape == step.shape
        # Left flat region variance decreases after bilateral filtering
        assert bilat[:, :16].std() < noisy_step[:, :16].std()
        # Step jump across the boundary remains strong
        assert float(bilat[:, 28:].mean() - bilat[:, :20].mean()) > 150.0

    def test_unsharp_mask(self) -> None:
        step = _make_step_image(48, 48)
        # Mildly blurred image becomes sharper after unsharp masking
        soft = filters.apply_gaussian_blur(step, ksize=5, sigma=1.2)
        sharp = filters.unsharp_mask(soft, ksize=5, sigma=1.2, amount=1.5)
        assert sharp.shape == soft.shape
        assert sharp.dtype == np.uint8

        edge_grad_soft = np.abs(np.diff(soft.astype(np.float64), axis=1)).max()
        edge_grad_sharp = np.abs(np.diff(sharp.astype(np.float64), axis=1)).max()
        assert edge_grad_sharp > edge_grad_soft

        noop = filters.unsharp_mask(soft, ksize=5, sigma=1.2, amount=0.0)
        assert np.array_equal(noop, soft)

        with pytest.raises(ValueError):
            filters.unsharp_mask(soft, amount=-0.5)


class TestFrequencyFilters:
    def test_compute_dft_spectrum(self) -> None:
        img = _make_step_image(64, 64)
        fshift, mag = filters.compute_dft_spectrum(img)
        assert fshift.shape == (64, 64)
        assert np.iscomplexobj(fshift)
        assert mag.shape == (64, 64)
        assert mag.dtype == np.uint8
        # Centered DC component is bright
        assert mag[32, 32] > mag[0, 0]

    @pytest.mark.parametrize("gaussian", [True, False])
    def test_frequency_filter_modes(self, gaussian: bool) -> None:
        # High-frequency checkerboard superimposed on a DC offset
        yy, xx = np.indices((64, 64))
        checker = (((xx + yy) % 2) * 80 + 80).astype(np.uint8)

        lp = filters.frequency_filter(checker, filter_type="lowpass", cutoff=8.0, gaussian=gaussian)
        hp = filters.frequency_filter(checker, filter_type="highpass", cutoff=8.0, gaussian=gaussian)
        bp = filters.frequency_filter(checker, filter_type="bandpass", cutoff=12.0, gaussian=gaussian)

        for out in (lp, hp, bp):
            assert out.shape == (64, 64)
            assert out.dtype == np.uint8

        # Lowpass removes checkerboard oscillation; highpass preserves high-freq energy & removes DC
        assert lp.std() < checker.std()
        assert hp.mean() < checker.mean()

    def test_frequency_filter_invalid_type(self) -> None:
        img = _make_step_image(32, 32)
        with pytest.raises(ValueError):
            filters.frequency_filter(img, filter_type="notch", cutoff=10.0)
