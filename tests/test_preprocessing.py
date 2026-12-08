"""Unit tests for src.preprocessing and src.utils."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from src import preprocessing as pp
from src import utils


def _make_bgr_gradient(height: int = 64, width: int = 80) -> np.ndarray:
    """Create a deterministic BGR gradient image with distinct channels."""
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    b = np.broadcast_to(x, (height, width)).copy()
    g = np.broadcast_to(y, (height, width)).copy()
    r = ((b.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


class TestUtils:
    def test_bgr_to_rgb_conversions(self) -> None:
        bgr = np.zeros((10, 12, 3), dtype=np.uint8)
        bgr[:, :, 0] = 10   # B
        bgr[:, :, 1] = 20   # G
        bgr[:, :, 2] = 200  # R

        rgb = utils.bgr_to_rgb(bgr)
        assert rgb.shape == bgr.shape
        assert np.array_equal(rgb[:, :, 0], bgr[:, :, 2])
        assert np.array_equal(rgb[:, :, 1], bgr[:, :, 1])
        assert np.array_equal(rgb[:, :, 2], bgr[:, :, 0])

        bgra = np.dstack([bgr, np.full((10, 12), 128, dtype=np.uint8)])
        rgba = utils.bgr_to_rgb(bgra)
        assert rgba.shape == (10, 12, 4)
        assert np.array_equal(rgba[:, :, 0], bgr[:, :, 2])
        assert np.array_equal(rgba[:, :, 3], bgra[:, :, 3])

        gray = np.arange(20, dtype=np.uint8).reshape(4, 5)
        assert np.array_equal(utils.bgr_to_rgb(gray), gray)

        with pytest.raises(ValueError):
            utils.bgr_to_rgb(np.empty((0, 0, 3), dtype=np.uint8))

    def test_save_and_load_unicode_filename(self, tmp_path: Path) -> None:
        img = _make_bgr_gradient(48, 64)
        unicode_dir = tmp_path / "türkçe_klasör_şğıöç"
        unicode_file = unicode_dir / "örnek_görüntü_ŞĞIÖÇ.png"

        saved_path = utils.save_image(img, unicode_file)
        assert saved_path.is_file()

        loaded_pp = pp.load_image(unicode_file)
        loaded_utils = utils.load_image(unicode_file)
        assert loaded_pp.shape == img.shape
        assert np.array_equal(loaded_pp, img)
        assert np.array_equal(loaded_utils, img)

    def test_save_image_invalid_inputs(self, tmp_path: Path) -> None:
        img = _make_bgr_gradient(16, 16)
        with pytest.raises(ValueError):
            utils.save_image(img, tmp_path / "no_extension")
        with pytest.raises(ValueError):
            utils.save_image(np.empty((0, 0), dtype=np.uint8), tmp_path / "empty.png")

    def test_get_sample_path(self) -> None:
        resolved = Path(utils.get_sample_path("test_sample.png"))
        assert resolved.name == "test_sample.png"
        assert resolved.parent.name == "samples"
        assert resolved.parent.parent.name == "data"

    def test_headless_visualization_helpers(self, tmp_path: Path) -> None:
        bgr = _make_bgr_gradient(40, 50)
        gray = pp.to_grayscale(bgr)

        single_out = tmp_path / "çıktı" / "show_single.png"
        grid_out = tmp_path / "çıktı" / "compare_grid.png"
        hist_gray_out = tmp_path / "çıktı" / "hist_gray.png"
        hist_bgr_out = tmp_path / "çıktı" / "hist_bgr.png"

        utils.show_image(bgr, title="BGR", save_path=single_out, show=False)
        utils.compare_images(
            [bgr, gray],
            titles=["BGR", "Gray"],
            rows=1,
            cols=2,
            save_path=grid_out,
            show=False,
        )
        utils.plot_histogram(gray, title="Gray Hist", save_path=hist_gray_out, show=False)
        utils.plot_histogram(bgr, title="BGR Hist", save_path=hist_bgr_out, show=False)

        for p in (single_out, grid_out, hist_gray_out, hist_bgr_out):
            assert p.is_file()
            assert p.stat().st_size > 0


class TestPreprocessing:
    def test_load_image_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            pp.load_image(tmp_path / "olmayan_dosya.png")

    def test_to_grayscale_variants(self) -> None:
        bgr = _make_bgr_gradient(24, 32)
        gray = pp.to_grayscale(bgr)
        assert gray.ndim == 2
        assert gray.shape == (24, 32)
        assert gray.dtype == np.uint8

        gray_copy = pp.to_grayscale(gray)
        assert gray_copy.shape == (24, 32)
        assert np.array_equal(gray_copy, gray)
        assert gray_copy is not gray

        bgra = np.dstack([bgr, np.full((24, 32), 255, dtype=np.uint8)])
        assert pp.to_grayscale(bgra).shape == (24, 32)

    def test_resize_image_aspect_and_explicit(self) -> None:
        img = _make_bgr_gradient(60, 120)

        w_only = pp.resize_image(img, width=60)
        assert w_only.shape == (30, 60, 3)

        h_only = pp.resize_image(img, height=30)
        assert h_only.shape == (30, 60, 3)

        exact = pp.resize_image(img, width=50, height=50)
        assert exact.shape == (50, 50, 3)

        same = pp.resize_image(img)
        assert same.shape == img.shape
        assert same is not img

        with pytest.raises(ValueError):
            pp.resize_image(img, width=0)
        with pytest.raises(ValueError):
            pp.resize_image(img, height=-5)

    def test_clahe_grayscale_and_color(self) -> None:
        # Low-contrast grayscale patch with subtle gradient
        low_contrast = np.linspace(110, 140, 64 * 64, dtype=np.uint8).reshape(64, 64)
        clahe_gray = pp.apply_clahe(low_contrast, clip_limit=3.0, tile_grid_size=(4, 4))
        assert clahe_gray.shape == (64, 64)
        assert clahe_gray.dtype == np.uint8
        assert clahe_gray.std() > low_contrast.std()

        low_bgr = np.stack([low_contrast, low_contrast, low_contrast], axis=-1)
        clahe_bgr = pp.apply_clahe_color(low_bgr, clip_limit=3.0, tile_grid_size=(4, 4))
        assert clahe_bgr.shape == low_bgr.shape
        assert clahe_bgr.dtype == np.uint8
        assert clahe_bgr.std() > low_bgr.std()

    def test_convert_color_space(self) -> None:
        bgr = _make_bgr_gradient(32, 32)
        for space in ("HSV", "hsv", "LAB", "YCrCb", "RGB"):
            out = pp.convert_color_space(bgr, target=space)
            assert out.shape == (32, 32, 3)

        gray = pp.convert_color_space(bgr, target="GRAY")
        assert gray.shape == (32, 32)

        with pytest.raises(ValueError):
            pp.convert_color_space(bgr, target="CMYK")

    def test_equalize_histogram(self) -> None:
        low_gray = np.linspace(90, 150, 48 * 48, dtype=np.uint8).reshape(48, 48)
        eq_gray = pp.equalize_histogram(low_gray)
        assert eq_gray.shape == (48, 48)
        assert eq_gray.dtype == np.uint8
        assert int(eq_gray.max()) - int(eq_gray.min()) > int(low_gray.max()) - int(low_gray.min())

        low_bgr = np.stack([low_gray, low_gray, low_gray], axis=-1)
        eq_bgr = pp.equalize_histogram(low_bgr)
        assert eq_bgr.shape == (48, 48, 3)
        assert eq_bgr.dtype == np.uint8

    def test_adjust_gamma(self) -> None:
        mid = np.full((32, 32, 3), 120, dtype=np.uint8)
        brighter = pp.adjust_gamma(mid, gamma=2.0)
        darker = pp.adjust_gamma(mid, gamma=0.5)
        identity = pp.adjust_gamma(mid, gamma=1.0)

        assert brighter.mean() > mid.mean()
        assert darker.mean() < mid.mean()
        assert np.array_equal(identity, mid)

        with pytest.raises(ValueError):
            pp.adjust_gamma(mid, gamma=0.0)
        with pytest.raises(ValueError):
            pp.adjust_gamma(mid, gamma=-1.5)

    def test_compare_interpolations(self) -> None:
        img = _make_bgr_gradient(20, 30)
        results = pp.compare_interpolations(img, scale=2.0)
        assert set(results.keys()) == {"nearest", "bilinear", "bicubic", "lanczos"}
        for resized in results.values():
            assert resized.shape == (40, 60, 3)

        with pytest.raises(ValueError):
            pp.compare_interpolations(img, scale=0.0)
