"""Unit tests for VisionMaster v3.0 advanced camera & optics functions in src.camera."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import camera


class TestVignettingAndAberration:
    def test_simulate_vignetting_and_correct_flat_field(self) -> None:
        uniform = np.full((80, 100, 3), 200, dtype=np.uint8)
        vignetted = camera.simulate_vignetting(uniform, strength=0.7)
        assert vignetted.shape == uniform.shape
        assert vignetted.dtype == np.uint8

        # Center remains bright while corners darken noticeably
        center_val = float(vignetted[40, 50].mean())
        corner_val = float(vignetted[0, 0].mean())
        assert center_val > corner_val + 40.0

        # Zero strength leaves image unchanged
        unchanged = camera.simulate_vignetting(uniform, strength=0.0)
        assert np.array_equal(unchanged, uniform)

        # Flat-field correction restores uniform illumination from vignetted reference
        corrected = camera.correct_flat_field(vignetted, vignetted.astype(np.float64))
        assert corrected.shape == uniform.shape
        assert corrected.dtype == np.uint8
        assert float(corrected.std()) < float(vignetted.std()) * 0.25

        with pytest.raises(ValueError):
            camera.simulate_vignetting(uniform, strength=1.5)
        with pytest.raises(ValueError):
            camera.correct_flat_field(uniform, uniform[:40, :])

    def test_simulate_chromatic_aberration(self) -> None:
        # White vertical bar on black background exhibits R/B color fringing near edges
        img = np.zeros((96, 96, 3), dtype=np.uint8)
        img[20:76, 16:28, :] = 240
        img[20:76, 68:80, :] = 240

        ca = camera.simulate_chromatic_aberration(img, red_scale=1.06, blue_scale=0.94)
        assert ca.shape == img.shape
        assert ca.dtype == np.uint8
        # Green channel stays unscaled, while B and R channels separate at off-center edges
        assert np.array_equal(ca[:, :, 1], img[:, :, 1])
        assert not np.array_equal(ca[:, :, 0], ca[:, :, 2])

        with pytest.raises(ValueError):
            camera.simulate_chromatic_aberration(img[:, :, 0])
        with pytest.raises(ValueError):
            camera.simulate_chromatic_aberration(img, red_scale=0.0)


class TestMTFSlantedEdge:
    def test_compute_mtf_slanted_edge_sharp_vs_blurred(self) -> None:
        # Synthesize a clean ~6-degree slanted step edge on a 128x128 patch
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        edge_pos = 64.0 + 0.1 * (yy - h / 2.0)
        sharp = np.where(xx >= edge_pos, 230.0, 25.0).astype(np.uint8)
        blurred = cv2.GaussianBlur(sharp, (9, 9), 2.2)

        res_sharp = camera.compute_mtf_slanted_edge(sharp)
        res_blur = camera.compute_mtf_slanted_edge(blurred)

        for res in (res_sharp, res_blur):
            assert set(res.keys()) == {"esf", "lsf", "frequencies", "mtf", "mtf50"}
            assert res["esf"].ndim == 1 and res["lsf"].ndim == 1
            assert len(res["frequencies"]) == len(res["mtf"])
            assert res["mtf"][0] == pytest.approx(1.0, abs=1e-6)
            assert 0.0 <= res["mtf50"] <= 0.5

        assert res_sharp["mtf50"] > res_blur["mtf50"]

        # 3-channel BGR input is also supported
        res_bgr = camera.compute_mtf_slanted_edge(cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR))
        assert res_bgr["mtf50"] == pytest.approx(res_sharp["mtf50"], abs=1e-4)


class TestHDRAndToneMapping:
    def test_fuse_hdr_mertens_and_tone_map_reinhard(self) -> None:
        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        radiance = np.stack(
            [
                np.exp((xx / w) * 3.0) * 0.2,
                np.exp((yy / h) * 3.0) * 0.3,
                np.exp(((xx + yy) / (w + h)) * 3.5) * 0.25,
            ],
            axis=-1,
        ).astype(np.float32)

        low_exp = np.clip(radiance * 15.0, 0, 255).astype(np.uint8)
        mid_exp = np.clip(radiance * 60.0, 0, 255).astype(np.uint8)
        high_exp = np.clip(radiance * 180.0, 0, 255).astype(np.uint8)

        fused = camera.fuse_hdr_mertens([low_exp, mid_exp, high_exp])
        assert fused.shape == (h, w, 3)
        assert fused.dtype == np.uint8
        assert fused.std() > 5.0

        toned = camera.tone_map_reinhard(radiance, gamma=2.2, intensity=0.0)
        assert toned.shape == (h, w, 3)
        assert toned.dtype == np.uint8

        with pytest.raises(ValueError):
            camera.fuse_hdr_mertens([low_exp])
        with pytest.raises(ValueError):
            camera.tone_map_reinhard(-radiance)


class TestMotionBlurAndWienerDeconvolution:
    def test_simulate_motion_blur_and_wiener_restore(self) -> None:
        clean = np.zeros((96, 96, 3), dtype=np.uint8)
        cv2.rectangle(clean, (20, 20), (76, 76), (220, 180, 60), -1)
        cv2.circle(clean, (48, 48), 16, (30, 50, 240), -1)
        cv2.line(clean, (10, 84), (86, 12), (245, 245, 245), 2)

        blurred, psf = camera.simulate_motion_blur(clean, kernel_size=11, angle_deg=15.0)
        assert blurred.shape == clean.shape and blurred.dtype == np.uint8
        assert psf.shape == (11, 11) and psf.dtype == np.float64
        assert float(psf.sum()) == pytest.approx(1.0, abs=1e-6)

        restored = camera.wiener_deconvolution(blurred, psf, k=0.005)
        assert restored.shape == clean.shape
        assert restored.dtype == np.uint8

        mse_blur = float(np.mean((clean.astype(np.float64) - blurred.astype(np.float64)) ** 2))
        mse_restored = float(np.mean((clean.astype(np.float64) - restored.astype(np.float64)) ** 2))
        assert mse_restored < mse_blur

        with pytest.raises(ValueError):
            camera.simulate_motion_blur(clean, kernel_size=0)
        with pytest.raises(ValueError):
            camera.wiener_deconvolution(blurred, psf, k=-0.1)
