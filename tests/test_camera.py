"""Unit tests for src.camera."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src import camera


class TestOpticsAndProjection:
    def test_camera_intrinsics_matrix_and_fov(self) -> None:
        intr = camera.CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
        k_mat = intr.matrix()
        assert k_mat.shape == (3, 3)
        assert k_mat.dtype == np.float64
        assert np.allclose(k_mat, [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])

        hfov, vfov = intr.fov_degrees()
        assert hfov == pytest.approx(2.0 * math.degrees(math.atan(640.0 / 1200.0)))
        assert vfov == pytest.approx(2.0 * math.degrees(math.atan(480.0 / 1200.0)))
        assert hfov > vfov

        with pytest.raises(ValueError):
            camera.CameraIntrinsics(fx=0.0, fy=500.0, cx=100.0, cy=100.0, width=200, height=200)

    def test_thin_lens_and_depth_of_field(self) -> None:
        d_i = camera.thin_lens_image_distance(focal_length_mm=50.0, object_distance_mm=100.0)
        assert d_i == pytest.approx(100.0)

        with pytest.raises(ValueError):
            camera.thin_lens_image_distance(focal_length_mm=50.0, object_distance_mm=50.0)

        dof = camera.compute_depth_of_field(
            focal_length_mm=50.0, f_number=5.6, focus_distance_mm=3000.0, coc_mm=0.03
        )
        assert set(dof.keys()) == {"hyperfocal_mm", "near_limit_mm", "far_limit_mm", "dof_mm"}
        assert dof["near_limit_mm"] < 3000.0 < dof["far_limit_mm"]
        assert dof["dof_mm"] == pytest.approx(dof["far_limit_mm"] - dof["near_limit_mm"])

        dof_inf = camera.compute_depth_of_field(
            focal_length_mm=50.0, f_number=8.0, focus_distance_mm=20000.0, coc_mm=0.03
        )
        assert math.isinf(dof_inf["far_limit_mm"])
        assert math.isinf(dof_inf["dof_mm"])

    def test_project_points_3d(self) -> None:
        intr = camera.CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
        pts = np.array([[0.0, 0.0, 100.0], [100.0, 0.0, 100.0], [0.0, -50.0, 100.0]])
        uv = camera.project_points_3d(pts, intr)
        assert uv.shape == (3, 2)
        assert np.allclose(uv[0], [320.0, 240.0], atol=1e-4)
        assert np.allclose(uv[1], [820.0, 240.0], atol=1e-4)
        assert np.allclose(uv[2], [320.0, -10.0], atol=1e-4)


class TestBayerNoiseAndISP:
    @pytest.mark.parametrize("method", ["opencv", "bilinear"])
    def test_bayer_mosaic_and_demosaic_preserves_pure_red(self, method: str) -> None:
        # Pure red in BGR is [0, 0, 220]
        pure_red = np.zeros((32, 32, 3), dtype=np.uint8)
        pure_red[:, :, 2] = 220

        raw = camera.simulate_bayer_mosaic(pure_red, pattern="RGGB")
        assert raw.shape == (32, 32)
        assert raw.dtype == np.uint8

        recon = camera.demosaic_bayer(raw, pattern="RGGB", method=method)
        assert recon.shape == (32, 32, 3)
        assert recon.dtype == np.uint8

        # Check interior pixels to avoid border artifacts: red stays strongly red!
        interior = recon[4:-4, 4:-4]
        assert interior[:, :, 2].mean() > 200.0
        assert interior[:, :, 1].mean() < 20.0
        assert interior[:, :, 0].mean() < 20.0

    def test_sensor_noise_and_snr_db(self) -> None:
        clean = np.full((64, 64, 3), 128, dtype=np.uint8)
        low_iso = camera.simulate_sensor_noise(clean, iso=100, base_iso=100, seed=7)
        high_iso = camera.simulate_sensor_noise(clean, iso=3200, base_iso=100, seed=7)

        assert low_iso.shape == clean.shape and low_iso.dtype == np.uint8
        assert high_iso.shape == clean.shape and high_iso.dtype == np.uint8

        snr_low = camera.compute_snr_db(clean, low_iso)
        snr_high = camera.compute_snr_db(clean, high_iso)
        assert snr_low > snr_high
        assert math.isinf(camera.compute_snr_db(clean, clean))

    def test_rolling_shutter_skews_vertical_line(self) -> None:
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, 30:34, :] = 255
        skewed = camera.simulate_rolling_shutter(img, horizontal_shift_per_row=0.4)
        assert skewed.shape == img.shape
        top_x = float(np.argmax(skewed[4, :, 0]))
        bot_x = float(np.argmax(skewed[59, :, 0]))
        assert bot_x > top_x

    def test_white_balance_gamma_and_isp_pipeline(self) -> None:
        # Warm/blue-deficient test image
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[:, :, 0] = 60
        img[:, :, 1] = 120
        img[:, :, 2] = 180

        wb_gw = camera.apply_white_balance(img, method="gray_world")
        wb_wp = camera.apply_white_balance(img, method="white_patch")
        assert abs(float(wb_gw[:, :, 0].mean()) - float(wb_gw[:, :, 2].mean())) < 3.0
        assert wb_wp[:, :, 0].max() >= 250

        gamma_img = camera.apply_gamma_encoding(img, gamma=2.2)
        assert gamma_img.mean() > img.mean()

        raw = camera.simulate_bayer_mosaic(img, pattern="RGGB")
        stages = camera.run_isp_pipeline(raw, pattern="RGGB", black_level=4, denoise_h=3.0)
        assert set(stages.keys()) == {
            "raw",
            "black_corrected",
            "demosaiced",
            "white_balanced",
            "gamma_corrected",
            "final",
        }
        assert stages["final"].shape == (32, 32, 3)


class TestDistortionAndCalibration:
    def test_simulate_lens_distortion(self) -> None:
        grid = np.zeros((96, 96, 3), dtype=np.uint8)
        for p in range(16, 96, 16):
            cv2.line(grid, (p, 0), (p, 95), (255, 255, 255), 1)
            cv2.line(grid, (0, p), (95, p), (255, 255, 255), 1)

        distorted = camera.simulate_lens_distortion(grid, k1=-0.35, k2=0.05)
        assert distorted.shape == grid.shape
        assert not np.array_equal(distorted, grid)

    def test_synthetic_calibration_and_undistort(self) -> None:
        views, gt_k, gt_dist = camera.generate_synthetic_calibration_views(
            pattern_size=(7, 5),
            num_views=6,
            image_size=(320, 240),
            k1=-0.22,
            k2=0.04,
            seed=42,
        )
        assert len(views) == 6
        assert gt_k.shape == (3, 3)

        calib = camera.calibrate_camera_from_images(views, pattern_size=(7, 5), square_size_mm=25.0)
        assert calib["valid_views"] >= 5
        assert calib["mean_reprojection_error"] < 1.5
        assert calib["camera_matrix"].shape == (3, 3)

        undist = camera.undistort_image(views[0], calib["camera_matrix"], calib["dist_coeffs"])
        assert undist.shape == views[0].shape
        assert undist.dtype == views[0].dtype
