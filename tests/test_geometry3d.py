"""Unit tests for src.geometry3d."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import geometry3d


def _make_textured_scene(width: int = 360, height: int = 240) -> np.ndarray:
    """Create a synthetic high-texture BGR image suitable for ORB/SIFT and stereo."""
    rng = np.random.default_rng(123)
    base = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    # Smooth slightly so features have distinct gradients across scales
    scene = cv2.GaussianBlur(base, (5, 5), 1.0)
    # Add crisp rectangles and circles
    cv2.rectangle(scene, (40, 40), (140, 140), (240, 60, 40), -1)
    cv2.rectangle(scene, (40, 40), (140, 140), (10, 10, 10), 2)
    cv2.circle(scene, (220, 120), 45, (40, 230, 190), -1)
    cv2.circle(scene, (220, 120), 20, (20, 30, 200), -1)
    for x in range(80, 300, 24):
        cv2.line(scene, (x, 20), (x + 12, 220), (255, 255, 255), 1)
    return scene


class TestHomographyAndStitching:
    def test_compute_homography_known_planar_transform(self) -> None:
        h_true = np.array(
            [
                [1.05, 0.08, 25.0],
                [-0.04, 0.98, -12.0],
                [0.0002, -0.0001, 1.0],
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(7)
        src = rng.uniform(20.0, 220.0, size=(16, 2))
        src_h = np.hstack([src, np.ones((16, 1))])
        proj = (h_true @ src_h.T).T
        dst = proj[:, :2] / proj[:, 2:3]

        h_est, mask = geometry3d.compute_homography(src, dst, ransac_thresh=3.0)
        assert h_est.shape == (3, 3)
        assert h_est.dtype == np.float64
        assert mask.shape == (16, 1)
        assert mask.dtype == np.uint8
        assert int(mask.sum()) == 16

        # Verify reprojection accuracy
        reproj = (h_est @ src_h.T).T
        reproj_2d = reproj[:, :2] / reproj[:, 2:3]
        assert np.allclose(reproj_2d, dst, atol=1e-2)

    def test_compute_homography_validation_errors(self) -> None:
        pts = np.zeros((3, 2), dtype=np.float64)
        with pytest.raises(ValueError):
            geometry3d.compute_homography(pts, pts)
        with pytest.raises(ValueError):
            geometry3d.compute_homography(np.zeros((5, 2)), np.zeros((4, 2)))
        with pytest.raises(ValueError):
            geometry3d.compute_homography(np.zeros((5, 2)), np.zeros((5, 2)), ransac_thresh=0.0)

    def test_warp_and_stitch_pair_orb_and_sift(self) -> None:
        wide = _make_textured_scene(width=460, height=220)
        left = wide[:, :280].copy()
        right = wide[:, 180:].copy()  # 100px overlap

        for det in ("orb", "sift"):
            res = geometry3d.warp_and_stitch_pair(left, right, detector=det, ratio_thresh=0.75)
            assert set(res.keys()) == {"panorama", "homography", "num_matches", "inliers"}
            pano = res["panorama"]
            assert pano.ndim == 3 and pano.shape[2] == 3 and pano.dtype == np.uint8
            assert pano.shape[1] >= left.shape[1]
            assert res["homography"].shape == (3, 3)
            assert res["num_matches"] >= 4
            assert res["inliers"] >= 4

        with pytest.raises(ValueError):
            geometry3d.warp_and_stitch_pair(left, right, detector="unknown")


class TestEpipolarGeometry:
    @staticmethod
    def _simulate_two_view_correspondences() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rng = np.random.default_rng(99)
        pts_3d = np.column_stack(
            [
                rng.uniform(-1.5, 1.5, size=24),
                rng.uniform(-1.0, 1.0, size=24),
                rng.uniform(3.5, 8.0, size=24),
            ]
        )
        rvec1 = np.zeros((3, 1), dtype=np.float64)
        tvec1 = np.zeros((3, 1), dtype=np.float64)
        rvec2 = np.array([[0.03], [-0.12], [0.02]], dtype=np.float64)
        tvec2 = np.array([[-0.6], [0.05], [0.15]], dtype=np.float64)

        pts1, _ = cv2.projectPoints(pts_3d, rvec1, tvec1, K, None)
        pts2, _ = cv2.projectPoints(pts_3d, rvec2, tvec2, K, None)
        return pts1.reshape(-1, 2), pts2.reshape(-1, 2), K

    def test_estimate_fundamental_and_essential_matrices(self) -> None:
        pts1, pts2, K = self._simulate_two_view_correspondences()

        F, f_mask = geometry3d.estimate_fundamental_matrix(pts1, pts2)
        assert F.shape == (3, 3) and F.dtype == np.float64
        assert f_mask.shape == (len(pts1), 1) and f_mask.dtype == np.uint8
        assert int(f_mask.sum()) >= 18

        # Epipolar constraint x2^T * F * x1 ~= 0 for inliers
        inliers = f_mask.ravel().astype(bool)
        x1_h = np.hstack([pts1[inliers], np.ones((int(inliers.sum()), 1))])
        x2_h = np.hstack([pts2[inliers], np.ones((int(inliers.sum()), 1))])
        epipolar_err = np.abs(np.sum(x2_h * (x1_h @ F.T), axis=1))
        assert np.median(epipolar_err) < 0.05

        E, e_mask = geometry3d.estimate_essential_matrix(pts1, pts2, K)
        assert E.shape == (3, 3) and E.dtype == np.float64
        assert e_mask.shape == (len(pts1), 1) and e_mask.dtype == np.uint8
        assert int(e_mask.sum()) >= 18

        # Essential matrix singular values satisfy sigma1 ~= sigma2, sigma3 ~= 0
        sv = np.linalg.svd(E, compute_uv=False)
        assert sv[2] < 1e-3 * max(sv[0], 1e-9)

        with pytest.raises(ValueError):
            geometry3d.estimate_fundamental_matrix(pts1[:7], pts2[:7])
        with pytest.raises(ValueError):
            geometry3d.estimate_essential_matrix(pts1[:4], pts2[:4], K)


class TestStereoAndPnP:
    def test_stereo_disparity_and_triangulate_depth(self) -> None:
        base = _make_textured_scene(width=240, height=160)
        shift_px = 12
        M = np.float32([[1.0, 0.0, -float(shift_px)], [0.0, 1.0, 0.0]])
        right = cv2.warpAffine(base, M, (240, 160), borderMode=cv2.BORDER_REFLECT_101)

        for method in ("sgbm", "bm"):
            disp = geometry3d.compute_stereo_disparity(
                base, right, num_disparities=32, block_size=7, method=method
            )
            assert disp.shape == (160, 240)
            assert disp.dtype == np.float32
            interior = disp[20:-20, 40:-20]
            valid = interior[interior > 1.0]
            assert valid.size > 100
            assert abs(float(np.median(valid)) - shift_px) < 2.5

        depth = geometry3d.disparity_to_depth(
            np.array([[10.0, 20.0, 0.2, -1.0]], dtype=np.float32),
            focal_length_px=500.0,
            baseline_m=0.1,
            min_disparity=0.5,
        )
        assert depth.dtype == np.float32
        assert np.allclose(depth, [[5.0, 2.5, 0.0, 0.0]], atol=1e-5)

        with pytest.raises(ValueError):
            geometry3d.compute_stereo_disparity(base, right, num_disparities=20)
        with pytest.raises(ValueError):
            geometry3d.compute_stereo_disparity(base, right, block_size=3, method="bm")
        with pytest.raises(ValueError):
            geometry3d.disparity_to_depth(np.ones((4, 4)), focal_length_px=0.0, baseline_m=0.1)

    def test_solve_object_pose_pnp_and_draw_pose_axes(self) -> None:
        K = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        obj_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [40.0, 0.0, 0.0],
                [40.0, 40.0, 0.0],
                [0.0, 40.0, 0.0],
                [0.0, 0.0, -30.0],
                [40.0, 40.0, -30.0],
            ],
            dtype=np.float64,
        )
        rvec_gt = np.array([[0.15], [-0.2], [0.1]], dtype=np.float64)
        tvec_gt = np.array([[-20.0], [-15.0], [220.0]], dtype=np.float64)
        img_pts, _ = cv2.projectPoints(obj_pts, rvec_gt, tvec_gt, K, None)

        ok, rvec_est, tvec_est = geometry3d.solve_object_pose_pnp(
            obj_pts, img_pts.reshape(-1, 2), K
        )
        assert ok is True
        assert rvec_est.shape == (3, 1)
        assert tvec_est.shape == (3, 1)
        assert np.allclose(rvec_est, rvec_gt, atol=1e-2)
        assert np.allclose(tvec_est, tvec_gt, atol=1e-1)

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        drawn = geometry3d.draw_pose_axes(blank, K, None, rvec_est, tvec_est, axis_length=35.0)
        assert drawn.shape == blank.shape and drawn.dtype == np.uint8
        assert np.count_nonzero(drawn) > 0
        # Original image must not be mutated in place
        assert np.count_nonzero(blank) == 0
