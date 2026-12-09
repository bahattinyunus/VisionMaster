"""3D vision, projective geometry, stereo depth, and pose estimation for VisionMaster.

Covers homography estimation and RANSAC-based panorama stitching, epipolar
geometry (Fundamental and Essential matrices), stereo disparity (SGBM/BM) and
metric depth triangulation, as well as 6-DoF PnP pose solving and visualization.

Note:
    Workspace paths may contain Turkish Unicode characters. Never use
    ``cv2.imread`` or ``cv2.imwrite`` directly; use ``src.utils.load_image``
    and ``src.utils.save_image`` instead.
"""

from __future__ import annotations

import cv2
import numpy as np


def _normalize_points_2d(pts: np.ndarray, name: str, min_points: int) -> np.ndarray:
    """Validate and reshape a 2D point array to shape (N, 2) float64."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] == 2:
        arr = arr.reshape(-1, 2)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) or (N, 1, 2), got {arr.shape}.")
    if arr.shape[0] < min_points:
        raise ValueError(f"{name} requires at least {min_points} points, got {arr.shape[0]}.")
    return arr


def _to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D/4-channel image to 3-channel uint8 BGR copy."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.ndim == 2:
        img_u8 = np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        if image.shape[2] == 1:
            img_u8 = np.clip(image[:, :, 0], 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image[:, :, 0]
            return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 3:
            return image.copy() if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
        if image.shape[2] == 4:
            img_u8 = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
            return cv2.cvtColor(img_u8, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an input image (grayscale, BGR, or BGRA) to 2D uint8 grayscale."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            img_u8 = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
            return cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            img_u8 = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
            return cv2.cvtColor(img_u8, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}")

    if gray.dtype == np.uint8:
        return gray
    if np.issubdtype(gray.dtype, np.floating) and gray.max() <= 1.0 and gray.min() >= 0.0:
        return np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return np.clip(gray, 0, 255).astype(np.uint8)


def compute_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    ransac_thresh: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a 3x3 planar homography matrix using RANSAC.

    Args:
        src_pts: Source 2D points of shape ``(N, 2)`` (or ``(N, 1, 2)``).
        dst_pts: Destination 2D points of shape ``(N, 2)`` (or ``(N, 1, 2)``).
        ransac_thresh: Maximum allowed reprojection error (pixels) for inliers.

    Returns:
        Tuple ``(H, inlier_mask)`` where ``H`` is ``(3, 3)`` ``float64`` and
        ``inlier_mask`` is ``(N, 1)`` ``uint8`` binary mask.

    Raises:
        ValueError: If fewer than 4 correspondences are given, shapes mismatch,
            ``ransac_thresh <= 0``, or ``cv2.findHomography`` returns ``None``.
    """
    if ransac_thresh <= 0:
        raise ValueError("ransac_thresh must be positive.")

    src = _normalize_points_2d(src_pts, "src_pts", min_points=4)
    dst = _normalize_points_2d(dst_pts, "dst_pts", min_points=4)
    if src.shape[0] != dst.shape[0]:
        raise ValueError(
            f"Point count mismatch: src_pts has {src.shape[0]}, dst_pts has {dst.shape[0]}."
        )

    H, mask = cv2.findHomography(
        src.astype(np.float32),
        dst.astype(np.float32),
        cv2.RANSAC,
        float(ransac_thresh),
    )
    if H is None or mask is None:
        raise ValueError("Failed to compute a valid homography from the provided points.")

    return H.astype(np.float64), mask.astype(np.uint8)


def warp_and_stitch_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    detector: str = "orb",
    ratio_thresh: float = 0.75,
) -> dict:
    """Stitch two overlapping images into a blended panorama via RANSAC homography.

    Extracts keypoints and descriptors from both images using ORB or SIFT,
    filters matches with Lowe's ratio test, computes the homography mapping
    ``right_bgr -> left_bgr``, projects onto an expanded canvas handling
    negative coordinate offsets, and smoothly feathers the overlapping region.

    Args:
        left_bgr: Reference (left) image.
        right_bgr: Second (right) image to warp onto the reference frame.
        detector: Feature detector name, either ``"orb"`` or ``"sift"``.
        ratio_thresh: Lowe's ratio test threshold in ``(0, 1]``.

    Returns:
        Dictionary with keys:
            - ``"panorama"``: Stitched BGR ``uint8`` image.
            - ``"homography"``: ``(3, 3)`` ``float64`` matrix mapping ``right -> left``.
            - ``"num_matches"``: Number of Lowe-ratio-filtered matches.
            - ``"inliers"``: Number of RANSAC inlier correspondences.
    """
    if not (0.0 < ratio_thresh <= 1.0):
        raise ValueError("ratio_thresh must be in the interval (0, 1].")

    left_img = _to_bgr_uint8(left_bgr)
    right_img = _to_bgr_uint8(right_bgr)
    gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

    det_name = detector.strip().lower()
    if det_name == "orb":
        extractor = cv2.ORB_create(nfeatures=2000)
        norm_type = cv2.NORM_HAMMING
    elif det_name == "sift":
        extractor = cv2.SIFT_create()
        norm_type = cv2.NORM_L2
    else:
        raise ValueError(f"Unsupported detector '{detector}'. Choose 'orb' or 'sift'.")

    kp_left, des_left = extractor.detectAndCompute(gray_left, None)
    kp_right, des_right = extractor.detectAndCompute(gray_right, None)

    if des_left is None or des_right is None or len(kp_left) < 4 or len(kp_right) < 4:
        raise ValueError("Insufficient keypoints detected to stitch the image pair.")

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(des_right, des_left, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    num_matches = len(good_matches)
    if num_matches < 4:
        raise ValueError(
            f"Too few good matches ({num_matches} < 4) after Lowe ratio filtering."
        )

    src_pts = np.float32([kp_right[m.queryIdx].pt for m in good_matches])
    dst_pts = np.float32([kp_left[m.trainIdx].pt for m in good_matches])

    H, mask = compute_homography(src_pts, dst_pts, ransac_thresh=5.0)
    inliers = int(mask.ravel().astype(bool).sum())

    h_l, w_l = left_img.shape[:2]
    h_r, w_r = right_img.shape[:2]

    corners_l = np.float64([[0, 0], [0, h_l], [w_l, h_l], [w_l, 0]])
    corners_r = np.float64([[0, 0], [0, h_r], [w_r, h_r], [w_r, 0]]).reshape(-1, 1, 2)
    warped_corners_r = cv2.perspectiveTransform(corners_r, H).reshape(-1, 2)

    all_corners = np.vstack([corners_l, warped_corners_r])
    x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)

    tx = -int(x_min)
    ty = -int(y_min)
    canvas_w = max(1, int(x_max - x_min))
    canvas_h = max(1, int(y_max - y_min))

    translation = np.array(
        [
            [1.0, 0.0, float(tx)],
            [0.0, 1.0, float(ty)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    warped_right = cv2.warpPerspective(right_img, translation @ H, (canvas_w, canvas_h))
    mask_right = cv2.warpPerspective(
        np.full((h_r, w_r), 255, dtype=np.uint8),
        translation @ H,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
    )

    canvas_left = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas_left[ty : ty + h_l, tx : tx + w_l] = left_img

    mask_left = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    mask_left[ty : ty + h_l, tx : tx + w_l] = 255

    overlap = (mask_left > 0) & (mask_right > 0)
    only_left = (mask_left > 0) & (mask_right == 0)
    only_right = (mask_right > 0) & (mask_left == 0)

    panorama = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    panorama[only_left] = canvas_left[only_left]
    panorama[only_right] = warped_right[only_right]

    if np.any(overlap):
        # Distance-transform feathering avoids visible hard seams at overlap edges.
        dist_left = cv2.distanceTransform(mask_left, cv2.DIST_L2, 5)
        dist_right = cv2.distanceTransform(mask_right, cv2.DIST_L2, 5)
        denom = dist_left + dist_right
        alpha = np.where(denom > 1e-6, dist_left / np.maximum(denom, 1e-6), 0.5)
        alpha_ov = alpha[overlap][:, np.newaxis]
        blended = (
            alpha_ov * canvas_left[overlap].astype(np.float32)
            + (1.0 - alpha_ov) * warped_right[overlap].astype(np.float32)
        )
        panorama[overlap] = np.clip(blended, 0, 255).astype(np.uint8)

    return {
        "panorama": panorama,
        "homography": H,
        "num_matches": int(num_matches),
        "inliers": int(inliers),
    }


def estimate_fundamental_matrix(
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the 3x3 Fundamental matrix between two uncalibrated views using RANSAC.

    Args:
        pts1: Image points in the first view, shape ``(N, 2)``.
        pts2: Corresponding image points in the second view, shape ``(N, 2)``.

    Returns:
        Tuple ``(F, mask)`` where ``F`` is ``(3, 3)`` ``float64`` and ``mask``
        is ``(N, 1)`` ``uint8`` inlier mask.
    """
    p1 = _normalize_points_2d(pts1, "pts1", min_points=8)
    p2 = _normalize_points_2d(pts2, "pts2", min_points=8)
    if p1.shape[0] != p2.shape[0]:
        raise ValueError(
            f"Point count mismatch: pts1 has {p1.shape[0]}, pts2 has {p2.shape[0]}."
        )

    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 3.0, 0.99)
    if F is None or mask is None:
        raise ValueError("Failed to estimate Fundamental matrix.")
    if F.shape != (3, 3):
        F = F[:3, :3]

    return F.astype(np.float64), mask.astype(np.uint8)


def estimate_essential_matrix(
    pts1: np.ndarray,
    pts2: np.ndarray,
    camera_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the 3x3 Essential matrix for calibrated cameras using RANSAC.

    Args:
        pts1: Image points in the first view, shape ``(N, 2)``.
        pts2: Corresponding image points in the second view, shape ``(N, 2)``.
        camera_matrix: Camera intrinsic matrix ``K`` of shape ``(3, 3)``.

    Returns:
        Tuple ``(E, mask)`` where ``E`` is ``(3, 3)`` ``float64`` and ``mask``
        is ``(N, 1)`` ``uint8`` inlier mask.
    """
    p1 = _normalize_points_2d(pts1, "pts1", min_points=5)
    p2 = _normalize_points_2d(pts2, "pts2", min_points=5)
    if p1.shape[0] != p2.shape[0]:
        raise ValueError(
            f"Point count mismatch: pts1 has {p1.shape[0]}, pts2 has {p2.shape[0]}."
        )

    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"camera_matrix must have shape (3, 3), got {K.shape}.")

    E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None or mask is None:
        raise ValueError("Failed to estimate Essential matrix.")
    if E.shape != (3, 3):
        E = E[:3, :3]

    return E.astype(np.float64), mask.astype(np.uint8)


def compute_stereo_disparity(
    left_img: np.ndarray,
    right_img: np.ndarray,
    num_disparities: int = 64,
    block_size: int = 7,
    method: str = "sgbm",
) -> np.ndarray:
    """Compute a dense float32 stereo disparity map from a rectified stereo pair.

    Args:
        left_img: Rectified left image (grayscale or BGR).
        right_img: Rectified right image (grayscale or BGR).
        num_disparities: Maximum disparity search range (positive multiple of 16).
        block_size: Matching block size (odd integer >= 3; >= 5 for ``"bm"``).
        method: Stereo matcher algorithm, ``"sgbm"`` or ``"bm"``.

    Returns:
        Disparity map of shape ``(H, W)`` with dtype ``float32``.
    """
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError(
            f"num_disparities must be a positive multiple of 16, got {num_disparities}."
        )
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}.")

    left_gray = _to_gray_uint8(left_img)
    right_gray = _to_gray_uint8(right_img)
    if left_gray.shape != right_gray.shape:
        raise ValueError(
            f"Stereo image shapes must match: {left_gray.shape} vs {right_gray.shape}."
        )

    method_key = method.strip().lower()
    if method_key == "sgbm":
        matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=int(num_disparities),
            blockSize=int(block_size),
            P1=8 * (block_size ** 2),
            P2=32 * (block_size ** 2),
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
    elif method_key == "bm":
        if block_size < 5:
            raise ValueError(
                f"StereoBM requires odd block_size >= 5, got {block_size}."
            )
        matcher = cv2.StereoBM_create(
            numDisparities=int(num_disparities),
            blockSize=int(block_size),
        )
    else:
        raise ValueError(f"Unsupported stereo method '{method}'. Choose 'sgbm' or 'bm'.")

    raw_disparity = matcher.compute(left_gray, right_gray)
    # OpenCV stereo matchers output 16x fixed-point int16 disparity values.
    return (raw_disparity.astype(np.float32) / 16.0).astype(np.float32)


def disparity_to_depth(
    disparity: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
    min_disparity: float = 0.5,
) -> np.ndarray:
    """Triangulate metric depth ``Z = f * B / d`` from a disparity map.

    Pixels with disparity below ``min_disparity`` are assigned ``0.0`` to avoid
    division by zero or unstable far-field estimates.

    Args:
        disparity: Disparity map in pixels.
        focal_length_px: Rectified camera focal length in pixels (must be > 0).
        baseline_m: Stereo camera baseline distance in meters (must be > 0).
        min_disparity: Minimum valid disparity threshold in pixels.

    Returns:
        Depth map in meters with dtype ``float32`` and the same shape as ``disparity``.
    """
    if focal_length_px <= 0:
        raise ValueError("focal_length_px must be positive.")
    if baseline_m <= 0:
        raise ValueError("baseline_m must be positive.")
    if min_disparity <= 0:
        raise ValueError("min_disparity must be positive.")

    disp = np.asarray(disparity, dtype=np.float32)
    depth = np.zeros(disp.shape, dtype=np.float32)
    valid = np.isfinite(disp) & (disp >= float(min_disparity))
    depth[valid] = np.float32(float(focal_length_px) * float(baseline_m)) / disp[valid]
    return depth


def solve_object_pose_pnp(
    object_points_3d: np.ndarray,
    image_points_2d: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Solve 6-DoF object pose ``(rvec, tvec)`` via Perspective-n-Point (PnP).

    Args:
        object_points_3d: 3D points in object coordinates, shape ``(N, 3)``.
        image_points_2d: Corresponding 2D image points, shape ``(N, 2)``.
        camera_matrix: Camera intrinsic matrix ``K`` of shape ``(3, 3)``.
        dist_coeffs: Optional lens distortion coefficients (defaults to zeros).

    Returns:
        Tuple ``(success, rvec, tvec)`` where ``rvec`` and ``tvec`` have shape ``(3, 1)``.
    """
    obj_pts = np.asarray(object_points_3d, dtype=np.float64).reshape(-1, 3)
    img_pts = _normalize_points_2d(image_points_2d, "image_points_2d", min_points=4)
    if obj_pts.shape[0] != img_pts.shape[0]:
        raise ValueError(
            f"Point count mismatch: object_points_3d has {obj_pts.shape[0]}, "
            f"image_points_2d has {img_pts.shape[0]}."
        )

    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"camera_matrix must have shape (3, 3), got {K.shape}.")

    dist = (
        np.zeros((4, 1), dtype=np.float64)
        if dist_coeffs is None
        else np.asarray(dist_coeffs, dtype=np.float64)
    )

    success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
    return bool(success), rvec, tvec


def draw_pose_axes(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
    rvec: np.ndarray,
    tvec: np.ndarray,
    axis_length: float = 50.0,
) -> np.ndarray:
    """Project and draw 3D X (Red), Y (Green), Z (Blue) coordinate axes onto an image.

    Args:
        image: Target BGR or grayscale image.
        camera_matrix: Camera intrinsic matrix ``K`` of shape ``(3, 3)``.
        dist_coeffs: Optional lens distortion coefficients (defaults to zeros).
        rvec: Rodrigues rotation vector ``(3, 1)``.
        tvec: Translation vector ``(3, 1)``.
        axis_length: Length of each projected axis in object world units.

    Returns:
        Annotated BGR ``uint8`` copy of the input image.
    """
    if axis_length <= 0:
        raise ValueError("axis_length must be positive.")

    canvas = _to_bgr_uint8(image)
    K = np.asarray(camera_matrix, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"camera_matrix must have shape (3, 3), got {K.shape}.")

    dist = (
        np.zeros((4, 1), dtype=np.float64)
        if dist_coeffs is None
        else np.asarray(dist_coeffs, dtype=np.float64)
    )

    L = float(axis_length)
    axis_points_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [L, 0.0, 0.0],
            [0.0, L, 0.0],
            [0.0, 0.0, L],
        ],
        dtype=np.float64,
    )

    projected, _ = cv2.projectPoints(
        axis_points_3d,
        np.asarray(rvec, dtype=np.float64),
        np.asarray(tvec, dtype=np.float64),
        K,
        dist,
    )
    pts = projected.reshape(-1, 2)

    if not np.all(np.isfinite(pts)):
        return canvas

    origin = (int(round(pts[0, 0])), int(round(pts[0, 1])))
    x_pt = (int(round(pts[1, 0])), int(round(pts[1, 1])))
    y_pt = (int(round(pts[2, 0])), int(round(pts[2, 1])))
    z_pt = (int(round(pts[3, 0])), int(round(pts[3, 1])))

    # BGR convention: Red = X, Green = Y, Blue = Z
    cv2.arrowedLine(canvas, origin, x_pt, (0, 0, 255), thickness=2, tipLength=0.2)
    cv2.arrowedLine(canvas, origin, y_pt, (0, 255, 0), thickness=2, tipLength=0.2)
    cv2.arrowedLine(canvas, origin, z_pt, (255, 0, 0), thickness=2, tipLength=0.2)
    return canvas
