"""Feature detection and geometric primitives for VisionMaster Module 03.

Provides edge detection (Canny, Sobel, Scharr), corner detection (Harris),
contour extraction, keypoint detection & matching (ORB, SIFT, BFMatcher),
and geometric shape detection (Hough Lines, Hough Circles).
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an input image (2D or 3/4-channel) to 2D uint8 grayscale."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}")

    if gray.dtype == np.uint8:
        return gray
    if np.issubdtype(gray.dtype, np.floating) and gray.size > 0 and gray.max() <= 1.0 and gray.min() >= 0.0:
        return np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return np.clip(gray, 0, 255).astype(np.uint8)


def _normalize_magnitude_uint8(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Compute gradient magnitude from float64 components and scale to uint8."""
    magnitude = np.hypot(gx, gy)
    max_val = float(magnitude.max()) if magnitude.size > 0 else 0.0
    if max_val <= 0.0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    return np.clip((magnitude / max_val) * 255.0, 0, 255).astype(np.uint8)


def detect_edges_canny(
    image: np.ndarray,
    low_threshold: float = 50,
    high_threshold: float = 150,
) -> np.ndarray:
    """Detect edges using the Canny algorithm with hysteresis thresholding."""
    gray = _to_gray_uint8(image)
    return cv2.Canny(gray, low_threshold, high_threshold)


def detect_corners_harris(
    image: np.ndarray,
    block_size: int = 2,
    ksize: int = 3,
    k: float = 0.04,
) -> np.ndarray:
    """Detect corners via Harris response and mark them in red on a BGR copy."""
    gray = _to_gray_uint8(image)

    if image.ndim == 2:
        image_out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 1:
        image_out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image_out = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        image_out = image.copy()

    if image_out.dtype != np.uint8:
        if np.issubdtype(image_out.dtype, np.floating) and image_out.size > 0 and image_out.max() <= 1.0:
            image_out = np.clip(image_out * 255.0, 0, 255).astype(np.uint8)
        else:
            image_out = np.clip(image_out, 0, 255).astype(np.uint8)

    dst = cv2.cornerHarris(np.float32(gray), block_size, ksize, k)
    dst = cv2.dilate(dst, None)

    max_val = float(dst.max()) if dst.size > 0 else 0.0
    if max_val > 0.0:
        image_out[dst > 0.01 * max_val] = [0, 0, 255]

    return image_out


def find_contours(image: np.ndarray) -> list[np.ndarray]:
    """Find external contours safely from grayscale, binary, or BGR images."""
    gray = _to_gray_uint8(image)
    if gray.size == 0:
        return []

    is_binary_0_255 = bool(np.all((gray == 0) | (gray == 255)))
    is_binary_0_1 = bool(np.all((gray == 0) | (gray == 1)))

    if is_binary_0_255:
        binary = gray
    elif is_binary_0_1:
        binary = (gray * 255).astype(np.uint8)
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def sobel_gradients(
    image: np.ndarray,
    ksize: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel horizontal/vertical float64 gradients and uint8 magnitude."""
    gray = _to_gray_uint8(image)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize).astype(np.float64)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize).astype(np.float64)
    magnitude = _normalize_magnitude_uint8(gx, gy)
    return gx, gy, magnitude


def scharr_gradients(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Scharr horizontal/vertical float64 gradients and uint8 magnitude."""
    gray = _to_gray_uint8(image)
    gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0).astype(np.float64)
    gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1).astype(np.float64)
    magnitude = _normalize_magnitude_uint8(gx, gy)
    return gx, gy, magnitude


def detect_and_describe_orb(
    image: np.ndarray,
    n_features: int = 500,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect ORB keypoints and compute binary descriptors."""
    gray = _to_gray_uint8(image)
    orb = cv2.ORB_create(nfeatures=n_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return list(keypoints), descriptors


def detect_and_describe_sift(
    image: np.ndarray,
    n_features: int = 500,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect SIFT keypoints and compute float32 descriptors."""
    gray = _to_gray_uint8(image)
    sift = cv2.SIFT_create(nfeatures=n_features)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return list(keypoints), descriptors


def match_features(
    desc1: np.ndarray | None,
    desc2: np.ndarray | None,
    norm_type: str = "hamming",
    ratio_thresh: float = 0.75,
) -> list[cv2.DMatch]:
    """Match feature descriptors using BFMatcher and Lowe's ratio test."""
    if desc1 is None or desc2 is None:
        return []
    if len(desc1) < 2 or len(desc2) < 2:
        return []

    norm_key = norm_type.lower().strip()
    if norm_key in ("hamming", "norm_hamming"):
        norm = cv2.NORM_HAMMING
    elif norm_key in ("l2", "norm_l2", "euclidean"):
        norm = cv2.NORM_L2
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type!r}. Expected 'hamming' or 'l2'.")

    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn_matches = matcher.knnMatch(desc1, desc2, k=2)

    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    good_matches.sort(key=lambda m: m.distance)
    return good_matches


def detect_lines_hough(
    image: np.ndarray,
    rho: float = 1,
    theta: float = np.pi / 180,
    threshold: int = 50,
    min_line_length: float = 30,
    max_line_gap: float = 10,
) -> list[tuple[int, int, int, int]]:
    """Detect line segments via Probabilistic Hough Transform."""
    if image.ndim == 2:
        gray = _to_gray_uint8(image)
        if np.all((gray == 0) | (gray == 255)):
            edges = gray
        elif np.all((gray == 0) | (gray == 1)):
            edges = (gray * 255).astype(np.uint8)
        else:
            edges = detect_edges_canny(gray)
    else:
        edges = detect_edges_canny(image)

    lines = cv2.HoughLinesP(
        edges,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if lines is None:
        return []

    return [
        (int(x1), int(y1), int(x2), int(y2))
        for x1, y1, x2, y2 in lines.reshape(-1, 4)
    ]


def detect_circles_hough(
    image: np.ndarray,
    dp: float = 1.2,
    min_dist: float = 20,
    param1: float = 100,
    param2: float = 30,
    min_radius: int = 5,
    max_radius: int = 100,
) -> list[tuple[int, int, int]]:
    """Detect circles on a Gaussian-blurred grayscale image via Hough Gradient."""
    gray = _to_gray_uint8(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    rounded = np.round(circles[0]).astype(int)
    return [(int(x), int(y), int(r)) for x, y, r in rounded]


def detect_corners_shi_tomasi(
    image: np.ndarray,
    max_corners: int = 100,
    quality_level: float = 0.01,
    min_distance: float = 10.0,
) -> np.ndarray:
    """Detect strong corners via the Shi-Tomasi minimum-eigenvalue detector.

    Args:
        image: Input 2D grayscale or 3D color image.
        max_corners: Maximum number of corners to return (0 for unlimited).
        quality_level: Minimal accepted corner quality multiplier (> 0, < 1).
        min_distance: Minimum Euclidean distance between returned corners (>= 0).

    Returns:
        ``(N, 2)`` ``float32`` array of ``(x, y)`` corner coordinates, or an
        empty ``(0, 2)`` ``float32`` array when no corners are found.
    """
    gray = _to_gray_uint8(image)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(max_corners),
        qualityLevel=float(quality_level),
        minDistance=float(min_distance),
    )
    if corners is None or len(corners) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return corners.reshape(-1, 2).astype(np.float32)


def estimate_homography_ransac(
    kp1: list,
    kp2: list,
    matches: list,
    ransac_thresh: float = 5.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate a 3x3 planar homography matrix from keypoint matches using RANSAC.

    Args:
        kp1: Query keypoints (``cv2.KeyPoint`` instances or ``(x, y)`` pairs).
        kp2: Train keypoints (``cv2.KeyPoint`` instances or ``(x, y)`` pairs).
        matches: Sequence of ``cv2.DMatch`` correspondences.
        ransac_thresh: Maximum reprojection error threshold in pixels.

    Returns:
        Tuple ``(H_3x3, mask)`` from ``cv2.findHomography``, or ``(None, None)``
        if fewer than 4 matches are provided or estimation fails.
    """
    if len(matches) < 4:
        return None, None

    src_coords = [
        kp1[m.queryIdx].pt if hasattr(kp1[m.queryIdx], "pt") else kp1[m.queryIdx]
        for m in matches
    ]
    dst_coords = [
        kp2[m.trainIdx].pt if hasattr(kp2[m.trainIdx], "pt") else kp2[m.trainIdx]
        for m in matches
    ]
    src_pts = np.asarray(src_coords, dtype=np.float32).reshape(-1, 1, 2)
    dst_pts = np.asarray(dst_coords, dtype=np.float32).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        float(ransac_thresh),
    )
    if homography is None or mask is None:
        return None, None
    return homography, mask


def match_template_normalized(image: np.ndarray, template: np.ndarray) -> dict:
    """Locate a template inside an image using normalized cross-correlation.

    Runs ``cv2.matchTemplate`` with ``cv2.TM_CCOEFF_NORMED`` on 3-channel BGR
    inputs when both images are 3-channel color, or on grayscale otherwise.

    Args:
        image: Target search image (2D grayscale or 3D BGR).
        template: Template patch (2D grayscale or 3D BGR), no larger than ``image``.

    Returns:
        Dictionary with keys ``"score"`` (float), ``"top_left"`` ``(x, y)``,
        ``"bottom_right"`` ``(x, y)``, and ``"response_map"`` (2D float32 array).
    """
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError(
            f"Template shape {template.shape[:2]} cannot exceed image shape {image.shape[:2]}."
        )

    if (
        image.ndim == 3
        and template.ndim == 3
        and image.shape[2] == 3
        and template.shape[2] == 3
        and image.dtype == np.uint8
        and template.dtype == np.uint8
    ):
        img_proc = image
        tmpl_proc = template
    else:
        img_proc = _to_gray_uint8(image)
        tmpl_proc = _to_gray_uint8(template)

    response_map = cv2.matchTemplate(img_proc, tmpl_proc, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(response_map)
    tmpl_h, tmpl_w = tmpl_proc.shape[:2]
    top_left = (int(max_loc[0]), int(max_loc[1]))
    bottom_right = (int(max_loc[0] + tmpl_w), int(max_loc[1] + tmpl_h))

    return {
        "score": float(max_val),
        "top_left": top_left,
        "bottom_right": bottom_right,
        "response_map": response_map,
    }


def describe_contour_moments(contour: np.ndarray) -> dict:
    """Compute geometric moments, shape metrics, and Hu moments for a contour.

    Args:
        contour: Contour points array of shape ``(N, 1, 2)`` or ``(N, 2)``.

    Returns:
        Dictionary containing ``"moments"``, ``"area"``, ``"perimeter"``,
        ``"centroid"`` ``(cx, cy)``, ``"circularity"``, and ``"hu_moments"``
        (flattened 7-element ``float64`` vector).
    """
    contour_arr = np.asarray(contour)
    moments = cv2.moments(contour_arr)
    area = float(cv2.contourArea(contour_arr))
    perimeter = float(cv2.arcLength(contour_arr, True))

    if moments["m00"] != 0.0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx, cy = 0.0, 0.0

    circularity = float(4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0.0 else 0.0
    hu_moments = cv2.HuMoments(moments).flatten().astype(np.float64)

    return {
        "moments": moments,
        "area": area,
        "perimeter": perimeter,
        "centroid": (cx, cy),
        "circularity": circularity,
        "hu_moments": hu_moments,
    }
