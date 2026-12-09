"""Panorama Stitcher — Feature Matching (ORB/SIFT), RANSAC Homography & Feather Blending.

Stitches two overlapping views into a seamless wide-field panorama and renders
a labeled comparison montage (Left | Right | Stitched Panorama).
"""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Ensure repository root is importable when invoked from any working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import src.geometry3d as _src_geometry3d  # type: ignore[import-not-found]
except ImportError:
    _src_geometry3d = None

try:
    from src.preprocessing import load_image as _src_load_image  # type: ignore[import-not-found]
except ImportError:
    _src_load_image = None

try:
    from src.utils import (  # type: ignore[import-not-found]
        get_sample_path as _src_get_sample_path,
        save_image as _src_save_image,
    )
except ImportError:
    _src_get_sample_path = None
    _src_save_image = None


def _load_image_unicode(path: str | Path) -> np.ndarray:
    """Load an image from a potentially Unicode path using np.fromfile + cv2.imdecode."""
    if _src_load_image is not None:
        return _src_load_image(str(path))
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {p}")
    return img


def _save_image_unicode(image: np.ndarray, path: str | Path) -> Path:
    """Save an image to a potentially Unicode path using cv2.imencode + .tofile."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if _src_save_image is not None:
        try:
            sig = inspect.signature(_src_save_image)
            params = list(sig.parameters.keys())
            if params and params[0] in ("path", "file_path", "filepath", "output_path"):
                _src_save_image(str(p), image)
            else:
                _src_save_image(image, str(p))
            return p
        except Exception:
            pass
    ext = p.suffix if p.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for path: {p}")
    buf.tofile(str(p))
    return p


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize input array to 3-channel BGR uint8."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy array.")
    arr = image
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    return arr


def _create_detector(detector: str) -> tuple[cv2.Feature2D, int]:
    """Create feature detector and appropriate BFMatcher norm type."""
    name = detector.strip().lower()
    if name == "orb":
        return cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8), cv2.NORM_HAMMING
    if name == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT is unavailable in this OpenCV build.")
        return cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2
    raise ValueError(f"Unsupported detector '{detector}'. Choose 'orb' or 'sift'.")


def _match_and_estimate_homography(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    detector: str = "orb",
) -> tuple[np.ndarray, int, int]:
    """Extract keypoints/descriptors, match with Lowe's ratio test, and compute RANSAC homography."""
    feat, norm_type = _create_detector(detector)
    kp_left, des_left = feat.detectAndCompute(left_gray, None)
    kp_right, des_right = feat.detectAndCompute(right_gray, None)

    if des_left is None or des_right is None or len(kp_left) < 4 or len(kp_right) < 4:
        raise ValueError("Insufficient features detected in input images for stitching.")

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(des_right, des_left, k=2)

    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    num_matches = len(good_matches)
    if num_matches < 4:
        raise ValueError(f"Not enough good feature matches ({num_matches} < 4) for homography.")

    src_pts = np.float32([kp_right[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_left[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Prefer src.geometry3d homography helper when available and compatible
    homography: np.ndarray | None = None
    inliers = 0
    if _src_geometry3d is not None and hasattr(_src_geometry3d, "estimate_homography_ransac"):
        try:
            res = _src_geometry3d.estimate_homography_ransac(src_pts, dst_pts)
            if isinstance(res, tuple) and len(res) >= 2 and res[0] is not None:
                homography = np.asarray(res[0], dtype=np.float64)
                mask = res[1]
                inliers = int(np.sum(mask)) if mask is not None else 0
        except Exception:
            homography = None

    if homography is None:
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is None or mask is None:
            raise ValueError("RANSAC homography estimation failed.")
        inliers = int(mask.ravel().sum())

    return homography.astype(np.float64), num_matches, inliers


def _warp_and_feather_blend(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    """Warp right_bgr into left_bgr's frame and smoothly feather-blend the overlap."""
    hl, wl = left_bgr.shape[:2]
    hr, wr = right_bgr.shape[:2]

    corners_left = np.float32([[0, 0], [0, hl], [wl, hl], [wl, 0]]).reshape(-1, 1, 2)
    corners_right = np.float32([[0, 0], [0, hr], [wr, hr], [wr, 0]]).reshape(-1, 1, 2)
    warped_right_corners = cv2.perspectiveTransform(corners_right, homography)

    all_corners = np.concatenate((corners_left, warped_right_corners), axis=0)
    x_min, y_min = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

    # Guard against runaway warps
    canvas_w = int(np.clip(x_max - x_min, 1, max(wl, wr) * 5))
    canvas_h = int(np.clip(y_max - y_min, 1, max(hl, hr) * 3))

    tx = -x_min
    ty = -y_min
    translation = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    warped_right = cv2.warpPerspective(right_bgr, translation @ homography, (canvas_w, canvas_h))
    warped_left = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    x0, y0 = max(0, tx), max(0, ty)
    x1, y1 = min(canvas_w, tx + wl), min(canvas_h, ty + hl)
    src_x1 = x1 - x0
    src_y1 = y1 - y0
    if src_x1 > 0 and src_y1 > 0:
        warped_left[y0:y1, x0:x1] = left_bgr[:src_y1, :src_x1]

    # Distance-based feather blending over valid pixel masks
    mask_left = (warped_left.sum(axis=2) > 0).astype(np.uint8)
    mask_right = (warped_right.sum(axis=2) > 0).astype(np.uint8)

    dist_left = cv2.distanceTransform(mask_left, cv2.DIST_L2, 5).astype(np.float32)
    dist_right = cv2.distanceTransform(mask_right, cv2.DIST_L2, 5).astype(np.float32)

    weight_sum = dist_left + dist_right
    alpha_left = np.where(weight_sum > 1e-6, dist_left / np.maximum(weight_sum, 1e-6), 0.0)
    alpha_right = np.where(weight_sum > 1e-6, dist_right / np.maximum(weight_sum, 1e-6), 0.0)

    blended = (
        warped_left.astype(np.float32) * alpha_left[:, :, None]
        + warped_right.astype(np.float32) * alpha_right[:, :, None]
    )
    panorama = np.clip(blended, 0, 255).astype(np.uint8)

    # Crop outer unused black borders cleanly
    valid = (mask_left | mask_right) > 0
    ys, xs = np.where(valid)
    if ys.size > 0 and xs.size > 0:
        panorama = panorama[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return panorama


def _draw_labeled_tile(
    image: np.ndarray,
    label: str,
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Attach a crisp dark header banner onto a montage panel."""
    h, w = image.shape[:2]
    header_h = 34
    tile = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    tile[:header_h, :] = (28, 30, 36)
    tile[header_h - 3 : header_h, :] = accent_bgr
    tile[header_h:, :] = image
    cv2.putText(
        tile,
        label,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return tile


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    """Proportionally resize an image to `target_h` pixels tall."""
    h, w = image.shape[:2]
    if h == target_h:
        return image
    scale = target_h / float(max(h, 1))
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, target_h), interpolation=interp)


def _build_montage(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    panorama: np.ndarray,
    detector: str,
    num_matches: int,
    inliers: int,
) -> np.ndarray:
    """Build a horizontal Left | Right | Stitched Panorama comparison montage."""
    panel_h = min(max(left_bgr.shape[0], 280), 420)
    left_panel = _resize_to_height(left_bgr, panel_h)
    right_panel = _resize_to_height(right_bgr, panel_h)
    pano_panel = _resize_to_height(panorama, panel_h)

    tile_l = _draw_labeled_tile(left_panel, "1. Left View", (255, 195, 70))
    tile_r = _draw_labeled_tile(right_panel, "2. Right View", (80, 185, 255))
    tile_p = _draw_labeled_tile(
        pano_panel,
        f"3. Stitched Panorama ({detector.upper()} | {inliers}/{num_matches} inliers)",
        (90, 225, 130),
    )

    pad = 10
    total_h = tile_l.shape[0] + pad * 2
    total_w = tile_l.shape[1] + tile_r.shape[1] + tile_p.shape[1] + pad * 4
    canvas = np.full((total_h, total_w, 3), (16, 18, 22), dtype=np.uint8)

    x = pad
    for tile in (tile_l, tile_r, tile_p):
        th, tw = tile.shape[:2]
        canvas[pad : pad + th, x : x + tw] = tile
        x += tw + pad
    return canvas


def stitch_panorama(
    left_img: np.ndarray,
    right_img: np.ndarray,
    detector: str = "orb",
) -> dict:
    """Stitch two overlapping images using ORB/SIFT features and RANSAC homography.

    Args:
        left_img: Left reference image (BGR or grayscale).
        right_img: Right overlapping image to warp into the left view's frame.
        detector: Keypoint detector/descriptor to use (``"orb"`` or ``"sift"``).

    Returns:
        Dictionary containing:
            - ``"panorama"``: Stitched BGR panorama ``np.ndarray``.
            - ``"homography"``: Estimated ``3x3`` ``float64`` homography matrix.
            - ``"num_matches"``: Count of ratio-filtered descriptor matches.
            - ``"inliers"``: Count of RANSAC geometric inliers.
            - ``"montage"``: Labeled comparison montage (Left | Right | Stitched Panorama).
    """
    left_bgr = _ensure_bgr_uint8(left_img)
    right_bgr = _ensure_bgr_uint8(right_img)

    # Optional delegation to src.geometry3d if a full stitcher helper is provided
    if _src_geometry3d is not None and hasattr(_src_geometry3d, "stitch_images"):
        try:
            ext = _src_geometry3d.stitch_images(left_bgr, right_bgr, detector=detector)
            if isinstance(ext, dict) and {"panorama", "homography", "num_matches", "inliers"} <= ext.keys():
                pano = _ensure_bgr_uint8(ext["panorama"])
                H = np.asarray(ext["homography"], dtype=np.float64)
                nm = int(ext["num_matches"])
                inl = int(ext["inliers"])
                montage = _build_montage(left_bgr, right_bgr, pano, detector, nm, inl)
                return {
                    "panorama": pano,
                    "homography": H,
                    "num_matches": nm,
                    "inliers": inl,
                    "montage": montage,
                }
        except Exception:
            pass

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    homography, num_matches, inliers = _match_and_estimate_homography(
        left_gray, right_gray, detector=detector
    )
    panorama = _warp_and_feather_blend(left_bgr, right_bgr, homography)
    montage = _build_montage(left_bgr, right_bgr, panorama, detector, num_matches, inliers)

    return {
        "panorama": panorama,
        "homography": homography,
        "num_matches": int(num_matches),
        "inliers": int(inliers),
        "montage": montage,
    }


def generate_synthetic_panorama_pair(
    view_w: int = 520,
    view_h: int = 380,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a richly textured wide cityscape and extract two overlapping views."""
    full_w, full_h = 920, view_h
    rng = np.random.default_rng(7)
    scene = np.zeros((full_h, full_w, 3), dtype=np.uint8)

    # Twilight gradient sky
    y_grad = np.linspace(0.0, 1.0, int(full_h * 0.62))[:, None]
    sky = np.zeros((int(full_h * 0.62), full_w, 3), dtype=np.uint8)
    sky[:, :, 0] = np.clip(95 + 85 * y_grad, 0, 255).astype(np.uint8)
    sky[:, :, 1] = np.clip(45 + 65 * y_grad, 0, 255).astype(np.uint8)
    sky[:, :, 2] = np.clip(35 + 110 * (y_grad ** 1.4), 0, 255).astype(np.uint8)
    scene[: sky.shape[0], :] = sky

    # Textured ground plaza
    ground_y = sky.shape[0]
    scene[ground_y:, :] = (48, 52, 58)
    for gx in range(0, full_w, 32):
        cv2.line(scene, (gx, ground_y), (gx - 40, full_h), (78, 84, 94), 1)
    for gy in range(ground_y, full_h, 22):
        cv2.line(scene, (0, gy), (full_w, gy), (70, 76, 86), 1)

    # Stars & textured clouds in sky for upper keypoints
    for _ in range(90):
        sx = int(rng.integers(10, full_w - 10))
        sy = int(rng.integers(10, ground_y - 30))
        cv2.circle(scene, (sx, sy), int(rng.integers(1, 3)), (220, 230, 250), -1)

    # Sun / moon landmark
    cv2.circle(scene, (455, 88), 32, (110, 210, 255), -1)
    cv2.circle(scene, (455, 88), 44, (80, 150, 220), 2)

    # Skyline buildings with window grids & geometric signage (rich ORB/SIFT corners)
    buildings = [
        (35, 130, 120, (70, 82, 108), (190, 215, 240)),
        (145, 95, 105, (86, 74, 98), (150, 230, 255)),
        (265, 115, 130, (66, 98, 92), (245, 220, 140)),
        (405, 80, 110, (98, 78, 68), (210, 245, 190)),
        (525, 108, 125, (72, 86, 118), (255, 195, 130)),
        (660, 88, 115, (88, 68, 92), (170, 235, 255)),
        (785, 122, 105, (64, 92, 82), (240, 215, 150)),
    ]
    for bx, top_y, bw, body_col, win_col in buildings:
        cv2.rectangle(scene, (bx, top_y), (bx + bw, ground_y), body_col, -1)
        cv2.rectangle(scene, (bx, top_y), (bx + bw, ground_y), (30, 34, 40), 2)
        for wy in range(top_y + 14, ground_y - 16, 20):
            for wx in range(bx + 12, bx + bw - 14, 18):
                lit = rng.random() > 0.25
                col = win_col if lit else (38, 42, 50)
                cv2.rectangle(scene, (wx, wy), (wx + 10, wy + 12), col, -1)
        # Rooftop spire / antenna
        mid_x = bx + bw // 2
        cv2.line(scene, (mid_x, top_y), (mid_x, top_y - 24), (210, 215, 225), 2)
        cv2.circle(scene, (mid_x, top_y - 24), 4, (80, 120, 255), -1)

    # Add fine multi-scale speckle texture for robust descriptor uniqueness
    noise = rng.integers(-8, 9, size=scene.shape, dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Extract Left view [0:view_w]
    left_view = scene[:, :view_w].copy()

    # Create Right view via realistic pan + slight tilt/perspective transform (~45% overlap)
    pan_x = full_w - view_w
    center = (view_w / 2.0, view_h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle=-2.2, scale=0.985)
    H_view = np.vstack([rot_mat, [0.0, 0.0, 1.0]])
    H_shift = np.array([[1.0, 0.0, pan_x], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_persp = np.array([[1.0, 0.0, 0.0], [-0.00012, 1.0, 0.0], [0.00008, 0.0, 1.0]], dtype=np.float64)
    M_right = H_shift @ H_persp @ H_view
    right_view = cv2.warpPerspective(
        scene,
        M_right,
        (view_w, view_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return left_view, right_view


def _resolve_demo_pair() -> tuple[np.ndarray, np.ndarray]:
    """Load data/samples/panorama_left.png & panorama_right.png if present, else synthesize."""
    left_candidates = [_REPO_ROOT / "data" / "samples" / "panorama_left.png"]
    right_candidates = [_REPO_ROOT / "data" / "samples" / "panorama_right.png"]
    if _src_get_sample_path is not None:
        try:
            left_candidates.insert(0, Path(_src_get_sample_path("panorama_left.png")))
            right_candidates.insert(0, Path(_src_get_sample_path("panorama_right.png")))
        except Exception:
            pass
    for lc, rc in zip(left_candidates, right_candidates):
        if lc.exists() and rc.exists():
            return _load_image_unicode(lc), _load_image_unicode(rc)
    return generate_synthetic_panorama_pair()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionMaster Panorama Stitcher (ORB/SIFT + RANSAC Homography)"
    )
    parser.add_argument("--demo", action="store_true", help="Run headless demo with sample/synthetic pair")
    parser.add_argument("--left", type=str, default=None, help="Path to left input image")
    parser.add_argument("--right", type=str, default=None, help="Path to right input image")
    parser.add_argument(
        "--detector",
        type=str,
        default="orb",
        choices=["orb", "sift"],
        help="Feature detector/descriptor (default: orb)",
    )
    parser.add_argument("--output", type=str, default=None, help="Output montage image path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.left and args.right:
        left_img = _load_image_unicode(args.left)
        right_img = _load_image_unicode(args.right)
    elif args.left or args.right:
        raise ValueError("Both --left and --right must be provided together.")
    else:
        left_img, right_img = _resolve_demo_pair()

    results = stitch_panorama(left_img, right_img, detector=args.detector)

    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_panorama_stitcher.png"
    )
    saved = _save_image_unicode(results["montage"], output_path)
    print(
        f"[panorama_stitcher] Saved montage to: {saved} "
        f"(panorama={results['panorama'].shape}, matches={results['num_matches']}, inliers={results['inliers']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
