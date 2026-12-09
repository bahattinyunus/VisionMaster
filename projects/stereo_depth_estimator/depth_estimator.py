"""Stereo Depth Estimator — StereoSGBM Disparity & Metric Depth Reconstruction.

Computes dense disparity maps via Semi-Global Block Matching (StereoSGBM),
reconstructs metric depth (Z = f * B / d), generates an INFERNO depth heatmap,
and assembles a labeled 2x2 comparison montage (Left | Right | Disparity | Depth Heatmap).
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


def _compute_sgbm_disparity(left_gray: np.ndarray, right_gray: np.ndarray) -> np.ndarray:
    """Compute float32 pixel disparity using cv2.StereoSGBM."""
    if _src_geometry3d is not None and hasattr(_src_geometry3d, "compute_stereo_disparity"):
        try:
            disp = _src_geometry3d.compute_stereo_disparity(left_gray, right_gray)
            if isinstance(disp, np.ndarray) and disp.shape == left_gray.shape:
                return disp.astype(np.float32)
        except Exception:
            pass

    w = left_gray.shape[1]
    num_disparities = int(min(128, max(64, ((w // 8 + 15) // 16) * 16)))
    block_size = 7

    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw_disp = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disparity = np.where(raw_disp > 0.0, raw_disp, 0.0).astype(np.float32)
    return disparity


def _disparity_to_depth(
    disparity: np.ndarray,
    focal_px: float,
    baseline_m: float,
    max_depth_m: float = 50.0,
) -> np.ndarray:
    """Convert disparity (pixels) to metric depth Z = f * B / d."""
    if focal_px <= 0 or baseline_m <= 0:
        raise ValueError("focal_px and baseline_m must be strictly positive.")

    if _src_geometry3d is not None and hasattr(_src_geometry3d, "disparity_to_depth"):
        try:
            depth = _src_geometry3d.disparity_to_depth(
                disparity, focal_px=focal_px, baseline_m=baseline_m
            )
            if isinstance(depth, np.ndarray) and depth.shape == disparity.shape:
                depth = np.nan_to_num(depth, nan=0.0, posinf=max_depth_m, neginf=0.0)
                return np.clip(depth, 0.0, max_depth_m).astype(np.float32)
        except Exception:
            pass

    valid = disparity > 0.5
    depth_m = np.zeros_like(disparity, dtype=np.float32)
    depth_m[valid] = (float(focal_px) * float(baseline_m)) / disparity[valid]
    depth_m = np.clip(depth_m, 0.0, float(max_depth_m)).astype(np.float32)
    return depth_m


def _colorize_disparity(disparity: np.ndarray) -> np.ndarray:
    """Render disparity as a crisp TURBO visualization for the montage."""
    valid = disparity > 0.5
    norm = np.zeros(disparity.shape, dtype=np.uint8)
    if np.any(valid):
        vals = disparity[valid]
        lo, hi = np.percentile(vals, [2, 98])
        hi = max(hi, lo + 1e-3)
        scaled = np.clip((disparity - lo) / (hi - lo), 0.0, 1.0)
        norm = (scaled * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = (18, 20, 24)
    return colored


def _colorize_depth(depth_m: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    """Create an INFERNO depth heatmap where closer targets glow warmer."""
    valid = (disparity > 0.5) & (depth_m > 0.0)
    norm = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid):
        # Visualize inverse depth (proximity) so close objects stand out brightly
        inv_depth = np.zeros_like(depth_m, dtype=np.float32)
        inv_depth[valid] = 1.0 / np.maximum(depth_m[valid], 1e-3)
        vals = inv_depth[valid]
        lo, hi = np.percentile(vals, [2, 98])
        hi = max(hi, lo + 1e-4)
        scaled = np.clip((inv_depth - lo) / (hi - lo), 0.0, 1.0)
        norm = (scaled * 255.0).astype(np.uint8)

    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    heatmap[~valid] = (14, 14, 18)
    return heatmap


def _draw_labeled_tile(
    image: np.ndarray,
    label: str,
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Attach a crisp dark header banner onto a montage tile."""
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
        0.55,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return tile


def _build_montage(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    disparity: np.ndarray,
    depth_m: np.ndarray,
    depth_colormap: np.ndarray,
) -> np.ndarray:
    """Build a 2x2 comparison montage (Left | Right | Disparity | Depth Heatmap)."""
    disp_vis = _colorize_disparity(disparity)

    valid = (disparity > 0.5) & (depth_m > 0.0)
    if np.any(valid):
        z_min = float(np.percentile(depth_m[valid], 5))
        z_max = float(np.percentile(depth_m[valid], 95))
        depth_title = f"4. Depth Heatmap ({z_min:.2f}m - {z_max:.2f}m)"
    else:
        depth_title = "4. Depth Heatmap (Z = f*B/d)"

    tl = _draw_labeled_tile(left_bgr, "1. Left Stereo View", (255, 195, 70))
    tr = _draw_labeled_tile(right_bgr, "2. Right Stereo View", (80, 185, 255))
    bl = _draw_labeled_tile(disp_vis, "3. StereoSGBM Disparity", (90, 225, 130))
    br = _draw_labeled_tile(depth_colormap, depth_title, (180, 110, 255))

    pad = 8
    h_tile, w_tile = tl.shape[:2]
    canvas = np.full(
        (h_tile * 2 + pad * 3, w_tile * 2 + pad * 3, 3),
        (16, 18, 22),
        dtype=np.uint8,
    )
    canvas[pad : pad + h_tile, pad : pad + w_tile] = tl
    canvas[pad : pad + h_tile, pad * 2 + w_tile : pad * 2 + w_tile * 2] = tr
    canvas[pad * 2 + h_tile : pad * 2 + h_tile * 2, pad : pad + w_tile] = bl
    canvas[
        pad * 2 + h_tile : pad * 2 + h_tile * 2,
        pad * 2 + w_tile : pad * 2 + w_tile * 2,
    ] = br
    return canvas


def estimate_stereo_depth(
    left_img: np.ndarray,
    right_img: np.ndarray,
    focal_px: float = 500.0,
    baseline_m: float = 0.12,
) -> dict[str, np.ndarray]:
    """Estimate disparity and metric depth from a rectified stereo image pair.

    Args:
        left_img: Left rectified camera image (BGR or grayscale).
        right_img: Right rectified camera image (BGR or grayscale).
        focal_px: Camera focal length in pixels (default: 500.0).
        baseline_m: Stereo camera baseline in meters (default: 0.12).

    Returns:
        Dictionary with keys:
            - ``"disparity"``: ``float32`` disparity map in pixels.
            - ``"depth_m"``: ``float32`` metric depth map ``Z = f * B / d`` in meters.
            - ``"depth_colormap"``: ``uint8`` BGR ``INFERNO`` depth visualization.
            - ``"montage"``: 2x2 comparison montage (Left | Right | Disparity | Depth Heatmap).
    """
    left_bgr = _ensure_bgr_uint8(left_img)
    right_bgr = _ensure_bgr_uint8(right_img)

    if right_bgr.shape[:2] != left_bgr.shape[:2]:
        right_bgr = cv2.resize(
            right_bgr,
            (left_bgr.shape[1], left_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    disparity = _compute_sgbm_disparity(left_gray, right_gray)
    depth_m = _disparity_to_depth(disparity, focal_px=focal_px, baseline_m=baseline_m)
    depth_colormap = _colorize_depth(depth_m, disparity)
    montage = _build_montage(left_bgr, right_bgr, disparity, depth_m, depth_colormap)

    return {
        "disparity": disparity,
        "depth_m": depth_m,
        "depth_colormap": depth_colormap,
        "montage": montage,
    }


def _make_textured_patch(
    h: int,
    w: int,
    base_bgr: tuple[int, int, int],
    seed: int,
    pattern: str = "grid",
) -> np.ndarray:
    """Create a richly textured surface patch so StereoSGBM matches reliably."""
    rng = np.random.default_rng(seed)
    patch = np.full((h, w, 3), base_bgr, dtype=np.int16)

    # High-frequency random micro-texture
    speckle = rng.integers(-28, 29, size=(h, w, 3), dtype=np.int16)
    patch = np.clip(patch + speckle, 0, 255).astype(np.uint8)

    if pattern == "grid":
        for x in range(0, w, 16):
            cv2.line(patch, (x, 0), (x, h - 1), (220, 225, 235), 1)
        for y in range(0, h, 16):
            cv2.line(patch, (0, y), (w - 1, y), (220, 225, 235), 1)
    elif pattern == "stripes":
        for x in range(-h, w, 14):
            cv2.line(patch, (x, 0), (x + h, h - 1), (235, 210, 140), 2)
    elif pattern == "dots":
        for cy in range(12, h, 20):
            for cx in range(12, w, 20):
                cv2.circle(patch, (cx, cy), 4, (240, 240, 245), -1)
                cv2.circle(patch, (cx, cy), 6, (30, 35, 45), 1)
    return patch


def generate_synthetic_stereo_pair(
    width: int = 560,
    height: int = 380,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an occluded multi-layer textured stereo pair with ground-truth disparity steps."""
    # Back-to-front painter layers: (x0, y0, w, h, disparity_px, base_bgr, pattern, seed)
    bg_disp = 6
    layers = [
        (180, 70, 175, 210, 18, (150, 105, 70), "stripes", 102),
        (365, 110, 145, 200, 28, (75, 145, 115), "grid", 103),
        (95, 175, 150, 160, 38, (70, 115, 210), "dots", 104),
    ]

    # Oversize background slightly so right-shift wraps cleanly
    pad_w = width + 60
    bg_tex = _make_textured_patch(height, pad_w, (55, 62, 74), seed=101, pattern="grid")

    left = bg_tex[:, :width].copy()
    right = bg_tex[:, bg_disp : bg_disp + width].copy()

    # Add textured ground plane gradient disparity near the bottom
    floor_top = int(height * 0.72)
    for y in range(floor_top, height):
        t = (y - floor_top) / max(1, height - floor_top - 1)
        d = int(round(bg_disp + t * 28))
        row_tex = _make_textured_patch(1, pad_w, (72, 76, 84), seed=200 + y, pattern="none")[0]
        # Add deterministic bars on floor for unambiguous horizontal matching
        for bx in range(0, pad_w, 24):
            row_tex[bx : bx + 8] = (145, 150, 162)
        left[y, :] = row_tex[:width]
        right[y, :] = row_tex[d : d + width]

    # Paint foreground objects back-to-front with exact horizontal disparity shifts (-d in right)
    for x0, y0, lw, lh, disp, color, pattern, seed in layers:
        obj_patch = _make_textured_patch(lh, lw, color, seed=seed, pattern=pattern)
        cv2.rectangle(obj_patch, (0, 0), (lw - 1, lh - 1), (235, 240, 245), 2)

        # Left placement
        lx1 = min(width, x0 + lw)
        ly1 = min(height, y0 + lh)
        if lx1 > x0 and ly1 > y0:
            left[y0:ly1, x0:lx1] = obj_patch[: ly1 - y0, : lx1 - x0]

        # Right placement shifted left by `disp` pixels
        rx0 = x0 - disp
        rx1 = rx0 + lw
        sx0 = max(0, -rx0)
        dx0 = max(0, rx0)
        dx1 = min(width, rx1)
        if dx1 > dx0 and ly1 > y0:
            right[y0:ly1, dx0:dx1] = obj_patch[: ly1 - y0, sx0 : sx0 + (dx1 - dx0)]

    return left, right


def _resolve_demo_pair() -> tuple[np.ndarray, np.ndarray]:
    """Load data/samples/stereo_left.png & stereo_right.png if present, else synthesize."""
    left_candidates = [_REPO_ROOT / "data" / "samples" / "stereo_left.png"]
    right_candidates = [_REPO_ROOT / "data" / "samples" / "stereo_right.png"]
    if _src_get_sample_path is not None:
        try:
            left_candidates.insert(0, Path(_src_get_sample_path("stereo_left.png")))
            right_candidates.insert(0, Path(_src_get_sample_path("stereo_right.png")))
        except Exception:
            pass
    for lc, rc in zip(left_candidates, right_candidates):
        if lc.exists() and rc.exists():
            return _load_image_unicode(lc), _load_image_unicode(rc)
    return generate_synthetic_stereo_pair()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionMaster Stereo Depth Estimator (StereoSGBM + Metric Depth)"
    )
    parser.add_argument("--demo", action="store_true", help="Run headless demo with sample/synthetic pair")
    parser.add_argument("--left", type=str, default=None, help="Path to left rectified stereo image")
    parser.add_argument("--right", type=str, default=None, help="Path to right rectified stereo image")
    parser.add_argument("--focal", type=float, default=500.0, help="Focal length in pixels (default: 500.0)")
    parser.add_argument("--baseline", type=float, default=0.12, help="Stereo baseline in meters (default: 0.12)")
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

    results = estimate_stereo_depth(
        left_img,
        right_img,
        focal_px=args.focal,
        baseline_m=args.baseline,
    )

    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_stereo_depth.png"
    )
    saved = _save_image_unicode(results["montage"], output_path)
    valid_disp = results["disparity"][results["disparity"] > 0.5]
    mean_d = float(valid_disp.mean()) if valid_disp.size else 0.0
    print(
        f"[stereo_depth_estimator] Saved 2x2 montage to: {saved} "
        f"(shape={results['montage'].shape}, mean_disparity={mean_d:.2f}px)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
