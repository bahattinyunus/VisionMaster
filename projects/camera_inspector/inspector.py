"""Camera Pipeline Inspector — Bayer RAW, ISO Noise, ISP & Lens Distortion.

Simulates a digital camera imaging pipeline from Bayer RGGB sensor capture
through ISO noise, full ISP reconstruction, and radial lens distortion,
producing a labeled 2x2 comparison montage.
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
    from src.camera import (  # type: ignore[import-not-found]
        CameraIntrinsics,
        run_isp_pipeline as _src_run_isp_pipeline,
        simulate_bayer_mosaic as _src_simulate_bayer_mosaic,
        simulate_lens_distortion as _src_simulate_lens_distortion,
        simulate_sensor_noise as _src_simulate_sensor_noise,
        undistort_image as _src_undistort_image,
    )
    _HAS_SRC_CAMERA = True
except ImportError:
    CameraIntrinsics = None
    _src_simulate_bayer_mosaic = None
    _src_simulate_sensor_noise = None
    _src_run_isp_pipeline = None
    _src_simulate_lens_distortion = None
    _src_undistort_image = None
    _HAS_SRC_CAMERA = False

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
    """Ensure an image array is 3-channel BGR uint8."""
    if image is None or image.size == 0:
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


def _simulate_bayer_rggb(image: np.ndarray) -> np.ndarray:
    """Simulate a 2D RGGB Bayer color filter array mosaic from a BGR image."""
    if _HAS_SRC_CAMERA and _src_simulate_bayer_mosaic is not None:
        try:
            res = _src_simulate_bayer_mosaic(image)
            if isinstance(res, np.ndarray) and res.ndim == 2:
                return res.astype(np.uint8)
        except Exception:
            pass

    h, w = image.shape[:2]
    bayer = np.zeros((h, w), dtype=np.uint8)
    # BGR channels: B=0, G=1, R=2 -> RGGB pattern
    bayer[0::2, 0::2] = image[0::2, 0::2, 2]  # R
    bayer[0::2, 1::2] = image[0::2, 1::2, 1]  # G
    bayer[1::2, 0::2] = image[1::2, 0::2, 1]  # G
    bayer[1::2, 1::2] = image[1::2, 1::2, 0]  # B
    return bayer


def _simulate_iso_noise(raw: np.ndarray, iso: int = 800, seed: int = 42) -> np.ndarray:
    """Apply Poisson shot noise and Gaussian read noise scaled by ISO."""
    if _HAS_SRC_CAMERA and _src_simulate_sensor_noise is not None:
        try:
            sig = inspect.signature(_src_simulate_sensor_noise)
            if "iso" in sig.parameters:
                res = _src_simulate_sensor_noise(raw, iso=iso)
            else:
                res = _src_simulate_sensor_noise(raw)
            if isinstance(res, np.ndarray) and res.shape == raw.shape:
                return np.clip(res, 0, 255).astype(np.uint8)
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    gain = max(float(iso), 50.0) / 100.0
    signal = raw.astype(np.float32)

    # Shot noise scales with sqrt(signal * gain); read noise scales linearly with gain
    shot_std = np.sqrt(np.maximum(signal, 1.0)) * (0.45 * np.sqrt(gain))
    read_std = 1.2 * gain
    noise = rng.normal(0.0, 1.0, size=raw.shape).astype(np.float32) * np.sqrt(
        shot_std**2 + read_std**2
    )
    noisy = np.clip(signal + noise, 0.0, 255.0).astype(np.uint8)
    return noisy


def _gray_world_awb(bgr: np.ndarray) -> np.ndarray:
    """Balance channel gains using the Gray World assumption."""
    flt = bgr.astype(np.float32)
    means = flt.mean(axis=(0, 1))
    means = np.maximum(means, 1e-3)
    target = float(means.mean())
    gains = np.clip(target / means, 0.65, 1.65)
    balanced = np.clip(flt * gains[None, None, :], 0.0, 255.0).astype(np.uint8)
    return balanced


def _run_isp(noisy_raw: np.ndarray, iso: int = 800) -> np.ndarray:
    """Reconstruct a clean BGR image from noisy RGGB Bayer raw data."""
    if _HAS_SRC_CAMERA and _src_run_isp_pipeline is not None:
        try:
            res = _src_run_isp_pipeline(noisy_raw)
            if isinstance(res, dict) and "output" in res:
                res = res["output"]
            if isinstance(res, np.ndarray) and res.ndim == 3 and res.shape[2] == 3:
                return np.clip(res, 0, 255).astype(np.uint8)
        except Exception:
            pass

    # 1. Demosaicing: OpenCV labels Bayer patterns by the (1,0),(1,1) row -> BG2BGR for RGGB
    demosaiced = cv2.cvtColor(noisy_raw, cv2.COLOR_BAYER_BG2BGR)

    # 2. Chroma/luma denoising scaled by ISO
    sigma_color = float(np.clip(12.0 + (iso / 100.0) * 3.5, 12.0, 55.0))
    denoised = cv2.bilateralFilter(demosaiced, d=5, sigmaColor=sigma_color, sigmaSpace=5.0)

    # 3. Auto White Balance (Gray World)
    awb = _gray_world_awb(denoised)

    # 4. Mild unsharp mask to recover micro-contrast lost during demosaicing/denoising
    blurred = cv2.GaussianBlur(awb, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(awb, 1.18, blurred, -0.18, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _apply_radial_distortion(image: np.ndarray, k1: float = -0.22) -> np.ndarray:
    """Apply radial barrel (k1 < 0) or pincushion (k1 > 0) lens distortion."""
    h, w = image.shape[:2]
    if _HAS_SRC_CAMERA and _src_simulate_lens_distortion is not None:
        try:
            sig = inspect.signature(_src_simulate_lens_distortion)
            params = sig.parameters
            if "k1" in params:
                res = _src_simulate_lens_distortion(image, k1=k1)
            elif CameraIntrinsics is not None and "intrinsics" in params:
                f = float(max(h, w))
                intr = CameraIntrinsics(fx=f, fy=f, cx=w / 2.0, cy=h / 2.0)
                res = _src_simulate_lens_distortion(image, intr, k1=k1)
            else:
                res = _src_simulate_lens_distortion(image)
            if isinstance(res, np.ndarray) and res.shape == image.shape:
                return res.astype(np.uint8)
        except Exception:
            pass

    if abs(k1) < 1e-8:
        return image.copy()

    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    f = float(max(h, w)) * 0.85

    ys, xs = np.indices((h, w), dtype=np.float32)
    xn = (xs - cx) / f
    yn = (ys - cy) / f
    r2 = xn * xn + yn * yn

    # Inverse-mapping distortion factor for clean forward appearance:
    # Negative k1 pulls corners inward (barrel distortion).
    factor = 1.0 - k1 * r2
    map_x = (xn * factor) * f + cx
    map_y = (yn * factor) * f + cy

    distorted = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(18, 18, 22),
    )
    return distorted


def _visualize_bayer_mosaic(bayer: np.ndarray) -> np.ndarray:
    """Create a false-color RGB visualization of a 2D RGGB Bayer mosaic."""
    h, w = bayer.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[0::2, 0::2, 2] = bayer[0::2, 0::2]  # R
    vis[0::2, 1::2, 1] = bayer[0::2, 1::2]  # G
    vis[1::2, 0::2, 1] = bayer[1::2, 0::2]  # G
    vis[1::2, 1::2, 0] = bayer[1::2, 1::2]  # B
    return vis


def _draw_labeled_tile(image: np.ndarray, label: str, accent_bgr: tuple[int, int, int]) -> np.ndarray:
    """Attach a crisp dark header banner with label text onto a montage tile."""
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
        0.58,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return tile


def _build_montage(
    original: np.ndarray,
    noisy_bayer: np.ndarray,
    isp_final: np.ndarray,
    distorted: np.ndarray,
    iso: int,
    k1: float,
) -> np.ndarray:
    """Assemble a labeled 2x2 comparison montage."""
    bayer_vis = _visualize_bayer_mosaic(noisy_bayer)
    tl = _draw_labeled_tile(original, "1. Original", (255, 200, 80))
    tr = _draw_labeled_tile(bayer_vis, f"2. Bayer + Noise (ISO {iso})", (80, 180, 255))
    bl = _draw_labeled_tile(isp_final, "3. ISP Restored", (90, 220, 120))
    br = _draw_labeled_tile(distorted, f"4. Lens Distorted (k1={k1:.2f})", (180, 110, 255))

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


def inspect_camera_pipeline(
    image: np.ndarray,
    iso: int = 800,
    k1: float = -0.22,
) -> dict[str, np.ndarray]:
    """Run full camera pipeline inspection: Bayer RAW -> Noise -> ISP -> Distortion.

    Args:
        image: Input BGR image array.
        iso: Simulated sensor ISO sensitivity (higher values increase noise).
        k1: Radial distortion coefficient (negative = barrel, positive = pincushion).

    Returns:
        Dictionary with keys ``"raw"``, ``"noisy"``, ``"isp_final"``,
        ``"distorted"``, and ``"montage"``.
    """
    bgr = _ensure_bgr_uint8(image)
    raw = _simulate_bayer_rggb(bgr)
    noisy = _simulate_iso_noise(raw, iso=iso)
    isp_final = _run_isp(noisy, iso=iso)
    distorted = _apply_radial_distortion(isp_final, k1=k1)
    montage = _build_montage(bgr, noisy, isp_final, distorted, iso=iso, k1=k1)

    return {
        "raw": raw,
        "noisy": noisy,
        "isp_final": isp_final,
        "distorted": distorted,
        "montage": montage,
    }


def generate_synthetic_color_chart(width: int = 640, height: int = 480) -> np.ndarray:
    """Generate a synthetic Macbeth-inspired ColorChecker + calibration grid."""
    chart = np.full((height, width, 3), (38, 40, 44), dtype=np.uint8)

    # Outer calibration grid to make radial lens distortion clearly visible
    step = 40
    for x in range(0, width, step):
        cv2.line(chart, (x, 0), (x, height - 1), (62, 66, 72), 1)
    for y in range(0, height, step):
        cv2.line(chart, (0, y), (width - 1, y), (62, 66, 72), 1)

    # 24 classic ColorChecker-inspired swatches in BGR
    swatch_colors_bgr = [
        (68, 82, 115), (130, 150, 194), (157, 122, 98), (67, 108, 87),
        (177, 128, 133), (170, 189, 103), (44, 126, 214), (166, 91, 80),
        (99, 90, 193), (108, 60, 94), (64, 188, 157), (46, 163, 224),
        (150, 61, 56), (73, 148, 70), (60, 54, 175), (31, 199, 231),
        (149, 86, 187), (161, 133, 8), (242, 243, 243), (200, 200, 200),
        (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    ]

    cols, rows = 6, 4
    margin_x, margin_y = int(width * 0.10), int(height * 0.14)
    gap = 10
    grid_w = width - 2 * margin_x
    grid_h = height - 2 * margin_y
    cell_w = (grid_w - (cols - 1) * gap) // cols
    cell_h = (grid_h - (rows - 1) * gap) // rows

    for idx, color in enumerate(swatch_colors_bgr):
        r, c = divmod(idx, cols)
        x0 = margin_x + c * (cell_w + gap)
        y0 = margin_y + r * (cell_h + gap)
        cv2.rectangle(chart, (x0, y0), (x0 + cell_w, y0 + cell_h), color, -1)
        cv2.rectangle(chart, (x0, y0), (x0 + cell_w, y0 + cell_h), (20, 20, 22), 2)

    cv2.putText(
        chart,
        "VisionMaster Calibration Chart",
        (margin_x, margin_y - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (230, 234, 240),
        2,
        cv2.LINE_AA,
    )
    return chart


def _resolve_demo_image() -> np.ndarray:
    """Load data/samples/color_chart.png if available, otherwise generate one."""
    candidates = [_REPO_ROOT / "data" / "samples" / "color_chart.png"]
    if _src_get_sample_path is not None:
        try:
            candidates.insert(0, Path(_src_get_sample_path("color_chart.png")))
        except Exception:
            pass
    for candidate in candidates:
        if candidate.exists():
            return _load_image_unicode(candidate)
    return generate_synthetic_color_chart()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionMaster Camera Pipeline Inspector (Bayer, ISO Noise, ISP, Distortion)"
    )
    parser.add_argument("--demo", action="store_true", help="Run headless demo with sample/synthetic chart")
    parser.add_argument("--input", type=str, default=None, help="Path to input image")
    parser.add_argument("--iso", type=int, default=800, help="Simulated sensor ISO (default: 800)")
    parser.add_argument("--k1", type=float, default=-0.22, help="Radial distortion k1 (default: -0.22)")
    parser.add_argument("--output", type=str, default=None, help="Output montage image path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.input:
        image = _load_image_unicode(args.input)
    else:
        image = _resolve_demo_image()

    results = inspect_camera_pipeline(image, iso=args.iso, k1=args.k1)

    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_camera_inspector.png"
    )
    saved = _save_image_unicode(results["montage"], output_path)
    print(f"[camera_inspector] Saved 2x2 montage to: {saved} (shape={results['montage'].shape})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
