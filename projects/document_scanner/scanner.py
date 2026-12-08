"""Perspective Document Scanner — 4-Point Contour Detection & Top-Down Dewarping.

Detects the largest rectangular document boundary in an image, orders its four
corners, applies a homography perspective transform, and enhances readability
via CLAHE + adaptive thresholding.
"""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from src.preprocessing import (  # type: ignore[import-not-found]
        apply_clahe as _src_apply_clahe,
        load_image as _src_load_image,
        to_grayscale as _src_to_grayscale,
    )
except ImportError:
    _src_load_image = None
    _src_to_grayscale = None
    _src_apply_clahe = None

try:
    from src.detection import (  # type: ignore[import-not-found]
        detect_edges_canny as _src_detect_edges_canny,
        find_contours as _src_find_contours,
    )
except ImportError:
    _src_detect_edges_canny = None
    _src_find_contours = None

try:
    from src.utils import (  # type: ignore[import-not-found]
        get_sample_path as _src_get_sample_path,
        save_image as _src_save_image,
    )
except ImportError:
    _src_get_sample_path = None
    _src_save_image = None


def _load_image_unicode(path: str | Path) -> np.ndarray:
    """Load an image from a potentially Unicode path."""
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
    """Save an image to a potentially Unicode path."""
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


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if _src_to_grayscale is not None:
        try:
            return _src_to_grayscale(image)
        except Exception:
            pass
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _apply_clahe_gray(gray: np.ndarray) -> np.ndarray:
    if _src_apply_clahe is not None:
        try:
            res = _src_apply_clahe(gray)
            if isinstance(res, np.ndarray) and res.ndim == 2:
                return res
        except Exception:
            pass
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points as [top-left, top-right, bottom-right, bottom-left]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = arr.sum(axis=1)
    rect[0] = arr[np.argmin(s)]  # top-left has smallest x + y
    rect[2] = arr[np.argmax(s)]  # bottom-right has largest x + y

    diff = np.diff(arr, axis=1)  # y - x
    rect[1] = arr[np.argmin(diff)]  # top-right has smallest y - x
    rect[3] = arr[np.argmax(diff)]  # bottom-left has largest y - x
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Warp a quadrilateral region of ``image`` into a top-down rectangle."""
    rect = order_points(pts)
    tl, tr, br, bl = rect

    width_bottom = np.linalg.norm(br - bl)
    width_top = np.linalg.norm(tr - tl)
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)
    max_height = max(1, int(round(max(height_right, height_left))))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def _enhance_scanned_page(warped: np.ndarray) -> np.ndarray:
    """Enhance document readability with CLAHE and adaptive thresholding."""
    gray = _to_gray(warped)
    normalized = _apply_clahe_gray(gray)
    denoised = cv2.GaussianBlur(normalized, (3, 3), 0)
    block_size = max(11, (min(denoised.shape[:2]) // 20) | 1)
    scanned = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        10,
    )
    return scanned


def _find_document_quad(image: np.ndarray) -> np.ndarray | None:
    """Find the largest 4-vertex convex contour representing a document page."""
    h, w = image.shape[:2]
    target_h = 600.0
    ratio = h / target_h if h > target_h else 1.0
    resized = (
        cv2.resize(image, (max(1, int(round(w / ratio))), max(1, int(round(h / ratio)))))
        if ratio > 1.0
        else image.copy()
    )

    gray = _to_gray(resized)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if _src_detect_edges_canny is not None:
        try:
            edges = _src_detect_edges_canny(blurred, 50, 150)
        except Exception:
            edges = cv2.Canny(blurred, 50, 150)
    else:
        edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    if _src_find_contours is not None:
        try:
            contours = _src_find_contours(closed)
        except Exception:
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    else:
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    img_area = float(resized.shape[0] * resized.shape[1])
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.08:
            continue
        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(4, 2).astype(np.float32) * ratio
                return order_points(pts)

    return None


def scan_document(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Detect a document quadrilateral, warp to top-down view, and binarize.

    Args:
        image: Input BGR or grayscale image.

    Returns:
        Tuple of ``(scanned_image, contour_4pts)``. If no 4-corner document
        contour is found, falls back to the enhanced full image and ``None``.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be non-empty.")

    quad = _find_document_quad(image)
    if quad is None:
        return _enhance_scanned_page(image), None

    warped = four_point_transform(image, quad)
    scanned = _enhance_scanned_page(warped)
    return scanned, quad


def generate_synthetic_document_scene(width: int = 800, height: int = 600) -> np.ndarray:
    """Create a synthetic perspective-tilted document on a textured desk."""
    # Textured dark desk surface
    rng = np.random.default_rng(7)
    scene = np.full((height, width, 3), (48, 56, 68), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(height, width, 1), dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Clean flat document page
    doc_w, doc_h = 440, 580
    page = np.full((doc_h, doc_w, 3), (242, 242, 238), dtype=np.uint8)
    cv2.rectangle(page, (24, 28), (doc_w - 24, 86), (40, 60, 95), -1)
    cv2.putText(page, "VISIONMASTER LAB", (42, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    lines = [
        "DOCUMENT SCANNER TEST REPORT",
        "Perspective Homography & Adaptive Thresholding",
        "----------------------------------------",
        "1. Canny Edge + Morphological Closure",
        "2. Largest 4-Vertex Polygon Approximation",
        "3. Corner Ordering: TL, TR, BR, BL",
        "4. Warp Perspective Rectification",
        "5. CLAHE + Gaussian Adaptive Binarization",
        "",
        "Status: VERIFIED HEADLESS",
    ]
    y = 135
    for i, text in enumerate(lines):
        thick = 2 if i == 0 else 1
        scale = 0.62 if i == 0 else 0.48
        cv2.putText(page, text, (32, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (32, 34, 38), thick, cv2.LINE_AA)
        y += 38

    cv2.rectangle(page, (32, 490), (220, 545), (30, 30, 35), 2)
    cv2.putText(page, "APPROVED", (56, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 110, 40), 2, cv2.LINE_AA)

    # Warp document onto desk with realistic perspective tilt
    src_pts = np.array([[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]], dtype=np.float32)
    dst_pts = np.array([[210, 75], [610, 115], [670, 535], [140, 495]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_page = cv2.warpPerspective(page, matrix, (width, height))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    scene[mask > 0] = warped_page[mask > 0]
    return scene


def _build_demo_comparison(original: np.ndarray, scanned: np.ndarray, quad: np.ndarray | None) -> np.ndarray:
    """Create a side-by-side comparison showing detected contour and final scan."""
    annotated = original.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
    if quad is not None:
        pts = quad.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(annotated, [pts], True, (0, 230, 110), 3, cv2.LINE_AA)
        for idx, (x, y) in enumerate(quad.astype(np.int32)):
            cv2.circle(annotated, (int(x), int(y)), 7, (0, 180, 255), -1)
            cv2.putText(annotated, str(idx), (int(x) + 8, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    scanned_bgr = cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR) if scanned.ndim == 2 else scanned
    target_h = annotated.shape[0]
    scale = target_h / max(1, scanned_bgr.shape[0])
    scanned_resized = cv2.resize(
        scanned_bgr, (max(1, int(round(scanned_bgr.shape[1] * scale))), target_h)
    )
    divider = np.full((target_h, 8, 3), (30, 32, 38), dtype=np.uint8)
    return np.hstack([annotated, divider, scanned_resized])


def _resolve_demo_image() -> np.ndarray:
    for name in ("document.png", "receipt.png"):
        candidates = [_REPO_ROOT / "data" / "samples" / name]
        if _src_get_sample_path is not None:
            try:
                candidates.insert(0, Path(_src_get_sample_path(name)))
            except Exception:
                pass
        for cand in candidates:
            if cand.exists():
                return _load_image_unicode(cand)
    return generate_synthetic_document_scene()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionMaster Perspective Document Scanner")
    parser.add_argument("--demo", action="store_true", help="Run headless demo on sample/synthetic document")
    parser.add_argument("--input", type=str, default=None, help="Path to input document photo")
    parser.add_argument("--output", type=str, default=None, help="Path to save output image")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input:
        image = _load_image_unicode(args.input)
        scanned, quad = scan_document(image)
        out_img = scanned
    else:
        image = _resolve_demo_image()
        scanned, quad = scan_document(image)
        out_img = _build_demo_comparison(image, scanned, quad)

    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_document_scanner.png"
    )
    saved = _save_image_unicode(out_img, output_path)
    status = "4-corner contour found" if quad is not None else "fallback full-frame scan"
    print(f"[document_scanner] {status}; saved to {saved} (scanned shape={scanned.shape})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
