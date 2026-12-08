"""Autonomous Lane Tracker — Canny, Trapezoidal ROI & Hough Extrapolation.

Detects left and right road lane markings via Canny edge extraction,
trapezoidal region-of-interest masking, Probabilistic Hough Transform,
slope-based line clustering, and corridor polygon rendering.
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
        load_image as _src_load_image,
        to_grayscale as _src_to_grayscale,
    )
except ImportError:
    _src_load_image = None
    _src_to_grayscale = None

try:
    from src.detection import (  # type: ignore[import-not-found]
        detect_edges_canny as _src_detect_edges_canny,
        detect_lines_hough as _src_detect_lines_hough,
    )
except ImportError:
    _src_detect_edges_canny = None
    _src_detect_lines_hough = None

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


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _roi_mask(edges: np.ndarray) -> np.ndarray:
    """Keep only edges inside the forward trapezoidal road region of interest."""
    h, w = edges.shape[:2]
    polygon = np.array(
        [
            [
                (int(round(w * 0.04)), h - 1),
                (int(round(w * 0.36)), int(round(h * 0.54))),
                (int(round(w * 0.64)), int(round(h * 0.54))),
                (int(round(w * 0.96)), h - 1),
            ]
        ],
        dtype=np.int32,
    )
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def _average_lane_line(
    segments: list[tuple[float, float, float]],
    y_bottom: int,
    y_top: int,
) -> tuple[int, int, int, int] | None:
    """Compute length-weighted average (slope, intercept) and extrapolate segment."""
    if not segments:
        return None
    weights = np.array([seg[2] for seg in segments], dtype=np.float64)
    slopes = np.array([seg[0] for seg in segments], dtype=np.float64)
    intercepts = np.array([seg[1] for seg in segments], dtype=np.float64)

    total_w = float(weights.sum())
    if total_w <= 1e-6:
        return None

    avg_slope = float(np.sum(slopes * weights) / total_w)
    avg_intercept = float(np.sum(intercepts * weights) / total_w)
    if abs(avg_slope) < 1e-4:
        return None

    x_bottom = int(round((y_bottom - avg_intercept) / avg_slope))
    x_top = int(round((y_top - avg_intercept) / avg_slope))
    return (x_bottom, int(y_bottom), x_top, int(y_top))


def track_lanes(image: np.ndarray) -> dict:
    """Detect and extrapolate left/right road lanes on an input frame.

    Args:
        image: Input BGR or grayscale road image.

    Returns:
        Dictionary with keys:
        ``{"annotated": np.ndarray, "left_line": tuple | None,
        "right_line": tuple | None, "edges": np.ndarray}``.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be non-empty.")

    bgr = _ensure_bgr(image)
    h, w = bgr.shape[:2]

    gray = _to_gray(bgr)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if _src_detect_edges_canny is not None:
        try:
            edges = _src_detect_edges_canny(blurred, 50, 150)
        except Exception:
            edges = cv2.Canny(blurred, 50, 150)
    else:
        edges = cv2.Canny(blurred, 50, 150)

    roi_edges = _roi_mask(edges)

    min_line_len = max(15, int(round(min(h, w) * 0.06)))
    max_line_gap = max(20, int(round(min(h, w) * 0.09)))
    hough_thresh = max(18, int(round(min(h, w) * 0.05)))

    raw_lines = None
    if _src_detect_lines_hough is not None:
        try:
            raw_lines = _src_detect_lines_hough(
                roi_edges,
                threshold=hough_thresh,
                min_line_length=min_line_len,
                max_line_gap=max_line_gap,
            )
        except Exception:
            raw_lines = None

    if raw_lines is None:
        raw_lines = cv2.HoughLinesP(
            roi_edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=hough_thresh,
            minLineLength=min_line_len,
            maxLineGap=max_line_gap,
        )

    left_segments: list[tuple[float, float, float]] = []
    right_segments: list[tuple[float, float, float]] = []

    if raw_lines is not None:
        lines_arr = np.asarray(raw_lines).reshape(-1, 4)
        for x1, y1, x2, y2 in lines_arr:
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dx) < 1e-3:
                continue
            slope = dy / dx
            if abs(slope) < 0.35 or abs(slope) > 4.0:
                continue
            intercept = float(y1) - slope * float(x1)
            length = float(np.hypot(dx, dy))
            mid_x = 0.5 * (x1 + x2)
            # In image coords (y downward): left lane has negative slope, right lane positive
            if slope < 0.0 and mid_x < w * 0.65:
                left_segments.append((slope, intercept, length))
            elif slope > 0.0 and mid_x > w * 0.35:
                right_segments.append((slope, intercept, length))

    y_bottom = h - 1
    y_top = int(round(h * 0.58))
    left_line = _average_lane_line(left_segments, y_bottom, y_top)
    right_line = _average_lane_line(right_segments, y_bottom, y_top)

    annotated = bgr.copy()

    # Semi-transparent green lane corridor polygon when both lanes are found
    if left_line is not None and right_line is not None:
        overlay = annotated.copy()
        poly = np.array(
            [
                [left_line[0], left_line[1]],
                [left_line[2], left_line[3]],
                [right_line[2], right_line[3]],
                [right_line[0], right_line[1]],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(overlay, poly, (60, 210, 90))
        annotated = cv2.addWeighted(overlay, 0.30, annotated, 0.70, 0.0)

    # Cyan left lane, amber right lane
    if left_line is not None:
        cv2.line(
            annotated,
            (left_line[0], left_line[1]),
            (left_line[2], left_line[3]),
            (255, 225, 0),
            5,
            cv2.LINE_AA,
        )
    if right_line is not None:
        cv2.line(
            annotated,
            (right_line[0], right_line[1]),
            (right_line[2], right_line[3]),
            (0, 185, 255),
            5,
            cv2.LINE_AA,
        )

    hud = (
        f"Left: {'OK' if left_line else 'NONE'} | "
        f"Right: {'OK' if right_line else 'NONE'}"
    )
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 30), (20, 22, 26), -1)
    cv2.putText(
        annotated,
        hud,
        (12, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    return {
        "annotated": annotated,
        "left_line": left_line,
        "right_line": right_line,
        "edges": roi_edges,
    }


def generate_synthetic_road_scene(width: int = 640, height: int = 480) -> np.ndarray:
    """Generate a synthetic highway perspective scene with left and right lane markings."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(height * 0.48)

    # Sky gradient
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        img[y, :] = (
            int(195 - 50 * t),
            int(150 - 25 * t),
            int(95 - 15 * t),
        )

    # Roadside terrain
    img[horizon_y:, :] = (52, 74, 54)

    # Asphalt road trapezoid
    road_poly = np.array(
        [
            [int(width * 0.04), height - 1],
            [int(width * 0.42), horizon_y],
            [int(width * 0.58), horizon_y],
            [int(width * 0.96), height - 1],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, road_poly, (58, 60, 64))

    # Left solid amber/white lane line
    cv2.line(
        img,
        (int(width * 0.14), height - 1),
        (int(width * 0.44), int(height * 0.56)),
        (235, 240, 245),
        8,
        cv2.LINE_AA,
    )
    # Right solid white lane line
    cv2.line(
        img,
        (int(width * 0.86), height - 1),
        (int(width * 0.56), int(height * 0.56)),
        (235, 240, 245),
        8,
        cv2.LINE_AA,
    )
    # Center dashed divider (outside primary lane borders for realism)
    for k in range(5):
        t0 = 0.58 + k * 0.085
        t1 = min(0.98, t0 + 0.045)
        y0 = int(height * t0)
        y1 = int(height * t1)
        cv2.line(img, (width // 2, y0), (width // 2, y1), (70, 210, 240), 4, cv2.LINE_AA)

    return img


def _resolve_demo_image() -> np.ndarray:
    for name in ("road.png", "lane_road.png", "lanes.png"):
        candidates = [_REPO_ROOT / "data" / "samples" / name]
        if _src_get_sample_path is not None:
            try:
                candidates.insert(0, Path(_src_get_sample_path(name)))
            except Exception:
                pass
        for cand in candidates:
            if cand.exists():
                return _load_image_unicode(cand)
    return generate_synthetic_road_scene()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionMaster Autonomous Lane Tracker")
    parser.add_argument("--demo", action="store_true", help="Run headless demo on sample/synthetic road")
    parser.add_argument("--input", type=str, default=None, help="Path to input road image")
    parser.add_argument("--output", type=str, default=None, help="Output annotated image path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input:
        image = _load_image_unicode(args.input)
    else:
        image = _resolve_demo_image()

    res = track_lanes(image)
    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_lane_tracker.png"
    )
    saved = _save_image_unicode(res["annotated"], output_path)
    print(
        f"[lane_tracker] left={res['left_line']} right={res['right_line']} -> saved to {saved}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
