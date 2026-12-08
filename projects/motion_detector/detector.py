"""Motion Detector — Background Baseline Differencing & Contour Tracking.

Detects moving objects across video/image sequences using background baseline
differencing, morphological cleanup, and contour bounding-box extraction.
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
    from src.detection import find_contours as _src_find_contours  # type: ignore[import-not-found]
except ImportError:
    _src_find_contours = None

try:
    from src.utils import save_image as _src_save_image  # type: ignore[import-not-found]
except ImportError:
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


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if _src_to_grayscale is not None:
        try:
            return _src_to_grayscale(frame)
        except Exception:
            pass
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame.copy()


def detect_motion_sequence(
    frames: list[np.ndarray],
    min_area: int = 300,
) -> list[dict]:
    """Detect moving regions across an ordered sequence of frames.

    Args:
        frames: List of BGR or grayscale video frames.
        min_area: Minimum contour area (in pixels) to count as valid motion.

    Returns:
        List of dicts per frame with keys:
        ``{"frame_index": int, "boxes": list[tuple[int, int, int, int]],
        "motion_area": float, "annotated": np.ndarray}``.
    """
    if not frames:
        return []

    results: list[dict] = []
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    first_gray = cv2.GaussianBlur(_to_gray(frames[0]), (7, 7), 0)
    bg_model = first_gray.astype(np.float32)

    for idx, frame in enumerate(frames):
        annotated = _ensure_bgr(frame)
        gray = cv2.GaussianBlur(_to_gray(frame), (7, 7), 0)

        if idx == 0:
            boxes: list[tuple[int, int, int, int]] = []
            motion_area = 0.0
        else:
            bg_uint8 = cv2.convertScaleAbs(bg_model)
            diff = cv2.absdiff(bg_uint8, gray)
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
            mask = cv2.dilate(mask, dilate_kernel, iterations=2)

            if _src_find_contours is not None:
                try:
                    contours = _src_find_contours(mask)
                except Exception:
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
            else:
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )

            boxes = []
            motion_area = 0.0
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < float(min_area):
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                boxes.append((int(x), int(y), int(w), int(h)))
                motion_area += area

                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 235, 110), 2)
                cv2.putText(
                    annotated,
                    f"Motion ({int(area)}px)",
                    (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 235, 110),
                    1,
                    cv2.LINE_AA,
                )

            # Slowly adapt background baseline to resist gradual illumination drift
            cv2.accumulateWeighted(gray, bg_model, 0.02)

        # HUD overlay
        status = f"Frame {idx:02d} | Targets: {len(boxes)} | Area: {int(motion_area)} px"
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 30), (22, 24, 28), -1)
        cv2.putText(
            annotated,
            status,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 240, 245) if boxes else (160, 170, 180),
            1,
            cv2.LINE_AA,
        )

        results.append(
            {
                "frame_index": idx,
                "boxes": boxes,
                "motion_area": float(motion_area),
                "annotated": annotated,
            }
        )

    return results


def generate_synthetic_motion_sequence(
    num_frames: int = 12,
    width: int = 480,
    height: int = 320,
) -> list[np.ndarray]:
    """Generate a synthetic corridor scene with a moving target."""
    bg = np.full((height, width, 3), (36, 40, 46), dtype=np.uint8)
    # Static scene structure (floor perspective & columns)
    cv2.rectangle(bg, (0, int(height * 0.65)), (width, height), (52, 56, 62), -1)
    for x in range(60, width, 120):
        cv2.rectangle(bg, (x, 30), (x + 24, int(height * 0.65)), (64, 70, 80), -1)
    cv2.line(bg, (0, int(height * 0.65)), (width, int(height * 0.65)), (90, 96, 106), 2)

    frames: list[np.ndarray] = [bg.copy()]
    for i in range(1, num_frames):
        frame = bg.copy()
        t = (i - 1) / max(1, num_frames - 2)
        cx = int(55 + t * (width - 120))
        cy = int(height * 0.62 - 20 * np.sin(t * np.pi))

        # Moving autonomous rover/person silhouette
        cv2.rectangle(frame, (cx - 28, cy - 42), (cx + 28, cy + 28), (60, 165, 245), -1)
        cv2.circle(frame, (cx, cy - 56), 14, (190, 215, 245), -1)
        frames.append(frame)
    return frames


def _load_frames_from_dir(frames_dir: Path) -> list[np.ndarray]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No image frames found in directory: {frames_dir}")
    return [_load_image_unicode(p) for p in paths]


def _build_sequence_montage(results: list[dict], max_panels: int = 6) -> np.ndarray:
    """Arrange evenly spaced annotated frames into a summary grid."""
    if len(results) <= max_panels:
        chosen = results
    else:
        indices = np.linspace(0, len(results) - 1, max_panels, dtype=int)
        chosen = [results[i] for i in indices]

    panels = [item["annotated"] for item in chosen]
    while len(panels) % 3 != 0 and len(panels) > 3:
        panels.append(np.full_like(panels[0], (20, 22, 26)))

    if len(panels) <= 3:
        return np.hstack(panels)
    rows = [np.hstack(panels[i : i + 3]) for i in range(0, len(panels), 3)]
    return np.vstack(rows)


def _run_camera_loop(camera_index: int, output_path: Path, min_area: int) -> int:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    captured: list[np.ndarray] = []
    try:
        for _ in range(120):
            ok, frame = cap.read()
            if not ok:
                break
            captured.append(frame)
            if len(captured) >= 30:
                break
    finally:
        cap.release()

    if not captured:
        raise RuntimeError("No frames captured from camera.")

    results = detect_motion_sequence(captured, min_area=min_area)
    montage = _build_sequence_montage(results)
    saved = _save_image_unicode(montage, output_path)
    print(f"[motion_detector] Processed {len(results)} camera frames; saved to {saved}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionMaster Motion Detector")
    parser.add_argument("--demo", action="store_true", help="Run headless demo on sample or synthetic sequence")
    parser.add_argument("--frames-dir", type=str, default=None, help="Directory of ordered image frames")
    parser.add_argument("--camera", type=int, default=None, help="Optional webcam device index")
    parser.add_argument("--min-area", type=int, default=300, help="Minimum contour area in pixels")
    parser.add_argument("--output", type=str, default=None, help="Output annotated montage path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_motion_detector.png"
    )

    if args.camera is not None:
        return _run_camera_loop(args.camera, output_path, args.min_area)

    if args.frames_dir:
        frames = _load_frames_from_dir(Path(args.frames_dir))
    else:
        sample_dir = _REPO_ROOT / "data" / "samples" / "motion_frames"
        if sample_dir.exists() and any(sample_dir.iterdir()):
            frames = _load_frames_from_dir(sample_dir)
        else:
            frames = generate_synthetic_motion_sequence()

    results = detect_motion_sequence(frames, min_area=args.min_area)
    montage = _build_sequence_montage(results)
    saved = _save_image_unicode(montage, output_path)
    motion_frames = sum(1 for r in results if r["boxes"])
    print(
        f"[motion_detector] Processed {len(results)} frames "
        f"({motion_frames} with motion); saved montage to {saved}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
