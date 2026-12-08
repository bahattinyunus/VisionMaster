"""Virtual Painter — HSV Stylus Tracking & Augmented Canvas Blending.

Tracks a colored stylus tip in HSV color space across video frames, draws
anti-aliased strokes onto a persistent canvas, and composites the artwork
back onto the live frame.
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
    from src.detection import find_contours as _src_find_contours  # type: ignore[import-not-found]
except ImportError:
    _src_find_contours = None

try:
    from src.utils import save_image as _src_save_image  # type: ignore[import-not-found]
except ImportError:
    _src_save_image = None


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


class VirtualPainter:
    """Interactive air-drawing canvas driven by HSV color-masked stylus tracking."""

    def __init__(
        self,
        canvas_shape: tuple[int, int] = (480, 640),
        draw_color_bgr: tuple[int, int, int] = (0, 220, 255),
        brush_thickness: int = 8,
    ) -> None:
        self.canvas_shape = (int(canvas_shape[0]), int(canvas_shape[1]))
        self.draw_color_bgr = tuple(int(c) for c in draw_color_bgr)
        self.brush_thickness = max(1, int(brush_thickness))
        self.canvas = np.zeros((self.canvas_shape[0], self.canvas_shape[1], 3), dtype=np.uint8)
        self.prev_point: tuple[int, int] | None = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset_canvas(self) -> None:
        """Clear all strokes and reset previous tip tracking state."""
        self.canvas.fill(0)
        self.prev_point = None

    def _detect_stylus_tip(
        self,
        frame: np.ndarray,
        lower_hsv: tuple[int, int, int],
        upper_hsv: tuple[int, int, int],
    ) -> tuple[int, int] | None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.asarray(lower_hsv, dtype=np.uint8)
        upper = np.asarray(upper_hsv, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)

        if _src_find_contours is not None:
            try:
                contours = _src_find_contours(mask)
            except Exception:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        else:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 35.0:
            return None

        moments = cv2.moments(largest)
        if moments["m00"] > 1e-5:
            cx = int(round(moments["m10"] / moments["m00"]))
            cy = int(round(moments["m01"] / moments["m00"]))
        else:
            x, y, w, h = cv2.boundingRect(largest)
            cx, cy = x + w // 2, y + h // 2
        return (cx, cy)

    def process_frame(
        self,
        frame: np.ndarray,
        lower_hsv: tuple[int, int, int] = (95, 120, 80),
        upper_hsv: tuple[int, int, int] = (130, 255, 255),
    ) -> np.ndarray:
        """Detect stylus tip, update stroke canvas, and return blended BGR frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame must be non-empty.")

        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        if bgr.shape[:2] != self.canvas.shape[:2]:
            self.canvas = cv2.resize(
                self.canvas,
                (bgr.shape[1], bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            self.canvas_shape = (bgr.shape[0], bgr.shape[1])

        tip = self._detect_stylus_tip(bgr, lower_hsv, upper_hsv)
        if tip is not None:
            if self.prev_point is None:
                cv2.circle(
                    self.canvas,
                    tip,
                    max(1, self.brush_thickness // 2),
                    self.draw_color_bgr,
                    -1,
                    cv2.LINE_AA,
                )
            else:
                cv2.line(
                    self.canvas,
                    self.prev_point,
                    tip,
                    self.draw_color_bgr,
                    self.brush_thickness,
                    cv2.LINE_AA,
                )
            self.prev_point = tip
        else:
            self.prev_point = None

        # Composite non-zero canvas strokes onto frame
        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        paint_mask = canvas_gray > 0
        annotated = bgr.copy()
        if np.any(paint_mask):
            blended = cv2.addWeighted(annotated, 0.2, self.canvas, 0.8, 0.0)
            annotated[paint_mask] = blended[paint_mask]

        if tip is not None:
            cv2.circle(annotated, tip, self.brush_thickness + 4, (255, 255, 255), 2, cv2.LINE_AA)

        return annotated


def generate_synthetic_stylus_frames(
    num_frames: int = 50,
    width: int = 640,
    height: int = 480,
) -> list[np.ndarray]:
    """Generate synthetic frames with a smooth blue stylus moving on a Lissajous path."""
    bg = np.full((height, width, 3), (26, 30, 38), dtype=np.uint8)
    for x in range(0, width, 40):
        cv2.line(bg, (x, 0), (x, height), (36, 42, 52), 1)
    for y in range(0, height, 40):
        cv2.line(bg, (0, y), (width, y), (36, 42, 52), 1)

    cv2.putText(
        bg,
        "VisionMaster Virtual Painter (HSV Blue Stylus)",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )

    frames: list[np.ndarray] = []
    # BGR (240, 80, 20) corresponds to HSV ~(111, 234, 240) -> inside (95..130, 120..255, 80..255)
    stylus_bgr = (240, 80, 20)
    for i in range(num_frames):
        t = (i / max(1, num_frames - 1)) * 2.0 * np.pi
        cx = int(width * 0.5 + (width * 0.32) * np.sin(t))
        cy = int(height * 0.54 + (height * 0.24) * np.sin(2.0 * t))
        frame = bg.copy()
        cv2.circle(frame, (cx, cy), 14, stylus_bgr, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 16, (220, 230, 240), 2, cv2.LINE_AA)
        frames.append(frame)
    return frames


def _run_camera_capture(camera_index: int, output_path: Path) -> int:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    painter: VirtualPainter | None = None
    last_frame: np.ndarray | None = None
    try:
        for _ in range(60):
            ok, frame = cap.read()
            if not ok:
                break
            if painter is None:
                painter = VirtualPainter(canvas_shape=(frame.shape[0], frame.shape[1]))
            last_frame = painter.process_frame(frame)
    finally:
        cap.release()

    if last_frame is None:
        raise RuntimeError("Failed to capture frames from camera.")

    saved = _save_image_unicode(last_frame, output_path)
    print(f"[virtual_painter] Saved camera painted frame to {saved}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionMaster Virtual Painter (HSV Stylus)")
    parser.add_argument("--demo", action="store_true", help="Run headless synthetic stylus trajectory demo")
    parser.add_argument("--camera", type=int, default=None, help="Optional webcam device index")
    parser.add_argument("--output", type=str, default=None, help="Output painted image path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / "visionmaster_virtual_painter.png"
    )

    if args.camera is not None:
        return _run_camera_capture(args.camera, output_path)

    frames = generate_synthetic_stylus_frames()
    painter = VirtualPainter(canvas_shape=(frames[0].shape[0], frames[0].shape[1]))
    final_frame = frames[0]
    for frame in frames:
        final_frame = painter.process_frame(frame)

    saved = _save_image_unicode(final_frame, output_path)
    print(f"[virtual_painter] Rendered {len(frames)} frames; saved painted canvas to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
