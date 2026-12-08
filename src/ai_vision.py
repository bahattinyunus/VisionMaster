"""Module 05: AI Integration utilities for VisionMaster.

Provides classical object detection (Haar Cascades, HOG + Linear SVM),
Non-Maximum Suppression (NMS), letterbox preprocessing, and an OpenCV DNN /
YOLO detection wrapper.
"""

from __future__ import annotations

import os
from typing import Sequence

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    """Validate that the input is a non-empty numpy image array."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray.")


def _load_haar_cascade(xml_filename: str) -> cv2.CascadeClassifier:
    """Load a built-in OpenCV Haar cascade XML classifier."""
    cascade_path = os.path.join(cv2.data.haarcascades, xml_filename)
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise FileNotFoundError(f"Haar cascade file could not be loaded: {cascade_path}")
    return cascade


def _to_equalized_gray(image: np.ndarray) -> np.ndarray:
    """Convert an image to uint8 grayscale and apply histogram equalization."""
    _validate_image(image)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(gray)


def _format_boxes(detections: Sequence | np.ndarray) -> list[tuple[int, int, int, int]]:
    """Normalize OpenCV detection rectangles into a list of (x, y, w, h) int tuples."""
    if detections is None or len(detections) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]


def detect_faces_haar(
    image: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (30, 30),
) -> list[tuple[int, int, int, int]]:
    """Detect frontal faces using OpenCV's default Haar cascade classifier.

    Args:
        image: Input BGR or grayscale image.
        scale_factor: Image pyramid reduction factor (> 1.0).
        min_neighbors: Minimum neighbor rectangles required to retain a detection.
        min_size: Minimum possible object size (width, height).

    Returns:
        List of bounding boxes as ``(x, y, w, h)`` integer tuples.
    """
    cascade = _load_haar_cascade("haarcascade_frontalface_default.xml")
    gray_eq = _to_equalized_gray(image)
    faces = cascade.detectMultiScale(
        gray_eq,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    return _format_boxes(faces)


def detect_eyes_haar(
    image: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
) -> list[tuple[int, int, int, int]]:
    """Detect eyes using OpenCV's Haar eye cascade classifier.

    Args:
        image: Input BGR or grayscale image (typically a face ROI or full frame).
        scale_factor: Image pyramid reduction factor (> 1.0).
        min_neighbors: Minimum neighbor rectangles required to retain a detection.

    Returns:
        List of bounding boxes as ``(x, y, w, h)`` integer tuples.
    """
    cascade = _load_haar_cascade("haarcascade_eye.xml")
    gray_eq = _to_equalized_gray(image)
    eyes = cascade.detectMultiScale(
        gray_eq,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
    )
    return _format_boxes(eyes)


def detect_people_hog(
    image: np.ndarray,
    win_stride: tuple[int, int] = (8, 8),
    padding: tuple[int, int] = (8, 8),
    scale: float = 1.05,
) -> tuple[list[tuple[int, int, int, int]], list[float]]:
    """Detect pedestrians using HOG descriptors and a pre-trained linear SVM.

    Args:
        image: Input BGR or grayscale image (at least 64x128 for detection).
        win_stride: Sliding window step size ``(dx, dy)``.
        padding: Border padding around the detection window ``(px, py)``.
        scale: Image pyramid scale factor (> 1.0).

    Returns:
        Tuple of ``(boxes, weights)`` where ``boxes`` is a list of
        ``(x, y, w, h)`` integer tuples and ``weights`` is a list of floats.
        Returns ``([], [])`` if the image is smaller than the 64x128 HOG window.
    """
    _validate_image(image)
    height, width = image.shape[:2]
    if width < 64 or height < 128:
        return [], []

    proc = image
    if proc.ndim == 3 and proc.shape[2] == 4:
        proc = cv2.cvtColor(proc, cv2.COLOR_BGRA2BGR)
    if proc.dtype != np.uint8:
        proc = np.clip(proc, 0, 255).astype(np.uint8)

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    rects, weights = hog.detectMultiScale(
        proc,
        winStride=win_stride,
        padding=padding,
        scale=scale,
    )
    boxes = _format_boxes(rects)
    if weights is None or len(weights) == 0:
        return boxes, []
    scores = [float(w) for w in np.asarray(weights).flatten()]
    return boxes, scores


def apply_nms(
    boxes: list,
    scores: list,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.4,
) -> list[int]:
    """Apply Non-Maximum Suppression to filter overlapping bounding boxes.

    Args:
        boxes: Sequence of ``[x, y, w, h]`` bounding boxes.
        scores: Confidence scores corresponding to each box.
        score_threshold: Minimum confidence required before NMS.
        nms_threshold: Intersection-over-Union (IoU) suppression threshold.

    Returns:
        List of kept box indices as Python ``int`` values.
    """
    if not boxes or not scores:
        return []

    formatted_boxes = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes]
    formatted_scores = [float(s) for s in scores]

    indices = cv2.dnn.NMSBoxes(
        formatted_boxes,
        formatted_scores,
        score_threshold,
        nms_threshold,
    )
    if indices is None or len(indices) == 0:
        return []
    return [int(idx) for idx in np.asarray(indices).flatten()]


def letterbox_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize an image preserving aspect ratio and pad symmetrically to target size.

    Args:
        image: Input image of shape ``(H, W)`` or ``(H, W, C)``.
        target_size: Target dimensions as ``(target_h, target_w)``.
        color: Padding border color ``(B, G, R)``.

    Returns:
        Tuple of ``(padded_image, scale_ratio, (pad_w, pad_h))`` where ``pad_w``
        and ``pad_h`` are the top-left padding offsets in pixels.
    """
    _validate_image(image)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")

    orig_h, orig_w = image.shape[:2]
    ratio = min(target_h / orig_h, target_w / orig_w)

    new_w = min(target_w, max(1, int(round(orig_w * ratio))))
    new_h = min(target_h, max(1, int(round(orig_h * ratio))))

    if (new_w, new_h) != (orig_w, orig_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image.copy()

    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    pad_w = int(round(dw - 0.1))
    pad_h = int(round(dh - 0.1))
    right = target_w - new_w - pad_w
    bottom = target_h - new_h - pad_h

    if resized.ndim == 2:
        border_value: tuple[int, ...] | int = int(color[0])
    elif resized.shape[2] == 4:
        border_value = (int(color[0]), int(color[1]), int(color[2]), 255)
    else:
        border_value = (int(color[0]), int(color[1]), int(color[2]))

    padded = cv2.copyMakeBorder(
        resized,
        pad_h,
        bottom,
        pad_w,
        right,
        cv2.BORDER_CONSTANT,
        value=border_value,
    )
    return padded, float(ratio), (pad_w, pad_h)


class DNNDetector:
    """OpenCV DNN inference wrapper with YOLO preprocessing and postprocessing."""

    def __init__(
        self,
        model_path: str | None = None,
        config_path: str | None = None,
    ) -> None:
        """Initialize the detector with an optional pre-trained model file.

        When ``model_path`` is ``None``, ``self.net`` stays ``None`` so that
        ``preprocess`` and ``postprocess_yolo`` can still be used offline.
        """
        self.model_path = model_path
        self.config_path = config_path
        self.net: cv2.dnn.Net | None = None

        if model_path is None:
            return

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if config_path is not None and not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        if str(model_path).lower().endswith(".onnx"):
            try:
                self.net = cv2.dnn.readNetFromONNX(str(model_path))
            except cv2.error:
                with open(model_path, "rb") as model_file:
                    buffer = np.frombuffer(model_file.read(), dtype=np.uint8)
                self.net = cv2.dnn.readNetFromONNX(buffer)
        elif config_path is not None:
            self.net = cv2.dnn.readNet(str(model_path), str(config_path))
        else:
            self.net = cv2.dnn.readNet(str(model_path))

    def preprocess(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] = (640, 640),
        scale: float = 1.0 / 255.0,
        swap_rb: bool = True,
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Letterbox an image and convert it into a 4D NCHW DNN input blob."""
        padded, ratio, pad = letterbox_image(image, target_size=input_size)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=scale,
            size=(padded.shape[1], padded.shape[0]),
            swapRB=swap_rb,
            crop=False,
        )
        return blob, ratio, pad

    def postprocess_yolo(
        self,
        output: np.ndarray,
        orig_shape: tuple[int, int],
        ratio: float = 1.0,
        pad: tuple[int, int] = (0, 0),
        conf_thresh: float = 0.25,
        nms_thresh: float = 0.45,
    ) -> list[dict]:
        """Decode YOLOv8/YOLOv5 raw output tensors and apply NMS.

        Supports YOLOv8-style ``(1, 4+C, N)`` / ``(4+C, N)`` and YOLOv5-style
        ``(1, N, 5+C)`` / ``(N, 5+C)`` layouts.

        Returns:
            List of dicts: ``{"box": (x, y, w, h), "class_id": int, "confidence": float}``.
        """
        arr = np.asarray(output, dtype=np.float32)
        if arr.size == 0:
            return []

        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D or 3D YOLO output tensor, got shape {output.shape}")

        # YOLOv8 outputs (4 + C, N) where feature count < anchor count;
        # YOLOv5 outputs (N, 5 + C) where anchor count >= feature count.
        if arr.shape[0] < arr.shape[1]:
            preds = arr.T
            if preds.shape[1] < 5:
                raise ValueError(f"YOLOv8 tensor must have at least 5 channels, got {preds.shape[1]}")
            class_scores = preds[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            confidences = class_scores[np.arange(preds.shape[0]), class_ids]
        else:
            preds = arr
            if preds.shape[1] < 5:
                raise ValueError(f"YOLOv5 tensor must have at least 5 columns, got {preds.shape[1]}")
            obj_conf = preds[:, 4]
            if preds.shape[1] > 5:
                class_scores = preds[:, 5:]
                class_ids = np.argmax(class_scores, axis=1)
                confidences = obj_conf * class_scores[np.arange(preds.shape[0]), class_ids]
            else:
                class_ids = np.zeros(preds.shape[0], dtype=np.int64)
                confidences = obj_conf

        mask = (confidences >= conf_thresh) & (preds[:, 2] > 0) & (preds[:, 3] > 0)
        if not np.any(mask):
            return []

        filtered_preds = preds[mask]
        filtered_classes = class_ids[mask]
        filtered_confs = confidences[mask]

        orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
        pad_w, pad_h = pad

        boxes: list[tuple[int, int, int, int]] = []
        scores: list[float] = []
        kept_classes: list[int] = []

        for row, cls_id, conf in zip(filtered_preds, filtered_classes, filtered_confs):
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = max(0.0, min(float(orig_w), (cx - bw / 2.0 - pad_w) / ratio))
            y1 = max(0.0, min(float(orig_h), (cy - bh / 2.0 - pad_h) / ratio))
            x2 = max(0.0, min(float(orig_w), (cx + bw / 2.0 - pad_w) / ratio))
            y2 = max(0.0, min(float(orig_h), (cy + bh / 2.0 - pad_h) / ratio))

            ix1, iy1 = int(round(x1)), int(round(y1))
            iw, ih = int(round(x2 - x1)), int(round(y2 - y1))
            if iw <= 0 or ih <= 0:
                continue

            boxes.append((ix1, iy1, iw, ih))
            scores.append(float(conf))
            kept_classes.append(int(cls_id))

        keep_indices = apply_nms(
            boxes,
            scores,
            score_threshold=conf_thresh,
            nms_threshold=nms_thresh,
        )
        return [
            {
                "box": boxes[i],
                "class_id": kept_classes[i],
                "confidence": scores[i],
            }
            for i in keep_indices
        ]

    def predict(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] = (640, 640),
        conf_thresh: float = 0.25,
        nms_thresh: float = 0.45,
        scale: float = 1.0 / 255.0,
        swap_rb: bool = True,
    ) -> list[dict]:
        """Run end-to-end DNN inference and YOLO postprocessing on an image."""
        if self.net is None:
            raise RuntimeError(
                "No DNN model loaded. Initialize DNNDetector with a valid model_path."
            )

        blob, ratio, pad = self.preprocess(
            image,
            input_size=input_size,
            scale=scale,
            swap_rb=swap_rb,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        return self.postprocess_yolo(
            output,
            orig_shape=image.shape[:2],
            ratio=ratio,
            pad=pad,
            conf_thresh=conf_thresh,
            nms_thresh=nms_thresh,
        )
