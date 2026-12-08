"""Morphological operations, thresholding, and segmentation utilities for VisionMaster.

Implemented using OpenCV and NumPy only (no scikit-image dependency).
"""

from __future__ import annotations

import cv2
import numpy as np

_SHAPE_MAP: dict[str, int] = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}

_ADAPTIVE_METHOD_MAP: dict[str, int] = {
    "gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    "mean": cv2.ADAPTIVE_THRESH_MEAN_C,
}


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to single-channel grayscale if it has 3 or 4 channels."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        if arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    """Convert an image to single-channel uint8 grayscale in [0, 255]."""
    gray = _to_grayscale(image)
    if gray.dtype == np.uint8:
        return gray
    if gray.dtype == np.bool_:
        return gray.astype(np.uint8) * 255
    if np.issubdtype(gray.dtype, np.floating) and gray.size > 0 and gray.max() <= 1.0 and gray.min() >= 0.0:
        return np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
    return np.clip(gray, 0, 255).astype(np.uint8)


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Ensure an image is 3-channel BGR uint8."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(_to_uint8_gray(arr), cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(_to_uint8_gray(arr[:, :, 0]), cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.astype(np.uint8, copy=False).copy()
    raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")


def _to_binary_uint8(binary_image: np.ndarray) -> np.ndarray:
    """Normalize a binary/grayscale image into uint8 with values in {0, 255}."""
    gray = _to_grayscale(binary_image)
    if gray.dtype == np.bool_:
        return np.where(gray, 255, 0).astype(np.uint8)
    if gray.size == 0:
        return gray.astype(np.uint8)
    if gray.max() <= 1 and gray.min() >= 0:
        return np.where(gray > 0, 255, 0).astype(np.uint8)
    if gray.dtype == np.uint8 and np.all((gray == 0) | (gray == 255)):
        return gray
    return np.where(gray > 127, 255, 0).astype(np.uint8)


def make_kernel(shape: str = "rect", ksize: int = 5) -> np.ndarray:
    """Create a morphological structuring element.

    Args:
        shape: Kernel shape, one of ``"rect"``, ``"ellipse"``, or ``"cross"``.
        ksize: Side length of the square structuring element (must be >= 1).

    Returns:
        2D ``uint8`` structuring element array of shape ``(ksize, ksize)``.
    """
    if not isinstance(shape, str) or shape.lower() not in _SHAPE_MAP:
        raise ValueError(
            f"Invalid kernel shape {shape!r}. Expected one of {tuple(_SHAPE_MAP)}."
        )
    if not isinstance(ksize, (int, np.integer)) or int(ksize) < 1:
        raise ValueError(f"ksize must be a positive integer, got {ksize!r}.")
    size = int(ksize)
    return cv2.getStructuringElement(_SHAPE_MAP[shape.lower()], (size, size))


def erode(
    image: np.ndarray,
    ksize: int = 5,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """Apply morphological erosion to an image."""
    if int(iterations) < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations!r}.")
    kernel = make_kernel(shape=shape, ksize=ksize)
    return cv2.erode(image, kernel, iterations=int(iterations))


def dilate(
    image: np.ndarray,
    ksize: int = 5,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """Apply morphological dilation to an image."""
    if int(iterations) < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations!r}.")
    kernel = make_kernel(shape=shape, ksize=ksize)
    return cv2.dilate(image, kernel, iterations=int(iterations))


def morph_open(
    image: np.ndarray,
    ksize: int = 5,
    shape: str = "rect",
) -> np.ndarray:
    """Apply morphological opening (erosion followed by dilation)."""
    kernel = make_kernel(shape=shape, ksize=ksize)
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def morph_close(
    image: np.ndarray,
    ksize: int = 5,
    shape: str = "rect",
) -> np.ndarray:
    """Apply morphological closing (dilation followed by erosion)."""
    kernel = make_kernel(shape=shape, ksize=ksize)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def morph_gradient(
    image: np.ndarray,
    ksize: int = 5,
    shape: str = "rect",
) -> np.ndarray:
    """Compute the morphological gradient (dilation minus erosion)."""
    kernel = make_kernel(shape=shape, ksize=ksize)
    return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)


def hit_or_miss(binary_image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply the Hit-or-Miss transform on a binary image.

    Converts ``binary_image`` to ``uint8`` ``{0, 255}`` if needed and applies
    ``cv2.morphologyEx(..., cv2.MORPH_HITMISS, kernel)`` with ``{-1, 0, 1}``
    pattern entries.
    """
    binary = _to_binary_uint8(binary_image)
    k = np.asarray(kernel, dtype=np.int32)
    if k.ndim != 2:
        raise ValueError(f"kernel must be 2D, got shape {k.shape}.")
    return cv2.morphologyEx(binary, cv2.MORPH_HITMISS, k)


def threshold_otsu(image: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute global Otsu threshold and binary mask.

    Converts 3-channel images to grayscale automatically.

    Returns:
        Tuple of ``(thresh_val, binary_uint8)`` with values in ``{0, 255}``.
    """
    gray = _to_uint8_gray(image)
    thresh_val, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return float(thresh_val), binary.astype(np.uint8, copy=False)


def threshold_adaptive(
    image: np.ndarray,
    block_size: int = 11,
    c: int = 2,
    method: str = "gaussian",
) -> np.ndarray:
    """Apply adaptive local thresholding using Gaussian or mean neighborhoods.

    Enforces an odd ``block_size >= 3``.
    """
    if not isinstance(method, str) or method.lower() not in _ADAPTIVE_METHOD_MAP:
        raise ValueError(
            f"Invalid adaptive method {method!r}. Expected one of {tuple(_ADAPTIVE_METHOD_MAP)}."
        )
    if not isinstance(block_size, (int, np.integer)) or int(block_size) < 3 or int(block_size) % 2 == 0:
        raise ValueError(
            f"block_size must be an odd integer >= 3, got {block_size!r}."
        )
    gray = _to_uint8_gray(image)
    return cv2.adaptiveThreshold(
        gray,
        255,
        _ADAPTIVE_METHOD_MAP[method.lower()],
        cv2.THRESH_BINARY,
        int(block_size),
        float(c),
    )


def threshold_niblack(
    image: np.ndarray,
    window_size: int = 15,
    k: float = -0.2,
) -> np.ndarray:
    """Apply Niblack local thresholding using pure OpenCV/NumPy box filtering.

    Computes local mean and standard deviation via ``cv2.boxFilter`` in
    ``float64``: ``thresh = mean + k * sqrt(max(0, E[X^2] - E[X]^2))``.
    """
    if not isinstance(window_size, (int, np.integer)) or int(window_size) < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size!r}.")
    win = int(window_size)
    gray = _to_grayscale(image).astype(np.float64)
    mean = cv2.boxFilter(
        gray,
        cv2.CV_64F,
        (win, win),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    mean_sq = cv2.boxFilter(
        gray * gray,
        cv2.CV_64F,
        (win, win),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    std = np.sqrt(np.maximum(0.0, mean_sq - mean * mean))
    thresh = mean + float(k) * std
    return np.where(gray > thresh, 255, 0).astype(np.uint8)


def segment_watershed(bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment touching objects via Otsu + opening + distance transform + watershed.

    Returns:
        Tuple of ``(markers_int32, visualized_bgr)``, where ``markers_int32`` has
        watershed boundaries labeled ``-1``, background labeled ``1``, and each
        segmented region labeled ``>= 2``.
    """
    bgr = _to_bgr(bgr_image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = make_kernel("rect", 3)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist.max()) if dist.size > 0 else 0.0
    if max_dist > 0.0:
        _, sure_fg = cv2.threshold(dist, 0.7 * max_dist, 255, cv2.THRESH_BINARY)
        sure_fg = sure_fg.astype(np.uint8)
    else:
        sure_fg = np.zeros_like(opening, dtype=np.uint8)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(bgr, markers)

    visualized = bgr.copy()
    rng = np.random.default_rng(42)
    unique_labels = [int(lbl) for lbl in np.unique(markers) if lbl > 1]
    if unique_labels:
        overlay = visualized.copy()
        for lbl in unique_labels:
            color = rng.integers(50, 255, size=3, dtype=np.uint8)
            overlay[markers == lbl] = color
        visualized = cv2.addWeighted(visualized, 0.55, overlay, 0.45, 0)
    visualized[markers == -1] = (0, 0, 255)

    return markers, visualized


def segment_grabcut(
    bgr_image: np.ndarray,
    rect: tuple[int, int, int, int],
    iter_count: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract foreground using OpenCV GrabCut initialized with a bounding rect.

    Args:
        bgr_image: Input BGR image.
        rect: Bounding box ``(x, y, width, height)`` enclosing the foreground.
        iter_count: Number of GrabCut EM iterations.

    Returns:
        Tuple of ``(binary_mask_uint8_0_255, foreground_bgr)``.
    """
    if int(iter_count) < 1:
        raise ValueError(f"iter_count must be >= 1, got {iter_count!r}.")
    if len(rect) != 4:
        raise ValueError(f"rect must be a 4-tuple (x, y, w, h), got {rect!r}.")

    bgr = _to_bgr(bgr_image)
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        bgr,
        mask,
        tuple(int(v) for v in rect),
        bgd_model,
        fgd_model,
        int(iter_count),
        cv2.GC_INIT_WITH_RECT,
    )

    binary_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    foreground_bgr = cv2.bitwise_and(bgr, bgr, mask=binary_mask)
    return binary_mask, foreground_bgr
