"""
VisionMaster — Module 01: Image Preprocessing & Fundamental Operations.

Provides Unicode-safe image loading for Windows paths and foundational
spatial, color-space, and intensity transformation utilities built on OpenCV
and NumPy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np


PathLike = Union[str, Path]

_COLOR_CONVERSIONS: Dict[str, int] = {
    "HSV": cv2.COLOR_BGR2HSV,
    "LAB": cv2.COLOR_BGR2LAB,
    "YCRCB": cv2.COLOR_BGR2YCrCb,
    "RGB": cv2.COLOR_BGR2RGB,
    "GRAY": cv2.COLOR_BGR2GRAY,
}

_INTERPOLATIONS: Dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate that `image` is a non-empty NumPy array with 2 or 3 dimensions."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray image, got {type(image).__name__}.")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(
            f"Expected a non-empty 2D or 3D image array, got shape {image.shape}."
        )
    return image


def _ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Return `image` as uint8, clipping values if conversion is needed."""
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Convert 2D grayscale or 4-channel BGRA images to 3-channel BGR."""
    _validate_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    channels = image.shape[2]
    if channels == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if channels == 3:
        return image
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported channel count {channels}; expected 1, 3, or 4.")


def load_image(file_path: PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Load an image from disk in a Unicode-safe manner.

    Uses ``np.fromfile`` + ``cv2.imdecode`` instead of ``cv2.imread`` so that
    non-ASCII / Turkish characters in Windows file paths are handled reliably.

    Args:
        file_path: Path to the image file.
        flags: OpenCV ``imread`` flag (default: ``cv2.IMREAD_COLOR``).

    Returns:
        Decoded image as a NumPy ``ndarray``.

    Raises:
        ValueError: If the file does not exist or cannot be decoded.
    """
    path = Path(file_path)
    if not path.is_file():
        raise ValueError(f"Could not load image at {file_path}")

    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"Could not load image at {file_path}")

    image = cv2.imdecode(buf, flags)
    if image is None:
        raise ValueError(f"Could not load image at {file_path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to 2D grayscale, or copy if already grayscale.

    Args:
        image: Input 2D grayscale or 3D (1/3/4-channel) image array.

    Returns:
        2D grayscale ``ndarray``.
    """
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0].copy()
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported channel count {channels}; expected 1, 3, or 4.")


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    inter: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Resize an image while preserving aspect ratio when one dimension is omitted.

    Args:
        image: Input image array.
        width: Target width in pixels, or ``None`` to scale proportionally.
        height: Target height in pixels, or ``None`` to scale proportionally.
        inter: OpenCV interpolation flag (default: ``cv2.INTER_AREA``).

    Returns:
        Resized image array.
    """
    _validate_image(image)
    if width is None and height is None:
        return image.copy()

    if width is not None and width <= 0:
        raise ValueError(f"width must be positive, got {width}.")
    if height is not None and height <= 0:
        raise ValueError(f"height must be positive, got {height}.")

    orig_h, orig_w = image.shape[:2]
    if width is not None and height is not None:
        dim = (int(width), int(height))
    elif width is None:
        ratio = float(height) / float(orig_h)
        dim = (max(1, int(round(orig_w * ratio))), int(height))
    else:
        ratio = float(width) / float(orig_w)
        dim = (int(width), max(1, int(round(orig_h * ratio))))

    return cv2.resize(image, dim, interpolation=inter)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) in grayscale.

    Args:
        image: Input grayscale or color image.
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization ``(cols, rows)``.

    Returns:
        2D contrast-enhanced grayscale ``uint8`` image.
    """
    gray = _ensure_uint8(to_grayscale(image))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_clahe_color(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE selectively to the luminance (L) channel in CIELAB color space.

    Converts BGR -> LAB, enhances only the L channel so hue and chroma remain
    undistorted, and converts back to BGR.

    Args:
        image: Input BGR image (grayscale inputs are promoted to 3-channel BGR).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization ``(cols, rows)``.

    Returns:
        Contrast-enhanced 3-channel BGR ``uint8`` image.
    """
    bgr = _ensure_uint8(_ensure_bgr(image))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def convert_color_space(image: np.ndarray, target: str = "HSV") -> np.ndarray:
    """Convert a BGR image into a target color space.

    Supported targets: ``"HSV"``, ``"LAB"``, ``"YCrCb"``, ``"RGB"``, ``"GRAY"``.

    Args:
        image: Input BGR image (or 2D grayscale image).
        target: Destination color space name (case-insensitive).

    Returns:
        Converted image in the requested color space.

    Raises:
        ValueError: If ``target`` is not a supported color space.
    """
    _validate_image(image)
    if not isinstance(target, str):
        raise ValueError(f"Unsupported target color space: {target!r}")

    key = target.strip().upper()
    if key not in _COLOR_CONVERSIONS:
        supported = ", ".join(["HSV", "LAB", "YCrCb", "RGB", "GRAY"])
        raise ValueError(
            f"Unsupported target color space {target!r}. Expected one of: {supported}."
        )

    if key == "GRAY":
        return to_grayscale(image)

    bgr = _ensure_bgr(image)
    return cv2.cvtColor(bgr, _COLOR_CONVERSIONS[key])


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization on grayscale or LAB L-channel for color.

    Args:
        image: Input 2D grayscale or 3-channel BGR image.

    Returns:
        Histogram-equalized ``uint8`` image (2D for grayscale, 3-channel BGR for color).
    """
    _validate_image(image)
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        gray = _ensure_uint8(to_grayscale(image))
        return cv2.equalizeHist(gray)

    bgr = _ensure_uint8(_ensure_bgr(image))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_channel)
    return cv2.cvtColor(cv2.merge((l_eq, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply Look-Up Table (LUT) gamma correction to an image.

    Computes ``output = 255 * (input / 255) ** (1 / gamma)``. Values of
    ``gamma > 1.0`` brighten midtones, while ``0 < gamma < 1.0`` darken them.

    Args:
        image: Input grayscale or color image.
        gamma: Positive gamma factor (must be ``> 0``).

    Returns:
        Gamma-corrected ``uint8`` image.

    Raises:
        ValueError: If ``gamma`` is not a finite number greater than zero.
    """
    _validate_image(image)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise ValueError(f"gamma must be a positive number, got {gamma!r}.")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}.")

    src = _ensure_uint8(image)
    inv_gamma = 1.0 / float(gamma)
    normalized = np.arange(256, dtype=np.float32) / 255.0
    table = np.clip(np.round((normalized ** inv_gamma) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(src, table)


def compare_interpolations(
    image: np.ndarray,
    scale: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Resize an image using four interpolation methods for visual/numeric comparison.

    Args:
        image: Input image array.
        scale: Positive scaling factor (e.g., ``2.0`` doubles width and height).

    Returns:
        Dictionary mapping ``"nearest"``, ``"bilinear"``, ``"bicubic"``, and
        ``"lanczos"`` to their respective resized images.
    """
    _validate_image(image)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"scale must be a positive number, got {scale!r}.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}.")

    orig_h, orig_w = image.shape[:2]
    target_w = max(1, int(round(orig_w * float(scale))))
    target_h = max(1, int(round(orig_h * float(scale))))

    return {
        name: cv2.resize(image, (target_w, target_h), interpolation=flag)
        for name, flag in _INTERPOLATIONS.items()
    }
