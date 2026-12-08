"""Core image I/O and visualization utilities for VisionMaster.

Provides Windows-Unicode-safe image loading/saving and headless-safe Matplotlib
visualization helpers for notebooks and projects.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR(A) image to RGB(A), passing grayscale images through.

    Args:
        image: Input image array (2D grayscale, 3-channel BGR, or 4-channel BGRA).

    Returns:
        Converted RGB/RGBA array, or the original grayscale array unchanged.

    Raises:
        ValueError: If ``image`` is empty or has an unsupported number of dimensions/channels.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        return image

    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return image
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

    raise ValueError(f"Unsupported image shape for color conversion: {image.shape}")


def load_image(file_path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Load an image from a path safely, supporting Windows Unicode paths.

    Args:
        file_path: Path to the image file.
        flags: OpenCV ``imread`` flags (default: ``cv2.IMREAD_COLOR``).

    Returns:
        Decoded image as a NumPy array.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, flags)
    if image is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return image


def save_image(image: np.ndarray, file_path: str | Path) -> Path:
    """Save an image to disk using a Windows-Unicode-safe encoding path.

    Creates parent directories if they do not exist and encodes via
    ``cv2.imencode`` + ``tofile`` instead of ``cv2.imwrite``.

    Args:
        image: Image array to save.
        file_path: Destination file path (must include an image extension such as ``.png``).

    Returns:
        Resolved ``Path`` to the saved image file.

    Raises:
        ValueError: If the image is invalid, extension is missing, or encoding fails.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Cannot save an empty or invalid image.")

    path = Path(file_path)
    ext = path.suffix
    if not ext:
        raise ValueError(f"File path must include an image extension: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        success, encoded = cv2.imencode(ext, image)
    except cv2.error as exc:
        raise ValueError(f"Failed to encode image with extension '{ext}': {exc}") from exc

    if not success or encoded is None:
        raise ValueError(f"cv2.imencode failed for path: {path}")

    encoded.tofile(str(path))
    return path


def _prepare_display_image(image: np.ndarray, cmap: str | None) -> tuple[np.ndarray, str | None]:
    """Normalize image array and colormap for Matplotlib ``imshow``."""
    if image.ndim == 2:
        return image, cmap if cmap is not None else "gray"
    if image.ndim == 3 and image.shape[2] == 1:
        return np.squeeze(image, axis=2), cmap if cmap is not None else "gray"
    if cmap is not None:
        return bgr_to_rgb(image), cmap
    return bgr_to_rgb(image), None


def _finalize_figure(fig: plt.Figure, save_path: str | Path | None, show: bool) -> None:
    """Save figure if requested, optionally display it, and close when headless."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_path), bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def show_image(
    image: np.ndarray,
    title: str = "Image",
    cmap: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Display a single image with Matplotlib in a BGR/grayscale/headless-safe way.

    Args:
        image: Input image (2D grayscale or 3/4-channel BGR/BGRA).
        title: Figure title.
        cmap: Optional Matplotlib colormap override.
        save_path: Optional path to save the rendered figure.
        show: Whether to call ``plt.show()``. When ``False``, closes the figure to avoid leaks.
    """
    display_img, resolved_cmap = _prepare_display_image(image, cmap)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(display_img, cmap=resolved_cmap)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    _finalize_figure(fig, save_path, show)


def compare_images(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | Iterable[str] | None = None,
    rows: int = 1,
    cols: int | None = None,
    figsize: tuple[float, float] = (15, 5),
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Display multiple images side by side in a grid.

    Args:
        images: Sequence of images (each 2D grayscale or 3/4-channel BGR/BGRA).
        titles: Titles corresponding to ``images``.
        rows: Number of grid rows.
        cols: Number of grid columns. Computed automatically from ``len(images)`` if ``None``.
        figsize: Matplotlib figure size ``(width, height)``.
        save_path: Optional path to save the rendered figure.
        show: Whether to call ``plt.show()``. When ``False``, closes the figure to avoid leaks.

    Raises:
        ValueError: If ``images`` is empty or ``rows``/``cols`` are invalid.
    """
    if not images:
        raise ValueError("compare_images requires at least one image.")
    if rows < 1:
        raise ValueError("rows must be >= 1.")

    resolved_cols = cols if cols is not None else math.ceil(len(images) / rows)
    if resolved_cols < 1:
        raise ValueError("cols must be >= 1.")

    title_list = list(titles) if titles is not None else []

    fig, axes = plt.subplots(rows, resolved_cols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < len(images):
            display_img, resolved_cmap = _prepare_display_image(images[idx], None)
            ax.imshow(display_img, cmap=resolved_cmap)
            if idx < len(title_list):
                ax.set_title(title_list[idx])
        ax.axis("off")

    fig.tight_layout()
    _finalize_figure(fig, save_path, show)


def plot_histogram(
    image: np.ndarray,
    title: str = "Histogram",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot pixel intensity histogram for a grayscale or BGR image.

    Args:
        image: Input image (2D grayscale or 3-channel BGR).
        title: Plot title.
        save_path: Optional path to save the rendered figure.
        show: Whether to call ``plt.show()``. When ``False``, closes the figure to avoid leaks.

    Raises:
        ValueError: If ``image`` is empty or has unsupported dimensions.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot plot histogram of an empty image.")

    fig, ax = plt.subplots(figsize=(8, 4))

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        gray = np.squeeze(image)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        ax.plot(hist, color="black", label="Intensity")
    elif image.ndim == 3 and image.shape[2] >= 3:
        for channel_idx, (color, label) in enumerate(zip(("b", "g", "r"), ("Blue", "Green", "Red"))):
            hist = cv2.calcHist([image], [channel_idx], None, [256], [0, 256]).ravel()
            ax.plot(hist, color=color, label=label)
        ax.legend()
    else:
        plt.close(fig)
        raise ValueError(f"Unsupported image shape for histogram: {image.shape}")

    ax.set_title(title)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Pixel Count")
    ax.set_xlim([0, 255])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _finalize_figure(fig, save_path, show)


def get_sample_path(filename: str) -> str:
    """Resolve ``<repo_root>/data/samples/<filename>`` as a string path.

    Args:
        filename: Relative filename (or subpath like ``"motion_frames/frame_00.png"``)
            inside ``data/samples/``.

    Returns:
        Absolute path string to the sample asset.
    """
    sample_path = Path(__file__).resolve().parent.parent / "data" / "samples" / filename
    return str(sample_path)
