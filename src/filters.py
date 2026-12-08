"""Spatial and frequency-domain image filtering utilities for VisionMaster.

This module implements pure-NumPy 2D convolution, kernel generation,
OpenCV-backed spatial smoothing/sharpening filters, and 2D Discrete Fourier
Transform (DFT) spectrum analysis and frequency-domain filtering.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "convolve2d_manual",
    "gaussian_kernel_2d",
    "apply_box_blur",
    "apply_gaussian_blur",
    "apply_median_blur",
    "apply_bilateral_filter",
    "unsharp_mask",
    "compute_dft_spectrum",
    "frequency_filter",
]

_PADDING_MODES = {
    "reflect": "reflect",
    "zero": "constant",
    "constant": "constant",
    "edge": "edge",
}


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate that the input is a non-empty 2D or 3D NumPy image array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray image, got {type(image).__name__}.")
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError(
            f"Image must be a non-empty 2D or 3D array, got shape {image.shape}."
        )
    return image


def _validate_odd_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a positive odd integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ivalue = int(value)
    if ivalue <= 0 or ivalue % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {ivalue}.")
    return ivalue


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that a numeric parameter is strictly positive."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    fvalue = float(value)
    if not np.isfinite(fvalue) or fvalue <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {fvalue}.")
    return fvalue


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip and round a numeric array to uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D (BGR/BGRA/single-channel) image to 2D grayscale."""
    _validate_image(image)
    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported channel count {channels} for grayscale conversion.")


def _pad_image(
    image: np.ndarray,
    pad_bounds: tuple[int, int, int, int],
    padding: str,
) -> np.ndarray:
    """Pad a 2D or 3D float64 image according to the requested boundary policy."""
    if padding not in _PADDING_MODES:
        raise ValueError(
            f"Unsupported padding mode {padding!r}. "
            f"Choose from {tuple(_PADDING_MODES.keys())}."
        )
    np_mode = _PADDING_MODES[padding]
    pad_top, pad_bottom, pad_left, pad_right = pad_bounds

    # NumPy reflect mode cannot reflect across an axis of length 1; fall back to edge.
    if np_mode == "reflect" and (image.shape[0] == 1 or image.shape[1] == 1):
        np_mode = "edge"

    pad_width: list[tuple[int, int]] = [(pad_top, pad_bottom), (pad_left, pad_right)]
    if image.ndim == 3:
        pad_width.append((0, 0))

    kwargs = {"constant_values": 0.0} if np_mode == "constant" else {}
    return np.pad(image, pad_width=pad_width, mode=np_mode, **kwargs)


def convolve2d_manual(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: str = "reflect",
    return_float: bool = False,
) -> np.ndarray:
    """Perform true 2D spatial convolution in pure NumPy.

    The kernel is flipped along both spatial axes (true mathematical convolution)
    and applied uniformly across 2D grayscale or 3D color images.

    Args:
        image: Input 2D grayscale `(H, W)` or 3D color `(H, W, C)` array.
        kernel: 2D convolution kernel `(kH, kW)`.
        padding: Boundary handling mode: `"reflect"`, `"zero"`, `"constant"`, or `"edge"`.
        return_float: If True, return unclipped `float64` values (useful for
            signed derivative kernels such as Sobel). Defaults to False, returning
            `uint8` clipped to `[0, 255]`.

    Returns:
        Convolved image with the exact same shape as `image`.
    """
    _validate_image(image)
    kernel_arr = np.asarray(kernel, dtype=np.float64)
    if kernel_arr.ndim != 2 or kernel_arr.size == 0:
        raise ValueError(
            f"Kernel must be a non-empty 2D array, got shape {kernel_arr.shape}."
        )

    kh, kw = kernel_arr.shape
    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    flipped = kernel_arr[::-1, ::-1]
    padded = _pad_image(
        image.astype(np.float64),
        (pad_top, pad_bottom, pad_left, pad_right),
        padding,
    )

    height, width = image.shape[:2]
    output = np.zeros(image.shape, dtype=np.float64)
    for ky in range(kh):
        for kx in range(kw):
            weight = flipped[ky, kx]
            if weight == 0.0:
                continue
            output += weight * padded[ky : ky + height, kx : kx + width]

    if return_float:
        return output
    return _to_uint8(output)


def gaussian_kernel_2d(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Generate a normalized 2D isotropic Gaussian kernel.

    Args:
        ksize: Kernel width and height (positive odd integer).
        sigma: Standard deviation of the Gaussian distribution (> 0).

    Returns:
        2D `float64` kernel of shape `(ksize, ksize)` summing to `1.0`.
    """
    k = _validate_odd_positive_int(ksize, "ksize")
    sig = _validate_positive_float(sigma, "sigma")

    radius = k // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sig ** 2))
    kernel /= np.sum(kernel)
    return kernel


def apply_box_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply normalized box (mean) smoothing using OpenCV.

    Args:
        image: Input 2D or 3D image array.
        ksize: Square kernel size (positive odd integer).

    Returns:
        Smoothed image matching the input shape and dtype.
    """
    _validate_image(image)
    k = _validate_odd_positive_int(ksize, "ksize")
    return cv2.blur(image, (k, k))


def apply_gaussian_blur(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply 2D Gaussian smoothing using OpenCV.

    Args:
        image: Input 2D or 3D image array.
        ksize: Square kernel size (positive odd integer).
        sigma: Gaussian standard deviation (> 0).

    Returns:
        Gaussian-smoothed image matching the input shape.
    """
    _validate_image(image)
    k = _validate_odd_positive_int(ksize, "ksize")
    sig = _validate_positive_float(sigma, "sigma")
    return cv2.GaussianBlur(image, (k, k), sigmaX=sig, sigmaY=sig)


def apply_median_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply non-linear median filtering to suppress impulse (salt-and-pepper) noise.

    Args:
        image: Input 2D or 3D image array.
        ksize: Square neighborhood size (positive odd integer).

    Returns:
        Median-filtered `uint8` image matching the input shape.
    """
    _validate_image(image)
    k = _validate_odd_positive_int(ksize, "ksize")
    src = _to_uint8(image)
    if k == 1:
        return src.copy()
    return cv2.medianBlur(src, k)


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering using OpenCV.

    Args:
        image: Input 2D grayscale or 3D BGR image.
        d: Diameter of each pixel neighborhood (non-positive derives from `sigma_space`).
        sigma_color: Filter sigma in the color/intensity space (> 0).
        sigma_space: Filter sigma in the coordinate space (> 0).

    Returns:
        Edge-preserving smoothed image.
    """
    _validate_image(image)
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)):
        raise TypeError(f"d must be an integer, got {type(d).__name__}.")
    sc = _validate_positive_float(sigma_color, "sigma_color")
    ss = _validate_positive_float(sigma_space, "sigma_space")

    src = image if image.dtype in (np.uint8, np.float32) else _to_uint8(image)
    return cv2.bilateralFilter(src, int(d), sc, ss)


def unsharp_mask(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
    amount: float = 1.5,
) -> np.ndarray:
    """Sharpen an image by adding scaled high-frequency detail (unsharp masking).

    Computes `sharpened = image + amount * (image - gaussian_blur(image))`.

    Args:
        image: Input 2D or 3D image array.
        ksize: Gaussian kernel size (positive odd integer).
        sigma: Gaussian standard deviation (> 0).
        amount: Sharpening strength factor (>= 0).

    Returns:
        Sharpened `uint8` image matching the input shape.
    """
    _validate_image(image)
    if isinstance(amount, bool) or not isinstance(amount, (int, float, np.number)):
        raise TypeError(f"amount must be a real number, got {type(amount).__name__}.")
    amt = float(amount)
    if not np.isfinite(amt) or amt < 0.0:
        raise ValueError(f"amount must be finite and >= 0, got {amt}.")

    blurred = apply_gaussian_blur(image, ksize=ksize, sigma=sigma).astype(np.float64)
    src_float = image.astype(np.float64)
    sharpened = src_float + amt * (src_float - blurred)
    return _to_uint8(sharpened)


def compute_dft_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the centered 2D Discrete Fourier Transform and log-magnitude spectrum.

    Args:
        image: Input 2D grayscale or 3D color image.

    Returns:
        Tuple `(fshift_complex, magnitude_uint8)` where `fshift_complex` is the
        zero-frequency-centered complex spectrum (`complex128`) and
        `magnitude_uint8` is the log-scaled magnitude normalized to `uint8` `[0, 255]`.
    """
    gray = _to_grayscale(image).astype(np.float64)
    fshift = np.fft.fftshift(np.fft.fft2(gray))

    log_mag = np.log1p(np.abs(fshift))
    mag_min = float(np.min(log_mag))
    mag_max = float(np.max(log_mag))
    if mag_max > mag_min:
        scaled = (log_mag - mag_min) / (mag_max - mag_min) * 255.0
    else:
        scaled = np.zeros_like(log_mag)

    return fshift, _to_uint8(scaled)


def _build_frequency_mask(
    shape: tuple[int, int],
    filter_type: str,
    cutoff: float,
    gaussian: bool,
) -> np.ndarray:
    """Construct an ideal or Gaussian 2D frequency-domain transfer mask."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y_coords = np.arange(rows, dtype=np.float64) - crow
    x_coords = np.arange(cols, dtype=np.float64) - ccol
    xx, yy = np.meshgrid(x_coords, y_coords)
    dist = np.sqrt(xx ** 2 + yy ** 2)

    if filter_type == "lowpass":
        if gaussian:
            return np.exp(-(dist ** 2) / (2.0 * cutoff ** 2))
        return (dist <= cutoff).astype(np.float64)

    if filter_type == "highpass":
        if gaussian:
            return 1.0 - np.exp(-(dist ** 2) / (2.0 * cutoff ** 2))
        return (dist > cutoff).astype(np.float64)

    if filter_type == "bandpass":
        low_cut = 0.5 * cutoff
        high_cut = 1.5 * cutoff
        if gaussian:
            sigma_band = 0.35 * cutoff
            return np.exp(-((dist - cutoff) ** 2) / (2.0 * sigma_band ** 2))
        return ((dist >= low_cut) & (dist <= high_cut)).astype(np.float64)

    raise ValueError(
        f"Unsupported filter_type {filter_type!r}. "
        "Choose from ('lowpass', 'highpass', 'bandpass')."
    )


def frequency_filter(
    image: np.ndarray,
    filter_type: str = "lowpass",
    cutoff: float = 30.0,
    gaussian: bool = True,
) -> np.ndarray:
    """Filter an image in the 2D frequency domain and reconstruct via inverse DFT.

    Args:
        image: Input 2D grayscale or 3D color image.
        filter_type: Mask type: `"lowpass"`, `"highpass"`, or `"bandpass"`.
        cutoff: Cutoff radius in frequency pixels (> 0). For `"bandpass"`, the
            passband spans `[0.5 * cutoff, 1.5 * cutoff]`.
        gaussian: If True, use a smooth Gaussian transfer function to avoid
            ringing artifacts; if False, use an ideal step mask.

    Returns:
        Filtered `uint8` grayscale image of exact shape `(H, W)`.
    """
    d0 = _validate_positive_float(cutoff, "cutoff")
    gray = _to_grayscale(image).astype(np.float64)

    fshift = np.fft.fftshift(np.fft.fft2(gray))
    mask = _build_frequency_mask(gray.shape, filter_type, d0, gaussian)
    filtered_shift = fshift * mask

    reconstructed = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
    return _to_uint8(reconstructed)
