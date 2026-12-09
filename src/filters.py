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
    "gabor_filter_bank",
    "apply_laplacian_sharpen",
    "notch_reject_filter",
    "build_gaussian_pyramid",
    "build_laplacian_pyramid",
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


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ivalue = int(value)
    if ivalue <= 0:
        raise ValueError(f"{name} must be >= 1, got {ivalue}.")
    return ivalue


def gabor_filter_bank(
    image: np.ndarray,
    orientations: int = 4,
    ksize: int = 21,
    sigma: float = 4.0,
    lambd: float = 10.0,
    gamma: float = 0.5,
) -> list[np.ndarray]:
    """Apply an oriented bank of 2D Gabor filters to a grayscale image.

    Generates ``orientations`` evenly spaced kernels over ``[0, pi)`` using
    ``cv2.getGaborKernel`` and convolves each with the grayscale input.

    Args:
        image: Input 2D grayscale or 3D color image.
        orientations: Number of filter orientations (>= 1).
        ksize: Square Gabor kernel size (positive odd integer).
        sigma: Gaussian envelope standard deviation (> 0).
        lambd: Sinusoidal carrier wavelength in pixels (> 0).
        gamma: Spatial aspect ratio (> 0).

    Returns:
        List of ``orientations`` ``uint8`` response arrays matching ``(H, W)``.
    """
    n_orient = _validate_positive_int(orientations, "orientations")
    k = _validate_odd_positive_int(ksize, "ksize")
    sig = _validate_positive_float(sigma, "sigma")
    wav = _validate_positive_float(lambd, "lambd")
    asp = _validate_positive_float(gamma, "gamma")

    gray = _to_grayscale(image).astype(np.float32)
    responses: list[np.ndarray] = []
    for idx in range(n_orient):
        theta = idx * np.pi / n_orient
        kernel = cv2.getGaborKernel((k, k), sig, theta, wav, asp, ktype=cv2.CV_32F)
        abs_sum = float(np.sum(np.abs(kernel)))
        if abs_sum > 0.0:
            kernel = kernel / (0.5 * abs_sum)
        filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
        responses.append(_to_uint8(np.abs(filtered)))
    return responses


def apply_laplacian_sharpen(image: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Sharpen a grayscale or BGR image by subtracting a scaled Laplacian.

    Computes ``image - alpha * Laplacian(image)`` and clips to ``uint8``.

    Args:
        image: Input 2D grayscale or 3D color image.
        alpha: Sharpening weight (>= 0).

    Returns:
        Sharpened ``uint8`` image matching the input shape.
    """
    _validate_image(image)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
        raise TypeError(f"alpha must be a real number, got {type(alpha).__name__}.")
    weight = float(alpha)
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {weight}.")

    src = image.astype(np.float64)
    laplacian = cv2.Laplacian(src, cv2.CV_64F)
    sharpened = src - weight * laplacian
    return _to_uint8(sharpened)


def notch_reject_filter(
    image: np.ndarray,
    centers: list[tuple[int, int]],
    radius: float = 10.0,
) -> np.ndarray:
    """Suppress periodic frequency components with a symmetric Gaussian notch-reject filter.

    Each entry ``(dx, dy)`` in ``centers`` specifies an offset from the centered
    DFT origin ``(cy, cx) = (H // 2, W // 2)`` (horizontal offset ``dx``,
    vertical offset ``dy``), suppressing both ``(cy + dy, cx + dx)`` and its
    conjugate-symmetric counterpart ``(cy - dy, cx - dx)``.

    Args:
        image: Input 2D grayscale or 3D color image.
        centers: Sequence of ``(dx, dy)`` frequency offsets from the DFT center.
        radius: Notch cutoff radius in frequency pixels (> 0).

    Returns:
        Filtered ``uint8`` grayscale image of shape ``(H, W)``.
    """
    d0 = _validate_positive_float(radius, "radius")
    gray = _to_grayscale(image).astype(np.float64)
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2

    y_coords = np.arange(rows, dtype=np.float64) - crow
    x_coords = np.arange(cols, dtype=np.float64) - ccol
    xx, yy = np.meshgrid(x_coords, y_coords)

    mask = np.ones((rows, cols), dtype=np.float64)
    sigma_notch = max(0.5 * d0, 1e-6)
    denom = 2.0 * (sigma_notch ** 2)

    for dx, dy in centers:
        d1_sq = (xx - float(dx)) ** 2 + (yy - float(dy)) ** 2
        d2_sq = (xx + float(dx)) ** 2 + (yy + float(dy)) ** 2
        mask *= (1.0 - np.exp(-d1_sq / denom)) * (1.0 - np.exp(-d2_sq / denom))

    fshift = np.fft.fftshift(np.fft.fft2(gray))
    reconstructed = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    return _to_uint8(reconstructed)


def build_gaussian_pyramid(image: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """Build a multi-scale Gaussian pyramid using ``cv2.pyrDown``.

    Args:
        image: Input 2D or 3D image array.
        levels: Total number of pyramid levels (>= 1), including level 0.

    Returns:
        List of ``levels`` images ordered from finest (original resolution) to coarsest.
    """
    _validate_image(image)
    n_levels = _validate_positive_int(levels, "levels")

    pyramid: list[np.ndarray] = [image.copy()]
    current = pyramid[0]
    for _ in range(1, n_levels):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


def build_laplacian_pyramid(image: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """Build a multi-scale Laplacian pyramid from a Gaussian pyramid.

    Args:
        image: Input 2D or 3D image array.
        levels: Total number of pyramid levels (>= 1).

    Returns:
        List of ``levels`` ``float32`` arrays containing ``levels - 1`` band-pass
        difference levels followed by the coarsest Gaussian base level.
    """
    gaussian_pyr = build_gaussian_pyramid(image, levels=levels)
    laplacian_pyr: list[np.ndarray] = []

    for idx in range(len(gaussian_pyr) - 1):
        curr = gaussian_pyr[idx]
        nxt = gaussian_pyr[idx + 1]
        upsampled = cv2.pyrUp(nxt.astype(np.float32), dstsize=(curr.shape[1], curr.shape[0]))
        diff = curr.astype(np.float32) - upsampled
        laplacian_pyr.append(diff)

    laplacian_pyr.append(gaussian_pyr[-1].astype(np.float32))
    return laplacian_pyr
