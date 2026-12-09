"""Camera technology core module for VisionMaster.

Covers physical camera optics, pinhole projection, Bayer CFA mosaicing/demosaicing,
sensor noise & rolling shutter simulation, ISP pipeline stages, Brown-Conrady
lens distortion, and Zhang's chessboard camera calibration.

Note on file I/O:
    Because workspace paths may contain non-ASCII (e.g. Turkish) characters,
    use ``read_image_utf8`` / ``write_image_utf8`` instead of ``cv2.imread`` /
    ``cv2.imwrite`` on Windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


_VALID_BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")

# OpenCV names Bayer codes by the 2x2 sub-block starting at row=1, col=1
# (equivalently the bottom-right pixel of the top-left 2x2 tile).
_OPENCV_BAYER_CODES = {
    "RGGB": cv2.COLOR_BayerBG2BGR,
    "BGGR": cv2.COLOR_BayerRG2BGR,
    "GRBG": cv2.COLOR_BayerGB2BGR,
    "GBRG": cv2.COLOR_BayerGR2BGR,
}


def read_image_utf8(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image from a Unicode/UTF-8 file path safely on Windows."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, flags)
    if image is None:
        raise ValueError(f"Failed to decode image from: {file_path}")
    return image


def write_image_utf8(path: str | Path, image: np.ndarray) -> None:
    """Write an image to a Unicode/UTF-8 file path safely on Windows."""
    file_path = Path(path)
    ext = file_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image with extension '{ext}'")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(file_path))


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters.

    Attributes:
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Principal point x-coordinate in pixels.
        cy: Principal point y-coordinate in pixels.
        width: Image sensor width in pixels.
        height: Image sensor height in pixels.
        sensor_width_mm: Physical sensor width in millimeters (default 36.0 full-frame).
        sensor_height_mm: Physical sensor height in millimeters (default 24.0 full-frame).
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Focal lengths fx and fy must be positive.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image width and height must be positive integers.")
        if self.sensor_width_mm <= 0 or self.sensor_height_mm <= 0:
            raise ValueError("Physical sensor dimensions must be positive.")

    def matrix(self) -> np.ndarray:
        """Return the 3x3 float64 pinhole camera intrinsic matrix K."""
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def fov_degrees(self) -> tuple[float, float]:
        """Return horizontal and vertical field of view (hfov_deg, vfov_deg)."""
        hfov_deg = 2.0 * math.degrees(math.atan(self.width / (2.0 * self.fx)))
        vfov_deg = 2.0 * math.degrees(math.atan(self.height / (2.0 * self.fy)))
        return (hfov_deg, vfov_deg)


def thin_lens_image_distance(focal_length_mm: float, object_distance_mm: float) -> float:
    """Compute thin-lens image distance ``d_i`` from ``1/f = 1/d_o + 1/d_i``.

    Args:
        focal_length_mm: Lens focal length in millimeters (must be > 0).
        object_distance_mm: Object distance from lens in millimeters
            (must be > ``focal_length_mm`` to form a real image).

    Returns:
        Image distance ``d_i`` in millimeters.
    """
    if focal_length_mm <= 0:
        raise ValueError("focal_length_mm must be positive.")
    if object_distance_mm <= focal_length_mm:
        raise ValueError(
            "object_distance_mm must be strictly greater than focal_length_mm."
        )
    return float((focal_length_mm * object_distance_mm) / (object_distance_mm - focal_length_mm))


def compute_depth_of_field(
    focal_length_mm: float,
    f_number: float,
    focus_distance_mm: float,
    coc_mm: float = 0.03,
) -> dict[str, float]:
    """Compute hyperfocal distance, near/far focus limits, and depth of field.

    Args:
        focal_length_mm: Focal length in millimeters.
        f_number: Aperture f-number (N, e.g. 2.8, 5.6, 11).
        focus_distance_mm: Focus subject distance in millimeters.
        coc_mm: Circle of confusion diameter in millimeters (default 0.03 mm).

    Returns:
        Dictionary with ``hyperfocal_mm``, ``near_limit_mm``, ``far_limit_mm``,
        and ``dof_mm``.
    """
    if focal_length_mm <= 0 or f_number <= 0 or coc_mm <= 0:
        raise ValueError("focal_length_mm, f_number, and coc_mm must be positive.")
    if focus_distance_mm <= focal_length_mm:
        raise ValueError("focus_distance_mm must be greater than focal_length_mm.")

    h0 = (focal_length_mm ** 2) / (f_number * coc_mm)
    hyperfocal_mm = h0 + focal_length_mm

    near_limit_mm = (h0 * focus_distance_mm) / (h0 + (focus_distance_mm - focal_length_mm))
    if focus_distance_mm >= hyperfocal_mm:
        far_limit_mm = float("inf")
        dof_mm = float("inf")
    else:
        far_limit_mm = (h0 * focus_distance_mm) / (h0 - (focus_distance_mm - focal_length_mm))
        dof_mm = far_limit_mm - near_limit_mm

    return {
        "hyperfocal_mm": float(hyperfocal_mm),
        "near_limit_mm": float(near_limit_mm),
        "far_limit_mm": float(far_limit_mm),
        "dof_mm": float(dof_mm),
    }


def project_points_3d(
    points_3d: np.ndarray,
    intrinsics: CameraIntrinsics,
    rvec: np.ndarray | None = None,
    tvec: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D world points onto 2D image pixel coordinates (ideal pinhole).

    Args:
        points_3d: Array of shape ``(N, 3)`` containing 3D coordinates.
        intrinsics: Camera intrinsic parameters.
        rvec: Optional Rodrigues rotation vector of shape ``(3,)`` or ``(3, 1)``.
        tvec: Optional translation vector of shape ``(3,)`` or ``(3, 1)``.

    Returns:
        Array of shape ``(N, 2)`` (float64) with projected ``(u, v)`` pixel coordinates.
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim == 1 and pts.shape[0] == 3:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_3d must have shape (N, 3), got {pts.shape}.")
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    r = np.zeros((3, 1), dtype=np.float64) if rvec is None else np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    t = np.zeros((3, 1), dtype=np.float64) if tvec is None else np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    dist = np.zeros(5, dtype=np.float64)

    projected, _ = cv2.projectPoints(pts, r, t, intrinsics.matrix(), dist)
    return projected.reshape(-1, 2).astype(np.float64)


def _bayer_channel_masks(height: int, width: int, pattern: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks ``(mask_b, mask_g, mask_r)`` for a Bayer CFA pattern."""
    pat = pattern.upper()
    if pat not in _VALID_BAYER_PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern '{pattern}'. Choose from {_VALID_BAYER_PATTERNS}.")

    # Channel indices in OpenCV BGR: 0=B, 1=G, 2=R
    tile_map = {
        "RGGB": ((2, 1), (1, 0)),
        "BGGR": ((0, 1), (1, 2)),
        "GRBG": ((1, 2), (0, 1)),
        "GBRG": ((1, 0), (2, 1)),
    }[pat]

    r_idx = np.arange(height)[:, None] % 2
    c_idx = np.arange(width)[None, :] % 2

    channel_grid = np.empty((height, width), dtype=np.uint8)
    for dr in (0, 1):
        for dc in (0, 1):
            channel_grid[(r_idx == dr) & (c_idx == dc)] = tile_map[dr][dc]

    return (channel_grid == 0), (channel_grid == 1), (channel_grid == 2)


def simulate_bayer_mosaic(bgr_image: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """Convert a 3-channel BGR uint8 image into a single-channel Bayer CFA mosaic.

    Args:
        bgr_image: Input BGR image of shape ``(H, W, 3)``.
        pattern: Bayer pattern among ``"RGGB"``, ``"BGGR"``, ``"GRBG"``, ``"GBRG"``.

    Returns:
        Single-channel ``(H, W)`` uint8 raw Bayer array.
    """
    img = np.asarray(bgr_image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"bgr_image must have shape (H, W, 3), got {img.shape}.")
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    h, w, _ = img.shape
    mask_b, mask_g, mask_r = _bayer_channel_masks(h, w, pattern)

    raw = np.zeros((h, w), dtype=np.uint8)
    raw[mask_b] = img[:, :, 0][mask_b]
    raw[mask_g] = img[:, :, 1][mask_g]
    raw[mask_r] = img[:, :, 2][mask_r]
    return raw


def demosaic_bayer(raw_bayer: np.ndarray, pattern: str = "RGGB", method: str = "opencv") -> np.ndarray:
    """Demosaic a single-channel Bayer CFA image into a 3-channel BGR uint8 image.

    Args:
        raw_bayer: Single-channel ``(H, W)`` Bayer mosaic array.
        pattern: Bayer pattern among ``"RGGB"``, ``"BGGR"``, ``"GRBG"``, ``"GBRG"``.
        method: ``"opencv"`` (edge-aware OpenCV demosaicing) or ``"bilinear"``.

    Returns:
        Reconstructed ``(H, W, 3)`` uint8 BGR image.
    """
    raw = np.asarray(raw_bayer)
    if raw.ndim != 2:
        raise ValueError(f"raw_bayer must be a 2D array, got shape {raw.shape}.")
    if raw.dtype != np.uint8:
        raw = np.clip(np.rint(raw), 0, 255).astype(np.uint8)

    pat = pattern.upper()
    if pat not in _VALID_BAYER_PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern '{pattern}'. Choose from {_VALID_BAYER_PATTERNS}.")

    method_key = method.lower()
    if method_key == "opencv":
        return cv2.cvtColor(raw, _OPENCV_BAYER_CODES[pat])
    if method_key == "bilinear":
        h, w = raw.shape
        raw_f = raw.astype(np.float64)
        mask_b, mask_g, mask_r = _bayer_channel_masks(h, w, pat)

        k_rb = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float64)
        k_g = np.array([[0.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        channels = []
        for mask, kernel in ((mask_b, k_rb), (mask_g, k_g), (mask_r, k_rb)):
            mask_f = mask.astype(np.float64)
            num = cv2.filter2D(raw_f * mask_f, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
            den = cv2.filter2D(mask_f, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
            interp = num / np.maximum(den, 1e-8)
            plane = np.where(mask, raw_f, interp)
            channels.append(plane)

        bgr = np.stack(channels, axis=-1)
        return np.clip(np.rint(bgr), 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported demosaic method '{method}'. Use 'opencv' or 'bilinear'.")


def simulate_sensor_noise(
    image: np.ndarray,
    iso: int = 800,
    base_iso: int = 100,
    read_noise_std: float = 2.0,
    seed: int | None = 42,
) -> np.ndarray:
    """Simulate Poisson photon shot noise and Gaussian read noise scaled by ISO.

    Args:
        image: Input clean uint8 image (grayscale or BGR).
        iso: Target ISO sensitivity (> 0).
        base_iso: Sensor base ISO sensitivity (> 0).
        read_noise_std: Gaussian read-noise standard deviation in DN at ``base_iso``.
        seed: Optional random seed for reproducibility.

    Returns:
        Noisy image clipped to ``[0, 255]`` as ``uint8``.
    """
    if iso <= 0 or base_iso <= 0:
        raise ValueError("iso and base_iso must be positive.")
    if read_noise_std < 0:
        raise ValueError("read_noise_std must be non-negative.")

    img_f = np.clip(np.asarray(image, dtype=np.float64), 0.0, 255.0)
    gain = float(iso) / float(base_iso)
    # Electrons per digital number at base ISO; higher ISO reduces effective photons per DN.
    electrons_per_dn = max(1e-6, 16.0 / gain)

    rng = np.random.default_rng(seed)
    photon_counts = rng.poisson(img_f * electrons_per_dn).astype(np.float64)
    shot_noisy = photon_counts / electrons_per_dn
    read_noise = rng.normal(0.0, read_noise_std * gain, size=img_f.shape)

    return np.clip(np.rint(shot_noisy + read_noise), 0, 255).astype(np.uint8)


def compute_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in decibels: ``10 * log10(P_signal / MSE)``."""
    clean_f = np.asarray(clean, dtype=np.float64)
    noisy_f = np.asarray(noisy, dtype=np.float64)
    if clean_f.shape != noisy_f.shape:
        raise ValueError(f"Shape mismatch: clean {clean_f.shape} vs noisy {noisy_f.shape}.")

    mse = float(np.mean((clean_f - noisy_f) ** 2))
    if mse == 0.0:
        return float("inf")
    signal_power = float(np.mean(clean_f ** 2))
    if signal_power == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(signal_power / mse))


def simulate_rolling_shutter(
    image: np.ndarray,
    horizontal_shift_per_row: float = 0.25,
) -> np.ndarray:
    """Simulate CMOS rolling-shutter skew via row-dependent horizontal displacement.

    Args:
        image: Input image (2D or 3D).
        horizontal_shift_per_row: Horizontal shift in pixels per scanline row.

    Returns:
        Warped image with the same shape and dtype as input.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {img.shape}.")

    h, w = img.shape[:2]
    y_grid, x_grid = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    map_x = x_grid - (y_grid - (h - 1) / 2.0) * np.float32(horizontal_shift_per_row)
    map_y = y_grid
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def apply_white_balance(bgr_image: np.ndarray, method: str = "gray_world") -> np.ndarray:
    """Apply automatic white balance to a BGR uint8 image.

    Args:
        bgr_image: Input ``(H, W, 3)`` BGR image.
        method: ``"gray_world"`` or ``"white_patch"``.

    Returns:
        White-balanced ``uint8`` BGR image.
    """
    img = np.asarray(bgr_image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"bgr_image must have shape (H, W, 3), got {img.shape}.")

    method_key = method.lower()
    if method_key == "gray_world":
        means = img.mean(axis=(0, 1))
        gray_target = float(np.mean(means))
        gains = gray_target / np.maximum(means, 1e-6)
        balanced = img * gains[None, None, :]
    elif method_key == "white_patch":
        maxima = img.max(axis=(0, 1))
        gains = 255.0 / np.maximum(maxima, 1e-6)
        balanced = img * gains[None, None, :]
    else:
        raise ValueError(f"Unsupported white balance method '{method}'. Use 'gray_world' or 'white_patch'.")

    return np.clip(np.rint(balanced), 0, 255).astype(np.uint8)


def apply_gamma_encoding(image: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Apply sRGB-style power-law gamma encoding ``((img / 255) ** (1 / gamma)) * 255``."""
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    norm = np.clip(np.asarray(image, dtype=np.float64) / 255.0, 0.0, 1.0)
    encoded = (norm ** (1.0 / float(gamma))) * 255.0
    return np.clip(np.rint(encoded), 0, 255).astype(np.uint8)


def run_isp_pipeline(
    raw_bayer: np.ndarray,
    pattern: str = "RGGB",
    black_level: int = 0,
    wb_method: str = "gray_world",
    gamma: float = 2.2,
    denoise_h: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run an educational Image Signal Processor (ISP) pipeline on raw Bayer data.

    Stages:
        1. ``raw``: Input raw Bayer array.
        2. ``black_corrected``: Black-level subtraction & dynamic-range rescale.
        3. ``demosaiced``: Bayer-to-BGR interpolation.
        4. ``white_balanced``: Channel gain adjustment (Gray World / White Patch).
        5. ``gamma_corrected``: Linear-to-display non-linear gamma encoding.
        6. ``final``: Optional Non-Local Means chroma/luma denoising when ``denoise_h > 0``.
    """
    if not (0 <= black_level < 255):
        raise ValueError("black_level must satisfy 0 <= black_level < 255.")
    if denoise_h < 0:
        raise ValueError("denoise_h must be non-negative.")

    raw = np.asarray(raw_bayer)
    if raw.ndim != 2:
        raise ValueError(f"raw_bayer must be a 2D array, got shape {raw.shape}.")
    if raw.dtype != np.uint8:
        raw = np.clip(np.rint(raw), 0, 255).astype(np.uint8)

    if black_level > 0:
        scale = 255.0 / (255.0 - float(black_level))
        black_corrected = np.clip(
            np.rint((raw.astype(np.float64) - float(black_level)) * scale),
            0,
            255,
        ).astype(np.uint8)
    else:
        black_corrected = raw.copy()

    demosaiced = demosaic_bayer(black_corrected, pattern=pattern, method="opencv")
    white_balanced = apply_white_balance(demosaiced, method=wb_method)
    gamma_corrected = apply_gamma_encoding(white_balanced, gamma=gamma)

    if denoise_h > 0.0:
        final = cv2.fastNlMeansDenoisingColored(
            gamma_corrected,
            None,
            h=float(denoise_h),
            hColor=float(denoise_h),
            templateWindowSize=7,
            searchWindowSize=21,
        )
    else:
        final = gamma_corrected.copy()

    return {
        "raw": raw.copy(),
        "black_corrected": black_corrected,
        "demosaiced": demosaiced,
        "white_balanced": white_balanced,
        "gamma_corrected": gamma_corrected,
        "final": final,
    }


def simulate_lens_distortion(
    image: np.ndarray,
    k1: float = -0.25,
    k2: float = 0.05,
    p1: float = 0.0,
    p2: float = 0.0,
) -> np.ndarray:
    """Apply Brown-Conrady radial and tangential lens distortion to an image.

    Negative ``k1`` produces barrel distortion; positive ``k1`` produces pincushion.
    Uses ``cv2.undistortPoints`` to invert the forward distortion mapping so that
    ``cv2.remap`` places each distorted output pixel accurately.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {img.shape}.")

    h, w = img.shape[:2]
    f = 0.6 * float(max(h, w))
    cx = w / 2.0
    cy = h / 2.0
    k_mat = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([k1, k2, p1, p2, 0.0], dtype=np.float64)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pts_distorted = np.stack([xx, yy], axis=-1).reshape(-1, 1, 2).astype(np.float64)
    pts_undistorted = cv2.undistortPoints(pts_distorted, k_mat, dist_coeffs, P=k_mat)

    maps = pts_undistorted.reshape(h, w, 2).astype(np.float32)
    return cv2.remap(img, maps[:, :, 0], maps[:, :, 1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _render_distorted_chessboard_view(
    pattern_size: tuple[int, int],
    square_size_mm: float,
    k_mat: np.ndarray,
    dist_coeffs: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Ray-trace a planar chessboard onto a camera image with exact Brown-Conrady distortion."""
    w, h = image_size
    cols_int, rows_int = pattern_size
    board_w_mm = (cols_int + 1) * square_size_mm
    board_h_mm = (rows_int + 1) * square_size_mm
    # Center the internal corners around (cols_int * sq, rows_int * sq) -> board spans [-sq, cols_int*sq]
    x_min, x_max = -square_size_mm, cols_int * square_size_mm
    y_min, y_max = -square_size_mm, rows_int * square_size_mm
    quiet = 0.6 * square_size_mm

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pts_d = np.stack([xx, yy], axis=-1).reshape(-1, 1, 2)
    # Normalized undistorted rays on Z=1 plane
    norm_u = cv2.undistortPoints(pts_d, k_mat, dist_coeffs).reshape(h, w, 2)
    rays = np.concatenate([norm_u, np.ones((h, w, 1), dtype=np.float64)], axis=-1)

    rmat, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    t = tvec.reshape(3)
    normal = rmat[:, 2]

    denom = np.einsum("ijk,k->ij", rays, normal)
    numer = float(np.dot(normal, t))
    valid_ray = denom > 1e-6
    lam = np.where(valid_ray, numer / np.where(valid_ray, denom, 1.0), -1.0)

    p_cam = rays * lam[:, :, None]
    p_rel = p_cam - t[None, None, :]
    # Project onto board X and Y axes (first two columns of R)
    xb = np.einsum("ijk,k->ij", p_rel, rmat[:, 0])
    yb = np.einsum("ijk,k->ij", p_rel, rmat[:, 1])

    # Background gray gradient
    bg = np.full((h, w), 145, dtype=np.uint8)
    in_card = (
        valid_ray
        & (lam > 0)
        & (xb >= x_min - quiet)
        & (xb <= x_max + quiet)
        & (yb >= y_min - quiet)
        & (yb <= y_max + quiet)
    )
    in_squares = (
        in_card
        & (xb >= x_min)
        & (xb <= x_max)
        & (yb >= y_min)
        & (yb <= y_max)
    )

    sq_x = np.floor((xb - x_min) / square_size_mm).astype(np.int32)
    sq_y = np.floor((yb - y_min) / square_size_mm).astype(np.int32)
    is_black = ((sq_x + sq_y) % 2) == 0

    img = bg.copy()
    img[in_card] = 240
    img[in_squares & is_black] = 20
    # Slight anti-aliasing blur helps subpixel corner localization
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate_synthetic_calibration_views(
    pattern_size: tuple[int, int] = (7, 5),
    num_views: int = 8,
    image_size: tuple[int, int] = (640, 480),
    k1: float = -0.2,
    k2: float = 0.04,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Generate synthetic 3D chessboard views with known intrinsics and lens distortion.

    Every returned view is verified with ``cv2.findChessboardCorners`` so calibration
    succeeds reliably across all ``num_views``.

    Returns:
        Tuple ``(views, ground_truth_K, ground_truth_dist_coeffs)``.
    """
    if num_views <= 0:
        raise ValueError("num_views must be positive.")
    cols_int, rows_int = pattern_size
    if cols_int < 3 or rows_int < 3:
        raise ValueError("pattern_size dimensions must be at least (3, 3).")

    w, h = image_size
    fx = 0.85 * float(max(w, h))
    fy = fx
    cx = w / 2.0
    cy = h / 2.0
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([[float(k1), float(k2), 0.0, 0.0, 0.0]], dtype=np.float64)

    square_size_mm = 25.0
    # Board outer corners including quiet zone for visibility margin check
    bx0, bx1 = -1.6 * square_size_mm, (cols_int + 0.6) * square_size_mm
    by0, by1 = -1.6 * square_size_mm, (rows_int + 0.6) * square_size_mm
    board_bounds = np.array(
        [[bx0, by0, 0.0], [bx1, by0, 0.0], [bx1, by1, 0.0], [bx0, by1, 0.0]],
        dtype=np.float64,
    )
    board_cx = (cols_int - 1) * square_size_mm / 2.0
    board_cy = (rows_int - 1) * square_size_mm / 2.0

    rng = np.random.default_rng(seed)
    views: list[np.ndarray] = []
    attempts = 0
    max_attempts = max(num_views * 25, 100)

    while len(views) < num_views and attempts < max_attempts:
        attempts += 1
        # Varied 3D Euler angles (radians) for well-conditioned Zhang calibration
        rx = rng.uniform(-0.52, 0.52)
        ry = rng.uniform(-0.52, 0.52)
        rz = rng.uniform(-0.35, 0.35)
        rvec, _ = cv2.Rodrigues(
            np.array(
                [
                    [math.cos(rz), -math.sin(rz), 0.0],
                    [math.sin(rz), math.cos(rz), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            @ np.array(
                [
                    [math.cos(ry), 0.0, math.sin(ry)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(ry), 0.0, math.cos(ry)],
                ],
                dtype=np.float64,
            )
            @ np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(rx), -math.sin(rx)],
                    [0.0, math.sin(rx), math.cos(rx)],
                ],
                dtype=np.float64,
            )
        )
        rmat, _ = cv2.Rodrigues(rvec)
        tz = rng.uniform(340.0, 500.0)
        tx_target = rng.uniform(-45.0, 45.0)
        ty_target = rng.uniform(-35.0, 35.0)
        board_center = np.array([board_cx, board_cy, 0.0], dtype=np.float64)
        tvec = np.array([tx_target, ty_target, tz], dtype=np.float64) - rmat @ board_center

        proj_bounds, _ = cv2.projectPoints(board_bounds, rvec, tvec, k_mat, dist_coeffs)
        pts2d = proj_bounds.reshape(-1, 2)
        if (
            np.any(pts2d[:, 0] < 15.0)
            or np.any(pts2d[:, 0] > w - 15.0)
            or np.any(pts2d[:, 1] < 15.0)
            or np.any(pts2d[:, 1] > h - 15.0)
        ):
            continue

        img = _render_distorted_chessboard_view(
            pattern_size=pattern_size,
            square_size_mm=square_size_mm,
            k_mat=k_mat,
            dist_coeffs=dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            image_size=image_size,
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, _ = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            views.append(img)

    if len(views) < num_views:
        raise RuntimeError(
            f"Could only generate {len(views)}/{num_views} valid calibration views."
        )

    return views, k_mat, dist_coeffs


def calibrate_camera_from_images(
    images: list[np.ndarray],
    pattern_size: tuple[int, int] = (7, 5),
    square_size_mm: float = 25.0,
) -> dict:
    """Calibrate camera intrinsics and distortion coefficients from chessboard views.

    Returns:
        Dictionary containing ``camera_matrix``, ``dist_coeffs``, ``rvecs``,
        ``tvecs``, ``mean_reprojection_error``, and ``valid_views``.
    """
    if not images:
        raise ValueError("images list must not be empty.")
    if square_size_mm <= 0:
        raise ValueError("square_size_mm must be positive.")

    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    img_shape: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for img in images:
        arr = np.asarray(img)
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        if img_shape is None:
            img_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(refined)

    if not imgpoints or img_shape is None:
        raise ValueError("No valid chessboard corners detected in any provided image.")

    _, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    total_err = 0.0
    total_pts = 0
    for obj, img_pts, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, mtx, dist)
        diffs = np.linalg.norm(img_pts.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
        total_err += float(np.sum(diffs))
        total_pts += len(diffs)

    mean_error = total_err / max(total_pts, 1)
    return {
        "camera_matrix": mtx,
        "dist_coeffs": dist,
        "rvecs": list(rvecs),
        "tvecs": list(tvecs),
        "mean_reprojection_error": float(mean_error),
        "valid_views": len(imgpoints),
    }


def undistort_image(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Remove radial and tangential lens distortion using ``cv2.undistort``."""
    return cv2.undistort(np.asarray(image), np.asarray(camera_matrix, dtype=np.float64), np.asarray(dist_coeffs, dtype=np.float64))


def simulate_vignetting(image: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Apply radial optical vignetting (cos^4 falloff) from image center to corners.

    Args:
        image: Input 2D grayscale or 3D image array.
        strength: Falloff strength in ``[0.0, 1.0]`` (0 = no vignetting).

    Returns:
        Vignetted image preserving input shape as ``uint8``.
    """
    if not (0.0 <= float(strength) <= 1.0):
        raise ValueError("strength must be in [0.0, 1.0].")
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {img.shape}.")
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("image height and width must be positive.")

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r_max = max(math.hypot(cx, cy), 1e-6)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    r_norm = np.hypot(xx - cx, yy - cy) / r_max

    # Optical cos^4(theta) illumination falloff with tan(theta) = r_norm
    cos4_falloff = 1.0 / ((1.0 + r_norm ** 2) ** 2)
    mask = 1.0 - float(strength) * (1.0 - cos4_falloff)
    if img.ndim == 3:
        mask = mask[:, :, None]

    out = img.astype(np.float64) * mask
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def correct_flat_field(
    image: np.ndarray,
    flat_field: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compensate illumination falloff or sensor PRNU using a flat-field reference.

    Normalizes ``flat_field`` by its spatial mean (or per-channel spatial mean)
    and divides ``image`` by the normalized flat field.

    Args:
        image: Input 2D or 3D image.
        flat_field: Reference flat-field illumination frame with matching ``(H, W)``.
        eps: Small positive floor to avoid division by zero.

    Returns:
        Flat-field corrected ``uint8`` image preserving ``image`` shape.
    """
    if eps <= 0:
        raise ValueError("eps must be positive.")
    img = np.asarray(image, dtype=np.float64)
    ff = np.asarray(flat_field, dtype=np.float64)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {img.shape}.")
    if ff.ndim not in (2, 3):
        raise ValueError(f"flat_field must be 2D or 3D, got shape {ff.shape}.")
    if img.shape[:2] != ff.shape[:2]:
        raise ValueError(
            f"Spatial shape mismatch: image {img.shape[:2]} vs flat_field {ff.shape[:2]}."
        )
    if ff.ndim == 3:
        if img.ndim == 2:
            raise ValueError("Cannot apply a 3D flat_field to a 2D grayscale image.")
        if img.shape[2] != ff.shape[2]:
            raise ValueError(
                f"Channel mismatch: image has {img.shape[2]} channels vs flat_field {ff.shape[2]}."
            )
        ff_mean = np.mean(ff, axis=(0, 1), keepdims=True)
        ff_norm = ff / np.maximum(ff_mean, float(eps))
    else:
        ff_mean = float(np.mean(ff))
        ff_norm = ff / max(ff_mean, float(eps))
        if img.ndim == 3:
            ff_norm = ff_norm[:, :, None]

    corrected = img / np.maximum(ff_norm, float(eps))
    return np.clip(np.rint(corrected), 0, 255).astype(np.uint8)


def simulate_chromatic_aberration(
    bgr_image: np.ndarray,
    red_scale: float = 1.01,
    blue_scale: float = 0.99,
) -> np.ndarray:
    """Simulate lateral chromatic aberration by radially scaling R and B relative to G.

    Args:
        bgr_image: Input 3-channel ``(H, W, 3)`` BGR image.
        red_scale: Radial magnification factor for Red (channel 2).
        blue_scale: Radial magnification factor for Blue (channel 0).

    Returns:
        BGR ``uint8`` image exhibiting radial color fringing away from center.
    """
    if red_scale <= 0 or blue_scale <= 0:
        raise ValueError("red_scale and blue_scale must be positive.")
    img = np.asarray(bgr_image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"bgr_image must have shape (H, W, 3), got {img.shape}.")
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    h, w, _ = img.shape
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    out = img.copy()
    for ch, scale in ((0, float(blue_scale)), (2, float(red_scale))):
        map_x = (cx + (xx - cx) / np.float32(scale)).astype(np.float32)
        map_y = (cy + (yy - cy) / np.float32(scale)).astype(np.float32)
        out[:, :, ch] = cv2.remap(
            img[:, :, ch],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def compute_mtf_slanted_edge(image: np.ndarray) -> dict:
    """Compute ESF, LSF, MTF curve, and MTF50 using the slanted-edge method.

    Converts the input to float64 grayscale, locates and aligns the edge across
    central rows (using 4x super-sampled binning when the edge is slanted, or
    direct row averaging for vertical edges), differentiates ESF to LSF, and
    computes normalized FFT magnitude up to Nyquist (0.5 cycles/pixel).

    Args:
        image: Input 2D grayscale or 3D BGR image containing a vertical or
            slightly slanted step edge.

    Returns:
        Dictionary with keys ``"esf"``, ``"lsf"``, ``"frequencies"``, ``"mtf"``,
        and ``"mtf50"`` (float in cycles/pixel).
    """
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr.astype(np.float32), cv2.COLOR_BGR2GRAY).astype(np.float64)
    elif arr.ndim == 2:
        gray = arr.astype(np.float64)
    else:
        raise ValueError(f"image must be 2D grayscale or (H, W, 3) BGR, got shape {arr.shape}.")

    h, w = gray.shape
    if h < 4 or w < 8:
        raise ValueError(f"image dimensions must be at least (4, 8), got {gray.shape}.")

    r0 = int(0.15 * h) if h >= 20 else 0
    r1 = int(0.85 * h) if h >= 20 else h
    roi = gray[r0:r1, :]
    rh = roi.shape[0]

    gx = np.abs(np.diff(roi, axis=1))
    cols = np.arange(w - 1, dtype=np.float64) + 0.5
    edge_x = np.empty(rh, dtype=np.float64)
    for idx in range(rh):
        g = gx[idx]
        pk = int(np.argmax(g))
        lo = max(0, pk - 6)
        hi = min(w - 1, pk + 7)
        gw = np.maximum(g[lo:hi] - 0.1 * g[lo:hi].max(), 0.0)
        weight_sum = float(gw.sum())
        if weight_sum > 1e-8:
            edge_x[idx] = float(np.sum(cols[lo:hi] * gw) / weight_sum)
        else:
            edge_x[idx] = pk + 0.5

    rows_y = np.arange(rh, dtype=np.float64)
    slope, intercept = np.polyfit(rows_y, edge_x, 1)
    fitted_x = slope * rows_y + intercept

    margin = float(min(np.min(fitted_x), (w - 1) - np.max(fitted_x)))
    half_span = max(4.0, min(32.0, margin - 1.0)) if margin >= 5.0 else min(w / 2.0 - 1.0, 24.0)

    if abs(slope) >= 0.01 and rh >= 12 and half_span >= 4.0:
        dx = 0.25
        bin_edges = np.arange(-half_span - dx / 2.0, half_span + dx, dx)
        n_bins = len(bin_edges) - 1
        x_grid = np.arange(w, dtype=np.float64)
        rel_x = (x_grid[None, :] - fitted_x[:, None]).ravel()
        flat_val = roi.ravel()
        in_win = (rel_x >= bin_edges[0]) & (rel_x < bin_edges[-1])
        bin_idx = np.clip(
            np.floor((rel_x[in_win] - bin_edges[0]) / dx).astype(np.int64),
            0,
            n_bins - 1,
        )
        sums = np.bincount(bin_idx, weights=flat_val[in_win], minlength=n_bins)
        cnts = np.bincount(bin_idx, minlength=n_bins)
        valid = cnts > 0
        if np.sum(valid) >= 4:
            esf = np.interp(np.arange(n_bins), np.flatnonzero(valid), sums[valid] / cnts[valid])
        else:
            dx = 1.0
            esf = np.mean(roi, axis=0)
    else:
        dx = 1.0
        esf = np.mean(roi, axis=0)

    lsf = np.diff(esf)
    if float(np.sum(lsf)) < 0.0:
        lsf = -lsf

    freqs = np.fft.rfftfreq(len(lsf), d=dx)
    nyq_mask = freqs <= 0.5 + 1e-9
    freqs = freqs[nyq_mask].astype(np.float64)

    win = np.hanning(len(lsf))
    lsf_win = lsf * win
    if float(np.sum(np.abs(lsf_win))) < 1e-12:
        lsf_win = lsf

    mag = np.abs(np.fft.rfft(lsf_win))[nyq_mask]
    dc = float(mag[0]) if len(mag) > 0 else 0.0
    if dc <= 1e-12:
        mtf = np.zeros_like(freqs, dtype=np.float64)
        if len(mtf) > 0:
            mtf[0] = 1.0
        return {
            "esf": esf.astype(np.float64),
            "lsf": lsf.astype(np.float64),
            "frequencies": freqs,
            "mtf": mtf,
            "mtf50": 0.0,
        }

    mtf = (mag / dc).astype(np.float64)
    below = np.flatnonzero(mtf <= 0.5)
    if len(below) == 0:
        mtf50 = float(freqs[-1])
    else:
        idx = int(below[0])
        if idx == 0:
            mtf50 = float(freqs[0])
        else:
            f0, f1 = float(freqs[idx - 1]), float(freqs[idx])
            m0, m1 = float(mtf[idx - 1]), float(mtf[idx])
            mtf50 = float(f0 + (0.5 - m0) * (f1 - f0) / (m1 - m0)) if m1 != m0 else f1

    return {
        "esf": esf.astype(np.float64),
        "lsf": lsf.astype(np.float64),
        "frequencies": freqs,
        "mtf": mtf,
        "mtf50": float(mtf50),
    }


def fuse_hdr_mertens(images: list[np.ndarray]) -> np.ndarray:
    """Fuse an exposure-bracketed sequence into a well-exposed LDR image via Mertens.

    Args:
        images: List of at least 2 BGR images with identical ``(H, W, 3)`` shape.

    Returns:
        Fused ``uint8`` BGR image.
    """
    if len(images) < 2:
        raise ValueError("images must contain at least 2 exposure-bracketed frames.")

    prepared: list[np.ndarray] = []
    ref_shape: tuple[int, ...] | None = None
    for idx, img in enumerate(images):
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Image at index {idx} must have shape (H, W, 3), got {arr.shape}.")
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch at index {idx}: expected {ref_shape}, got {arr.shape}."
            )
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        prepared.append(arr)

    fusion = cv2.createMergeMertens().process(prepared)
    fusion = np.nan_to_num(fusion, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(np.clip(fusion, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def tone_map_reinhard(
    hdr_float_image: np.ndarray,
    gamma: float = 2.2,
    intensity: float = 0.0,
) -> np.ndarray:
    """Tone-map a linear HDR float32 BGR image to displayable uint8 using Reinhard.

    Args:
        hdr_float_image: Non-negative ``(H, W, 3)`` HDR radiance image.
        gamma: Display gamma exponent (> 0).
        intensity: Reinhard brightness adaptation offset in ``[-8.0, 8.0]``.

    Returns:
        Tone-mapped ``uint8`` BGR image.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    hdr = np.asarray(hdr_float_image, dtype=np.float32)
    if hdr.ndim != 3 or hdr.shape[2] != 3:
        raise ValueError(f"hdr_float_image must have shape (H, W, 3), got {hdr.shape}.")
    if not np.all(np.isfinite(hdr)) or np.any(hdr < 0):
        raise ValueError("hdr_float_image must contain finite, non-negative values.")

    tonemap = cv2.createTonemapReinhard(gamma=float(gamma), intensity=float(intensity))
    ldr = tonemap.process(hdr)
    ldr = np.nan_to_num(ldr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(np.clip(ldr, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def simulate_motion_blur(
    image: np.ndarray,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply directional linear motion blur and return ``(blurred_uint8, psf_float64)``.

    Args:
        image: Input 2D or 3D image.
        kernel_size: Size of the square PSF kernel (>= 1).
        angle_deg: Motion angle in degrees (counter-clockwise from horizontal).

    Returns:
        Tuple ``(blurred_uint8, psf_float64)`` where ``psf_float64`` sums to 1.0.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {img.shape}.")
    if isinstance(kernel_size, bool) or int(kernel_size) != kernel_size or kernel_size < 1:
        raise ValueError("kernel_size must be a positive integer >= 1.")

    k = int(kernel_size)
    if k == 1:
        psf = np.ones((1, 1), dtype=np.float64)
    else:
        psf = np.zeros((k, k), dtype=np.float64)
        psf[k // 2, :] = 1.0
        center = ((k - 1) / 2.0, (k - 1) / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
        psf = cv2.warpAffine(psf, rot_mat, (k, k), flags=cv2.INTER_LINEAR)
        psf = np.maximum(psf, 0.0)
        psf_sum = float(psf.sum())
        if psf_sum <= 1e-12:
            psf[k // 2, :] = 1.0
            psf_sum = float(psf.sum())
        psf /= psf_sum

    blurred = cv2.filter2D(
        img.astype(np.float64),
        cv2.CV_64F,
        psf,
        borderType=cv2.BORDER_REPLICATE,
    )
    blurred_u8 = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    return blurred_u8, psf.astype(np.float64)


def wiener_deconvolution(
    blurred: np.ndarray,
    psf: np.ndarray,
    k: float = 0.01,
) -> np.ndarray:
    """Restore a blurred image using frequency-domain Wiener deconvolution.

    Pads ``psf`` into ``(H, W)`` and centers its anchor at ``(0, 0)`` via
    ``np.fft.ifftshift`` to prevent spatial shifts, then evaluates
    ``H* / (|H|^2 + k)`` in the 2D Fourier domain.

    Args:
        blurred: Motion-blurred 2D grayscale or 3D BGR image.
        psf: 2D Point Spread Function kernel (smaller than or equal to ``blurred``).
        k: Wiener regularization constant (noise-to-signal power ratio, ``>= 0``).

    Returns:
        Deconvolved image clipped to ``[0, 255]`` as ``uint8``.
    """
    if k < 0:
        raise ValueError("k must be non-negative.")
    img = np.asarray(blurred, dtype=np.float64)
    if img.ndim not in (2, 3):
        raise ValueError(f"blurred must be 2D or 3D, got shape {img.shape}.")
    psf_arr = np.asarray(psf, dtype=np.float64)
    if psf_arr.ndim != 2:
        raise ValueError(f"psf must be 2D, got shape {psf_arr.shape}.")

    h, w = img.shape[:2]
    kh, kw = psf_arr.shape
    if kh == 0 or kw == 0 or kh > h or kw > w:
        raise ValueError(
            f"psf shape {psf_arr.shape} must fit within image spatial shape {(h, w)}."
        )

    psf_sum = float(psf_arr.sum())
    if psf_sum <= 1e-12:
        raise ValueError("psf sum must be positive.")
    psf_norm = psf_arr / psf_sum

    padded = np.zeros((h, w), dtype=np.float64)
    y0 = h // 2 - kh // 2
    x0 = w // 2 - kw // 2
    padded[y0 : y0 + kh, x0 : x0 + kw] = psf_norm

    psf_centered = np.fft.ifftshift(padded)
    h_fft = np.fft.fft2(psf_centered)
    wiener_filter = np.conj(h_fft) / np.maximum((np.abs(h_fft) ** 2) + float(k), 1e-12)

    if img.ndim == 2:
        b_fft = np.fft.fft2(img)
        restored = np.real(np.fft.ifft2(b_fft * wiener_filter))
    else:
        b_fft = np.fft.fft2(img, axes=(0, 1))
        restored = np.real(np.fft.ifft2(b_fft * wiener_filter[:, :, None], axes=(0, 1)))

    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)
