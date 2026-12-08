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
