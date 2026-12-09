"""Image quality, focus, compression, and evaluation metrics for VisionMaster Module 07.

Implements classical image quality assessment (MSE, PSNR, Wang et al. 2004 SSIM),
focus/blur scoring (Laplacian variance), segmentation metrics (IoU, Dice, precision,
recall, pixel accuracy), object detection evaluation (Precision-Recall curve and
Average Precision), and educational 8x8 block DCT (JPEG-style) compression.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

# Standard ITU-T T.81 / JPEG Annex K.1 8x8 luminance quantization table (Q=50).
_JPEG_LUMA_QUANT_MATRIX = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _validate_image_pair(img1: np.ndarray, img2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate that two arrays are non-empty and have matching shapes."""
    if img1 is None or img2 is None:
        raise ValueError("Input images must not be None.")
    a = np.asarray(img1)
    b = np.asarray(img2)
    if a.size == 0 or b.size == 0:
        raise ValueError("Input images must not be empty.")
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} and {b.shape}.")
    return a, b


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D image array to 2D grayscale preserving dtype."""
    if image is None:
        raise ValueError("Input image must not be None.")
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Input image must not be empty.")
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            return arr[:, :, 0]
        if channels == 3:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        raise ValueError(f"Unsupported channel count: {channels}")
    raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}.")


def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Mean Squared Error (MSE) between two images of identical shape.

    Args:
        img1: Reference image array.
        img2: Comparison image array.

    Returns:
        Mean squared error as a Python float.

    Raises:
        ValueError: If inputs are empty or their shapes differ.
    """
    a, b = _validate_image_pair(img1, img2)
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def compute_psnr(
    img1: np.ndarray,
    img2: np.ndarray,
    max_val: float = 255.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).

    Args:
        img1: Reference image array.
        img2: Comparison image array.
        max_val: Maximum possible pixel intensity (default: 255.0 for uint8).

    Returns:
        PSNR value in dB, or ``float('inf')`` when MSE is zero.

    Raises:
        ValueError: If ``max_val <= 0`` or image shapes differ.
    """
    if max_val <= 0.0:
        raise ValueError(f"max_val must be positive, got {max_val}.")
    mse = compute_mse(img1, img2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((max_val ** 2) / mse))


def _ssim_channel(
    x: np.ndarray,
    y: np.ndarray,
    ksize: int,
    sigma: float,
    c1: float,
    c2: float,
) -> np.ndarray:
    """Compute 2D SSIM map for a single float64 channel (Wang et al., 2004)."""
    kernel = (ksize, ksize)
    mu1 = cv2.GaussianBlur(x, kernel, sigma)
    mu2 = cv2.GaussianBlur(y, kernel, sigma)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(x * x, kernel, sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(y * y, kernel, sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(x * y, kernel, sigma) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return numerator / denominator


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    ksize: int = 11,
    sigma: float = 1.5,
) -> tuple[float, np.ndarray]:
    """Compute Structural Similarity Index (SSIM) following Wang et al. (2004).

    Uses Gaussian windowing with ``C1 = (0.01 * 255)^2`` and ``C2 = (0.03 * 255)^2``
    on ``float64`` images. Multi-channel images are evaluated per channel and averaged
    to yield a 2D SSIM map.

    Args:
        img1: Reference image array (2D or 3D).
        img2: Comparison image array with the same shape as ``img1``.
        ksize: Odd Gaussian kernel size (default: 11).
        sigma: Gaussian standard deviation (default: 1.5).

    Returns:
        Tuple ``(mean_ssim, ssim_map_2d)`` where ``mean_ssim`` is a float in ``[-1, 1]``
        (guaranteed ``1.0`` for identical images) and ``ssim_map_2d`` has shape ``(H, W)``.

    Raises:
        ValueError: If shapes differ, dimensionality is unsupported, or kernel args are invalid.
    """
    a, b = _validate_image_pair(img1, img2)
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize}.")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}.")
    if a.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D images, got shape {a.shape}.")

    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)

    if np.array_equal(a_f, b_f):
        return 1.0, np.ones(a_f.shape[:2], dtype=np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if a_f.ndim == 2:
        ssim_map = _ssim_channel(a_f, b_f, ksize, sigma, c1, c2)
    else:
        channels = a_f.shape[2]
        channel_maps = [
            _ssim_channel(a_f[:, :, c], b_f[:, :, c], ksize, sigma, c1, c2)
            for c in range(channels)
        ]
        ssim_map = np.mean(channel_maps, axis=0)

    return float(np.mean(ssim_map)), ssim_map


def compute_blur_score_laplacian(image: np.ndarray) -> float:
    """Compute focus/sharpness score as the variance of the Laplacian response.

    Higher values indicate sharper edges and less blur.

    Args:
        image: Input grayscale or color (BGR/BGRA) image.

    Returns:
        Variance of ``cv2.Laplacian(gray, cv2.CV_64F)`` as a float.
    """
    gray = _to_gray(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def compute_mask_iou_and_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> dict[str, float]:
    """Compute binary segmentation metrics between predicted and ground-truth masks.

    Both masks are binarized with ``> 0``. When both masks are completely empty,
    ``iou``, ``dice``, ``precision``, ``recall``, and ``pixel_accuracy`` all return ``1.0``.

    Args:
        pred_mask: Predicted mask array.
        gt_mask: Ground-truth mask array with the same shape as ``pred_mask``.

    Returns:
        Dictionary with keys ``iou``, ``dice``, ``precision``, ``recall``, and
        ``pixel_accuracy``.
    """
    pred_arr, gt_arr = _validate_image_pair(pred_mask, gt_mask)
    pred_bin = pred_arr > 0
    gt_bin = gt_arr > 0

    tp = int(np.sum(pred_bin & gt_bin))
    fp = int(np.sum(pred_bin & ~gt_bin))
    fn = int(np.sum(~pred_bin & gt_bin))
    tn = int(np.sum(~pred_bin & ~gt_bin))

    total = pred_bin.size
    pixel_accuracy = float((tp + tn) / total)

    if tp + fp + fn == 0:
        return {
            "iou": 1.0,
            "dice": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "pixel_accuracy": pixel_accuracy,
        }

    iou = float(tp / (tp + fp + fn))
    dice = float((2.0 * tp) / (2 * tp + fp + fn))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": pixel_accuracy,
    }


def _box_iou_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union for two ``(x, y, w, h)`` bounding boxes."""
    ax, ay, aw, ah = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx, by, bw, bh = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax + aw, bx + bw)
    inter_y2 = min(ay + ah, by + bh)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    union_area = (aw * ah) + (bw * bh) - inter_area
    return float(inter_area / union_area) if union_area > 0.0 else 0.0


def compute_average_precision(
    pred_boxes: list,
    pred_scores: list,
    gt_boxes: list,
    iou_threshold: float = 0.5,
) -> dict:
    """Compute Precision-Recall curve and Average Precision (AP) for object detection.

    Uses ``(x, y, w, h)`` boxes, sorts predictions by descending confidence, performs
    greedy 1-to-1 matching against ``gt_boxes`` above ``iou_threshold``, and integrates
    the monotonic precision envelope (all-point interpolation).

    Args:
        pred_boxes: List of predicted ``(x, y, w, h)`` bounding boxes.
        pred_scores: Confidence scores aligned with ``pred_boxes``.
        gt_boxes: List of ground-truth ``(x, y, w, h)`` bounding boxes.
        iou_threshold: Minimum IoU required for a true-positive match (default: 0.5).

    Returns:
        Dictionary ``{"ap": float, "precisions": list[float], "recalls": list[float]}``.

    Raises:
        ValueError: If ``pred_boxes`` and ``pred_scores`` lengths differ or
            ``iou_threshold`` is outside ``[0, 1]``.
    """
    if len(pred_boxes) != len(pred_scores):
        raise ValueError(
            f"pred_boxes ({len(pred_boxes)}) and pred_scores ({len(pred_scores)}) "
            "must have the same length."
        )
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}.")

    num_preds = len(pred_boxes)
    num_gts = len(gt_boxes)

    if num_preds == 0:
        return {"ap": 0.0, "precisions": [], "recalls": []}

    if num_gts == 0:
        return {
            "ap": 0.0,
            "precisions": [0.0] * num_preds,
            "recalls": [0.0] * num_preds,
        }

    order = sorted(range(num_preds), key=lambda idx: float(pred_scores[idx]), reverse=True)
    matched_gt = [False] * num_gts

    tp = np.zeros(num_preds, dtype=np.float64)
    fp = np.zeros(num_preds, dtype=np.float64)

    for rank, pred_idx in enumerate(order):
        pred_box = pred_boxes[pred_idx]
        best_iou = -1.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gt_boxes):
            iou = _box_iou_xywh(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0 and not matched_gt[best_gt_idx]:
            tp[rank] = 1.0
            matched_gt[best_gt_idx] = True
        else:
            fp[rank] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    precisions_arr = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recalls_arr = tp_cum / float(num_gts)

    # Monotonic precision envelope with sentinel endpoints (VOC 2010+ all-point AP).
    mrec = np.concatenate(([0.0], recalls_arr, [1.0]))
    mpre = np.concatenate(([0.0], precisions_arr, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]

    change_indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_indices + 1] - mrec[change_indices]) * mpre[change_indices + 1]))

    return {
        "ap": ap,
        "precisions": [float(p) for p in precisions_arr],
        "recalls": [float(r) for r in recalls_arr],
    }


def _scaled_quant_matrix(quality: int) -> np.ndarray:
    """Scale the standard JPEG luminance quantization matrix for ``1 <= quality <= 100``."""
    scale = (5000.0 / quality) if quality < 50 else (200.0 - 2.0 * quality)
    q_mat = np.floor((_JPEG_LUMA_QUANT_MATRIX * scale + 50.0) / 100.0)
    return np.clip(q_mat, 1.0, 255.0)


def _compress_plane_dct(plane: np.ndarray, q_matrix: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Compress and reconstruct a single 2D plane using 8x8 block DCT."""
    h, w = plane.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8

    padded = np.pad(plane.astype(np.float64), ((0, pad_h), (0, pad_w)), mode="edge")
    padded -= 128.0

    ph, pw = padded.shape
    reconstructed_padded = np.empty_like(padded)
    nonzero_count = 0
    total_coeffs = ph * pw

    for r in range(0, ph, 8):
        for c in range(0, pw, 8):
            block = padded[r : r + 8, c : c + 8]
            dct_coeffs = cv2.dct(block)
            quantized = np.round(dct_coeffs / q_matrix)
            nonzero_count += int(np.count_nonzero(quantized))
            dequantized = quantized * q_matrix
            reconstructed_padded[r : r + 8, c : c + 8] = cv2.idct(dequantized)

    reconstructed_plane = reconstructed_padded[:h, :w] + 128.0
    reconstructed_u8 = np.clip(np.round(reconstructed_plane), 0.0, 255.0).astype(np.uint8)
    return reconstructed_u8, nonzero_count, total_coeffs


def block_dct_compress(image: np.ndarray, quality: int = 50) -> dict:
    """Simulate JPEG-style 8x8 block DCT compression on a grayscale or color image.

    Applies level-shifting (-128), 8x8 ``cv2.dct``, quality-scaled JPEG luminance
    quantization, rounding, and 8x8 ``cv2.idct`` reconstruction, then measures
    retained coefficient density, PSNR, and SSIM against the original image.

    Args:
        image: Input 2D grayscale or 3D BGR image (``uint8`` or numeric 0..255).
        quality: JPEG quality factor in ``[1, 100]`` (default: 50).

    Returns:
        Dictionary containing:
            - ``reconstructed``: Reconstructed ``uint8`` array matching ``image.shape``.
            - ``nonzero_ratio``: Fraction of nonzero quantized DCT coefficients.
            - ``psnr``: PSNR (dB) between ``image`` and ``reconstructed``.
            - ``ssim``: Mean SSIM between ``image`` and ``reconstructed``.

    Raises:
        ValueError: If ``quality`` is outside ``[1, 100]`` or ``image`` is invalid.
    """
    if image is None:
        raise ValueError("Input image must not be None.")
    arr = np.asarray(image)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise ValueError(f"Expected non-empty 2D or 3D image, got shape {arr.shape}.")
    if not (1 <= quality <= 100):
        raise ValueError(f"quality must be between 1 and 100, got {quality}.")

    q_matrix = _scaled_quant_matrix(int(quality))

    if arr.ndim == 2:
        reconstructed, nz, total = _compress_plane_dct(arr, q_matrix)
    else:
        channels = arr.shape[2]
        planes = []
        nz = 0
        total = 0
        for c in range(channels):
            rec_c, nz_c, tot_c = _compress_plane_dct(arr[:, :, c], q_matrix)
            planes.append(rec_c)
            nz += nz_c
            total += tot_c
        reconstructed = np.stack(planes, axis=2)

    nonzero_ratio = float(nz / total) if total > 0 else 0.0
    psnr_val = compute_psnr(arr, reconstructed, max_val=255.0)
    ssim_val, _ = compute_ssim(arr, reconstructed)

    return {
        "reconstructed": reconstructed,
        "nonzero_ratio": nonzero_ratio,
        "psnr": float(psnr_val),
        "ssim": float(ssim_val),
    }
