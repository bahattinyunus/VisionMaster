"""VisionMaster v3.0 — Deterministic Computer Vision Pipeline Benchmarks.

Measures wall-clock latency (median of 5 timed runs after 1 warmup) and output
statistics on deterministic 480x640 synthetic scenes across core VisionMaster
pipelines:
    1. Bayer Demosaicing (opencv vs bilinear)
    2. Spatial Blurs (box, gaussian, median, bilateral)
    3. 2D DFT Lowpass Filtering
    4. Feature Extraction (ORB vs SIFT)
    5. Thresholding (Otsu, Adaptive, Niblack)
    6. Stereo SGBM Disparity (src.geometry3d or cv2.StereoSGBM_create)
    7. Farneback Dense Optical Flow (src.tracking or cv2.calcOpticalFlowFarneback)
    8. 8x8 Block DCT Compression (Q=20, Q=50, Q=85)

Usage:
    python benchmarks/run_benchmarks.py
    python benchmarks/run_benchmarks.py --output benchmarks/latest_results.md
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera import demosaic_bayer, simulate_bayer_mosaic
from src.detection import detect_and_describe_orb, detect_and_describe_sift
from src.filters import (
    apply_bilateral_filter,
    apply_box_blur,
    apply_gaussian_blur,
    apply_median_blur,
    frequency_filter,
)
from src.segmentation import threshold_adaptive, threshold_niblack, threshold_otsu

try:
    from src import geometry3d as _geometry3d  # type: ignore[attr-defined]
except ImportError:
    _geometry3d = None

try:
    from src import tracking as _tracking  # type: ignore[attr-defined]
except ImportError:
    _tracking = None


HEIGHT = 480
WIDTH = 640
WARMUP_RUNS = 1
TIMED_RUNS = 5

# Standard ITU-T T.81 JPEG luminance quantization matrix (Q=50 baseline).
_JPEG_LUMA_Q50 = np.array(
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
    dtype=np.float32,
)


@dataclass(frozen=True)
class BenchmarkResult:
    """Single benchmark row."""

    category: str
    pipeline: str
    median_ms: float
    min_ms: float
    max_ms: float
    output_stats: str


def _make_synthetic_scenes(
    height: int = HEIGHT, width: int = WIDTH, seed: int = 42
) -> dict[str, np.ndarray]:
    """Generate deterministic 480x640 synthetic scenes for all benchmark tasks."""
    rng = np.random.default_rng(seed)

    # Smooth color gradient + geometric textures + checkerboard patch + circles.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    b_ch = 128.0 + 90.0 * np.sin(xx * 0.025) * np.cos(yy * 0.020)
    g_ch = 128.0 + 90.0 * np.cos(xx * 0.018 + yy * 0.015)
    r_ch = 128.0 + 80.0 * np.sin((xx + yy) * 0.022)
    bgr = np.stack([b_ch, g_ch, r_ch], axis=-1)

    # Add deterministic high-frequency texture & noise for features/stereo/flow.
    noise = rng.normal(0.0, 12.0, size=(height, width, 3)).astype(np.float32)
    bgr = np.clip(bgr + noise, 0, 255).astype(np.uint8)

    # Overlay crisp geometric shapes and grid blocks.
    for cx, cy, rad, col in (
        (140, 120, 55, (235, 70, 40)),
        (320, 240, 75, (40, 220, 190)),
        (500, 150, 48, (60, 130, 245)),
        (210, 360, 62, (240, 210, 50)),
    ):
        cv2.circle(bgr, (cx, cy), rad, col, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(bgr, (cx, cy), rad + 6, (20, 20, 20), thickness=2, lineType=cv2.LINE_AA)

    for row in range(60, 220, 20):
        for col in range(380, 580, 20):
            if ((row // 20) + (col // 20)) % 2 == 0:
                cv2.rectangle(bgr, (col, row), (col + 19, row + 19), (245, 245, 245), -1)
            else:
                cv2.rectangle(bgr, (col, row), (col + 19, row + 19), (25, 25, 25), -1)

    cv2.putText(
        bgr,
        "VisionMaster 480x640",
        (40, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Stereo right image (horizontal disparity shift of 12 px) and flow next frame.
    mat_stereo = np.float32([[1.0, 0.0, -12.0], [0.0, 1.0, 0.0]])
    gray_right = cv2.warpAffine(
        gray, mat_stereo, (width, height), borderMode=cv2.BORDER_REFLECT_101
    )

    mat_flow = np.float32([[1.0, 0.0, 4.5], [0.0, 1.0, -2.0]])
    gray_next = cv2.warpAffine(
        gray, mat_flow, (width, height), borderMode=cv2.BORDER_REFLECT_101
    )

    bayer_raw = simulate_bayer_mosaic(bgr, pattern="RGGB")

    return {
        "bgr": bgr,
        "gray": gray,
        "gray_right": gray_right,
        "gray_next": gray_next,
        "bayer_raw": bayer_raw,
    }


def _time_pipeline(
    fn: Callable[[], object],
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> tuple[float, float, float, object]:
    """Run warmup + timed iterations and return (median_ms, min_ms, max_ms, last_out)."""
    last_out: object = None
    for _ in range(warmup):
        last_out = fn()

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = fn()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return (
        float(statistics.median(timings_ms)),
        float(min(timings_ms)),
        float(max(timings_ms)),
        last_out,
    )


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
    """Compute PSNR (dB) between two uint8/float arrays."""
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * float(np.log10((255.0 ** 2) / mse))


def _scaled_quant_matrix(quality: int) -> np.ndarray:
    """Return JPEG quantization matrix scaled for quality in [1, 100]."""
    q = max(1, min(100, int(quality)))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    qmat = np.floor((_JPEG_LUMA_Q50 * scale + 50.0) / 100.0)
    return np.clip(qmat, 1.0, 255.0).astype(np.float32)


def _dct_8x8_compress_reconstruct(
    gray: np.ndarray, quality: int
) -> tuple[np.ndarray, float]:
    """Run 8x8 blockwise cv2.dct quantization and cv2.idct reconstruction."""
    h, w = gray.shape
    qmat = _scaled_quant_matrix(quality)
    centered = gray.astype(np.float32) - 128.0
    recon = np.empty_like(centered)

    nonzero_coeffs = 0
    total_coeffs = h * w

    for r in range(0, h, 8):
        for c in range(0, w, 8):
            block = centered[r : r + 8, c : c + 8]
            coeff = cv2.dct(block)
            quant = np.round(coeff / qmat)
            nonzero_coeffs += int(np.count_nonzero(quant))
            dequant = quant * qmat
            recon[r : r + 8, c : c + 8] = cv2.idct(dequant)

    out_u8 = np.clip(np.rint(recon + 128.0), 0, 255).astype(np.uint8)
    nz_ratio = 100.0 * (nonzero_coeffs / float(total_coeffs))
    return out_u8, nz_ratio


def _run_stereo_sgbm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Run Stereo SGBM via src.geometry3d if present, else cv2.StereoSGBM_create."""
    if _geometry3d is not None:
        for fn_name in ("compute_stereo_disparity", "stereo_sgbm", "compute_disparity_sgbm"):
            fn = getattr(_geometry3d, fn_name, None)
            if callable(fn):
                return np.asarray(fn(left, right))

    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=64,
        blockSize=5,
        P1=8 * 5 * 5,
        P2=32 * 5 * 5,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disp = sgbm.compute(left, right).astype(np.float32) / 16.0
    return disp


def _run_farneback_flow(prev_gray: np.ndarray, next_gray: np.ndarray) -> np.ndarray:
    """Run Farneback Optical Flow via src.tracking if present, else OpenCV directly."""
    if _tracking is not None:
        for fn_name in ("compute_optical_flow_farneback", "dense_optical_flow", "farneback_flow"):
            fn = getattr(_tracking, fn_name, None)
            if callable(fn):
                return np.asarray(fn(prev_gray, next_gray))

    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def run_all_benchmarks() -> list[BenchmarkResult]:
    """Execute all VisionMaster 480x640 benchmarks and return structured results."""
    scenes = _make_synthetic_scenes()
    bgr = scenes["bgr"]
    gray = scenes["gray"]
    gray_right = scenes["gray_right"]
    gray_next = scenes["gray_next"]
    bayer_raw = scenes["bayer_raw"]

    results: list[BenchmarkResult] = []

    def add(category: str, name: str, fn: Callable[[], object], stat_fn: Callable[[object], str]) -> None:
        med, mn, mx, out = _time_pipeline(fn)
        results.append(
            BenchmarkResult(
                category=category,
                pipeline=name,
                median_ms=med,
                min_ms=mn,
                max_ms=mx,
                output_stats=stat_fn(out),
            )
        )

    # 1. Bayer Demosaicing
    add(
        "00 Camera ISP",
        "Bayer Demosaic (opencv)",
        lambda: demosaic_bayer(bayer_raw, pattern="RGGB", method="opencv"),
        lambda out: f"shape={out.shape}, PSNR={_psnr(bgr, out):.2f} dB",
    )
    add(
        "00 Camera ISP",
        "Bayer Demosaic (bilinear)",
        lambda: demosaic_bayer(bayer_raw, pattern="RGGB", method="bilinear"),
        lambda out: f"shape={out.shape}, PSNR={_psnr(bgr, out):.2f} dB",
    )

    # 2. Spatial Blurs
    add(
        "02 Filters",
        "Box Blur (5x5)",
        lambda: apply_box_blur(bgr, ksize=5),
        lambda out: f"mean={float(np.mean(out)):.1f}, std={float(np.std(out)):.1f}",
    )
    add(
        "02 Filters",
        "Gaussian Blur (5x5, s=1.2)",
        lambda: apply_gaussian_blur(bgr, ksize=5, sigma=1.2),
        lambda out: f"mean={float(np.mean(out)):.1f}, std={float(np.std(out)):.1f}",
    )
    add(
        "02 Filters",
        "Median Blur (5x5)",
        lambda: apply_median_blur(bgr, ksize=5),
        lambda out: f"mean={float(np.mean(out)):.1f}, std={float(np.std(out)):.1f}",
    )
    add(
        "02 Filters",
        "Bilateral Filter (d=9)",
        lambda: apply_bilateral_filter(bgr, d=9, sigma_color=75.0, sigma_space=75.0),
        lambda out: f"mean={float(np.mean(out)):.1f}, std={float(np.std(out)):.1f}",
    )

    # 3. 2D DFT Lowpass
    add(
        "02 Filters",
        "2D DFT Lowpass (r=40, gauss)",
        lambda: frequency_filter(gray, filter_type="lowpass", cutoff=40.0, gaussian=True),
        lambda out: f"shape={out.shape}, mean={float(np.mean(out)):.1f}",
    )

    # 4. Feature Extraction
    add(
        "03 Features",
        "ORB Detect+Describe (n=500)",
        lambda: detect_and_describe_orb(gray, n_features=500),
        lambda out: f"kpts={len(out[0])}, desc={tuple(out[1].shape) if out[1] is not None else None}",
    )
    add(
        "03 Features",
        "SIFT Detect+Describe (n=500)",
        lambda: detect_and_describe_sift(gray, n_features=500),
        lambda out: f"kpts={len(out[0])}, desc={tuple(out[1].shape) if out[1] is not None else None}",
    )

    # 5. Thresholding
    add(
        "04 Segmentation",
        "Threshold Otsu",
        lambda: threshold_otsu(gray),
        lambda out: f"T={out[0]:.1f}, fg={100.0 * float(np.mean(out[1] > 0)):.1f}%",
    )
    add(
        "04 Segmentation",
        "Threshold Adaptive (11, C=2)",
        lambda: threshold_adaptive(gray, block_size=11, c=2, method="gaussian"),
        lambda out: f"fg={100.0 * float(np.mean(out > 0)):.1f}%",
    )
    add(
        "04 Segmentation",
        "Threshold Niblack (15, k=-0.2)",
        lambda: threshold_niblack(gray, window_size=15, k=-0.2),
        lambda out: f"fg={100.0 * float(np.mean(out > 0)):.1f}%",
    )

    # 6. Stereo SGBM
    sgbm_backend = "src.geometry3d" if _geometry3d is not None else "cv2.StereoSGBM"
    add(
        "06 3D Geometry",
        f"Stereo SGBM ({sgbm_backend})",
        lambda: _run_stereo_sgbm(gray, gray_right),
        lambda out: (
            f"valid={100.0 * float(np.mean(out > 0)):.1f}%, "
            f"med_disp={float(np.median(out[out > 0])) if np.any(out > 0) else 0.0:.2f} px"
        ),
    )

    # 7. Farneback Optical Flow
    flow_backend = "src.tracking" if _tracking is not None else "cv2.Farneback"
    add(
        "07 Tracking",
        f"Farneback Flow ({flow_backend})",
        lambda: _run_farneback_flow(gray, gray_next),
        lambda out: (
            f"mean_dx={float(np.mean(out[..., 0])):.2f}, "
            f"mean_dy={float(np.mean(out[..., 1])):.2f} px"
        ),
    )

    # 8. 8x8 DCT Compression (Q=20, 50, 85)
    for q in (20, 50, 85):
        add(
            "Compression",
            f"8x8 DCT Quant/IDCT (Q={q})",
            lambda quality=q: _dct_8x8_compress_reconstruct(gray, quality),
            lambda out: f"PSNR={_psnr(gray, out[0]):.2f} dB, nz={out[1]:.1f}%",
        )

    return results


def format_markdown_report(results: list[BenchmarkResult]) -> str:
    """Format benchmark results into a clean Markdown report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# VisionMaster v3.0 — Benchmark Raporu",
        "",
        f"- **Tarih:** {now}",
        f"- **Çözünürlük:** `{HEIGHT}x{WIDTH}` sentetik deterministik sahne (`seed=42`)",
        f"- **Ölçüm Protokolü:** {WARMUP_RUNS} warmup + {TIMED_RUNS} ölçüm (medyan süre)",
        f"- **Sistem:** Python {platform.python_version()} | OpenCV {cv2.__version__} | NumPy {np.__version__} | {platform.system()} {platform.machine()}",
        "",
        "| Kategori | Boru Hattı (Pipeline) | Medyan (ms) | Min (ms) | Max (ms) | Çıktı İstatistikleri |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for res in results:
        lines.append(
            f"| {res.category} | {res.pipeline} | {res.median_ms:.3f} | "
            f"{res.min_ms:.3f} | {res.max_ms:.3f} | {res.output_stats} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run benchmarks, print Markdown table, and optionally write UTF-8 report."""
    parser = argparse.ArgumentParser(
        description="Run VisionMaster 480x640 deterministic CV benchmarks."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional UTF-8 Markdown file path to save the report",
    )
    args = parser.parse_args(argv)

    results = run_all_benchmarks()
    report = format_markdown_report(results)
    print(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
