"""Deterministic synthetic dataset generator for VisionMaster.

Generates 8 static computer vision test images and a 20-frame motion sequence
in ``data/samples/`` using Windows-Unicode-safe image I/O from ``src.utils``.

Run from repository root:
    python data/generate_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import get_sample_path, save_image  # noqa: E402


def _add_subtle_noise(image: np.ndarray, rng: np.random.Generator, sigma: float = 3.0) -> np.ndarray:
    """Add zero-mean deterministic Gaussian noise and clip to uint8."""
    noise = rng.normal(0.0, sigma, size=image.shape)
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def generate_color_chart(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 Macbeth-inspired 24-patch chart + grayscale ramp."""
    h, w = 480, 640
    img = np.full((h, w, 3), (34, 34, 34), dtype=np.uint8)

    # 24 classic ColorChecker-inspired RGB values -> converted to BGR
    rgb_patches = [
        # Row 1: Natural tones
        (115, 82, 68), (194, 150, 130), (98, 122, 157),
        (87, 108, 67), (133, 128, 177), (103, 189, 170),
        # Row 2: Chromatic midtones
        (214, 126, 44), (80, 91, 166), (193, 90, 99),
        (94, 60, 108), (157, 188, 64), (224, 163, 46),
        # Row 3: Primaries & secondaries
        (56, 61, 150), (70, 148, 73), (175, 54, 60),
        (231, 199, 31), (187, 86, 149), (8, 133, 161),
        # Row 4: Neutral steps
        (243, 243, 242), (200, 200, 200), (160, 160, 160),
        (122, 122, 121), (85, 85, 85), (52, 52, 52),
    ]

    cols, rows = 6, 4
    margin_x, margin_y = 28, 22
    gap = 10
    patch_w = (w - 2 * margin_x - (cols - 1) * gap) // cols
    patch_h = 74

    for idx, (r, g, b) in enumerate(rgb_patches):
        row = idx // cols
        col = idx % cols
        x1 = margin_x + col * (patch_w + gap)
        y1 = margin_y + row * (patch_h + gap)
        x2 = x1 + patch_w
        y2 = y1 + patch_h
        cv2.rectangle(img, (x1, y1), (x2, y2), (b, g, r), thickness=-1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), thickness=1)

    # Stepped neutral grayscale ramp (12 steps) + continuous gradient bar
    ramp_top = margin_y + rows * (patch_h + gap) + 8
    step_h = 34
    num_steps = 12
    ramp_w = w - 2 * margin_x
    for i in range(num_steps):
        val = int(round(255 * i / (num_steps - 1)))
        sx1 = margin_x + (i * ramp_w) // num_steps
        sx2 = margin_x + ((i + 1) * ramp_w) // num_steps
        cv2.rectangle(img, (sx1, ramp_top), (sx2, ramp_top + step_h), (val, val, val), thickness=-1)
    cv2.rectangle(img, (margin_x, ramp_top), (margin_x + ramp_w, ramp_top + step_h), (20, 20, 20), 1)

    grad_top = ramp_top + step_h + 12
    grad_h = 36
    grad_line = np.linspace(0, 255, ramp_w, dtype=np.uint8)
    grad_block = np.tile(grad_line[None, :, None], (grad_h, 1, 3))
    img[grad_top : grad_top + grad_h, margin_x : margin_x + ramp_w] = grad_block
    cv2.rectangle(img, (margin_x, grad_top), (margin_x + ramp_w, grad_top + grad_h), (20, 20, 20), 1)

    return _add_subtle_noise(img, rng, sigma=1.5)


def generate_shapes_scene(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 crisp geometric shapes scene for edge/corner/Hough/feature ops."""
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Split background: subtle textured light region (left) & dark slate region (right)
    yy, xx = np.mgrid[0:h, 0:w]
    texture = (4.0 * np.sin(xx * 0.12) * np.cos(yy * 0.12)).astype(np.float32)

    light_bg = np.full((h, w // 2, 3), (228, 224, 218), dtype=np.float32) + texture[:, : w // 2, None]
    dark_bg = np.full((h, w - w // 2, 3), (48, 52, 60), dtype=np.float32) + texture[:, w // 2 :, None]
    img[:, : w // 2] = np.clip(light_bg, 0, 255).astype(np.uint8)
    img[:, w // 2 :] = np.clip(dark_bg, 0, 255).astype(np.uint8)

    # Crisp circles (ideal for HoughCircles)
    cv2.circle(img, (115, 110), 54, (45, 70, 200), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (115, 110), 54, (20, 20, 20), thickness=2, lineType=cv2.LINE_AA)
    cv2.circle(img, (240, 365), 42, (35, 145, 75), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (485, 115), 58, (235, 185, 45), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (485, 115), 28, (48, 52, 60), thickness=-1, lineType=cv2.LINE_AA)

    # Filled + outlined rectangles & rotated box (strong Harris corners)
    cv2.rectangle(img, (45, 225), (175, 315), (175, 85, 40), thickness=-1)
    cv2.rectangle(img, (45, 225), (175, 315), (25, 25, 25), thickness=2)

    rect_rot = np.array([[395, 215], [520, 185], [545, 285], [420, 315]], dtype=np.int32)
    cv2.fillPoly(img, [rect_rot], (70, 205, 235), lineType=cv2.LINE_AA)
    cv2.polylines(img, [rect_rot], True, (245, 245, 245), thickness=2, lineType=cv2.LINE_AA)

    # Triangles
    tri_left = np.array([[240, 65], [185, 185], [295, 185]], dtype=np.int32)
    cv2.fillPoly(img, [tri_left], (60, 60, 60), lineType=cv2.LINE_AA)

    tri_right = np.array([[385, 355], [340, 445], [450, 440]], dtype=np.int32)
    cv2.fillPoly(img, [tri_right], (110, 95, 240), lineType=cv2.LINE_AA)

    # 6-point star / polygon for rich SIFT/ORB keypoints
    center = np.array([555, 385], dtype=np.float32)
    star_pts = []
    for k in range(12):
        angle = k * np.pi / 6.0 - np.pi / 2.0
        rad = 55.0 if k % 2 == 0 else 25.0
        star_pts.append([int(round(center[0] + rad * np.cos(angle))), int(round(center[1] + rad * np.sin(angle)))])
    star_arr = np.array(star_pts, dtype=np.int32)
    cv2.fillPoly(img, [star_arr], (220, 235, 240), lineType=cv2.LINE_AA)
    cv2.polylines(img, [star_arr], True, (30, 160, 250), thickness=2, lineType=cv2.LINE_AA)

    # Crisp straight lines (ideal for HoughLines / HoughLinesP)
    cv2.line(img, (35, 420), (170, 350), (30, 30, 30), thickness=4, lineType=cv2.LINE_AA)
    cv2.line(img, (35, 445), (170, 375), (30, 30, 30), thickness=3, lineType=cv2.LINE_AA)
    cv2.line(img, (215, 225), (305, 305), (40, 40, 180), thickness=4, lineType=cv2.LINE_AA)
    cv2.line(img, (345, 55), (415, 165), (240, 240, 240), thickness=3, lineType=cv2.LINE_AA)
    cv2.line(img, (575, 45), (615, 255), (240, 240, 240), thickness=3, lineType=cv2.LINE_AA)

    return _add_subtle_noise(img, rng, sigma=2.5)


def generate_document_page(rng: np.random.Generator) -> np.ndarray:
    """Generate a 600x800x3 perspective-tilted document on a dark desk background."""
    h, w = 600, 800

    # Darker wood/slate desk background with subtle grain
    yy, xx = np.mgrid[0:h, 0:w]
    grain = (6.0 * np.sin(yy * 0.14 + 2.0 * np.sin(xx * 0.02)) + 3.0 * np.cos(xx * 0.03)).astype(np.float32)
    desk = np.zeros((h, w, 3), dtype=np.float32)
    desk[:, :, 0] = 48.0 + grain * 0.6  # B
    desk[:, :, 1] = 42.0 + grain * 0.8  # G
    desk[:, :, 2] = 38.0 + grain        # R
    desk_u8 = _add_subtle_noise(np.clip(desk, 0, 255).astype(np.uint8), rng, sigma=2.5)

    # Create fronto-parallel virtual paper (440x580)
    pw, ph = 440, 580
    paper = np.full((ph, pw, 3), (244, 246, 248), dtype=np.uint8)

    # Outer subtle border & dark header banner
    cv2.rectangle(paper, (14, 14), (pw - 14, ph - 14), (195, 200, 205), thickness=2)
    cv2.rectangle(paper, (26, 26), (pw - 26, 102), (65, 42, 30), thickness=-1)
    cv2.putText(paper, "VISIONMASTER DOC", (44, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.line(paper, (26, 114), (pw - 26, 114), (180, 120, 40), thickness=3)

    # Simulated text paragraphs
    line_lengths = [350, 370, 330, 260, 0, 365, 355, 340, 295, 0, 360, 345, 210]
    y_cursor = 142
    for length in line_lengths:
        if length == 0:
            y_cursor += 16
            continue
        cv2.rectangle(paper, (38, y_cursor), (38 + length, y_cursor + 10), (70, 74, 80), thickness=-1)
        y_cursor += 24

    # Simulated table / figure block at bottom of page
    cv2.rectangle(paper, (38, 435), (pw - 38, 540), (226, 232, 238), thickness=-1)
    cv2.rectangle(paper, (38, 435), (pw - 38, 540), (95, 105, 115), thickness=2)
    for row_y in (470, 505):
        cv2.line(paper, (38, row_y), (pw - 38, row_y), (140, 148, 156), thickness=1)
    cv2.line(paper, (195, 435), (195, 540), (140, 148, 156), thickness=1)
    cv2.putText(paper, "METRIC", (56, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(paper, "STATUS: PASS", (215, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 110, 50), 1, cv2.LINE_AA)

    # Perspective warp onto clean tilted quadrilateral inside 800x600 frame
    src_pts = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    dst_pts = np.array([[185, 62], [585, 88], [648, 535], [125, 505]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped_paper = cv2.warpPerspective(paper, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)

    # Soft drop shadow under tilted page
    shadow_pts = (dst_pts + np.array([[10, 12]], dtype=np.float32)).astype(np.int32)
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(shadow_mask, [shadow_pts], 255)
    shadow_blur = cv2.GaussianBlur(shadow_mask.astype(np.float32) / 255.0, (25, 25), 8.0)

    out = desk_u8.astype(np.float32) * (1.0 - 0.45 * shadow_blur[:, :, None])
    paper_alpha = (mask > 0)[:, :, None]
    out = np.where(paper_alpha, warped_paper.astype(np.float32), out)

    return np.clip(out, 0, 255).astype(np.uint8)


def generate_road_lanes(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 perspective road scene with lane markings."""
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon_y = 205

    # Sky vertical gradient
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        b = int(235 - 25 * t)
        g = int(185 + 35 * t)
        r = int(125 + 85 * t)
        img[y, :] = (b, g, r)

    # Roadside terrain below horizon
    img[horizon_y:, :] = (55, 95, 58)

    # Distant hill silhouettes along horizon
    hill_pts = np.array(
        [[0, horizon_y], [95, 178], [210, 195], [320, 182], [440, 194], [555, 176], [w, horizon_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [hill_pts], (65, 88, 62), lineType=cv2.LINE_AA)

    # Perspective asphalt road trapezoid
    road_poly = np.array([[285, horizon_y], [355, horizon_y], [615, h], [25, h]], dtype=np.int32)
    cv2.fillPoly(img, [road_poly], (68, 70, 74))

    # Subtle asphalt grain only inside road region
    road_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(road_mask, [road_poly], 255)
    asphalt_noise = rng.normal(0.0, 5.5, size=(h, w, 1))
    road_float = img.astype(np.float32) + asphalt_noise * (road_mask[:, :, None] > 0)
    img = np.clip(road_float, 0, 255).astype(np.uint8)

    # Helper to interpolate along perspective lane edges
    def draw_perspective_line(top_x: float, bot_x: float, color: tuple[int, int, int], top_w: float, bot_w: float) -> None:
        pts = np.array(
            [
                [top_x - top_w / 2, horizon_y + 8],
                [top_x + top_w / 2, horizon_y + 8],
                [bot_x + bot_w / 2, h],
                [bot_x - bot_w / 2, h],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], color, lineType=cv2.LINE_AA)

    # Solid yellow left lane line & solid white right lane line
    draw_perspective_line(294, 92, (0, 210, 255), top_w=3.0, bot_w=16.0)
    draw_perspective_line(346, 548, (245, 245, 245), top_w=3.0, bot_w=16.0)

    # Dashed center divider with perspective foreshortening
    num_dashes = 7
    for idx in range(num_dashes):
        t0 = (idx / num_dashes) ** 1.45
        t1 = ((idx + 0.52) / num_dashes) ** 1.45
        y0 = int(horizon_y + 12 + t0 * (h - horizon_y - 12))
        y1 = int(horizon_y + 12 + t1 * (h - horizon_y - 12))
        w0 = 2.0 + 10.0 * t0
        w1 = 2.0 + 10.0 * t1
        cx = 320.0
        dash_poly = np.array(
            [[cx - w0 / 2, y0], [cx + w0 / 2, y0], [cx + w1 / 2, y1], [cx - w1 / 2, y1]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [dash_poly], (242, 242, 242), lineType=cv2.LINE_AA)

    return _add_subtle_noise(img, rng, sigma=1.5)


def generate_checkerboard() -> np.ndarray:
    """Generate a 480x640x3 high-contrast 9x6 calibration checkerboard (8x5 internal corners)."""
    h, w = 480, 640
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    cols, rows = 9, 6
    sq = 54
    x0 = (w - cols * sq) // 2
    y0 = (h - rows * sq) // 2

    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x1, y1 = x0 + c * sq, y0 + r * sq
                cv2.rectangle(img, (x1, y1), (x1 + sq - 1, y1 + sq - 1), (0, 0, 0), thickness=-1)

    return img


def generate_coins_touching(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 image of touching/overlapping bright coins on a dark surface."""
    h, w = 480, 640
    bg = np.full((h, w, 3), (32, 28, 26), dtype=np.float32)
    bg += rng.normal(0.0, 2.5, size=(h, w, 3))
    img = np.clip(bg, 0, 255).astype(np.uint8)

    # Pairs/triplets intentionally spaced just below (r1 + r2) so Otsu merges them
    # while distance transform peaks remain cleanly separated for Watershed.
    coins = [
        # Cluster 1 (triplet)
        (130, 125, 45, (205, 225, 235)),
        (212, 130, 45, (195, 215, 230)),
        (168, 200, 45, (200, 222, 238)),
        # Cluster 2 (touching pair)
        (375, 125, 48, (215, 225, 232)),
        (462, 138, 48, (205, 218, 228)),
        # Cluster 3 (3-coin chain)
        (125, 360, 44, (200, 220, 230)),
        (206, 370, 45, (210, 228, 236)),
        (288, 358, 44, (198, 218, 228)),
        # Cluster 4 (touching pair)
        (465, 325, 50, (208, 226, 235)),
        (538, 382, 46, (200, 218, 230)),
        # Isolated coin
        (335, 235, 40, (212, 228, 236)),
    ]

    yy, xx = np.mgrid[0:h, 0:w]
    img_f = img.astype(np.float32)

    for cx, cy, radius, base_bgr in coins:
        dx = xx - cx
        dy = yy - cy
        dist = np.sqrt(dx * dx + dy * dy)
        inside = dist <= radius

        # Metallic radial + directional shading
        norm_r = np.clip(dist / radius, 0.0, 1.0)
        directional = (-dx * 0.25 - dy * 0.25) / radius
        shade = 1.0 - 0.18 * (norm_r ** 2) + 0.10 * directional
        rim = (norm_r > 0.84) & (norm_r <= 0.94)
        shade = np.where(rim, shade * 0.86, shade)

        coin_color = np.array(base_bgr, dtype=np.float32)[None, None, :] * shade[:, :, None]
        coin_color += rng.normal(0.0, 2.0, size=(h, w, 3))
        img_f = np.where(inside[:, :, None], np.clip(coin_color, 0, 255), img_f)

    return np.clip(img_f, 0, 255).astype(np.uint8)


def generate_low_contrast_scene(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 washed-out scene with pixel values compressed mostly to 90-145."""
    h, w = 480, 640
    # Build full-range rich scene first, then compress dynamic range
    scene = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky & sun glow
    yy, xx = np.mgrid[0:h, 0:w]
    sky_grad = np.clip(240 - yy * 0.45, 60, 250).astype(np.uint8)
    scene[:, :, 0] = sky_grad
    scene[:, :, 1] = np.clip(sky_grad - 10, 40, 240)
    scene[:, :, 2] = np.clip(sky_grad - 25, 30, 235)
    cv2.circle(scene, (490, 95), 42, (210, 245, 255), thickness=-1, lineType=cv2.LINE_AA)

    # Layered mountains
    mtn1 = np.array([[0, 260], [110, 155], [235, 220], [360, 140], [510, 230], [w, 175], [w, h], [0, h]], dtype=np.int32)
    mtn2 = np.array([[0, 310], [165, 215], [295, 275], [440, 200], [w, 270], [w, h], [0, h]], dtype=np.int32)
    cv2.fillPoly(scene, [mtn1], (115, 110, 105))
    cv2.fillPoly(scene, [mtn2], (70, 82, 75))

    # Architectural building with windows & arches in foreground
    cv2.rectangle(scene, (60, 250), (300, 455), (150, 145, 140), thickness=-1)
    cv2.rectangle(scene, (60, 250), (300, 455), (45, 45, 50), thickness=2)
    for wx in range(85, 275, 48):
        for wy in range(275, 405, 52):
            cv2.rectangle(scene, (wx, wy), (wx + 26, wy + 34), (40, 48, 60), thickness=-1)

    # Concentric target / detail texture on right side
    for rad, val in ((65, 220), (45, 55), (25, 235), (10, 45)):
        cv2.circle(scene, (485, 345), rad, (val, val, val), thickness=-1, lineType=cv2.LINE_AA)

    # Compress dynamic range to ~[92, 143]
    compressed = 92.0 + (scene.astype(np.float32) / 255.0) * 51.0
    compressed += rng.normal(0.0, 1.2, size=compressed.shape)
    return np.clip(compressed, 90, 145).astype(np.uint8)


def generate_noisy_stripes(rng: np.random.Generator) -> np.ndarray:
    """Generate a 480x640x3 geometric scene corrupted by periodic diagonal sine-wave noise."""
    h, w = 480, 640
    base = np.full((h, w, 3), (185, 185, 185), dtype=np.float32)

    # Clean geometric scene
    cv2.rectangle(base, (45, 45), (265, 225), (65, 95, 155), thickness=-1)
    cv2.rectangle(base, (75, 75), (235, 195), (215, 215, 215), thickness=4)
    cv2.circle(base, (460, 165), 95, (145, 175, 90), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(base, (460, 165), 52, (45, 65, 85), thickness=-1, lineType=cv2.LINE_AA)

    # Stepped bars in lower half
    for i in range(6):
        c = 55 + i * 30
        x1 = 60 + i * 88
        cv2.rectangle(base, (x1, 290), (x1 + 72, 425), (c, c, c), thickness=-1)

    # Strong periodic diagonal sine-wave interference (sharp symmetric peaks in 2D DFT)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = 0.0625, 0.045  # diagonal frequency in cycles/pixel
    interference = 44.0 * np.sin(2.0 * np.pi * (fx * xx + fy * yy))
    interference += 18.0 * np.sin(2.0 * np.pi * (-0.035 * xx + 0.055 * yy))

    corrupted = base + interference[:, :, None] + rng.normal(0.0, 1.5, size=base.shape)
    return np.clip(corrupted, 0, 255).astype(np.uint8)


def generate_motion_frames(rng: np.random.Generator) -> list[np.ndarray]:
    """Generate 20 static-background frames (360x480x3) with moving objects & blue marker."""
    h, w = 360, 480
    num_frames = 20

    # Static warm-toned textured background (explicitly NO blue hues so HSV blue mask isolates marker)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = 145.0 + 8.0 * np.sin(xx * 0.04) * np.cos(yy * 0.04)  # B
    bg[:, :, 1] = 175.0 + 8.0 * np.sin(xx * 0.04) * np.cos(yy * 0.04)  # G
    bg[:, :, 2] = 195.0 + 8.0 * np.sin(xx * 0.04) * np.cos(yy * 0.04)  # R
    bg += rng.normal(0.0, 2.0, size=(h, w, 3))
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    # Static studio landmarks (tabletop + warm wall frame)
    cv2.rectangle(bg_u8, (0, 275), (w, h), (105, 130, 155), thickness=-1)
    cv2.line(bg_u8, (0, 275), (w, 275), (80, 100, 125), thickness=2)
    cv2.rectangle(bg_u8, (35, 35), (145, 120), (115, 145, 175), thickness=-1)
    cv2.rectangle(bg_u8, (35, 35), (145, 120), (75, 95, 115), thickness=2)
    cv2.rectangle(bg_u8, (345, 45), (440, 115), (90, 135, 120), thickness=-1)

    frames: list[np.ndarray] = []
    for idx in range(num_frames):
        frame = bg_u8.copy()
        t = idx / (num_frames - 1)

        # Moving bright orange-red object in lower half (great for Motion Detector)
        obj_x = int(round(65 + 345 * t))
        obj_y = int(round(295 - 35 * np.sin(np.pi * t)))
        cv2.circle(frame, (obj_x, obj_y), 20, (20, 85, 245), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (obj_x, obj_y), 20, (15, 50, 170), thickness=2, lineType=cv2.LINE_AA)

        # Vivid blue marker moving along smooth curved trajectory (for Motion Detector & Virtual Painter)
        marker_x = int(round(65 + 350 * t))
        marker_y = int(round(165 - 70 * np.sin(2.0 * np.pi * t)))
        cv2.circle(frame, (marker_x, marker_y), 14, (255, 50, 15), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (marker_x, marker_y), 5, (255, 140, 90), thickness=-1, lineType=cv2.LINE_AA)

        frames.append(frame)

    return frames


def main() -> None:
    """Generate all sample images and motion frames into ``data/samples/``."""
    rng = np.random.default_rng(42)

    assets: list[tuple[str, np.ndarray]] = [
        ("color_chart.png", generate_color_chart(rng)),
        ("shapes_scene.png", generate_shapes_scene(rng)),
        ("document_page.png", generate_document_page(rng)),
        ("road_lanes.png", generate_road_lanes(rng)),
        ("checkerboard.png", generate_checkerboard()),
        ("coins_touching.png", generate_coins_touching(rng)),
        ("low_contrast_scene.png", generate_low_contrast_scene(rng)),
        ("noisy_stripes.png", generate_noisy_stripes(rng)),
    ]

    for filename, image in assets:
        out_path = save_image(image, get_sample_path(filename))
        print(f"Saved {out_path} ({image.shape})")

    motion_frames = generate_motion_frames(rng)
    for idx, frame in enumerate(motion_frames):
        frame_rel = f"motion_frames/frame_{idx:02d}.png"
        out_path = save_image(frame, get_sample_path(frame_rel))
        print(f"Saved {out_path} ({frame.shape})")


if __name__ == "__main__":
    main()
