"""Integration tests for VisionMaster end-to-end projects."""

from __future__ import annotations

import cv2
import numpy as np

from projects.camera_inspector.inspector import (
    generate_synthetic_color_chart,
    inspect_camera_pipeline,
)
from projects.document_scanner.scanner import (
    four_point_transform,
    generate_synthetic_document_scene,
    order_points,
    scan_document,
)
from projects.lane_tracker.lane_tracker import (
    generate_synthetic_road_scene,
    track_lanes,
)
from projects.motion_detector.detector import (
    detect_motion_sequence,
    generate_synthetic_motion_sequence,
)
from projects.virtual_painter.painter import (
    VirtualPainter,
    generate_synthetic_stylus_frames,
)


def test_camera_inspector_pipeline() -> None:
    chart = generate_synthetic_color_chart(width=320, height=240)
    result = inspect_camera_pipeline(chart, iso=400, k1=-0.2)

    assert set(result.keys()) == {"raw", "noisy", "isp_final", "distorted", "montage"}
    assert result["raw"].shape == (240, 320)
    assert result["noisy"].shape == (240, 320)
    assert result["isp_final"].shape == (240, 320, 3)
    assert result["distorted"].shape == (240, 320, 3)
    assert result["montage"].ndim == 3 and result["montage"].shape[2] == 3
    assert result["montage"].shape[0] > 480 and result["montage"].shape[1] > 640


def test_document_scanner_order_warp_and_scan() -> None:
    shuffled = np.array([[300, 300], [10, 290], [290, 20], [15, 10]], dtype=np.float32)
    ordered = order_points(shuffled)
    assert ordered.shape == (4, 2)
    # TL, TR, BR, BL order check
    assert np.allclose(ordered[0], [15, 10])
    assert np.allclose(ordered[1], [290, 20])
    assert np.allclose(ordered[2], [300, 300])
    assert np.allclose(ordered[3], [10, 290])

    scene = generate_synthetic_document_scene()
    warped = four_point_transform(scene, np.array([[210, 75], [610, 115], [670, 535], [140, 495]]))
    assert warped.ndim == 3 and warped.shape[0] > 100 and warped.shape[1] > 100

    scanned, quad = scan_document(scene)
    assert scanned.ndim == 2
    assert scanned.dtype == np.uint8
    assert set(np.unique(scanned)).issubset({0, 255})
    assert quad is not None and quad.shape == (4, 2)


def test_motion_detector_sequence() -> None:
    frames = generate_synthetic_motion_sequence(num_frames=6, width=320, height=240)
    results = detect_motion_sequence(frames, min_area=150)

    assert len(results) == 6
    assert results[0]["boxes"] == []
    assert results[0]["motion_area"] == 0.0
    assert any(len(r["boxes"]) >= 1 and r["motion_area"] >= 150.0 for r in results[1:])
    assert all(r["annotated"].shape == (240, 320, 3) for r in results)


def test_virtual_painter_tracks_stylus_and_draws() -> None:
    frames = generate_synthetic_stylus_frames(num_frames=8, width=320, height=240)
    painter = VirtualPainter(canvas_shape=(240, 320), draw_color_bgr=(0, 220, 255), brush_thickness=6)

    out_frames = [painter.process_frame(f) for f in frames]
    assert len(out_frames) == 8
    assert out_frames[-1].shape == (240, 320, 3)
    # Canvas should have non-zero strokes from tracking the blue stylus
    assert np.count_nonzero(painter.canvas) > 0

    # Blank frame resets prev_point without erasing canvas
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    _ = painter.process_frame(blank)
    assert painter.prev_point is None

    painter.reset_canvas()
    assert np.count_nonzero(painter.canvas) == 0


def test_lane_tracker_synthetic_road() -> None:
    road = generate_synthetic_road_scene(width=640, height=480)
    res = track_lanes(road)

    assert set(res.keys()) == {"annotated", "left_line", "right_line", "edges"}
    assert res["annotated"].shape == (480, 640, 3)
    assert res["edges"].shape == (480, 640)
    assert res["left_line"] is not None and len(res["left_line"]) == 4
    assert res["right_line"] is not None and len(res["right_line"]) == 4
