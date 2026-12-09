"""Integration tests for VisionMaster v3.0 projects, CLI, and benchmarks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks import run_benchmarks
from projects.optical_flow_tracker.flow_tracker import (
    analyze_optical_flow_sequence,
    generate_synthetic_optical_flow_sequence,
)
from projects.panorama_stitcher.stitcher import (
    generate_synthetic_panorama_pair,
    stitch_panorama,
)
from projects.stereo_depth_estimator.depth_estimator import (
    estimate_stereo_depth,
    generate_synthetic_stereo_pair,
)
import visionmaster_cli


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_panorama_stitcher_pipeline() -> None:
    left, right = generate_synthetic_panorama_pair(view_w=420, view_h=300)
    res = stitch_panorama(left, right, detector="orb")

    assert set(res.keys()) == {"panorama", "homography", "num_matches", "inliers", "montage"}
    assert res["panorama"].ndim == 3 and res["panorama"].shape[2] == 3
    assert res["panorama"].dtype == np.uint8
    assert res["panorama"].shape[1] > left.shape[1]
    assert res["homography"].shape == (3, 3)
    assert res["num_matches"] >= 4
    assert res["inliers"] >= 4
    assert res["montage"].ndim == 3 and res["montage"].shape[2] == 3


def test_stereo_depth_estimator_pipeline() -> None:
    left, right = generate_synthetic_stereo_pair(width=400, height=280)
    res = estimate_stereo_depth(left, right, focal_px=500.0, baseline_m=0.12)

    assert set(res.keys()) == {"disparity", "depth_m", "depth_colormap", "montage"}
    assert res["disparity"].shape == (280, 400)
    assert res["disparity"].dtype == np.float32
    assert res["depth_m"].shape == (280, 400)
    assert res["depth_m"].dtype == np.float32
    assert np.any(res["depth_m"] > 0.0)
    assert res["depth_colormap"].shape == (280, 400, 3)
    assert res["montage"].shape[0] > 560 and res["montage"].shape[1] > 800


def test_optical_flow_tracker_pipeline() -> None:
    frames = generate_synthetic_optical_flow_sequence(num_frames=8, width=320, height=240)
    res = analyze_optical_flow_sequence(frames)

    assert set(res.keys()) == {"flow_hsv", "kalman_trajectory", "annotated", "montage"}
    assert res["flow_hsv"].shape == (240, 320, 3) and res["flow_hsv"].dtype == np.uint8
    assert len(res["kalman_trajectory"]) == 8
    assert all(len(pt) == 2 for pt in res["kalman_trajectory"])
    assert res["annotated"].shape == (240, 320, 3)
    assert res["montage"].shape[0] > 480 and res["montage"].shape[1] > 640


def test_visionmaster_cli_commands(capsys) -> None:
    assert visionmaster_cli.main(["info"]) == 0
    out_info = capsys.readouterr().out
    assert "VisionMaster" in out_info
    assert "3.0.0" in out_info

    assert visionmaster_cli.main(["list-modules"]) == 0
    out_mods = capsys.readouterr().out
    assert "00" in out_mods and "07" in out_mods
    assert "src/geometry3d.py" in out_mods
    assert "src/tracking.py" in out_mods

    assert visionmaster_cli.main(["list-projects"]) == 0
    out_projs = capsys.readouterr().out
    for proj_name in (
        "camera_inspector",
        "panorama_stitcher",
        "stereo_depth_estimator",
        "optical_flow_tracker",
    ):
        assert proj_name in out_projs


def test_benchmarks_runner_and_cli(tmp_path: Path) -> None:
    scenes = run_benchmarks._make_synthetic_scenes(height=120, width=160, seed=42)
    assert set(scenes.keys()) == {"bgr", "gray", "gray_right", "gray_next", "bayer_raw"}
    assert scenes["bgr"].shape == (120, 160, 3)

    results = run_benchmarks.run_all_benchmarks()
    assert len(results) >= 10
    assert all(r.median_ms >= 0.0 and r.min_ms <= r.median_ms <= r.max_ms for r in results)

    report = run_benchmarks.format_markdown_report(results)
    assert "VisionMaster v3.0" in report
    assert "| Kategori |" in report

    out_md = tmp_path / "bench_report.md"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_benchmarks.py"), "--output", str(out_md)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0
    assert out_md.is_file()
    assert "Benchmark Raporu" in out_md.read_text(encoding="utf-8")
