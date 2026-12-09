"""VisionMaster v3.0 — Unified Command-Line Interface.

Provides a single headless-safe, Windows-Unicode-safe CLI entrypoint for
inspecting modules, projects, generating synthetic datasets, running project
demos, and executing performance benchmarks.

Usage:
    python visionmaster_cli.py info
    python visionmaster_cli.py list-modules
    python visionmaster_cli.py list-projects
    python visionmaster_cli.py generate-data
    python visionmaster_cli.py run-demo camera_inspector --output out.png
    python visionmaster_cli.py run-all-demos --output-dir out_demos
    python visionmaster_cli.py benchmark --output benchmarks/latest.md
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class ModuleSpec:
    """Descriptor for a curriculum module (00..07)."""

    code: str
    name: str
    source_rel: str
    doc_candidates: tuple[str, ...]
    doc_fallback: str


@dataclass(frozen=True)
class ProjectSpec:
    """Descriptor for a runnable VisionMaster project."""

    name: str
    description: str
    script_candidates: tuple[str, ...]
    default_script: str


MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        code="00",
        name="Camera Tech & ISP",
        source_rel="src/camera.py",
        doc_candidates=("docs/00_camera_technology.md",),
        doc_fallback="docs/00_camera_technology.md",
    ),
    ModuleSpec(
        code="01",
        name="Image Fundamentals & Preprocessing",
        source_rel="src/preprocessing.py",
        doc_candidates=("docs/01_fundamentals.md", "docs/01_preprocessing.md"),
        doc_fallback="docs/01_fundamentals.md",
    ),
    ModuleSpec(
        code="02",
        name="Spatial & Frequency Filters",
        source_rel="src/filters.py",
        doc_candidates=("docs/02_filters.md", "docs/02_spatial_and_frequency_filters.md"),
        doc_fallback="docs/02_filters.md",
    ),
    ModuleSpec(
        code="03",
        name="Edges, Features & Geometry",
        source_rel="src/detection.py",
        doc_candidates=("docs/03_features.md", "docs/03_detection.md"),
        doc_fallback="docs/03_features.md",
    ),
    ModuleSpec(
        code="04",
        name="Morphology & Segmentation",
        source_rel="src/segmentation.py",
        doc_candidates=("docs/04_segmentation.md", "docs/04_morphology.md"),
        doc_fallback="docs/04_segmentation.md",
    ),
    ModuleSpec(
        code="05",
        name="AI Vision, Haar, HOG & DNN",
        source_rel="src/ai_vision.py",
        doc_candidates=("docs/05_ai_vision.md", "docs/05_ai_integration.md"),
        doc_fallback="docs/05_ai_vision.md",
    ),
    ModuleSpec(
        code="06",
        name="3D Vision, Stereo & Tracking",
        source_rel="src/geometry3d.py, src/tracking.py",
        doc_candidates=("docs/06_3d_vision_and_tracking.md",),
        doc_fallback="docs/06_3d_vision_and_tracking.md",
    ),
    ModuleSpec(
        code="07",
        name="Metrics, Evaluation & Compression",
        source_rel="src/metrics.py",
        doc_candidates=("docs/07_metrics_and_evaluation.md",),
        doc_fallback="docs/07_metrics_and_evaluation.md",
    ),
)

PROJECTS: tuple[ProjectSpec, ...] = (
    ProjectSpec(
        name="camera_inspector",
        description="Bayer RGGB + ISO noise + ISP + lens distortion 2x2 inspector",
        script_candidates=("projects/camera_inspector/inspector.py",),
        default_script="projects/camera_inspector/inspector.py",
    ),
    ProjectSpec(
        name="document_scanner",
        description="4-point contour detection + perspective warp + adaptive scan",
        script_candidates=("projects/document_scanner/scanner.py",),
        default_script="projects/document_scanner/scanner.py",
    ),
    ProjectSpec(
        name="motion_detector",
        description="Background differencing + morphology + moving target boxing",
        script_candidates=("projects/motion_detector/detector.py",),
        default_script="projects/motion_detector/detector.py",
    ),
    ProjectSpec(
        name="virtual_painter",
        description="HSV color-mask stylus tracking & canvas drawing",
        script_candidates=("projects/virtual_painter/painter.py",),
        default_script="projects/virtual_painter/painter.py",
    ),
    ProjectSpec(
        name="lane_tracker",
        description="Trapezoidal ROI + Canny + Hough lane corridor overlay",
        script_candidates=("projects/lane_tracker/lane_tracker.py",),
        default_script="projects/lane_tracker/lane_tracker.py",
    ),
    ProjectSpec(
        name="panorama_stitcher",
        description="ORB/SIFT + RANSAC homography panorama stitching",
        script_candidates=(
            "projects/panorama_stitcher/stitcher.py",
            "projects/panorama_stitcher/panorama_stitcher.py",
        ),
        default_script="projects/panorama_stitcher/stitcher.py",
    ),
    ProjectSpec(
        name="stereo_depth_estimator",
        description="Rectified stereo pair + SGBM disparity & depth map",
        script_candidates=(
            "projects/stereo_depth_estimator/estimator.py",
            "projects/stereo_depth_estimator/stereo_depth_estimator.py",
            "projects/stereo_depth_estimator/depth_estimator.py",
        ),
        default_script="projects/stereo_depth_estimator/estimator.py",
    ),
    ProjectSpec(
        name="optical_flow_tracker",
        description="Lucas-Kanade / Farneback flow + Kalman state tracking",
        script_candidates=(
            "projects/optical_flow_tracker/tracker.py",
            "projects/optical_flow_tracker/optical_flow_tracker.py",
            "projects/optical_flow_tracker/flow_tracker.py",
        ),
        default_script="projects/optical_flow_tracker/tracker.py",
    ),
)


def _headless_env() -> dict[str, str]:
    """Return a subprocess environment configured for headless execution."""
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _resolve_doc_path(spec: ModuleSpec) -> tuple[str, bool]:
    """Find an existing doc file for a module, matching candidates or prefix."""
    for rel in spec.doc_candidates:
        if (REPO_ROOT / rel).is_file():
            return rel, True
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.is_dir():
        matches = sorted(docs_dir.glob(f"{spec.code}_*.md"))
        if matches:
            return f"docs/{matches[0].name}", True
    return spec.doc_fallback, False


def _resolve_project_script(spec: ProjectSpec) -> tuple[Path, bool]:
    """Resolve the Python entrypoint path for a project."""
    for rel in spec.script_candidates:
        candidate = REPO_ROOT / rel
        if candidate.is_file():
            return candidate, True
    proj_dir = REPO_ROOT / "projects" / spec.name
    if proj_dir.is_dir():
        py_files = sorted(
            p for p in proj_dir.glob("*.py") if p.name != "__init__.py"
        )
        if py_files:
            return py_files[0], True
    return REPO_ROOT / spec.default_script, False


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a clean ASCII/Markdown-compatible table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def _safe_pkg_version(module_name: str) -> str:
    """Return an installed package version string or 'not installed'."""
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "not installed"


def cmd_info(_args: argparse.Namespace) -> int:
    """Print VisionMaster environment, version, and repository inventory."""
    try:
        import src  # type: ignore[import-not-found]

        pkg_version = str(getattr(src, "__version__", "3.0.0"))
    except Exception:
        pkg_version = "unknown"

    src_dir = REPO_ROOT / "src"
    notebooks_dir = REPO_ROOT / "notebooks"
    docs_dir = REPO_ROOT / "docs"
    projects_dir = REPO_ROOT / "projects"

    module_files = (
        [p for p in src_dir.glob("*.py") if p.name != "__init__.py"]
        if src_dir.is_dir()
        else []
    )
    notebook_files = (
        list(notebooks_dir.rglob("*.ipynb")) if notebooks_dir.is_dir() else []
    )
    doc_files = list(docs_dir.glob("*.md")) if docs_dir.is_dir() else []
    project_dirs = (
        [
            p
            for p in projects_dir.iterdir()
            if p.is_dir() and not p.name.startswith("__")
        ]
        if projects_dir.is_dir()
        else []
    )

    py_ver = sys.version.split()[0]
    print("VisionMaster CLI — Environment & Repository Info")
    print("=" * 52)
    print(f"Suite Target      : VisionMaster v3.0 (src.__version__={pkg_version})")
    print(f"Workspace Root    : {REPO_ROOT}")
    print(f"Python            : {py_ver}")
    print(f"OpenCV (cv2)      : {_safe_pkg_version('cv2')}")
    print(f"NumPy             : {_safe_pkg_version('numpy')}")
    print(f"SciPy             : {_safe_pkg_version('scipy')}")
    print(f"Matplotlib        : {_safe_pkg_version('matplotlib')}")
    print(f"Pillow (PIL)      : {_safe_pkg_version('PIL')}")
    print("-" * 52)
    print(f"Core Modules (src/)      : {len(module_files)}")
    print(f"Notebooks (notebooks/)   : {len(notebook_files)}")
    print(f"Docs (docs/*.md)         : {len(doc_files)}")
    print(f"Projects (projects/)     : {len(project_dirs)}")
    return 0


def cmd_list_modules(_args: argparse.Namespace) -> int:
    """Print formatted table of Modules 00..07 with source & doc paths."""
    rows: list[list[str]] = []
    for mod in MODULES:
        src_parts = [s.strip() for s in mod.source_rel.split(",") if s.strip()]
        src_exists = bool(src_parts) and all((REPO_ROOT / s).is_file() for s in src_parts)
        doc_rel, doc_exists = _resolve_doc_path(mod)
        src_cell = f"{mod.source_rel} ({'OK' if src_exists else 'missing'})"
        doc_cell = f"{doc_rel} ({'OK' if doc_exists else 'missing'})"
        rows.append([f"Modül {mod.code}", mod.name, src_cell, doc_cell])

    print(_format_table(("Module", "Topic", "Source Path", "Doc Path"), rows))
    return 0


def cmd_list_projects(_args: argparse.Namespace) -> int:
    """Print all 8 VisionMaster projects with resolved script paths."""
    rows: list[list[str]] = []
    for proj in PROJECTS:
        script_path, exists = _resolve_project_script(proj)
        rel_path = script_path.relative_to(REPO_ROOT).as_posix()
        status = "OK" if exists else "missing"
        rows.append([proj.name, rel_path, status, proj.description])

    print(_format_table(("Project", "Script Path", "Status", "Description"), rows))
    return 0


def cmd_generate_data(_args: argparse.Namespace) -> int:
    """Execute data/generate_samples.py to regenerate synthetic sample images."""
    script = REPO_ROOT / "data" / "generate_samples.py"
    if not script.is_file():
        print(f"Error: data generator not found: {script}", file=sys.stderr)
        return 1

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        env=_headless_env(),
    )
    return int(result.returncode)


def _run_single_project_demo(
    proj: ProjectSpec, output_path: Path | None
) -> tuple[int, str]:
    """Run one project's --demo mode and return (exit_code, detail_message)."""
    script_path, exists = _resolve_project_script(proj)
    if not exists:
        return 1, f"script not found ({script_path.relative_to(REPO_ROOT).as_posix()})"

    cmd = [sys.executable, str(script_path), "--demo"]
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--output", str(output_path)])

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_headless_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        last_line = err[-1] if err else f"exit code {proc.returncode}"
        return int(proc.returncode), last_line

    if output_path is not None:
        if not output_path.is_file():
            return 1, f"output file missing: {output_path}"
        size = output_path.stat().st_size
        if size <= 0:
            return 1, f"output file empty: {output_path}"
        return 0, f"{size:,} bytes"

    return 0, "ok"


def cmd_run_demo(args: argparse.Namespace) -> int:
    """Run a single project's --demo script."""
    by_name = {p.name: p for p in PROJECTS}
    spec = by_name.get(args.project_name)
    if spec is None:
        valid = ", ".join(by_name)
        print(
            f"Error: unknown project '{args.project_name}'. Choose from: {valid}",
            file=sys.stderr,
        )
        return 2

    script_path, exists = _resolve_project_script(spec)
    if not exists:
        print(
            f"Error: project script not found for '{spec.name}': {script_path}",
            file=sys.stderr,
        )
        return 1

    cmd = [sys.executable, str(script_path), "--demo"]
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--output", str(out)])

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_headless_env())
    return int(proc.returncode)


def cmd_run_all_demos(args: argparse.Namespace) -> int:
    """Run all 8 project demos into <output_dir>/<project>.png and verify outputs."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[list[str]] = []
    any_failed = False

    for proj in PROJECTS:
        out_file = output_dir / f"{proj.name}.png"
        t0 = time.perf_counter()
        rc, detail = _run_single_project_demo(proj, out_file)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            any_failed = True
        rows.append([
            proj.name,
            status,
            f"{elapsed_ms:.0f} ms",
            str(out_file),
            detail,
        ])

    print(_format_table(("Project", "Status", "Duration", "Output Path", "Detail"), rows))
    return 1 if any_failed else 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run benchmarks/run_benchmarks.py."""
    script = REPO_ROOT / "benchmarks" / "run_benchmarks.py"
    if not script.is_file():
        print(f"Error: benchmark script not found: {script}", file=sys.stderr)
        return 1

    cmd = [sys.executable, str(script)]
    if args.output:
        cmd.extend(["--output", str(args.output)])

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_headless_env())
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level VisionMaster CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="visionmaster_cli.py",
        description="VisionMaster v3.0 — Unified Computer Vision CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_info = subparsers.add_parser("info", help="Show environment and repository stats")
    p_info.set_defaults(func=cmd_info)

    p_mods = subparsers.add_parser(
        "list-modules", help="List Curriculum Modules 00..07 with source and doc paths"
    )
    p_mods.set_defaults(func=cmd_list_modules)

    p_projs = subparsers.add_parser(
        "list-projects", help="List all 8 VisionMaster demo projects"
    )
    p_projs.set_defaults(func=cmd_list_projects)

    p_data = subparsers.add_parser(
        "generate-data", help="Generate deterministic sample images via data/generate_samples.py"
    )
    p_data.set_defaults(func=cmd_generate_data)

    p_demo = subparsers.add_parser(
        "run-demo", help="Run a single project's --demo script"
    )
    p_demo.add_argument(
        "project_name",
        choices=[p.name for p in PROJECTS],
        help="Target project name",
    )
    p_demo.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output image path",
    )
    p_demo.set_defaults(func=cmd_run_demo)

    p_all = subparsers.add_parser(
        "run-all-demos", help="Run all 8 project demos and summarize results"
    )
    p_all.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write <project>.png demo outputs",
    )
    p_all.set_defaults(func=cmd_run_all_demos)

    p_bench = subparsers.add_parser(
        "benchmark", help="Run core CV pipeline benchmarks"
    )
    p_bench.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional Markdown output path",
    )
    p_bench.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
