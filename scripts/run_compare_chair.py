#!/usr/bin/env python3
"""Run the live single-frame chair comparison against Brush."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import (
    append_default_backend,
    build_brush_offscreen,
    build_viewer,
    capture_rerun_view,
    probe_image_size,
    repo_path,
    require_linux_xvfb,
    run,
    run_python,
)


@dataclass
class Config:
    output_dir: Path = repo_path(".artifacts", "render_compare")
    chair_ply: Path = repo_path("examples", "brush_chair_30000steps.ply")
    chair_camera: Path = repo_path("camera_presets", "chair_example.json")
    capture_delay_seconds: int = 4
    screen_spec: str = "-screen 0 1920x1080x24"


def main(config: Config) -> None:
    require_linux_xvfb("compare-chair")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    cpu_image = config.output_dir / "chair_rerun_cpu_view.png"
    compute_image = config.output_dir / "chair_rerun_compute_view.png"
    brush_image = config.output_dir / "chair_brush_offscreen.png"
    for path in (cpu_image, compute_image, brush_image):
        path.unlink(missing_ok=True)

    build_viewer()
    build_brush_offscreen()

    viewer_bin = str(repo_path("target", "release", "gsplat-rerun"))
    base_args = append_default_backend(
        ["--ply", str(config.chair_ply), "--camera-preset", str(config.chair_camera)]
    )
    capture_rerun_view(
        cpu_image,
        delay_seconds=config.capture_delay_seconds,
        screen_spec=config.screen_spec,
        command=[viewer_bin, *base_args, "--renderer-path", "cpu", "--hide-controls"],
    )
    capture_rerun_view(
        compute_image,
        delay_seconds=config.capture_delay_seconds,
        screen_spec=config.screen_spec,
        command=[viewer_bin, *base_args, "--renderer-path", "compute", "--hide-controls"],
    )

    width, height = probe_image_size(compute_image)
    run(
        [
            repo_path("third_party", "brush", "target", "release", "brush-offscreen"),
            "--ply",
            config.chair_ply,
            "--camera-preset",
            config.chair_camera,
            "--output",
            brush_image,
            "--width",
            str(width),
            "--height",
            str(height),
        ]
    )

    run_python(
        "compare-chair-metrics.py",
        "--input-dir",
        config.output_dir,
        "--pair",
        "rerun_compute_view_vs_rerun_cpu_view=chair_rerun_compute_view.png,chair_rerun_cpu_view.png",
        "rerun_compute_view_vs_brush_offscreen=chair_rerun_compute_view.png,chair_brush_offscreen.png",
        "rerun_cpu_view_vs_brush_offscreen=chair_rerun_cpu_view.png,chair_brush_offscreen.png",
        "--linearize-image",
        "chair_rerun_cpu_view.png",
        "chair_rerun_compute_view.png",
        "--crop",
        "0,0,0,0",
        "--note",
        "This live-view gate uses Rerun's direct per-view screenshot path rather than X11 window capture.",
        "Brush remains the renderer oracle via its offscreen renderer.",
        "Rerun view screenshots are linearized before comparison because the saved PNGs are display-encoded.",
    )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
