#!/usr/bin/env python3
"""Run the multi-view orbit comparison against Brush."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import (
    append_default_backend,
    build_brush_offscreen,
    build_offscreen_renderer,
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
    output_dir: Path = repo_path(".artifacts", "render_compare_orbit")
    chair_ply: Path = repo_path("examples", "brush_chair_30000steps.ply")
    base_camera: Path = repo_path("camera_presets", "chair_example.json")
    orbit_frames: int = 20
    live_capture_delay_seconds: int = 4
    live_screen_spec: str = "-screen 0 1600x900x24"
    offscreen_width: int = 960
    offscreen_height: int = 540


def main(config: Config) -> None:
    require_linux_xvfb("compare-chair-orbit")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    preset_dir = config.output_dir / "presets"
    run_python(
        "generate_orbit_presets.py",
        "--base-preset",
        config.base_camera,
        "--output-dir",
        preset_dir,
        "--frames",
        str(config.orbit_frames),
    )

    build_viewer()
    build_offscreen_renderer()
    build_brush_offscreen()

    viewer_bin = str(repo_path("target", "release", "gsplat-rerun"))
    brush_bin = repo_path("third_party", "brush", "target", "release", "brush-offscreen")
    offscreen_bin = repo_path("target", "release", "offscreen_render")

    for preset_path in sorted(preset_dir.glob("orbit_*.json")):
        frame_name = preset_path.stem.split("_", 1)[1]
        live_rerun = config.output_dir / f"live_rerun_compute_view_{frame_name}.png"
        live_brush = config.output_dir / f"live_brush_offscreen_{frame_name}.png"
        offscreen_rerun = config.output_dir / f"offscreen_rerun_{frame_name}.png"
        offscreen_brush = config.output_dir / f"offscreen_brush_{frame_name}.png"

        viewer_args = append_default_backend(
            ["--ply", str(config.chair_ply), "--camera-preset", str(preset_path)]
        )
        capture_rerun_view(
            live_rerun,
            delay_seconds=config.live_capture_delay_seconds,
            screen_spec=config.live_screen_spec,
            command=[viewer_bin, *viewer_args, "--renderer-path", "compute", "--hide-controls"],
        )
        live_width, live_height = probe_image_size(live_rerun)

        run(
            [
                brush_bin,
                "--ply",
                config.chair_ply,
                "--camera-preset",
                preset_path,
                "--output",
                live_brush,
                "--width",
                str(live_width),
                "--height",
                str(live_height),
            ]
        )
        run(
            [
                offscreen_bin,
                "--ply",
                config.chair_ply,
                "--camera-preset",
                preset_path,
                "--output",
                offscreen_rerun,
                "--width",
                str(config.offscreen_width),
                "--height",
                str(config.offscreen_height),
            ]
        )
        run(
            [
                brush_bin,
                "--ply",
                config.chair_ply,
                "--camera-preset",
                preset_path,
                "--output",
                offscreen_brush,
                "--width",
                str(config.offscreen_width),
                "--height",
                str(config.offscreen_height),
            ]
        )

    run_python(
        "compare-chair-orbit-metrics.py",
        "--input-dir",
        config.output_dir,
        "--manifest",
        preset_dir / "manifest.json",
    )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
