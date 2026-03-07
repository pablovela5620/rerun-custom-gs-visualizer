#!/usr/bin/env python3
"""Run the direct offscreen chair comparison against Brush."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import (
    build_brush_offscreen,
    build_offscreen_renderer,
    repo_path,
    run,
    run_python,
)


@dataclass
class Config:
    output_dir: Path = repo_path(".artifacts", "render_compare_offscreen")
    chair_ply: Path = repo_path("examples", "brush_chair_30000steps.ply")
    chair_camera: Path = repo_path("camera_presets", "chair_example.json")
    width: int = 960
    height: int = 540


def main(config: Config) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    rerun_image = config.output_dir / "chair_rerun_offscreen.png"
    brush_image = config.output_dir / "chair_brush_offscreen.png"
    metrics_path = config.output_dir / "metrics.json"
    for path in (rerun_image, brush_image, metrics_path):
        path.unlink(missing_ok=True)

    build_offscreen_renderer()
    build_brush_offscreen()

    run(
        [
            repo_path("target", "release", "offscreen_render"),
            "--ply",
            config.chair_ply,
            "--camera-preset",
            config.chair_camera,
            "--output",
            rerun_image,
            "--width",
            str(config.width),
            "--height",
            str(config.height),
        ]
    )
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
            str(config.width),
            "--height",
            str(config.height),
        ]
    )

    run_python(
        "compare-chair-metrics.py",
        "--input-dir",
        config.output_dir,
        "--pair",
        "rerun_offscreen_vs_brush_offscreen=chair_rerun_offscreen.png,chair_brush_offscreen.png",
        "--crop",
        "0,0,0,0",
        "--expected-size",
        f"{config.width}x{config.height}",
        "--output-json",
        metrics_path,
        "--note",
        "This is a direct offscreen renderer comparison with shared camera preset and resolution.",
        "The Rerun side currently uses the repo's CPU reference math path rather than the live viewer swapchain output.",
        "Use this as the primary visual parity gate while porting more of the Brush renderer pipeline.",
    )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
