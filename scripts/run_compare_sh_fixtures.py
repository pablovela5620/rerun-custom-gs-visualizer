#!/usr/bin/env python3
"""Run the synthetic SH-only offscreen comparisons against Brush."""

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
    output_dir: Path = repo_path(".artifacts", "render_compare_sh")
    width: int = 256
    height: int = 256


def run_case(config: Config, case_name: str, ply_name: str, camera_name: str) -> None:
    fixtures_dir = config.output_dir / "fixtures"
    run(
        [
            repo_path("target", "release", "offscreen_render"),
            "--ply",
            fixtures_dir / ply_name,
            "--camera-preset",
            fixtures_dir / camera_name,
            "--output",
            config.output_dir / f"{case_name}_rerun.png",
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
            fixtures_dir / ply_name,
            "--camera-preset",
            fixtures_dir / camera_name,
            "--output",
            config.output_dir / f"{case_name}_brush.png",
            "--width",
            str(config.width),
            "--height",
            str(config.height),
        ]
    )


def main(config: Config) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = config.output_dir / "fixtures"
    run_python("generate_sh_fixtures.py", "--output-dir", fixtures_dir)
    build_offscreen_renderer()
    build_brush_offscreen()

    run_case(config, "dc_only_center", "dc_only.ply", "camera_center.json")
    run_case(config, "degree1_pos_x", "degree1_x_lobe.ply", "camera_pos_x.json")
    run_case(config, "degree1_neg_x", "degree1_x_lobe.ply", "camera_neg_x.json")
    run_case(config, "degree2_mixed_center", "degree2_mixed.ply", "camera_center.json")

    run_python(
        "compare-chair-metrics.py",
        "--input-dir",
        config.output_dir,
        "--pair",
        "sh_dc_only_center=dc_only_center_rerun.png,dc_only_center_brush.png",
        "sh_degree1_pos_x=degree1_pos_x_rerun.png,degree1_pos_x_brush.png",
        "sh_degree1_neg_x=degree1_neg_x_rerun.png,degree1_neg_x_brush.png",
        "sh_degree2_mixed_center=degree2_mixed_center_rerun.png,degree2_mixed_center_brush.png",
        "--crop",
        "0,0,0,0",
        "--expected-size",
        f"{config.width}x{config.height}",
        "--output-json",
        config.output_dir / "metrics.json",
        "--note",
        "Synthetic SH-only offscreen fixtures rendered through both Rerun and Brush.",
        "These cases isolate SH/DC decode and evaluation from the live viewer path.",
    )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
