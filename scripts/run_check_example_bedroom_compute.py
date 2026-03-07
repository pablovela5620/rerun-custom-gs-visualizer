#!/usr/bin/env python3
"""Compare bedroom CPU and compute captures to catch dense-scene corruption."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import (
    append_default_backend,
    build_viewer,
    capture_rerun_view,
    repo_path,
    require_linux_xvfb,
    run_python,
)


@dataclass
class Config:
    output_dir: Path = repo_path(".artifacts", "bedroom_compute_smoke")
    bedroom_ply: Path = repo_path(".artifacts", "hf_assets", "splat-bedroom.ply")
    capture_delay_seconds: int = 4
    timeout_seconds: int = 14
    screen_spec: str = "-screen 0 1600x900x24"
    max_mae: float = 18.0


def main(config: Config) -> None:
    require_linux_xvfb("check-example-bedroom-compute")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    cpu_image = config.output_dir / "bedroom_cpu.png"
    compute_image = config.output_dir / "bedroom_compute.png"
    metrics_path = config.output_dir / "metrics.json"
    diff_path = config.output_dir / "bedroom_compute_vs_cpu_diff.png"
    for path in (cpu_image, compute_image, metrics_path, diff_path):
        path.unlink(missing_ok=True)

    build_viewer()
    viewer_bin = str(repo_path("target", "release", "gsplat-rerun"))

    base_args = append_default_backend(["--ply", str(config.bedroom_ply)])
    capture_rerun_view(
        cpu_image,
        delay_seconds=config.capture_delay_seconds,
        screen_spec=config.screen_spec,
        command=[
            "timeout",
            f"{config.timeout_seconds}s",
            viewer_bin,
            *base_args,
            "--renderer-path",
            "cpu",
        ],
    )
    capture_rerun_view(
        compute_image,
        delay_seconds=config.capture_delay_seconds,
        screen_spec=config.screen_spec,
        command=[
            "timeout",
            f"{config.timeout_seconds}s",
            viewer_bin,
            *base_args,
            "--renderer-path",
            "compute",
        ],
    )

    run_python(
        "compare-chair-metrics.py",
        "--input-dir",
        config.output_dir,
        "--pair",
        "bedroom_compute_vs_cpu=bedroom_compute.png,bedroom_cpu.png",
        "--linearize-image",
        "bedroom_cpu.png",
        "bedroom_compute.png",
        "--crop",
        "0,0,0,0",
        "--output-json",
        metrics_path,
        "--note",
        "Bedroom compute smoke compares direct Rerun view screenshots on the same asset.",
        "This is a loose regression gate intended to catch catastrophic tile corruption.",
    )

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    pair = metrics["pairs"]["bedroom_compute_vs_cpu"]
    mae = float(pair["full_frame"]["mae"])
    psnr = float(pair["full_frame"]["psnr_db"])
    print(f"Bedroom compute smoke: full_mae={mae:.3f}, full_psnr={psnr:.3f}")
    if mae > config.max_mae:
        raise SystemExit(
            "bedroom compute smoke failed: compute path diverged too far from the "
            "stable CPU view"
        )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
