#!/usr/bin/env python3
"""Smoke-check the Python `.rrd` path using a direct view screenshot."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import (
    append_default_backend,
    build_viewer,
    capture_rerun_view,
    repo_path,
    require_linux_xvfb,
    run,
    run_python,
)


@dataclass
class Config:
    output_dir: Path = repo_path(".artifacts", "example_smoke_python")
    delay_seconds: int = 6
    screen_spec: str = "-screen 0 1600x900x24"


def main(config: Config) -> None:
    require_linux_xvfb("check-example-chair-python")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = config.output_dir / "example_chair_python.png"
    log_path = config.output_dir / "example_chair_python.log"
    json_path = config.output_dir / "example_chair_python.json"

    for path in (image_path, log_path, json_path):
        path.unlink(missing_ok=True)

    run(["pixi", "run", "generate-chair-python-rrd"], stdout=subprocess.DEVNULL)
    build_viewer()

    viewer_args = append_default_backend(
        [
            str(repo_path("target", "release", "gsplat-rerun")),
            "--rrd",
            ".artifacts/python_rrd/chair_python.rrd",
            "--camera-preset",
            "camera_presets/chair_example.json",
        ]
    )
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            [
                "xvfb-run",
                "-a",
                "-s",
                config.screen_spec,
                *viewer_args,
                "--capture-view-screenshot",
                str(image_path),
                "--capture-delay-seconds",
                str(config.delay_seconds),
            ],
            check=True,
            cwd=repo_path(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

    run_python(
        "check-example-chair.py",
        "--image",
        image_path,
        "--output-json",
        json_path,
    )
    print(f"Wrote {config.output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
