#!/usr/bin/env python3
"""Smoke-check the normal chair example by capturing one viewer frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tyro

from gsplat_tasklib import capture_window_smoke, repo_path, require_linux_xvfb, run_python


@dataclass
class Config:
    output_dir: Path = repo_path(".artifacts", "example_smoke")
    delay_seconds: int = 8
    screen_spec: str = "-screen 0 1600x900x24"
    video_size: str = "1600x900"


def main(config: Config) -> None:
    require_linux_xvfb("check-example-chair")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = config.output_dir / "example_chair.png"
    log_path = config.output_dir / "example_chair.log"
    json_path = config.output_dir / "example_chair.json"

    for path in (image_path, log_path, json_path):
        path.unlink(missing_ok=True)

    capture_window_smoke(
        image_path,
        log_path=log_path,
        delay_seconds=config.delay_seconds,
        screen_spec=config.screen_spec,
        video_size=config.video_size,
        command=["pixi", "run", "example-chair"],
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
