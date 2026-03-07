#!/usr/bin/env python3
"""Shared helpers for the validation and comparison task scripts.

These helpers keep the task scripts small and explicit without pushing the
workflow back into shell. They intentionally mirror the old shell helpers
closely so the migration from `.sh` to Python is easy to audit.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def require_linux_xvfb(task_name: str) -> None:
    if sys.platform != "linux":
        raise SystemExit(
            f"pixi run {task_name} is currently Linux-only because it launches the "
            "native viewer under xvfb."
        )


def default_backend() -> str:
    backend_override = os.environ.get("GSPLAT_WGPU_BACKEND")
    if backend_override:
        return backend_override
    if sys.platform == "darwin":
        return "metal"
    if sys.platform == "linux":
        return "vulkan"
    return ""


def append_default_backend(args: Sequence[str]) -> list[str]:
    prepared = [str(arg) for arg in args]
    if any(
        arg == "--wgpu-backend" or arg.startswith("--wgpu-backend=")
        for arg in prepared
    ):
        return prepared
    backend = default_backend()
    if backend:
        prepared.extend(["--wgpu-backend", backend])
    return prepared


def run(
    command: Sequence[object],
    *,
    stdout: int | None = None,
    stderr: int | None = None,
    cwd: Path = REPO_ROOT,
) -> None:
    subprocess.run(
        [str(arg) for arg in command],
        check=True,
        cwd=cwd,
        stdout=stdout,
        stderr=stderr,
    )


def run_python(script_name: str, *args: object) -> None:
    run([sys.executable, repo_path("scripts", script_name), *args])


def build_viewer() -> None:
    run(["cargo", "build", "--release", "--bin", "gsplat-rerun"], stdout=subprocess.DEVNULL)


def build_offscreen_renderer() -> None:
    run(["cargo", "build", "--release", "--bin", "offscreen_render"], stdout=subprocess.DEVNULL)


def build_brush_offscreen() -> None:
    run(
        [
            "cargo",
            "build",
            "--manifest-path",
            "third_party/brush/Cargo.toml",
            "--locked",
            "--release",
            "-p",
            "brush-app",
            "--bin",
            "brush-offscreen",
        ],
        stdout=subprocess.DEVNULL,
    )


def probe_image_size(path: Path) -> tuple[int, int]:
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        text=True,
        cwd=REPO_ROOT,
    )
    stream = json.loads(probe)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def capture_rerun_view(
    output_png: Path,
    *,
    delay_seconds: int | float,
    screen_spec: str,
    command: Sequence[object],
) -> None:
    run(
        [
            "xvfb-run",
            "-a",
            "-s",
            screen_spec,
            *command,
            "--capture-view-screenshot",
            output_png,
            "--capture-delay-seconds",
            str(delay_seconds),
        ]
    )


def capture_window_smoke(
    output_png: Path,
    *,
    log_path: Path,
    delay_seconds: int | float,
    screen_spec: str,
    video_size: str,
    command: Sequence[object],
) -> None:
    quoted_command = shlex.join(str(arg) for arg in command)
    inline_script = "\n".join(
        [
            "set -euo pipefail",
            f"cd {shlex.quote(str(REPO_ROOT))}",
            f"({quoted_command} > {shlex.quote(str(log_path))} 2>&1) &",
            "app_pid=$!",
            f"sleep {delay_seconds}",
            'if ! kill -0 "$app_pid" 2>/dev/null; then',
            "  echo 'command exited before smoke capture' >&2",
            '  wait "$app_pid" || true',
            "  exit 1",
            "fi",
            (
                "ffmpeg -y -loglevel error -f x11grab "
                f"-video_size {shlex.quote(video_size)} -i \"$DISPLAY\" "
                f"-frames:v 1 {shlex.quote(str(output_png))}"
            ),
            'kill "$app_pid" || true',
            'wait "$app_pid" || true',
        ]
    )
    run(["xvfb-run", "-a", "-s", screen_spec, "bash", "-lc", inline_script])
