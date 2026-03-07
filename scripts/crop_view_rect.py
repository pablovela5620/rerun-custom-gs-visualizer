#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--view-rect-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.view_rect_json.read_text(encoding="utf-8"))
    rect = payload["rect_pixels"]
    width = int(rect["width"])
    height = int(rect["height"])
    x = int(rect["x"])
    y = int(rect["y"])

    if width <= 0 or height <= 0:
        raise SystemExit(f"invalid crop size in {args.view_rect_json}: {width}x{height}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(args.input),
            "-vf",
            f"crop={width}:{height}:{x}:{y}",
            str(args.output),
        ],
        check=True,
    )

    print(
        f"Cropped {args.input} -> {args.output} using {width}x{height}+{x}+{y}"
    )


if __name__ == "__main__":
    main()
