#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


DEFAULT_MIN_MEAN_LUMA = 0.03
DEFAULT_MIN_BRIGHT_FRACTION = 0.05
DEFAULT_MIN_P99_LUMA = 0.15


def load_rgb_image(path: Path) -> np.ndarray:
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
    )
    stream = json.loads(probe)["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--min-mean-luma", type=float, default=DEFAULT_MIN_MEAN_LUMA)
    parser.add_argument(
        "--min-bright-fraction", type=float, default=DEFAULT_MIN_BRIGHT_FRACTION
    )
    parser.add_argument("--min-p99-luma", type=float, default=DEFAULT_MIN_P99_LUMA)
    args = parser.parse_args()

    image = load_rgb_image(args.image)
    luma = 0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]

    mean_luma = float(np.mean(luma))
    p99_luma = float(np.quantile(luma, 0.99))
    bright_fraction_0_05 = float(np.mean(luma > 0.05))
    bright_fraction_0_10 = float(np.mean(luma > 0.10))
    bright_fraction_0_20 = float(np.mean(luma > 0.20))

    passed = (
        mean_luma >= args.min_mean_luma
        and bright_fraction_0_05 >= args.min_bright_fraction
        and p99_luma >= args.min_p99_luma
    )

    report = {
        "image": str(args.image),
        "mean_luma": mean_luma,
        "p99_luma": p99_luma,
        "bright_fraction_0_05": bright_fraction_0_05,
        "bright_fraction_0_10": bright_fraction_0_10,
        "bright_fraction_0_20": bright_fraction_0_20,
        "thresholds": {
            "min_mean_luma": args.min_mean_luma,
            "min_bright_fraction": args.min_bright_fraction,
            "min_p99_luma": args.min_p99_luma,
        },
        "passed": passed,
    }
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        "Example-chair smoke:"
        f" mean_luma={mean_luma:.4f},"
        f" p99_luma={p99_luma:.4f},"
        f" bright_fraction_0_05={bright_fraction_0_05:.4f}"
    )
    if not passed:
        raise SystemExit("captured example-chair frame looks blank or black")


if __name__ == "__main__":
    main()
