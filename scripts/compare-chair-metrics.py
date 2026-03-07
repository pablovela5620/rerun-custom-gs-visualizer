#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


DEFAULT_CAPTURE_SIZE = (1920, 1080)
DEFAULT_INTERIOR_CROP = (16, 48, 16, 16)
DEFAULT_PAIRS = [
    ("rerun_compute_vs_rerun_cpu", "chair_rerun_compute.png", "chair_rerun_cpu.png"),
    ("rerun_compute_vs_brush", "chair_rerun_compute.png", "chair_brush.png"),
    ("rerun_cpu_vs_brush", "chair_rerun_cpu.png", "chair_brush.png"),
]
DEFAULT_NOTES = [
    "This is a viewer-capture quality gate, not yet a direct offscreen renderer comparison.",
    "The interior crop removes thin window chrome so metrics focus more on the 3D viewport.",
    "The next-quality milestone is a direct offscreen render harness for both Brush and Rerun.",
]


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
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)


def srgb_u8_to_linear_u8(image: np.ndarray) -> np.ndarray:
    normalized = np.clip(image / 255.0, 0.0, 1.0)
    linear = np.where(
        normalized <= 0.04045,
        normalized / 12.92,
        ((normalized + 0.055) / 1.055) ** 2.4,
    )
    return linear * 255.0


def write_rgb_image(path: Path, image: np.ndarray) -> None:
    height, width, _ = image.shape
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-i",
            "-",
            str(path),
        ],
        input=image.astype(np.uint8).tobytes(),
        check=True,
    )


def parse_crop(raw: str) -> tuple[int, int, int, int]:
    try:
        left, top, right, bottom = (int(value) for value in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid crop {raw!r}; expected left,top,right,bottom"
        ) from exc
    if min(left, top, right, bottom) < 0:
        raise argparse.ArgumentTypeError("crop values must be non-negative")
    return left, top, right, bottom


def parse_pair(raw: str) -> tuple[str, str, str]:
    try:
        name, files = raw.split("=", 1)
        lhs_name, rhs_name = files.split(",", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid pair {raw!r}; expected name=lhs.png,rhs.png"
        ) from exc
    if not name:
        raise argparse.ArgumentTypeError("pair name must not be empty")
    return name, lhs_name, rhs_name


def crop_image(image: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = crop
    height, width, _ = image.shape
    return image[top : height - bottom, left : width - right]


def center_crop(image: np.ndarray, width_ratio: float, height_ratio: float) -> np.ndarray:
    height, width, _ = image.shape
    crop_width = int(width * width_ratio)
    crop_height = int(height * height_ratio)
    x0 = max((width - crop_width) // 2, 0)
    y0 = max((height - crop_height) // 2, 0)
    return image[y0 : y0 + crop_height, x0 : x0 + crop_width]


def image_metrics(lhs: np.ndarray, rhs: np.ndarray) -> dict[str, float]:
    diff = lhs - rhs
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / rmse)
    return {
        "mae": mae,
        "rmse": rmse,
        "psnr_db": psnr,
        "max_abs_diff": max_abs,
    }


def save_diff(path: Path, lhs: np.ndarray, rhs: np.ndarray) -> None:
    abs_diff = np.abs(lhs - rhs)
    boosted = np.clip(abs_diff * 4.0, 0.0, 255.0)
    write_rgb_image(path, boosted)


def compare_pair(
    name: str,
    lhs: np.ndarray,
    rhs: np.ndarray,
    output_dir: Path,
    crop: tuple[int, int, int, int],
) -> dict[str, object]:
    full = image_metrics(lhs, rhs)
    cropped_lhs = crop_image(lhs, crop)
    cropped_rhs = crop_image(rhs, crop)
    cropped = image_metrics(cropped_lhs, cropped_rhs)
    center = image_metrics(center_crop(lhs, 0.6, 0.6), center_crop(rhs, 0.6, 0.6))
    diff_name = f"{name}_diff.png"
    save_diff(output_dir / diff_name, lhs, rhs)
    return {
        "diff_image": diff_name,
        "full_frame": full,
        "cropped": cropped,
        "center_crop": center,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".artifacts/render_compare"),
        help="Directory containing PNG outputs to compare",
    )
    parser.add_argument(
        "--pair",
        action="append",
        type=parse_pair,
        default=None,
        help="Comparison pair in the form name=lhs.png,rhs.png",
    )
    parser.add_argument(
        "--crop",
        type=parse_crop,
        default=DEFAULT_INTERIOR_CROP,
        help="Crop used for the secondary metric in left,top,right,bottom pixels",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional explicit metrics output path",
    )
    parser.add_argument(
        "--expected-size",
        default=f"{DEFAULT_CAPTURE_SIZE[0]}x{DEFAULT_CAPTURE_SIZE[1]}",
        help="Expected image size metadata in WIDTHxHEIGHT form",
    )
    parser.add_argument(
        "--note",
        action="append",
        default=[],
        help="Extra note to include in the output JSON",
    )
    parser.add_argument(
        "--linearize-image",
        action="append",
        default=[],
        help="Image filename to linearize from sRGB before comparison",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    pairs = args.pair or DEFAULT_PAIRS
    linearize = set(args.linearize_image)
    images: dict[str, np.ndarray] = {}
    for _, lhs_name, rhs_name in pairs:
        for image_name in (lhs_name, rhs_name):
            if image_name not in images:
                image = load_rgb_image(input_dir / image_name)
                if image_name in linearize:
                    image = srgb_u8_to_linear_u8(image)
                images[image_name] = image

    shapes = {name: image.shape for name, image in images.items()}
    if len(set(shapes.values())) != 1:
        raise SystemExit(f"mismatched image sizes: {shapes}")

    expected_width, expected_height = (
        int(value) for value in args.expected_size.lower().split("x", 1)
    )
    height, width, _ = next(iter(images.values())).shape
    summary = {
        "capture_size": {"width": width, "height": height},
        "expected_capture_size": {
            "width": expected_width,
            "height": expected_height,
        },
        "crop_px": {
            "left": args.crop[0],
            "top": args.crop[1],
            "right": args.crop[2],
            "bottom": args.crop[3],
        },
        "pairs": {
            name: compare_pair(name, images[lhs_name], images[rhs_name], input_dir, args.crop)
            for name, lhs_name, rhs_name in pairs
        },
        "notes": (args.note or DEFAULT_NOTES)
        + (
            [f"These images were linearized from sRGB before comparison: {sorted(linearize)}"]
            if linearize
            else []
        ),
    }

    metrics_path = args.output_json or (input_dir / "metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {metrics_path}")
    for name, pair_metrics in summary["pairs"].items():
        cropped = pair_metrics["cropped"]
        print(
            f"{name}: cropped_mae={cropped['mae']:.3f},"
            f" cropped_psnr={cropped['psnr_db']:.3f}"
        )


if __name__ == "__main__":
    main()
