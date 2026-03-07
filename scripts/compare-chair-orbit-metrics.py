#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


DEFAULT_OFFSCREEN_CROP = (16, 48, 16, 16)
DEFAULT_LIVE_CROP = (0, 0, 0, 0)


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


def crop_image(image: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = crop
    height, width, _ = image.shape
    return image[top : height - bottom, left : width - right]


def image_metrics(lhs: np.ndarray, rhs: np.ndarray) -> dict[str, float]:
    diff = lhs - rhs
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(abs_diff))
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / rmse)
    return {
        "mae": mae,
        "rmse": rmse,
        "psnr_db": psnr,
        "max_abs_diff": float(np.max(abs_diff)),
    }


def save_diff(path: Path, lhs: np.ndarray, rhs: np.ndarray) -> None:
    boosted = np.clip(np.abs(lhs - rhs) * 4.0, 0.0, 255.0)
    write_rgb_image(path, boosted)


def compare_family(
    output_dir: Path,
    manifest: list[dict[str, object]],
    lhs_prefix: str,
    rhs_prefix: str,
    family_name: str,
    crop: tuple[int, int, int, int],
    linearize_lhs: bool = False,
    linearize_rhs: bool = False,
) -> dict[str, object]:
    frames: list[dict[str, object]] = []
    maes: list[float] = []
    psnrs: list[float] = []

    for entry in manifest:
        frame_index = int(entry["frame_index"])
        frame_name = f"{frame_index:02d}"
        lhs = load_rgb_image(output_dir / f"{lhs_prefix}_{frame_name}.png")
        rhs = load_rgb_image(output_dir / f"{rhs_prefix}_{frame_name}.png")
        if linearize_lhs:
            lhs = srgb_u8_to_linear_u8(lhs)
        if linearize_rhs:
            rhs = srgb_u8_to_linear_u8(rhs)
        cropped_lhs = crop_image(lhs, crop)
        cropped_rhs = crop_image(rhs, crop)
        metrics = image_metrics(cropped_lhs, cropped_rhs)
        save_diff(output_dir / f"{family_name}_{frame_name}_diff.png", lhs, rhs)
        frames.append(
            {
                "frame_index": frame_index,
                "lhs": f"{lhs_prefix}_{frame_name}.png",
                "rhs": f"{rhs_prefix}_{frame_name}.png",
                "cropped": metrics,
            }
        )
        maes.append(metrics["mae"])
        psnrs.append(metrics["psnr_db"])

    worst_index = int(np.argmax(maes))
    best_index = int(np.argmin(maes))
    return {
        "frame_count": len(frames),
        "summary": {
            "mean_mae": float(np.mean(maes)),
            "max_mae": float(np.max(maes)),
            "min_mae": float(np.min(maes)),
            "mean_psnr_db": float(np.mean(psnrs)),
            "min_psnr_db": float(np.min(psnrs)),
            "best_frame_index": frames[best_index]["frame_index"],
            "worst_frame_index": frames[worst_index]["frame_index"],
        },
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["presets"]
    results = {
        "crop_px": {
            "live": {
                "left": DEFAULT_LIVE_CROP[0],
                "top": DEFAULT_LIVE_CROP[1],
                "right": DEFAULT_LIVE_CROP[2],
                "bottom": DEFAULT_LIVE_CROP[3],
            },
            "offscreen": {
                "left": DEFAULT_OFFSCREEN_CROP[0],
                "top": DEFAULT_OFFSCREEN_CROP[1],
                "right": DEFAULT_OFFSCREEN_CROP[2],
                "bottom": DEFAULT_OFFSCREEN_CROP[3],
            },
        },
        "families": {
            "live_rerun_compute_view_vs_brush_offscreen": compare_family(
                args.input_dir,
                manifest,
                "live_rerun_compute_view",
                "live_brush_offscreen",
                "live_rerun_compute_view_vs_brush_offscreen",
                DEFAULT_LIVE_CROP,
                linearize_lhs=True,
            ),
            "offscreen_rerun_vs_brush_offscreen": compare_family(
                args.input_dir,
                manifest,
                "offscreen_rerun",
                "offscreen_brush",
                "offscreen_rerun_vs_brush_offscreen",
                DEFAULT_OFFSCREEN_CROP,
            ),
        },
        "notes": [
            "live_rerun_compute_view_vs_brush_offscreen compares the exact cropped Rerun Spatial3D viewport against Brush offscreen renders across the orbit.",
            "offscreen_rerun_vs_brush_offscreen is the direct renderer-to-renderer fidelity oracle across the same orbit.",
        ],
    }

    output_json = args.output_json or (args.input_dir / "metrics.json")
    output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {output_json}")
    for name, family in results["families"].items():
        summary = family["summary"]
        print(
            f"{name}: mean_mae={summary['mean_mae']:.3f},"
            f" max_mae={summary['max_mae']:.3f},"
            f" mean_psnr={summary['mean_psnr_db']:.3f},"
            f" min_psnr={summary['min_psnr_db']:.3f}"
        )


if __name__ == "__main__":
    main()
