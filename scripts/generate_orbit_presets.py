#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return vec / norm


def rotate_around_axis(vec: np.ndarray, axis: np.ndarray, angle_radians: float) -> np.ndarray:
    axis = normalize(axis)
    cos_theta = math.cos(angle_radians)
    sin_theta = math.sin(angle_radians)
    return (
        vec * cos_theta
        + np.cross(axis, vec) * sin_theta
        + axis * np.dot(axis, vec) * (1.0 - cos_theta)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-preset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()

    preset = json.loads(args.base_preset.read_text(encoding="utf-8"))
    position = np.asarray(preset["position"], dtype=np.float32)
    look_target = np.asarray(preset["look_target"], dtype=np.float32)
    up = normalize(np.asarray(preset["up"], dtype=np.float32))
    orbit_offset = position - look_target

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "base_preset": str(args.base_preset),
        "frames": args.frames,
        "presets": [],
    }

    for frame_index in range(args.frames):
        angle = 2.0 * math.pi * frame_index / args.frames
        rotated_offset = rotate_around_axis(orbit_offset, up, angle)
        orbit_preset = {
            "position": (look_target + rotated_offset).tolist(),
            "look_target": look_target.tolist(),
            "up": up.tolist(),
            "fov_y_degrees": preset["fov_y_degrees"],
        }
        preset_path = args.output_dir / f"orbit_{frame_index:02d}.json"
        preset_path.write_text(json.dumps(orbit_preset, indent=2) + "\n", encoding="utf-8")
        manifest["presets"].append(
            {
                "frame_index": frame_index,
                "path": str(preset_path),
            }
        )

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {args.frames} presets to {args.output_dir}")


if __name__ == "__main__":
    main()
