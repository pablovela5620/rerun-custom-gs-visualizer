#!/usr/bin/env python3
"""Log a GraphDECO/Brush-style Gaussian PLY into a Rerun `.rrd` from Python.

This uses the same custom component descriptors as the Rust `GaussianSplats3D` archetype, so the
custom Rust viewer can render the resulting recording without any Rust-side PLY loading.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
from plyfile import PlyData

SH_C0 = 0.2820948

APP_ID = "gsplat-rerun"
PYTHON_RECORDING_ID = "python-chair"
SPLAT_ENTITY_PATH = "world/splats/main"
WORLD_ROOT = "world"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sh_dc_to_rgb(dc_coeffs: np.ndarray) -> np.ndarray:
    raw_rgb = dc_coeffs * SH_C0
    return np.maximum(raw_rgb + 0.5, 0.0)


def normalize_quaternions_xyzw(quats_xyzw: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quats_xyzw, axis=1, keepdims=True)
    identity = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    return np.where(norms > 1e-12, quats_xyzw / np.maximum(norms, 1e-12), identity)


def component_descriptor(component: str, component_type: str) -> rr.ComponentDescriptor:
    return rr.ComponentDescriptor(
        component=component,
        archetype="GaussianSplats3D",
        component_type=component_type,
    )


def load_gaussian_ply(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    ply = PlyData.read(path)
    vertex = ply["vertex"].data
    names = vertex.dtype.names or ()

    centers = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)

    scales = np.exp(
        np.stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], axis=1).astype(
            np.float32
        )
    )

    quats_xyzw = np.stack(
        [vertex["rot_1"], vertex["rot_2"], vertex["rot_3"], vertex["rot_0"]], axis=1
    ).astype(np.float32)
    quats_xyzw = normalize_quaternions_xyzw(quats_xyzw)

    opacities = sigmoid(np.asarray(vertex["opacity"], dtype=np.float32)).astype(np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        dc = np.stack([vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], axis=1).astype(
            np.float32
        )
        colors_rgb = sh_dc_to_rgb(dc)
    elif {"red", "green", "blue"}.issubset(names):
        colors_rgb = (
            np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.float32)
            / 255.0
        )
        dc = None
    else:
        colors_rgb = np.ones((len(vertex), 3), dtype=np.float32)
        dc = None

    rest_names = sorted(
        (
            name
            for name in names
            if name.startswith("f_rest_") and name[len("f_rest_") :].isdigit()
        ),
        key=lambda name: int(name[len("f_rest_") :]),
    )

    sh_tensor = None
    if dc is not None or rest_names:
        extra_coeffs = len(rest_names) // 3
        coeffs_per_channel = extra_coeffs + 1
        sh_tensor = np.zeros((len(vertex), coeffs_per_channel, 3), dtype=np.float32)
        if dc is not None:
            sh_tensor[:, 0, :] = dc

        for coeff_index in range(extra_coeffs):
            sh_tensor[:, coeff_index + 1, 0] = vertex[f"f_rest_{coeff_index}"]
            sh_tensor[:, coeff_index + 1, 1] = vertex[f"f_rest_{extra_coeffs + coeff_index}"]
            sh_tensor[:, coeff_index + 1, 2] = vertex[
                f"f_rest_{extra_coeffs * 2 + coeff_index}"
            ]

    return (
        {
            "centers": centers,
            "quaternions": quats_xyzw,
            "scales": scales,
            "opacities": opacities,
            "colors_rgb": np.clip(colors_rgb, 0.0, 1.0),
        },
        sh_tensor,
    )


def log_gaussian_recording(output_path: Path, ply_path: Path) -> None:
    decoded, sh_tensor = load_gaussian_ply(ply_path)

    # Match the Rust viewer application id so the startup blueprint and custom Spatial3D view
    # apply to this recording when it is loaded back into the native app.
    rr.init(APP_ID, recording_id=PYTHON_RECORDING_ID, spawn=False)
    rr.save(output_path)
    rr.log(WORLD_ROOT, rr.Clear(recursive=True), static=True)

    color_bytes = np.round(decoded["colors_rgb"] * 255.0).astype(np.uint8)

    batches: list[rr.DescribedComponentBatch] = [
        rr.components.Translation3DBatch(decoded["centers"]).described(
            component_descriptor(
                "GaussianSplats3D:centers", "rerun.components.Translation3D"
            )
        ),
        rr.components.RotationQuatBatch(decoded["quaternions"]).described(
            component_descriptor(
                "GaussianSplats3D:quaternions", "rerun.components.RotationQuat"
            )
        ),
        rr.components.Scale3DBatch(decoded["scales"]).described(
            component_descriptor("GaussianSplats3D:scales", "rerun.components.Scale3D")
        ),
        rr.components.OpacityBatch(decoded["opacities"]).described(
            component_descriptor("GaussianSplats3D:opacities", "rerun.components.Opacity")
        ),
        rr.components.ColorBatch(color_bytes).described(
            component_descriptor("GaussianSplats3D:colors", "rerun.components.Color")
        ),
    ]

    if sh_tensor is not None:
        batches.append(
            rr.components.TensorDataBatch(
                [
                    rr.datatypes.TensorData(
                        array=sh_tensor,
                        dim_names=["splat", "coefficient", "channel"],
                    )
                ]
            ).described(
                component_descriptor(
                    "GaussianSplats3D:sh_coefficients", "rerun.components.TensorData"
                )
            )
        )

    rr.log(SPLAT_ENTITY_PATH, batches, static=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Log the chair PLY into a Rerun .rrd using the Python SDK."
    )
    parser.add_argument(
        "--ply",
        type=Path,
        default=Path("examples/brush_chair_30000steps.ply"),
        help="Input Gaussian PLY.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".artifacts/python_rrd/chair_python.rrd"),
        help="Output Rerun recording file.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_gaussian_recording(args.output, args.ply)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
