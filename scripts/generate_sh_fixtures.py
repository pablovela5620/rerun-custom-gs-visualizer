#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SH_C0 = 0.2820947917738781


def rgb_to_sh(rgb: tuple[float, float, float]) -> list[float]:
    return [(channel - 0.5) / SH_C0 for channel in rgb]


def write_camera(path: Path, position: tuple[float, float, float], look_target: tuple[float, float, float]) -> None:
    payload = {
        "position": list(position),
        "look_target": list(look_target),
        "up": [0.0, 1.0, 0.0],
        "fov_y_degrees": 55.0,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def coeffs_to_row(
    coeffs_per_channel: int,
    coefficients: list[float],
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    log_scales: tuple[float, float, float] = (-2.0, -2.0, -2.0),
    opacity_logit: float = 4.0,
) -> tuple[list[str], list[str]]:
    assert len(coefficients) == coeffs_per_channel * 3

    properties = [
        "property float x",
        "property float y",
        "property float z",
        "property float scale_0",
        "property float scale_1",
        "property float scale_2",
        "property float opacity",
        "property float rot_0",
        "property float rot_1",
        "property float rot_2",
        "property float rot_3",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]

    row = [
        f"{position[0]:.8f}",
        f"{position[1]:.8f}",
        f"{position[2]:.8f}",
        f"{log_scales[0]:.8f}",
        f"{log_scales[1]:.8f}",
        f"{log_scales[2]:.8f}",
        f"{opacity_logit:.8f}",
        "1.00000000",
        "0.00000000",
        "0.00000000",
        "0.00000000",
        f"{coefficients[0]:.8f}",
        f"{coefficients[1]:.8f}",
        f"{coefficients[2]:.8f}",
    ]

    extra_coeffs = coeffs_per_channel - 1
    if extra_coeffs > 0:
        for index in range(extra_coeffs * 3):
            properties.append(f"property float f_rest_{index}")

        coeff_triplets = [
            coefficients[3 + basis_index * 3 : 3 + (basis_index + 1) * 3]
            for basis_index in range(extra_coeffs)
        ]
        reds = [triplet[0] for triplet in coeff_triplets]
        greens = [triplet[1] for triplet in coeff_triplets]
        blues = [triplet[2] for triplet in coeff_triplets]
        for value in reds + greens + blues:
            row.append(f"{value:.8f}")

    return properties, row


def write_ply(path: Path, properties: list[str], row: list[str]) -> None:
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            "element vertex 1",
            *properties,
            "end_header",
        ]
    )
    path.write_text(f"{header}\n{' '.join(row)}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    write_camera(output_dir / "camera_center.json", (0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
    write_camera(output_dir / "camera_pos_x.json", (2.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    write_camera(output_dir / "camera_neg_x.json", (-2.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    dc_only = rgb_to_sh((0.92, 0.38, 0.18))
    properties, row = coeffs_to_row(1, dc_only)
    write_ply(output_dir / "dc_only.ply", properties, row)

    degree1 = rgb_to_sh((0.50, 0.50, 0.50)) + [
        0.00,
        0.00,
        0.00,  # basis 1
        0.00,
        0.00,
        0.00,  # basis 2
        0.75,
        -0.15,
        0.25,  # basis 3
    ]
    properties, row = coeffs_to_row(4, degree1)
    write_ply(output_dir / "degree1_x_lobe.ply", properties, row)

    degree2 = rgb_to_sh((0.56, 0.44, 0.61))
    for basis_index in range(1, 9):
        degree2.extend(
            [
                math.sin(basis_index * 0.41) * 0.22,
                math.cos(basis_index * 0.29) * 0.18,
                math.sin(basis_index * 0.17) * math.cos(basis_index * 0.37) * 0.24,
            ]
        )
    properties, row = coeffs_to_row(9, degree2)
    write_ply(output_dir / "degree2_mixed.ply", properties, row)

    manifest = {
        "cases": [
            {
                "name": "dc_only_center",
                "ply": "dc_only.ply",
                "camera": "camera_center.json",
            },
            {
                "name": "degree1_pos_x",
                "ply": "degree1_x_lobe.ply",
                "camera": "camera_pos_x.json",
            },
            {
                "name": "degree1_neg_x",
                "ply": "degree1_x_lobe.ply",
                "camera": "camera_neg_x.json",
            },
            {
                "name": "degree2_mixed_center",
                "ply": "degree2_mixed.ply",
                "camera": "camera_center.json",
            },
        ]
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
