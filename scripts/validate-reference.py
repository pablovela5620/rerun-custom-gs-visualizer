#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_MIN_OBSERVED_FPS = 75.0
DEFAULT_MIN_OFFSCREEN_PSNR = 35.0
DEFAULT_MAX_OFFSCREEN_MAE = 1.0
DEFAULT_MIN_SH_FIXTURE_PSNR = 35.0
DEFAULT_MAX_SH_FIXTURE_MAE = 1.0
DEFAULT_MIN_SMOKE_MEAN_LUMA = 0.03
DEFAULT_MAX_LIVE_SINGLE_MAE = 3.0
DEFAULT_MIN_ORBIT_OFFSCREEN_MEAN_PSNR = 35.0
DEFAULT_MAX_ORBIT_OFFSCREEN_MAX_MAE = 1.0
DEFAULT_MAX_ORBIT_LIVE_MEAN_MAE = 2.5
DEFAULT_MAX_ORBIT_LIVE_MAX_MAE = 3.0


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bench-json",
        type=Path,
        default=Path(".artifacts/bench/chair_reference.json"),
    )
    parser.add_argument(
        "--offscreen-json",
        type=Path,
        default=Path(".artifacts/render_compare_offscreen/metrics.json"),
    )
    parser.add_argument(
        "--sh-json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--live-json",
        type=Path,
        default=Path(".artifacts/render_compare/metrics.json"),
    )
    parser.add_argument(
        "--smoke-json",
        type=Path,
        default=Path(".artifacts/example_smoke/example_chair.json"),
    )
    parser.add_argument(
        "--orbit-json",
        type=Path,
        default=None,
    )
    parser.add_argument("--min-observed-fps", type=float, default=DEFAULT_MIN_OBSERVED_FPS)
    parser.add_argument("--min-offscreen-psnr", type=float, default=DEFAULT_MIN_OFFSCREEN_PSNR)
    parser.add_argument("--max-offscreen-mae", type=float, default=DEFAULT_MAX_OFFSCREEN_MAE)
    parser.add_argument(
        "--min-sh-fixture-psnr",
        type=float,
        default=DEFAULT_MIN_SH_FIXTURE_PSNR,
    )
    parser.add_argument(
        "--max-sh-fixture-mae",
        type=float,
        default=DEFAULT_MAX_SH_FIXTURE_MAE,
    )
    parser.add_argument("--min-smoke-mean-luma", type=float, default=DEFAULT_MIN_SMOKE_MEAN_LUMA)
    parser.add_argument("--max-live-single-mae", type=float, default=DEFAULT_MAX_LIVE_SINGLE_MAE)
    parser.add_argument(
        "--min-orbit-offscreen-mean-psnr",
        type=float,
        default=DEFAULT_MIN_ORBIT_OFFSCREEN_MEAN_PSNR,
    )
    parser.add_argument(
        "--max-orbit-offscreen-max-mae",
        type=float,
        default=DEFAULT_MAX_ORBIT_OFFSCREEN_MAX_MAE,
    )
    parser.add_argument(
        "--max-orbit-live-mean-mae",
        type=float,
        default=DEFAULT_MAX_ORBIT_LIVE_MEAN_MAE,
    )
    parser.add_argument(
        "--max-orbit-live-max-mae",
        type=float,
        default=DEFAULT_MAX_ORBIT_LIVE_MAX_MAE,
    )
    args = parser.parse_args()

    bench = load_json(args.bench_json)
    offscreen = load_json(args.offscreen_json)
    sh_metrics = load_json(args.sh_json) if args.sh_json is not None else None
    live = load_json(args.live_json)
    smoke = load_json(args.smoke_json)

    observed_fps = float(bench["observed_fps"])
    renderer_path = str(bench["renderer_path"])
    offscreen_pair = offscreen["pairs"]["rerun_offscreen_vs_brush_offscreen"]["cropped"]
    offscreen_psnr = float(offscreen_pair["psnr_db"])
    offscreen_mae = float(offscreen_pair["mae"])
    live_pair = live["pairs"]["rerun_compute_view_vs_brush_offscreen"]["cropped"]
    live_single_mae = float(live_pair["mae"])
    smoke_mean_luma = float(smoke["mean_luma"])
    smoke_passed = bool(smoke["passed"])
    orbit_live_mean_mae = None
    orbit_live_max_mae = None
    orbit_mean_psnr = None
    orbit_max_mae = None
    sh_fixture_summary = None

    if args.orbit_json is not None:
        orbit = load_json(args.orbit_json)
        orbit_summary = orbit["families"]["offscreen_rerun_vs_brush_offscreen"]["summary"]
        orbit_live_summary = orbit["families"]["live_rerun_compute_view_vs_brush_offscreen"]["summary"]
        orbit_live_mean_mae = float(orbit_live_summary["mean_mae"])
        orbit_live_max_mae = float(orbit_live_summary["max_mae"])
        orbit_mean_psnr = float(orbit_summary["mean_psnr_db"])
        orbit_max_mae = float(orbit_summary["max_mae"])

    if sh_metrics is not None:
        sh_fixture_summary = []
        for name, pair in sh_metrics["pairs"].items():
            full = pair["full_frame"]
            sh_fixture_summary.append(
                (
                    name,
                    float(full["psnr_db"]),
                    float(full["mae"]),
                )
            )

    failures: list[str] = []
    if not smoke_passed:
        failures.append("example-chair smoke capture failed")
    if smoke_mean_luma < args.min_smoke_mean_luma:
        failures.append(
            f"example-chair mean_luma {smoke_mean_luma:.4f} < required {args.min_smoke_mean_luma:.4f}"
        )
    if renderer_path != "compute":
        failures.append(f"expected compute renderer path, got {renderer_path}")
    if observed_fps < args.min_observed_fps:
        failures.append(
            f"observed_fps {observed_fps:.2f} < required {args.min_observed_fps:.2f}"
        )
    if offscreen_psnr < args.min_offscreen_psnr:
        failures.append(
            f"offscreen_psnr {offscreen_psnr:.3f} < required {args.min_offscreen_psnr:.3f}"
        )
    if offscreen_mae > args.max_offscreen_mae:
        failures.append(
            f"offscreen_mae {offscreen_mae:.3f} > allowed {args.max_offscreen_mae:.3f}"
        )
    if sh_fixture_summary is not None:
        for name, psnr, mae in sh_fixture_summary:
            if psnr < args.min_sh_fixture_psnr:
                failures.append(
                    f"{name}_psnr {psnr:.3f} < required {args.min_sh_fixture_psnr:.3f}"
                )
            if mae > args.max_sh_fixture_mae:
                failures.append(
                    f"{name}_mae {mae:.3f} > allowed {args.max_sh_fixture_mae:.3f}"
                )
    if live_single_mae > args.max_live_single_mae:
        failures.append(
            f"live_single_mae {live_single_mae:.3f} > allowed {args.max_live_single_mae:.3f}"
        )
    if orbit_mean_psnr is not None and orbit_mean_psnr < args.min_orbit_offscreen_mean_psnr:
        failures.append(
            f"orbit_offscreen_mean_psnr {orbit_mean_psnr:.3f} < required {args.min_orbit_offscreen_mean_psnr:.3f}"
        )
    if orbit_max_mae is not None and orbit_max_mae > args.max_orbit_offscreen_max_mae:
        failures.append(
            f"orbit_offscreen_max_mae {orbit_max_mae:.3f} > allowed {args.max_orbit_offscreen_max_mae:.3f}"
        )
    if orbit_live_mean_mae is not None and orbit_live_mean_mae > args.max_orbit_live_mean_mae:
        failures.append(
            f"orbit_live_mean_mae {orbit_live_mean_mae:.3f} > allowed {args.max_orbit_live_mean_mae:.3f}"
        )
    if orbit_live_max_mae is not None and orbit_live_max_mae > args.max_orbit_live_max_mae:
        failures.append(
            f"orbit_live_max_mae {orbit_live_max_mae:.3f} > allowed {args.max_orbit_live_max_mae:.3f}"
        )

    summary = (
        "Reference validation:"
        f" smoke_mean_luma={smoke_mean_luma:.4f},"
        f" renderer_path={renderer_path},"
        f" observed_fps={observed_fps:.2f},"
        f" offscreen_psnr={offscreen_psnr:.3f},"
        f" offscreen_mae={offscreen_mae:.3f},"
        f" live_single_mae={live_single_mae:.3f}"
    )
    if sh_fixture_summary:
        sh_summary = ", ".join(
            f"{name}:psnr={psnr:.3f}/mae={mae:.3f}"
            for name, psnr, mae in sh_fixture_summary
        )
        summary += f", sh_fixtures=[{sh_summary}]"
    if (
        orbit_mean_psnr is not None
        and orbit_max_mae is not None
        and orbit_live_mean_mae is not None
        and orbit_live_max_mae is not None
    ):
        summary += (
            f", orbit_offscreen_mean_psnr={orbit_mean_psnr:.3f},"
            f" orbit_offscreen_max_mae={orbit_max_mae:.3f},"
            f" orbit_live_mean_mae={orbit_live_mean_mae:.3f},"
            f" orbit_live_max_mae={orbit_live_max_mae:.3f}"
        )
    print(summary)

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)

    print("PASS: reference FPS and quality thresholds satisfied")


if __name__ == "__main__":
    main()
