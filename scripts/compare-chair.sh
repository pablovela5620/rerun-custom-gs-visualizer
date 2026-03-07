#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"
gsplat_cd_repo_root
gsplat_require_linux_xvfb "compare-chair"

gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset camera_presets/chair_example.json
rerun_args=("${GSPLAT_ARGS[@]}")

output_dir=".artifacts/render_compare"
mkdir -p "$output_dir"

gsplat_build_viewer
gsplat_build_brush_offscreen

rm -f "$output_dir/chair_rerun_cpu_view.png" "$output_dir/chair_rerun_compute_view.png"

gsplat_capture_rerun_view \
  "$output_dir/chair_rerun_cpu_view.png" \
  4 \
  "-screen 0 1920x1080x24" \
  target/release/gsplat-rerun \
  "${rerun_args[@]}" \
  --renderer-path cpu \
  --hide-controls

gsplat_capture_rerun_view \
  "$output_dir/chair_rerun_compute_view.png" \
  4 \
  "-screen 0 1920x1080x24" \
  target/release/gsplat-rerun \
  "${rerun_args[@]}" \
  --renderer-path compute \
  --hide-controls

read -r brush_width brush_height < <(gsplat_probe_image_size "$output_dir/chair_rerun_compute_view.png")

third_party/brush/target/release/brush-offscreen \
  --ply examples/brush_chair_30000steps.ply \
  --camera-preset camera_presets/chair_example.json \
  --output "$output_dir/chair_brush_offscreen.png" \
  --width "$brush_width" \
  --height "$brush_height"

python scripts/compare-chair-metrics.py \
  --input-dir "$output_dir" \
  --pair rerun_compute_view_vs_rerun_cpu_view=chair_rerun_compute_view.png,chair_rerun_cpu_view.png \
  --pair rerun_compute_view_vs_brush_offscreen=chair_rerun_compute_view.png,chair_brush_offscreen.png \
  --pair rerun_cpu_view_vs_brush_offscreen=chair_rerun_cpu_view.png,chair_brush_offscreen.png \
  --linearize-image chair_rerun_compute_view.png \
  --linearize-image chair_rerun_cpu_view.png \
  --crop 0,0,0,0 \
  --note "This live-view gate uses Rerun's direct per-view screenshot path rather than X11 window capture." \
  --note "Brush remains the renderer oracle via its offscreen renderer." \
  --note "Rerun view screenshots are linearized before comparison because the saved PNGs are display-encoded."

printf 'Wrote %s\n' "$output_dir"
