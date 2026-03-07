#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"
gsplat_cd_repo_root
gsplat_require_linux_xvfb "compare-chair-orbit"

output_dir=".artifacts/render_compare_orbit"
preset_dir="$output_dir/presets"
mkdir -p "$output_dir"

python scripts/generate_orbit_presets.py \
  --base-preset camera_presets/chair_example.json \
  --output-dir "$preset_dir" \
  --frames "${GSPLAT_ORBIT_FRAMES:-20}"

gsplat_build_viewer
gsplat_build_offscreen_renderer
gsplat_build_brush_offscreen

for preset_path in "$preset_dir"/orbit_*.json; do
  frame_name="$(basename "$preset_path" .json | cut -d_ -f2)"

  gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset "$preset_path"
  rerun_args=("${GSPLAT_ARGS[@]}")

  gsplat_capture_rerun_view \
    "$output_dir/live_rerun_compute_view_${frame_name}.png" \
    "${GSPLAT_ORBIT_CAPTURE_DELAY_SECONDS:-4}" \
    "-screen 0 1600x900x24" \
    target/release/gsplat-rerun \
    "${rerun_args[@]}" \
    --renderer-path compute \
    --hide-controls

  read -r live_width live_height < <(
    gsplat_probe_image_size "$output_dir/live_rerun_compute_view_${frame_name}.png"
  )

  third_party/brush/target/release/brush-offscreen \
    --ply examples/brush_chair_30000steps.ply \
    --camera-preset "$preset_path" \
    --output "$output_dir/live_brush_offscreen_${frame_name}.png" \
    --width "$live_width" \
    --height "$live_height"

  target/release/offscreen_render \
    --ply examples/brush_chair_30000steps.ply \
    --camera-preset "$preset_path" \
    --output "$output_dir/offscreen_rerun_${frame_name}.png" \
    --width 960 \
    --height 540

  third_party/brush/target/release/brush-offscreen \
    --ply examples/brush_chair_30000steps.ply \
    --camera-preset "$preset_path" \
    --output "$output_dir/offscreen_brush_${frame_name}.png" \
    --width 960 \
    --height 540
done

python scripts/compare-chair-orbit-metrics.py \
  --input-dir "$output_dir" \
  --manifest "$preset_dir/manifest.json"

printf 'Wrote %s\n' "$output_dir"
