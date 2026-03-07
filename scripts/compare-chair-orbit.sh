#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run compare-chair-orbit is currently Linux-only because it launches the native viewer under xvfb." >&2
  exit 2
fi

source scripts/gsplat-common.sh

output_dir=".artifacts/render_compare_orbit"
preset_dir="$output_dir/presets"
mkdir -p "$output_dir"

python scripts/generate_orbit_presets.py \
  --base-preset camera_presets/chair_example.json \
  --output-dir "$preset_dir" \
  --frames "${GSPLAT_ORBIT_FRAMES:-20}"

cargo build --release
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen

capture_live_view() {
  local output_png="$1"
  shift

  xvfb-run -a -s '-screen 0 1600x900x24' bash -lc "
    set -euo pipefail
    cd '$repo_root'
    rm -f '$output_png'
    $* --capture-view-screenshot '$output_png' --capture-delay-seconds ${GSPLAT_ORBIT_CAPTURE_DELAY_SECONDS:-4}
  "
}

for preset_path in "$preset_dir"/orbit_*.json; do
  frame_name="$(basename "$preset_path" .json | cut -d_ -f2)"

  gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset "$preset_path"
  rerun_args=("${GSPLAT_ARGS[@]}")

  capture_live_view \
    "$output_dir/live_rerun_compute_view_${frame_name}.png" \
    "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path compute --hide-controls"

  read live_width live_height < <(python - "$output_dir/live_rerun_compute_view_${frame_name}.png" <<'PY'
import json, subprocess, sys
probe = subprocess.check_output([
    'ffprobe', '-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height', '-of', 'json', sys.argv[1]
], text=True)
stream = json.loads(probe)['streams'][0]
print(stream['width'], stream['height'])
PY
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
