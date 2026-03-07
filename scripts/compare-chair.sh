#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run compare-chair is currently Linux-only because it launches the native viewer under xvfb." >&2
  exit 2
fi

source scripts/gsplat-common.sh
gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset camera_presets/chair_example.json
rerun_args=("${GSPLAT_ARGS[@]}")

output_dir=".artifacts/render_compare"
mkdir -p "$output_dir"

cargo build --release
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen

capture_view() {
  local output_png="$1"
  shift

  xvfb-run -a -s '-screen 0 1920x1080x24' bash -lc "
    set -euo pipefail
    cd '$repo_root'
    rm -f '$output_png'
    $* --capture-view-screenshot '$output_png' --capture-delay-seconds 4
  "
}

capture_view \
  "$output_dir/chair_rerun_cpu_view.png" \
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path cpu --hide-controls"

capture_view \
  "$output_dir/chair_rerun_compute_view.png" \
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path compute --hide-controls"

read brush_width brush_height < <(python - "$output_dir/chair_rerun_compute_view.png" <<'PY'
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
