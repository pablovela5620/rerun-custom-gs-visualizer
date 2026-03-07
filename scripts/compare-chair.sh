#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run compare-chair is currently Linux-only because it uses xvfb/X11 capture." >&2
  exit 2
fi

source scripts/gsplat-common.sh
gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset camera_presets/chair_example.json
rerun_args=("${GSPLAT_ARGS[@]}")

output_dir=".artifacts/render_compare"
mkdir -p "$output_dir"

cargo build --release
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen

capture() {
  local name="$1"
  local command="$2"

  xvfb-run -a -s '-screen 0 1920x1080x24' bash -lc "
    set -euo pipefail
    cd '$repo_root'
    rm -f '$output_dir/$name.png' '$output_dir/$name.log'
    ($command > '$output_dir/$name.log' 2>&1) &
    app_pid=\$!
    sleep 8
    ffmpeg -y -loglevel error -f x11grab -video_size 1920x1080 -i \"\$DISPLAY\" -frames:v 1 '$output_dir/$name.png'
    kill \"\$app_pid\" || true
    wait \"\$app_pid\" || true
  "
}

capture \
  "chair_rerun_cpu" \
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path cpu --hide-controls --capture-view-rect-json $output_dir/chair_rerun_cpu_view.json"

capture \
  "chair_rerun_compute" \
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path compute --hide-controls --capture-view-rect-json $output_dir/chair_rerun_compute_view.json"

python scripts/crop_view_rect.py \
  --input "$output_dir/chair_rerun_cpu.png" \
  --view-rect-json "$output_dir/chair_rerun_cpu_view.json" \
  --output "$output_dir/chair_rerun_cpu_view.png"

python scripts/crop_view_rect.py \
  --input "$output_dir/chair_rerun_compute.png" \
  --view-rect-json "$output_dir/chair_rerun_compute_view.json" \
  --output "$output_dir/chair_rerun_compute_view.png"

read brush_width brush_height < <(python - "$output_dir/chair_rerun_compute_view.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
rect = payload["rect_pixels"]
print(rect["width"], rect["height"])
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
  --crop 0,0,0,0 \
  --note "This live-view gate crops the exact Rerun Spatial3D viewport before comparing." \
  --note "Brush remains the renderer oracle via its offscreen renderer, not its live UI chrome."

printf 'Wrote %s\n' "$output_dir"
