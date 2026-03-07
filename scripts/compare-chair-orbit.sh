#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run compare-chair-orbit is currently Linux-only because it uses xvfb/X11 capture." >&2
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

capture_live() {
  local name="$1"
  local command="$2"

  xvfb-run -a -s '-screen 0 1600x900x24' bash -lc "
    set -euo pipefail
    cd '$repo_root'
    rm -f '$output_dir/$name.png' '$output_dir/$name.log'
    ($command > '$output_dir/$name.log' 2>&1) &
    app_pid=\$!
    sleep ${GSPLAT_ORBIT_CAPTURE_DELAY_SECONDS:-4}
    ffmpeg -y -loglevel error -f x11grab -video_size 1600x900 -i \"\$DISPLAY\" -frames:v 1 '$output_dir/$name.png'
    kill \"\$app_pid\" || true
    wait \"\$app_pid\" || true
  "
}

for preset_path in "$preset_dir"/orbit_*.json; do
  frame_name="$(basename "$preset_path" .json | cut -d_ -f2)"

  gsplat_prepare_args --ply examples/brush_chair_30000steps.ply --camera-preset "$preset_path"
  rerun_args=("${GSPLAT_ARGS[@]}")

  capture_live \
    "live_rerun_compute_${frame_name}" \
    "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path compute --hide-controls --capture-view-rect-json $output_dir/live_rerun_compute_${frame_name}_view.json"

  python scripts/crop_view_rect.py \
    --input "$output_dir/live_rerun_compute_${frame_name}.png" \
    --view-rect-json "$output_dir/live_rerun_compute_${frame_name}_view.json" \
    --output "$output_dir/live_rerun_compute_view_${frame_name}.png"

  read live_width live_height < <(python - "$output_dir/live_rerun_compute_${frame_name}_view.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
rect = payload["rect_pixels"]
print(rect["width"], rect["height"])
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
