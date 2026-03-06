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
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush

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
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path cpu"

capture \
  "chair_rerun_compute" \
  "target/release/gsplat-rerun ${rerun_args[*]} --renderer-path compute"

capture \
  "chair_brush" \
  "cargo run --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush -- --with-viewer --camera-preset camera_presets/chair_example.json examples/brush_chair_30000steps.ply"

printf 'Wrote %s\n' "$output_dir"
