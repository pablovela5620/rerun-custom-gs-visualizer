#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run check-example-chair-python is currently Linux-only because it uses xvfb/X11 capture." >&2
  exit 2
fi

output_dir=".artifacts/example_smoke_python"
mkdir -p "$output_dir"
rm -f "$output_dir/example_chair_python.png" "$output_dir/example_chair_python.log" "$output_dir/example_chair_python.json"

pixi run generate-chair-python-rrd >/dev/null
cargo build --release --bin gsplat-rerun >/dev/null

xvfb-run -a -s '-screen 0 1600x900x24' bash -lc "
  set -euo pipefail
  cd '$repo_root'
  target/release/gsplat-rerun \
      --rrd .artifacts/python_rrd/chair_python.rrd \
      --camera-preset camera_presets/chair_example.json \
      --wgpu-backend vulkan \
      --capture-view-screenshot '$output_dir/example_chair_python.png' \
      --capture-delay-seconds ${GSPLAT_SMOKE_CAPTURE_DELAY_SECONDS:-6} \
      > '$output_dir/example_chair_python.log' 2>&1
"

python scripts/check-example-chair.py \
  --image "$output_dir/example_chair_python.png" \
  --output-json "$output_dir/example_chair_python.json"

printf 'Wrote %s\n' "$output_dir"
