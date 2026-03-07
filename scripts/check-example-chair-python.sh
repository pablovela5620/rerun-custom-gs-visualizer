#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"
gsplat_cd_repo_root
gsplat_require_linux_xvfb "check-example-chair-python"

output_dir=".artifacts/example_smoke_python"
mkdir -p "$output_dir"
rm -f "$output_dir/example_chair_python.png" "$output_dir/example_chair_python.log" "$output_dir/example_chair_python.json"

pixi run generate-chair-python-rrd >/dev/null
gsplat_build_viewer

gsplat_capture_rerun_view \
  "$output_dir/example_chair_python.png" \
  "${GSPLAT_SMOKE_CAPTURE_DELAY_SECONDS:-6}" \
  "-screen 0 1600x900x24" \
  target/release/gsplat-rerun \
  --rrd .artifacts/python_rrd/chair_python.rrd \
  --camera-preset camera_presets/chair_example.json \
  --wgpu-backend vulkan \
  >"$output_dir/example_chair_python.log" 2>&1

python scripts/check-example-chair.py \
  --image "$output_dir/example_chair_python.png" \
  --output-json "$output_dir/example_chair_python.json"

printf 'Wrote %s\n' "$output_dir"
