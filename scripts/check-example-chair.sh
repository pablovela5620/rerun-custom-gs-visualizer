#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"
gsplat_cd_repo_root
gsplat_require_linux_xvfb "check-example-chair"

output_dir=".artifacts/example_smoke"
mkdir -p "$output_dir"
rm -f "$output_dir/example_chair.png" "$output_dir/example_chair.log" "$output_dir/example_chair.json"

gsplat_capture_window_smoke \
  "$output_dir/example_chair.png" \
  "$output_dir/example_chair.log" \
  "${GSPLAT_SMOKE_CAPTURE_DELAY_SECONDS:-8}" \
  "-screen 0 1600x900x24" \
  "1600x900" \
  pixi run example-chair

python scripts/check-example-chair.py \
  --image "$output_dir/example_chair.png" \
  --output-json "$output_dir/example_chair.json"

printf 'Wrote %s\n' "$output_dir"
