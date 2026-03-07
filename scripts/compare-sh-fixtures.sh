#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

output_dir=".artifacts/render_compare_sh"
fixtures_dir="$output_dir/fixtures"
mkdir -p "$output_dir"

python scripts/generate_sh_fixtures.py --output-dir "$fixtures_dir"

cargo build --release --bin offscreen_render
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen

run_case() {
  local case_name="$1"
  local ply_name="$2"
  local camera_name="$3"

  target/release/offscreen_render \
    --ply "$fixtures_dir/$ply_name" \
    --camera-preset "$fixtures_dir/$camera_name" \
    --output "$output_dir/${case_name}_rerun.png" \
    --width 256 \
    --height 256

  cargo run --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen -- \
    --ply "$fixtures_dir/$ply_name" \
    --camera-preset "$fixtures_dir/$camera_name" \
    --output "$output_dir/${case_name}_brush.png" \
    --width 256 \
    --height 256
}

run_case dc_only_center dc_only.ply camera_center.json
run_case degree1_pos_x degree1_x_lobe.ply camera_pos_x.json
run_case degree1_neg_x degree1_x_lobe.ply camera_neg_x.json
run_case degree2_mixed_center degree2_mixed.ply camera_center.json

python scripts/compare-chair-metrics.py \
  --input-dir "$output_dir" \
  --pair sh_dc_only_center=dc_only_center_rerun.png,dc_only_center_brush.png \
  --pair sh_degree1_pos_x=degree1_pos_x_rerun.png,degree1_pos_x_brush.png \
  --pair sh_degree1_neg_x=degree1_neg_x_rerun.png,degree1_neg_x_brush.png \
  --pair sh_degree2_mixed_center=degree2_mixed_center_rerun.png,degree2_mixed_center_brush.png \
  --crop 0,0,0,0 \
  --expected-size 256x256 \
  --output-json "$output_dir/metrics.json" \
  --note "Synthetic SH-only offscreen fixtures rendered through both Rerun and Brush." \
  --note "These cases isolate SH/DC decode and evaluation from the live viewer path."

printf 'Wrote %s\n' "$output_dir"
