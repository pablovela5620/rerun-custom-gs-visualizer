#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

output_dir=".artifacts/render_compare_offscreen"
mkdir -p "$output_dir"

cargo build --release --bin offscreen_render
cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen

target/release/offscreen_render \
  --ply examples/brush_chair_30000steps.ply \
  --camera-preset camera_presets/chair_example.json \
  --output "$output_dir/chair_rerun_offscreen.png" \
  --width 960 \
  --height 540

cargo run --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen -- \
  --ply examples/brush_chair_30000steps.ply \
  --camera-preset camera_presets/chair_example.json \
  --output "$output_dir/chair_brush_offscreen.png" \
  --width 960 \
  --height 540

python scripts/compare-chair-metrics.py \
  --input-dir "$output_dir" \
  --pair rerun_offscreen_vs_brush_offscreen=chair_rerun_offscreen.png,chair_brush_offscreen.png \
  --crop 0,0,0,0 \
  --expected-size 960x540 \
  --output-json "$output_dir/metrics.json" \
  --note "This is a direct offscreen renderer comparison with shared camera preset and resolution." \
  --note "The Rerun side currently uses the repo's CPU reference math path rather than the live viewer swapchain output." \
  --note "Use this as the primary visual parity gate while porting more of the Brush renderer pipeline."

printf 'Wrote %s\n' "$output_dir"
