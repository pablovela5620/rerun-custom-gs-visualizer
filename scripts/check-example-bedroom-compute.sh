#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"
gsplat_cd_repo_root
gsplat_require_linux_xvfb "check-example-bedroom-compute"

output_dir=".artifacts/bedroom_compute_smoke"
mkdir -p "$output_dir"
rm -f \
  "$output_dir/bedroom_cpu.png" \
  "$output_dir/bedroom_compute.png" \
  "$output_dir/metrics.json" \
  "$output_dir/bedroom_compute_vs_cpu_diff.png"

gsplat_build_viewer

gsplat_capture_rerun_view \
  "$output_dir/bedroom_cpu.png" \
  4 \
  "-screen 0 1600x900x24" \
  timeout 14s \
  target/release/gsplat-rerun \
  --ply .artifacts/hf_assets/splat-bedroom.ply \
  --renderer-path cpu \
  --wgpu-backend vulkan

gsplat_capture_rerun_view \
  "$output_dir/bedroom_compute.png" \
  4 \
  "-screen 0 1600x900x24" \
  timeout 14s \
  target/release/gsplat-rerun \
  --ply .artifacts/hf_assets/splat-bedroom.ply \
  --renderer-path compute \
  --wgpu-backend vulkan

python scripts/compare-chair-metrics.py \
  --input-dir "$output_dir" \
  --pair bedroom_compute_vs_cpu=bedroom_compute.png,bedroom_cpu.png \
  --linearize-image bedroom_compute.png \
  --linearize-image bedroom_cpu.png \
  --crop 0,0,0,0 \
  --output-json "$output_dir/metrics.json" \
  --note "Bedroom compute smoke compares direct Rerun view screenshots on the same asset." \
  --note "This is a loose regression gate intended to catch catastrophic tile corruption."

python - "$output_dir/metrics.json" <<'PY'
import json
import sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text())
pair = metrics["pairs"]["bedroom_compute_vs_cpu"]
mae = float(pair["full_frame"]["mae"])
psnr = float(pair["full_frame"]["psnr_db"])
print(f"Bedroom compute smoke: full_mae={mae:.3f}, full_psnr={psnr:.3f}")
if mae > 18.0:
    raise SystemExit(
        "bedroom compute smoke failed: compute path diverged too far from the stable CPU view"
    )
PY

printf 'Wrote %s\n' "$output_dir"
