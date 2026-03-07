#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/gsplat-common.sh"

if [[ "${1-}" == "--" ]]; then
  shift
fi

if [[ $# -lt 1 ]]; then
  echo "usage: pixi run bench-ply -- /absolute/path/to/scene.ply [extra gsplat-rerun args...]" >&2
  exit 2
fi

ply_path="$1"
shift

bench_dir=".artifacts/bench"
mkdir -p "${bench_dir}"
base_name="$(basename "${ply_path}")"
base_name="${base_name%.*}"
report_path="${bench_dir}/${base_name}.json"

gsplat_prepare_args \
  --ply "${ply_path}" \
  --benchmark-seconds "${GSPLAT_BENCH_SECONDS:-6}" \
  --benchmark-warmup-seconds "${GSPLAT_BENCH_WARMUP_SECONDS:-1}" \
  --benchmark-json "${report_path}" \
  "$@"

exec cargo run --release --bin gsplat-rerun -- "${GSPLAT_ARGS[@]}"
