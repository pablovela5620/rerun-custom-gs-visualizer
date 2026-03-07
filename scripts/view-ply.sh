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
  echo "usage: pixi run view-ply -- /absolute/path/to/scene.ply [extra gsplat-rerun args...]" >&2
  exit 2
fi

ply_path="$1"
shift

gsplat_prepare_args --ply "$ply_path" "$@"

exec cargo run --release --bin gsplat-rerun -- "${GSPLAT_ARGS[@]}"
