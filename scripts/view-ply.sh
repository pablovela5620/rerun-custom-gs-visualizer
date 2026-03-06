#!/usr/bin/env bash
set -euo pipefail

if [[ "${1-}" == "--" ]]; then
  shift
fi

if [[ $# -lt 1 ]]; then
  echo "usage: pixi run view-ply -- /absolute/path/to/scene.ply [extra gsplat-rerun args...]" >&2
  exit 2
fi

ply_path="$1"
shift

exec cargo run --release -- --ply "$ply_path" "$@"
