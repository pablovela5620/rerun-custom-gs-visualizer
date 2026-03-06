#!/usr/bin/env bash
set -euo pipefail

if [[ "${1-}" == "--" ]]; then
  shift
fi

if [[ $# -lt 1 ]]; then
  echo "usage: pixi run view-ply-brush -- /absolute/path/to/scene.ply [extra brush args...]" >&2
  exit 2
fi

exec cargo run \
  --manifest-path third_party/brush/Cargo.toml \
  --locked \
  --release \
  -p brush-app \
  --bin brush \
  -- \
  --with-viewer \
  "$@"
