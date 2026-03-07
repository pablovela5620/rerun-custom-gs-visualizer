#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "pixi run check-example-chair is currently Linux-only because it uses xvfb/X11 capture." >&2
  exit 2
fi

output_dir=".artifacts/example_smoke"
mkdir -p "$output_dir"
rm -f "$output_dir/example_chair.png" "$output_dir/example_chair.log" "$output_dir/example_chair.json"

xvfb-run -a -s '-screen 0 1600x900x24' bash -lc "
  set -euo pipefail
  cd '$repo_root'
  (pixi run example-chair > '$output_dir/example_chair.log' 2>&1) &
  app_pid=\$!
  sleep ${GSPLAT_SMOKE_CAPTURE_DELAY_SECONDS:-8}
  if ! kill -0 \"\$app_pid\" 2>/dev/null; then
    echo 'example-chair exited before smoke capture' >&2
    wait \"\$app_pid\" || true
    exit 1
  fi
  ffmpeg -y -loglevel error -f x11grab -video_size 1600x900 -i \"\$DISPLAY\" -frames:v 1 '$output_dir/example_chair.png'
  kill \"\$app_pid\" || true
  wait \"\$app_pid\" || true
"

python scripts/check-example-chair.py \
  --image "$output_dir/example_chair.png" \
  --output-json "$output_dir/example_chair.json"

printf 'Wrote %s\n' "$output_dir"
