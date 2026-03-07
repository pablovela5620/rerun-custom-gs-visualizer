#!/usr/bin/env bash
set -euo pipefail

GSPLAT_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly GSPLAT_REPO_ROOT

gsplat_cd_repo_root() {
  cd "$GSPLAT_REPO_ROOT"
}

gsplat_require_linux_xvfb() {
  local task_name="$1"
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "pixi run ${task_name} is currently Linux-only because it launches the native viewer under xvfb." >&2
    exit 2
  fi
}

gsplat_default_backend() {
  case "$(uname -s)" in
    Linux)
      printf '%s\n' "${GSPLAT_WGPU_BACKEND:-vulkan}"
      ;;
    Darwin)
      printf '%s\n' "${GSPLAT_WGPU_BACKEND:-metal}"
      ;;
    *)
      printf '%s\n' "${GSPLAT_WGPU_BACKEND:-}"
      ;;
  esac
}

gsplat_prepare_args() {
  GSPLAT_ARGS=("$@")

  for arg in "${GSPLAT_ARGS[@]}"; do
    if [[ "$arg" == "--wgpu-backend" || "$arg" == --wgpu-backend=* ]]; then
      return
    fi
  done

  local backend
  backend="$(gsplat_default_backend)"
  if [[ -n "$backend" ]]; then
    GSPLAT_ARGS+=(--wgpu-backend "$backend")
  fi
}

gsplat_build_viewer() {
  cargo build --release --bin gsplat-rerun >/dev/null
}

gsplat_build_offscreen_renderer() {
  cargo build --release --bin offscreen_render >/dev/null
}

gsplat_build_brush_offscreen() {
  cargo build --manifest-path third_party/brush/Cargo.toml --locked --release -p brush-app --bin brush-offscreen >/dev/null
}

gsplat_probe_image_size() {
  python - "$1" <<'PY'
import json
import subprocess
import sys

probe = subprocess.check_output(
    [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        sys.argv[1],
    ],
    text=True,
)
stream = json.loads(probe)["streams"][0]
print(stream["width"], stream["height"])
PY
}

gsplat_capture_rerun_view() {
  local output_png="$1"
  local delay_seconds="$2"
  local screen_spec="$3"
  shift 3

  xvfb-run -a -s "$screen_spec" "$@" \
    --capture-view-screenshot "$output_png" \
    --capture-delay-seconds "$delay_seconds"
}

gsplat_shell_quote_args() {
  printf '%q ' "$@"
}

gsplat_capture_window_smoke() {
  local output_png="$1"
  local log_path="$2"
  local delay_seconds="$3"
  local screen_spec="$4"
  local video_size="$5"
  shift 5

  local quoted_cmd
  quoted_cmd="$(gsplat_shell_quote_args "$@")"

  xvfb-run -a -s "$screen_spec" bash -lc "
    set -euo pipefail
    cd '$GSPLAT_REPO_ROOT'
    ($quoted_cmd > '$log_path' 2>&1) &
    app_pid=\$!
    sleep $delay_seconds
    if ! kill -0 \"\$app_pid\" 2>/dev/null; then
      echo 'command exited before smoke capture' >&2
      wait \"\$app_pid\" || true
      exit 1
    fi
    ffmpeg -y -loglevel error -f x11grab -video_size '$video_size' -i \"\$DISPLAY\" -frames:v 1 '$output_png'
    kill \"\$app_pid\" || true
    wait \"\$app_pid\" || true
  "
}
