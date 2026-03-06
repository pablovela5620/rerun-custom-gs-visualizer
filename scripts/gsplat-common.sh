#!/usr/bin/env bash
set -euo pipefail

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
