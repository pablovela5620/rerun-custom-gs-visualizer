# Architecture

This repo is organized so the Rerun-facing path stays small and the renderer-facing path stays local.

## High-level flow

1. [src/io/](/home/pablo/0Dev/personal/gsplat-rerun/src/io) parses input files into a canonical `GaussianSet`.
2. [src/gaussian_archetype.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_archetype.rs) logs that data into an in-memory Rerun recording.
3. [src/gaussian_visualizer.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_visualizer.rs) queries the archetype inside Rerun’s built-in `Spatial3DView`, extracts camera state, and builds the candidate set.
4. [src/gaussian_renderer/](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer) executes the compute tile path or the CPU fallback path.
5. The final image is composited back into the standard Rerun view.

## Module map

- [src/app/](/home/pablo/0Dev/personal/gsplat-rerun/src/app): native app glue, startup blueprint, loading, benchmark and screenshot helpers
- [src/scene.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/scene.rs): canonical Gaussian scene data and stable entity paths
- [src/render_state.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/render_state.rs): UI controls, diagnostics, shared render state
- [src/camera.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/camera.rs): camera approximation and quaternion normalization helpers
- [src/projection.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/projection.rs): CPU projection/reference math
- [src/sh.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/sh.rs): SH decode and evaluation
- [src/gaussian_visualizer.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_visualizer.rs): Rerun query layer and candidate construction
- [src/gaussian_renderer/mod.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer/mod.rs): thin renderer facade and shared GPU resource ownership
- [src/gaussian_renderer/cpu.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer/cpu.rs): CPU fallback preparation
- [src/gaussian_renderer/compute.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer/compute.rs): compute/tile renderer path
- [src/gaussian_renderer/gpu_types.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer/gpu_types.rs): hot-path GPU data layouts
- [src/bin/offscreen_render.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/bin/offscreen_render.rs): offscreen render oracle used by parity tooling

## Renderer paths

Compute path:

- exact GPU projection
- SH shading
- tile intersection build
- tile sort
- tile raster
- final composite

CPU fallback:

- CPU projection
- older instanced-quad submission path

The compute path is the main renderer on capable Vulkan/Metal backends. The CPU path exists for constrained backends and as a debugging reference.

## PLY conventions

The loader follows common GraphDECO/Brush conventions:

- `scale_0..2`: log-scales
- `opacity`: logit opacity
- `rot_0..3`: quaternion `w, x, y, z`
- `f_dc_*`: raw SH DC coefficients
- `f_rest_*`: higher-order SH coefficients

The SH coefficients stay in SH space until activation so the loader, CPU path, GPU path, and Brush comparison tooling all use the same interpretation.
