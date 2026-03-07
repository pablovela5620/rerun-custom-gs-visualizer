# gsplat-rerun

Native Rust Gaussian splat viewer built on top of Rerun 0.30.0. V1 extends the built-in `Spatial3DView` with a custom `GaussianSplats3D` archetype, a custom visualizer, and a custom WGSL renderer that draws projected screen-space splats from a static `.ply` file.

## What V1 supports

- One static GraphDECO/Brush-style Gaussian `.ply` file.
- View-dependent SH shading up to degree 4 when coefficients are present.
- Brush-style GPU exact projection, tile mapping, tile sort, tile raster, and SH shading on
  capable backends.
- CPU/instance fallback on constrained backends.
- Separate debug overlay via built-in `Ellipsoids3D`.
- Optional COLMAP sparse overlay from text `cameras.txt`, `images.txt`, and `points3D.txt`.
- Optional source image logging if an `images/` folder exists or `--images` is provided.
- Minimal side panel for viewer and overlay controls.

## What V1 does not support

- `.compressed.ply`.
- Animated `.zip` splats or timelines.
- Exact interoperability with every other transparent primitive in Rerun.
- COLMAP binary files, rigs, or advanced camera models.

## Render flow

The core path is intentionally small:

1. `io/*` loaders normalize data into a canonical `GaussianSet`.
2. `GaussianSplats3D` logs that scene into an in-memory Rerun recording.
3. `gaussian_visualizer` queries the archetype inside Rerun’s built-in `Spatial3DView`.
4. `gaussian_renderer` chooses the compute tile path or the CPU fallback path.
5. The final image is composited back into Rerun’s normal 3D view.

Static PLY decoding follows the common GraphDECO/Brush conventions:

- `scale_0..2` are treated as log-scales and decoded with `exp`.
- `opacity` is treated as a logit and decoded with `sigmoid`.
- `rot_0..3` are interpreted as quaternion `w, x, y, z`.
- `f_dc_*` values are kept in raw SH space until activation and now match Brush's lower-clamp-only
  behavior.
- `f_rest_*` values are preserved and evaluated per visible splat using the same SH basis ordering Brush uses.

At render time the custom visualizer queries `GaussianSplats3D` batches from the built-in spatial
view, reads the live Spatial3D eye state, and builds a depth-sorted candidate set for the current
camera. The renderer then does one of two things:

- Compute path: exact GPU projection, SH shading, tile intersection build, tile sort, tile raster,
  and final composite.
- CPU fallback: CPU projection into the older instanced-quad path for constrained backends.

When the active `wgpu` backend does not support compute storage buffers for this renderer path, the app automatically falls back to the CPU projection path instead of failing at startup. This keeps the viewer usable on constrained EGL/GLES setups while preserving the compute path on capable Vulkan/Metal/DX12 backends.

## Module map

- `src/app/*`: native app startup, egui controls, benchmark/capture glue, and Rerun blueprint setup
- `src/scene.rs`: canonical Gaussian scene data and stable entity paths
- `src/render_state.rs`: viewer controls, diagnostics, and shared UI-facing state
- `src/camera.rs`: camera approximation data and quaternion normalization
- `src/projection.rs`: Brush-style CPU projection/reference math
- `src/sh.rs`: SH decode/evaluation shared by loader/tests/offscreen tools
- `src/gaussian_visualizer.rs`: Rerun query + candidate building + renderer submission
- `src/gaussian_renderer/*`: thin renderer facade plus `cpu`, `compute`, and `gpu_types`
- `src/io/*`: PLY and COLMAP loaders
- `src/bin/offscreen_render.rs`: direct offscreen oracle for parity testing

## Pixi setup

This repo is configured to use `pixi` for the Rust toolchain and native viewer dependencies.
The normal first-run flow is just:

```bash
pixi run example-chair
```

Pixi will create the environment automatically on first use.

Core commands:

```bash
pixi run example-chair
pixi run example-bedroom
pixi run validate-all
pixi run validate-reference-strong
pixi run view-ply -- /absolute/path/to/scene.ply
pixi run view-ply-brush -- /absolute/path/to/scene.ply
```

Dev / research tooling:

```bash
pixi run check
pixi run test
pixi run fmt
pixi run clippy
pixi run run-release
pixi run bench-ply -- /absolute/path/to/scene.ply
pixi run example-splat
pixi run download-bedroom-example
pixi run bench-reference
pixi run bench-reference-compute
pixi run bench-reference-cpu
pixi run compare-chair
pixi run compare-chair-orbit
pixi run compare-chair-offscreen
pixi run compare-sh-fixtures
pixi run check-example-chair
pixi run check-example-bedroom-compute
pixi run example-splat-brush
pixi run example-chair-brush
pixi run example-chair-brush-fps
pixi run validate-all
pixi run validate-reference
pixi run validate-reference-strong
```

## Build and run

Launch with the built-in synthetic scene:

```bash
pixi run run
```

Launch a release build explicitly:

```bash
pixi run run-release
```

Launch with the included real Brush-trained example PLY:

```bash
pixi run example-splat
```

`example-splat` and `example-chair` intentionally use `cargo run --release` now. The earlier debug
tasks were not representative for FPS comparisons against Brush.

The fixed viewer tasks select a backend automatically:

- Linux: `vulkan`
- macOS: `metal`

That backend selection now lives directly in `pixi.toml`, not in extra wrapper scripts.

Open the same included example directly in Brush for comparison:

```bash
pixi run example-splat-brush
```

Both `example-splat` tasks use the checked-in `camera_presets/mask_example.json`, so Brush and
Rerun start from the same world-space pose.

Launch the higher-quality chair reference export in this viewer:

```bash
pixi run example-chair
```

Launch the downloadable bedroom example from Hugging Face:

```bash
pixi run example-bedroom
```

That task depends on `download-bedroom-example`, which fetches
`pablovela5620/supersplat-example/splat-bedroom.ply` on first use and then reuses the local copy
from `.artifacts/hf_assets/splat-bedroom.ply`.

Benchmark the current performance reference on this machine:

```bash
pixi run bench-reference
```

That task forces Vulkan, disables vsync for the benchmark window, hides the custom control panel so
it measures the renderer rather than the UI chrome, and writes a JSON report under
`.artifacts/bench/chair_reference.json`, and is the default benchmark target going forward.

The repo uses two reference scenes:

- `chair`: the canonical performance and fidelity reference
- `bedroom`: the dense-scene compute stress test

Current measured chair gain on this Linux/RTX 5090 machine is about `4.4x` for the compute tile
path versus the CPU fallback (`79.6 FPS` vs `18.0 FPS`).

Open the same chair reference directly in Brush:

```bash
pixi run example-chair-brush
```

Both `example-chair` tasks use `camera_presets/chair_example.json` for the same reason.

If you want a temporary live FPS readout in Brush’s GUI for manual comparison, use:

```bash
pixi run example-chair-brush-fps
```

That overlay is opt-in; normal Brush tasks stay unchanged.

Capture the shared chair preset in Rerun CPU mode and Rerun compute mode, crop the exact Spatial3D viewport, and compare those cropped live outputs against a size-matched Brush offscreen render:

```bash
pixi run compare-chair
```

That task writes screenshots, exported view-rect JSON, cropped viewport images, and `metrics.json`
under `.artifacts/render_compare/`.
Brush stays the oracle through its offscreen renderer rather than its live UI layout.
It is currently Linux-only because it launches the native viewer under `xvfb`, but the captured
image now comes from Rerun's direct per-view screenshot path rather than an X11 window grab.

Render the shared chair preset directly through both offscreen renderers:

```bash
pixi run compare-chair-offscreen
```

That task is cross-platform and is now the primary quality gate when changing projection or
rasterization code. It writes images, diff images, and `metrics.json` under
`.artifacts/render_compare_offscreen/`.

Smoke-test the actual user-facing Linux viewer command and fail if the captured frame is effectively
black:

```bash
pixi run check-example-chair
```

That task literally launches `pixi run example-chair` under `xvfb`, captures a frame, and checks
basic luma statistics under `.artifacts/example_smoke/`.

Run the stronger live smoke test over a 20-frame orbit around the chair:

```bash
pixi run compare-chair-orbit
```

That task captures a 20-frame orbit in live Rerun compute mode, crops the exact Spatial3D viewport
for each frame, renders size-matched Brush offscreen references, and also keeps the offscreen
renderer-to-renderer oracle across the same orbit. It writes aggregate metrics under
`.artifacts/render_compare_orbit/` and is the main guardrail against live-view regressions that
only show up while moving the camera.
Like `compare-chair`, it is currently Linux-only because it launches the viewer under `xvfb`, but
the live images come from direct per-view screenshots rather than raw window capture.

Validate the current chair reference against the repo thresholds:

```bash
pixi run validate-reference
```

Current hard thresholds are:

- `check-example-chair`: captured frame must pass the black-screen luma test
- `bench-reference`: `observed_fps >= 75`
- `compare-chair-offscreen`: `PSNR >= 35 dB`
- `compare-chair-offscreen`: `MAE <= 1.0`
- `compare-chair`: live single-frame `MAE <= 3.0`
- `compare-sh-fixtures`: every synthetic SH fixture must stay at `PSNR >= 35 dB` and `MAE <= 1.0`

Run the stronger Linux-only validation, including the 20-view offscreen orbit oracle:

```bash
pixi run validate-reference-strong
```

That adds these orbit thresholds on top of the normal validation:

- `compare-chair-orbit` offscreen family: `mean PSNR >= 35 dB`
- `compare-chair-orbit` offscreen family: `max MAE <= 1.0`
- `compare-chair-orbit` live family: `mean MAE <= 2.5`
- `compare-chair-orbit` live family: `max MAE <= 3.0`

Run the full stable validation set, including the dense-scene bedroom compute smoke test:

```bash
pixi run validate-all
```

`compare-chair` and `compare-chair-orbit` remain noisier than the offscreen oracle because they
still include live presentation and swapchain effects, but they now use direct per-view screenshots,
crop the exact Spatial3D viewport, linearize the saved Rerun PNGs back to linear space for
comparison, and no longer depend on Brush's live UI chrome.

The dedicated SH oracle is:

```bash
pixi run compare-sh-fixtures
```

It renders tiny synthetic SH-only scenes through both this repo's offscreen path and Brush
offscreen, then compares the outputs numerically. This is the main guardrail for SH/DC decode,
SH basis ordering, activation placement, and CPU-vs-GPU SH parity.

Render an arbitrary PLY through the repo's offscreen reference path:

```bash
pixi run render-offscreen -- --ply /absolute/path/to/scene.ply --camera-preset /absolute/path/to/preset.json --output /absolute/path/to/out.png
```

Render the same PLY through Brush's offscreen renderer:

```bash
pixi run render-offscreen-brush -- --ply /absolute/path/to/scene.ply --camera-preset /absolute/path/to/preset.json --output /absolute/path/to/out.png
```

Download that same reference back from Hugging Face:

```bash
pixi run download-chair-reference
```

The default remote path is:

```text
datasets/pablovela5620/splat-dataset/viewer_references/brush_chair_30000steps.ply
```

These tasks now use the plain `hf` CLI from `huggingface_hub`, not a custom helper script.

The default local download target is:

```text
.artifacts/hf_assets/viewer_references/brush_chair_30000steps.ply
```

`pixi run example-chair` does not depend on this download task. The chair reference PLY is already
checked into the repo, so a fresh clone can run the example directly.

Regenerate the Brush chair reference from the vendored Brush snapshot:

```bash
pixi run brush-train-chair
```

The Brush comparison path uses the vendored snapshot in `third_party/brush` and
its checked-in `Cargo.lock`.

Launch with a static Gaussian PLY:

```bash
pixi run run -- --ply /absolute/path/to/scene.ply
```

Launch with PLY plus COLMAP sparse overlay:

```bash
pixi run run -- --ply /absolute/path/to/scene.ply --colmap /absolute/path/to/colmap_sparse
```

Use an explicit source-image root when images are not under `COLMAP_DIR/images`:

```bash
pixi run run -- --ply /absolute/path/to/scene.ply --colmap /absolute/path/to/colmap_sparse --images /absolute/path/to/images
```

Available CLI flags:

- `--ply <path>`
- `--colmap <path>`
- `--images <path>`
- `--max-splats <n>`
- `--camera-preset <path>`
- `--wgpu-backend <vulkan|metal|dx12|gl>`
- `--renderer-path <auto|cpu|compute>`
- `--benchmark-seconds <seconds>`
- `--benchmark-warmup-seconds <seconds>`
- `--benchmark-json <path>`

## Included example assets

- `examples/brush_mask_example_50steps.ply`: real Brush-generated test asset trained from the `mask-example-nerfstudio.zip` sample in `pablovela5620/splat-dataset`
- `examples/brush_chair_30000steps.ply`: Brush-generated chair reference trained from `chair.zip`
- `examples/synthetic_gaussians.ply`: tiny hand-authored sanity-check scene
- `camera_presets/*.json`: shared world-space startup camera presets for Brush and Rerun comparisons
- `third_party/brush`: pinned Brush snapshot for reproducible comparisons via pixi/Cargo

## Controls

The left panel exposes:

- load and reload status
- total, visible, and drawn splat counts
- render mode toggle between splats, debug ellipsoids, and point fallback
- max splats, radius scale, opacity scale, alpha discard threshold, and debug ellipsoid cap
- toggles for debug ellipsoids, COLMAP points, cameras, and images

## Known limitations

- Camera preset support still seeds pose through `EyeControls3D`; the live renderer now reads the active Spatial3D eye state and published view rect when available, but Rerun still uses the built-in Spatial3D default perspective FOV, so the checked-in comparison presets use `55` degrees to match it.
- The highest-value benchmark path is now `pixi run bench-reference`, which uses the checked-in chair export as the stable performance target.
- The debug ellipsoid overlay is capped and downsampled intentionally.
- Only the common static PLY layout is supported in V1.
- Brush still uses its own renderer and training pipeline, so exact blending and tonality may differ from this viewer even when both consume the same exported SH `.ply`.
- Dense high-quality exports such as `examples/brush_chair_30000steps.ply` still reveal a background/tone/blending gap versus Brush, but the current CPU and compute Rerun paths now match each other closely again from the shared chair preset.
- The new SH fixture oracle shows the repo's SH/DC decode and SH evaluation path is now tightly
  aligned with Brush. The remaining visible gap is primarily in the live viewer/render path rather
  than SH math.
- Some Linux EGL/GLES backends report `max_storage_buffers_per_shader_stage == 0`; those machines now fall back to CPU projection automatically, which is slower than the compute path.
- The app uses one entity per splat cloud, not per splat.

## Project layout

- `src/model.rs`: canonical scene and renderer data model
- `src/io/ply.rs`: static Gaussian PLY loader
- `src/io/colmap.rs`: COLMAP text sparse loader
- `src/gaussian_archetype.rs`: custom `GaussianSplats3D` archetype
- `src/gaussian_visualizer.rs`: Rerun spatial view integration
- `src/gaussian_renderer.rs`: custom transparent GPU renderer
- `shader/gaussian_splat.wgsl`: projected splat shader

## M2 priorities

1. Add a direct GPU/offscreen harness for the live compute renderer so the exact live renderer path can be compared against Brush without window-capture noise.
2. Add optional `.compressed.ply` support without changing the canonical model.
3. Port Brush's live tile/intersection/raster pipeline behind the new offscreen quality gate and the chair benchmark.
