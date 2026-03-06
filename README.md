# gsplat-rerun

Native Rust Gaussian splat viewer built on top of Rerun 0.30.0. V1 extends the built-in `Spatial3DView` with a custom `GaussianSplats3D` archetype, a custom visualizer, and a custom WGSL renderer that draws projected screen-space splats from a static `.ply` file.

## What V1 supports

- One static GraphDECO/Brush-style Gaussian `.ply` file.
- View-dependent SH shading up to degree 4 when coefficients are present.
- GPU compute projection on capable backends, with CPU fallback on constrained ones.
- Screen-space projected splat rendering with instanced quads.
- Separate debug overlay via built-in `Ellipsoids3D`.
- Optional COLMAP sparse overlay from text `cameras.txt`, `images.txt`, and `points3D.txt`.
- Optional source image logging if an `images/` folder exists or `--images` is provided.
- Minimal side panel for viewer and overlay controls.

## What V1 does not support

- `.compressed.ply`.
- Animated `.zip` splats or timelines.
- GPU tile binning / tile-local rasterization.
- Exact interoperability with every other transparent primitive in Rerun.
- COLMAP binary files, rigs, or advanced camera models.

## Renderer overview

The loader converts every supported input format into a single `GaussianSet` model with means, quaternions, anisotropic scales, opacities, base/DC colors, and optional SH coefficients. Static PLY decoding follows the common GraphDECO/Brush conventions:

- `scale_0..2` are treated as log-scales and decoded with `exp`.
- `opacity` is treated as a logit and decoded with `sigmoid`.
- `rot_0..3` are interpreted as quaternion `w, x, y, z`.
- `f_dc_*` values are converted to RGB using the SH DC constant.
- `f_rest_*` values are preserved and evaluated per visible splat using the same SH basis ordering Brush uses.

At render time the custom visualizer queries `GaussianSplats3D` batches from the built-in spatial view, approximates the active camera from the current 3D eye controls, then:

1. Builds a 3D covariance from quaternion plus anisotropic scale.
2. Builds a candidate list on CPU from cached world-space data.
3. Preserves depth order on CPU so blending stays stable and predictable.
4. On compute-capable backends, projects/culls/shades in GPU compute and writes the projected instances directly into the final draw buffer.
5. On constrained backends, falls back to the CPU projection path.

The WGSL shader expands each instance into a quad and evaluates the 2D Gaussian in the fragment stage with premultiplied alpha compositing.

When the active `wgpu` backend does not support compute storage buffers for this renderer path, the app automatically falls back to the CPU projection path instead of failing at startup. This keeps the viewer usable on constrained EGL/GLES setups while preserving the compute path on capable Vulkan/Metal/DX12 backends.

## Pixi setup

This repo is configured to use `pixi` for the Rust toolchain and native viewer dependencies.
The normal first-run flow is just:

```bash
pixi run example-chair
```

Pixi will create the environment automatically on first use.

Useful tasks:

```bash
pixi run check
pixi run test
pixi run fmt
pixi run clippy
pixi run run-release
pixi run view-ply -- /absolute/path/to/scene.ply
pixi run bench-ply -- /absolute/path/to/scene.ply
pixi run download-chair-reference
pixi run example-splat
pixi run example-chair
pixi run bench-reference
pixi run compare-chair
pixi run brush-build
pixi run brush-train-chair
pixi run view-ply-brush -- /absolute/path/to/scene.ply
pixi run example-splat-brush
pixi run example-chair-brush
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

Benchmark the current performance reference on this machine:

```bash
pixi run bench-reference
```

That task forces Vulkan, disables vsync for the benchmark window, writes a JSON report under
`.artifacts/bench/chair_reference.json`, and is the default benchmark target going forward.

Open the same chair reference directly in Brush:

```bash
pixi run example-chair-brush
```

Both `example-chair` tasks use `camera_presets/chair_example.json` for the same reason.

Capture the shared chair preset in Brush, Rerun CPU mode, and Rerun compute mode:

```bash
pixi run compare-chair
```

That task writes screenshots and logs under `.artifacts/render_compare/`.
It is currently Linux-only because it uses `xvfb` plus X11 capture.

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

- The CPU projection path currently approximates the active Rerun camera from the Spatial3D eye-control blueprint rather than reading the exact internal renderer camera state.
- Camera preset support currently seeds pose through `EyeControls3D`; Rerun still uses the built-in Spatial3D default perspective FOV, so the checked-in comparison presets use `55` degrees to match it.
- The highest-value benchmark path is now `pixi run bench-reference`, which uses the checked-in chair export as the stable performance target.
- The debug ellipsoid overlay is capped and downsampled intentionally.
- Only the common static PLY layout is supported in V1.
- Brush still uses its own renderer and training pipeline, so exact blending and tonality may differ from this viewer even when both consume the same exported SH `.ply`.
- Dense high-quality exports such as `examples/brush_chair_30000steps.ply` still reveal a background/tone/blending gap versus Brush, but the current CPU and compute Rerun paths now match each other closely again from the shared chair preset.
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

1. Replace the approximate camera bridge with exact Spatial3D render-camera data from Rerun internals.
2. Add optional `.compressed.ply` support without changing the canonical model.
3. Reintroduce GPU compaction/binning only behind image-comparison checks against Brush and the CPU path.
