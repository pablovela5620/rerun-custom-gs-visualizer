# gsplat-rerun

Native Rust Gaussian splat viewer built on top of Rerun 0.30.0. V1 extends the built-in `Spatial3DView` with a custom `GaussianSplats3D` archetype, a custom visualizer, and a custom WGSL renderer that draws projected screen-space splats from a static `.ply` file.

## What V1 supports

- One static GraphDECO/Brush-style Gaussian `.ply` file.
- View-dependent SH shading up to degree 4 when coefficients are present.
- CPU frustum culling and back-to-front CPU depth sorting.
- Screen-space projected splat rendering with instanced quads.
- Separate debug overlay via built-in `Ellipsoids3D`.
- Optional COLMAP sparse overlay from text `cameras.txt`, `images.txt`, and `points3D.txt`.
- Optional source image logging if an `images/` folder exists or `--images` is provided.
- Minimal side panel for viewer and overlay controls.

## What V1 does not support

- `.compressed.ply`.
- Animated `.zip` splats or timelines.
- GPU tile binning or GPU sorting.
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
2. Projects that covariance to 2D with a local Jacobian around the mean.
3. Regularizes the resulting 2D covariance.
4. Computes a conservative `n-sigma` screen-space radius.
5. Frustum-culls and size-culls splats on CPU.
6. Sorts visible splats back-to-front on CPU.
7. Evaluates optional SH coefficients against the active view direction on CPU.
8. Uploads compact projected instances to a custom transparent renderer.

The WGSL shader expands each instance into a quad and evaluates the 2D Gaussian in the fragment stage with premultiplied alpha compositing.

## Pixi setup

This repo is configured to use `pixi` for the Rust toolchain and native viewer dependencies.

```bash
pixi install
```

Useful tasks:

```bash
pixi run check
pixi run test
pixi run fmt
pixi run clippy
pixi run run-release
pixi run example-splat
pixi run example-chair
pixi run brush-build
pixi run brush-train-chair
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

Open the same chair reference directly in Brush:

```bash
pixi run example-chair-brush
```

Both `example-chair` tasks use `camera_presets/chair_example.json` for the same reason.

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
- Transparent ordering is global CPU sorting only. This is correct enough for V1 but not fast for very large clouds.
- The debug ellipsoid overlay is capped and downsampled intentionally.
- Only the common static PLY layout is supported in V1.
- Brush still uses its own renderer and training pipeline, so exact blending and tonality may differ from this viewer even when both consume the same exported SH `.ply`.
- Dense high-quality exports such as `examples/brush_chair_30000steps.ply` still reveal a projection/rasterization gap versus Brush. The remaining mismatch is in the render path, not in the PLY SH decode.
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
3. Move culling and sort/binning toward GPU or tile-based paths for larger clouds.
