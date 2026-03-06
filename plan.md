# Plan

## Active goals

1. Raise the Rerun viewer to a reasonable interactive frame rate, especially on `brush_chair_30000steps.ply`.
2. Tighten the dense-scene projection and rasterization match against Brush once the frame-time bottlenecks are under control.
3. Keep the shared-camera comparison flow and vendored Brush reference path healthy so every performance change can be validated side-by-side.

## Performance plan

- Core observation:
  - We are already using a custom GPU renderer through Rerun's `custom_visualizer` pattern.
  - The problem is not "Rerun isn't using wgpu".
  - The problem is that our current pipeline does almost all expensive work on CPU and uses the GPU only for the final quad draw.

- Current hot path in this repo:
  - `src/gaussian_visualizer.rs` currently does, every frame:
    - SH color evaluation on CPU
    - covariance projection on CPU
    - frustum and size culling on CPU
    - full visible-splat depth sort on CPU
    - allocation of a fresh `Vec<PreparedSplat>`
  - `src/gaussian_renderer.rs` currently does, every frame:
    - rebuild a fresh CPU-side instance array
    - allocate a new mapped GPU vertex buffer
    - upload the full visible-splat payload again
  - For the `chair` scene we captured a debug-build run at roughly `4 FPS`, and even after camera sync the visualizer stats showed roughly `144k` visible/drawn splats. That is exactly the shape of workload that Brush moves off CPU.

- Brush reference architecture:
  - Brush's `brush-render` path uses GPU compute for:
    - projection
    - culling
    - SH shading
    - visibility compaction
    - intersection generation
    - prefix sums
    - sorting / tile setup
  - Its WGSL passes in:
    - `third_party/brush/crates/brush-render/src/shaders/project_visible.wgsl`
    - `third_party/brush/crates/brush-render/src/shaders/rasterize.wgsl`
  - That is the architectural direction to copy, selectively and incrementally, inside our Rerun renderer.

- Immediate actions:
  1. Fix the benchmark setup.
     - `pixi run example-splat` and `pixi run example-chair` now use `cargo run --release`.
     - Keep `pixi run run` for debug development and `pixi run run-release` for realistic profiling.
  2. Add frame-time instrumentation.
     - Break out CPU timings for:
       - query/decode
       - projection+cull
       - SH evaluation
       - sort
       - upload
       - draw
     - Surface those timings in the side panel so changes can be judged quickly.
  3. Establish concrete targets.
     - Mask scene:
       - target `60 FPS` on a discrete GPU in release.
     - Chair scene:
       - target at least `20-30 FPS` in release for the current reference asset before M2 tile rasterization.

- Milestone P1: low-risk wins inside the current architecture
  - Implemented:
    - Reuse prepared-splat CPU vectors per entity instead of allocating a fresh `Vec<PreparedSplat>` every frame.
    - Reuse grow-only GPU instance buffers and a persistent uniform buffer per entity; the renderer now uses `queue.write_buffer` instead of creating a new mapped buffer every frame.
    - Skip the expensive CPU projection/shading/sort rebuild when the camera, transform, and CPU-relevant controls are unchanged.
    - Replace the old two-full-sort truncation path with `select_nth_unstable_by` + one final back-to-front sort.
    - Stop cloning the full SH coefficient payload into a `Vec<f32>` every frame; the visualizer now keeps the Arrow-backed tensor buffer instead.
    - Surface CPU timing breakdowns and cache hit/miss stats in the side panel.
  - Expected result:
    - meaningful improvement
    - but not enough for Brush-like dense-scene performance on its own

- Milestone P2: move per-frame prep to GPU while keeping the current draw model
  - Keep the existing custom Rerun renderer integration and final draw pass.
  - Replace CPU projection/cull/SH with a compute pass that writes projected splats into storage buffers.
  - GPU outputs should include:
    - projected center
    - conic / inverse covariance
    - depth
    - shaded color
    - opacity
    - visibility flag
  - Add GPU compaction of visible splats.
  - Add GPU global depth ordering for the visible list.
  - Feed the compacted/sorted result into the existing instanced-quad render pass.
  - This is the smallest major architectural change that should materially improve FPS while preserving the current renderer shape.

- Milestone P3: Brush-style tiled visibility/raster path if P2 is still insufficient
  - Port the Brush-style tile/intersection pipeline as a custom renderer path on top of Rerun:
    - map gaussians to tiles
    - prefix sum / compact
    - tile-local rasterization
  - This is more invasive and should only be started after P2 data shows the quad path still leaves too much performance on the table.
  - If we reach this milestone, Brush becomes the direct implementation reference, not just the math reference.

- Important integration notes:
  - The Rerun `custom_visualizer` example is still the right integration model:
    - custom archetype
    - custom visualizer
    - custom renderer / draw data
  - The next performance leap does not require abandoning Rerun's `Spatial3DView`.
  - The next performance leap does require making the renderer own more GPU resources and more of the frame pipeline.

## Camera alignment plan

- Implemented:
  - Added a repo-local `CameraPreset` JSON format in `src/camera_preset.rs` with `position`, `look_target`, `up`, and `fov_y_degrees`.
  - Added `--camera-preset <path>` to this viewer and to vendored Brush.
  - This viewer now sends a custom startup blueprint with:
    - one fixed Spatial3D view
    - explicit `EyeControls3D` seeding when a preset is provided
    - hidden Rerun blueprint/selection panels and a collapsed time panel, so scene-to-scene captures are easier to compare
  - Vendored Brush now converts the same world-space preset into its local camera basis and applies it through `UiProcess::set_focal_point` plus `set_cam_fov`.
  - The default example tasks now use shared presets:
    - `pixi run example-splat`
    - `pixi run example-splat-brush`
    - `pixi run example-chair`
    - `pixi run example-chair-brush`
  - Headless comparison captures now work reliably with `ffmpeg -f x11grab` under `xvfb`; `xwd` capture was not useful on this machine because there is no installed converter.

- Learned:
  - Rerun 0.30.0's public high-level blueprint API does not expose a direct `Spatial3DView::with_eye_controls(...)` helper, but view properties are stored at a deterministic path:
    - `view/<uuid>/<archetype short name>`
    - for the eye controls that is `view/<uuid>/EyeControls3D`
  - Seeding a small custom blueprint is cleaner than trying to reach into viewer internals for the active blueprint store.
  - Rerun's default Spatial3D perspective FOV is `55` degrees, so the checked-in comparison presets use that same value and Brush is forced to match it.
  - After camera sync, the remaining visual differences are mostly render-path differences, not startup pose differences.

- Current comparison artifacts:
  - `.artifacts/camera_compare/rerun.png`
  - `.artifacts/camera_compare/brush.png`
  - `.artifacts/camera_compare/chair_rerun.png`
  - `.artifacts/camera_compare/chair_brush.png`

## Current status

- The default example tasks for this viewer used to run debug builds, which made FPS comparisons misleading. The example tasks now run release builds for realistic viewer performance checks.
- The first low-risk performance pass is now implemented:
  - the visualizer caches prepared splats per entity when the camera is unchanged
  - SH tensors are no longer copied into a fresh `Vec<f32>` every frame
  - the renderer reuses GPU buffers and updates them with `queue.write_buffer`
  - the UI now shows CPU timing breakdowns plus prepared-batch cache hit/miss counts
- `pixi run test`, `pixi run clippy`, `xvfb-run -a timeout 120s pixi run example-splat`, and `xvfb-run -a timeout 20s pixi run example-chair` all completed successfully after these changes. The two viewer launch commands timed out only because the app stayed open for the full timeout window.
- The renderer color-channel bug is fixed. The custom splat renderer now shows plausible base colors.
- Brush is vendored under `third_party/brush` and can be launched through pixi/Cargo with:
  - `pixi run brush-build`
  - `pixi run example-splat-brush`
- The custom viewer now evaluates SH coefficients on CPU using the same basis ordering as Brush.
- The requested `chair.zip` dataset is unpacked locally under `.artifacts/chair_dataset/unpacked/chair`.
- Brush failed on `chair.zip` because its Nerfstudio loader checked for image existence before appending the default `.png` extension for extensionless frame paths like `./train/r_0`. That caused every frame to be skipped, producing an empty camera set and invalid random-init bounds. The vendored Brush loader has been patched locally to normalize `.png` before the existence check.
- A 1-step Brush smoke run now succeeds on `chair.zip` and exports `.artifacts/chair_dataset/unpacked/chair_exports/export_1.ply`.
- A native-resolution `400x400` timing check showed Brush can train `chair.zip` quickly enough for a full `30000`-step reference export in this environment.
- The full `30000`-step chair reference run completed successfully in about `3:00` and exported `.artifacts/chair_brush_reference/chair_30000.ply`.
- The final trained reference has been promoted to `examples/brush_chair_30000steps.ply` and exposed through:
  - `pixi run example-chair`
  - `pixi run example-chair-brush`
  - `pixi run brush-train-chair`
- While validating the chair export, we found and fixed a second SH issue in our own loader: `f_rest_*` fields in Brush/GraphDECO PLYs are stored channel-major, not coefficient-major. Our loader now reconstructs them with the same `interleave_coeffs` layout Brush uses, and the regression is covered by `tests/ply_loader.rs`.
- There is still a visible dense-scene appearance gap versus Brush on the chair export. The remaining difference now appears to be in the projection/rasterization path rather than PLY decode or SH basis order.
- For the smaller `brush_mask_example_50steps.ply` asset, the new shared-preset captures show that the startup pose is now aligned closely enough that remaining disagreement is mostly scene background/UI differences and render-path tuning.
- For `brush_chair_30000steps.ply`, the shared-preset captures also line up in pose; the remaining mismatch is now concentrated in tone/projection/rasterization details.

## SH shading learnings

- The loader already parses SH coefficients into `GaussianSet::sh_coeffs`.
- Brush stores SH coefficients per splat as `[num_splats, coeffs_per_channel, 3]`.
- Brush evaluates SH with the Sloan JCGT basis from `third_party/brush/crates/brush-render/src/shaders/project_visible.wgsl`.
- Brush computes:
  - `viewdir = normalize(mean - camera_position)`
  - `color = sh_coeffs_to_color(sh_degree, viewdir, sh) + 0.5`
- Brush supports SH degree up to 4. The included exported PLYs carry the usual GraphDECO/Brush layout with `f_dc_*` plus `f_rest_*`.

## Planned implementation for SH

1. Extend `GaussianSplats3D` to log optional SH data into the recording.
2. Use a tensor component for flattened SH coefficients plus a scalar/tensor component for coeff count or degree.
3. In the visualizer, recover the SH tensor, evaluate SH on CPU per visible splat from the active camera direction, clamp to `[0, 1]`, and pass the shaded RGB to the existing renderer.
4. Keep the renderer architecture unchanged: only the per-instance color computation changes.
5. Add regression tests for SH basis evaluation and degree-0 compatibility.

## Reference dataset work

- New requested dataset:
  - `https://huggingface.co/datasets/pablovela5620/splat-dataset/blob/main/chair.zip`
- Goal:
  - download `chair.zip`
  - train with vendored Brush through the repo-local path
  - export a high-quality `.ply`
  - add a convenient pixi task and/or example asset path for direct comparison
- Dataset notes:
  - Blender/Nerfstudio-style synthetic scene
  - 100 train views and 100 val views
  - RGBA PNGs at 400x400
  - `transforms_train.json` and `transforms_val.json` use extensionless `file_path` entries (`./train/r_0`), which required the Brush loader fix above

## Notes to carry forward

- Keep as much as possible under pixi/Cargo and checked-in lockfiles.
- Use Brush as the math/reference implementation, not as our renderer integration.
- Prefer the smallest correct change set that preserves the current custom visualizer + custom renderer structure.
- The vendored Brush patch for extensionless Nerfstudio frame paths should be preserved until it is upstreamed or replaced.
- For dense high-quality exports, the next matching work should focus on the projected covariance/radius path, opacity tuning, exact camera bridge behavior, and moving per-frame prep to GPU, not on SH decode.
- For dense high-quality exports, the next performance step is still GPU compute for projection/culling/SH/compaction. The current P1 work removes obvious CPU waste, but the chair scene is still fundamentally too heavy for a CPU-prep pipeline.
