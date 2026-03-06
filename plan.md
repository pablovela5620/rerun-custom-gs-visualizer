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
  - In progress:
    - Keep the existing custom Rerun renderer integration and final draw pass.
    - CPU now builds only a sorted depth-ordered candidate list from cached world-space gaussian data when compute projection is enabled.
    - The renderer now caches raw gaussian attribute buffers on the GPU and dispatches a compute shader to do:
      - projection
      - covariance projection / inverse conic generation
      - SH shading
      - ordered visibility compaction via prefix-sum
      - final instance buffer writes
    - The draw pass now consumes the compute-written compact instance buffer via indirect draw.
  - Still missing for full P2:
    - GPU-side ordering
    - removal of the remaining CPU depth-sort path
    - exact visible/drawn stats surfaced from GPU output rather than CPU candidates
  - Current caveat:
    - some EGL/GLES backends expose `max_storage_buffers_per_shader_stage == 0`, which makes the compute bind-group layout invalid.
    - the renderer now detects that limit at startup and falls back to the CPU projection path instead of failing.
    - the exact user-reported failure mode was reproduced with `pixi run view-ply -- /mnt/8tb/.my_data/.4d-splats/exoego/2024-09-26_rp_lay_bed_frog_spread/exports/splat/splat.ply` and the fallback now keeps that command alive successfully.
    - on compute-capable backends the CPU no longer does the exact projected-radius visibility pass; it now does a cheaper depth-sorted candidate pass and lets the compute shader own the exact projected cull.
    - the new ordered compaction pass is implemented and covered by Rust-side resource/dispatch tests, but it still needs runtime validation on a backend with real compute storage-buffer support.
  - Small follow-up now implemented:
    - The CPU fallback path now uses Brush-style pixel-space covariance projection, blur regularization, opacity-dependent footprint sizing, and then converts that footprint back into the existing NDC quad renderer inputs.
    - The side panel now shows an approximate FPS derived from the full CPU submit time so timing changes are easier to judge quickly.
  - Latest follow-up now implemented:
    - The compute shader now uses the same Brush-style pixel-space covariance / blur / extent math as the CPU fallback path instead of the older NDC-radius approximation.
    - The compute path now uses effective opacity for culling/footprint sizing but keeps base opacity for the final blend payload, matching the CPU path and avoiding a double-application bug.
    - The CPU visible-candidate rebuild and final capped depth sort now use Rayon for large splat sets, which should lower the moving-camera CPU bottleneck on compute-capable machines without complicating the architecture.
    - Compute mode no longer relies on CPU depth sorting:
      - CPU now only builds an unsorted candidate list.
      - GPU compacts visible splats, runs a Brush-style radix argsort over depth keys, and reorders the final instance buffer before draw.
    - Added parser coverage for `gaussian_project.wgsl` and the new `gaussian_sort.wgsl` so compute-shader syntax is validated even on fallback-only CI machines.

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
- The viewer no longer requests Rerun's downlevel WebGL-style device limits. That was the hidden reason compute mode stayed disabled even on the RTX 5090.
  - `re_viewer` defaults to `DeviceCaps::limits()`, which intentionally start from `wgpu::Limits::downlevel_webgl2_defaults()`.
  - This app now overrides the eframe/wgpu setup and requests a high-performance device using the selected adapter's real limits/features, similar to Brush's viewer setup.
- The app now has a built-in benchmark mode:
  - `--benchmark-seconds`
  - `--benchmark-warmup-seconds`
  - `--benchmark-json`
  - benchmark mode also disables vsync/present-rate capping so reported FPS reflects renderer throughput rather than monitor refresh.
- The new stable performance reference is the checked-in chair export:
  - `pixi run bench-reference`
  - generic benchmarking still exists via `pixi run bench-ply -- /absolute/path/to/file.ply`
- The first low-risk performance pass is now implemented:
  - the visualizer caches prepared splats per entity when the camera is unchanged
  - SH tensors are no longer copied into a fresh `Vec<f32>` every frame
  - the renderer reuses GPU buffers and updates them with `queue.write_buffer`
  - the UI now shows CPU timing breakdowns plus prepared-batch cache hit/miss counts
- `pixi run test`, `pixi run clippy`, `xvfb-run -a timeout 120s pixi run example-splat`, and `xvfb-run -a timeout 20s pixi run example-chair` all completed successfully after these changes. The two viewer launch commands timed out only because the app stayed open for the full timeout window.
- After the compute-path prototype landed, `pixi run view-ply -- /mnt/8tb/.my_data/.4d-splats/exoego/2024-09-26_rp_lay_bed_frog_spread/exports/splat/splat.ply` initially failed on a zero-storage-buffer backend with `TooManyBindings(... StorageBuffers ... limit: 0, count: 7)`.
- The renderer now detects that backend limit and downgrades to CPU projection automatically. Both of these commands now stay alive for the full timeout window under `xvfb`:
  - `pixi run view-ply -- /mnt/8tb/.my_data/.4d-splats/exoego/2024-09-26_rp_lay_bed_frog_spread/exports/splat/splat.ply`
  - `pixi run view-ply-brush -- /mnt/8tb/.my_data/.4d-splats/exoego/2024-09-26_rp_lay_bed_frog_spread/exports/splat/splat.ply`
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

## Runtime findings from real PLY verification

- The generic pixi tasks now work for arbitrary local assets:
  - `pixi run view-ply -- /absolute/path/to/file.ply`
  - `pixi run view-ply-brush -- /absolute/path/to/file.ply`
  - `pixi run bench-ply -- /absolute/path/to/file.ply`
- The exact user path that exposed the failure was:
  - `/mnt/8tb/.my_data/.4d-splats/exoego/2024-09-26_rp_lay_bed_frog_spread/exports/splat/splat.ply`
- The failure was not a PLY parsing bug. It was a backend capability mismatch:
  - the active `wgpu` backend reported `max_storage_buffers_per_shader_stage == 0`
  - the current compute path needs 8 storage buffers in the projection stage
  - that caused a startup validation error before the viewer could render
- The renderer now handles that case correctly:
  - detect the limit during renderer initialization
  - disable the compute-prep path when the limit is too low
  - fall back to the CPU projection path instead of crashing
- This machine does have a working compute path on the RTX 5090 when the viewer requests a real high-performance device:
  - `pixi run bench-reference` now reports `renderer_path=compute`
  - `storage_buffers_per_shader_stage=1048576`
  - the checked-in chair reference now measures about `87.8 observed FPS` / `109.4 CPU-submit FPS estimate`
  - the included mask example measures about `298.6 observed FPS` / `468.3 CPU-submit FPS estimate`
  - the heavier external `splat.ply` path still measures about `66.0 observed FPS` / `77.0 CPU-submit FPS estimate`
- The fallback path still matters for compatibility and parity on constrained backends. Matching Brush's footprint math there was still the right work.
- While tightening parity, we found a real opacity bug:
  - the CPU path had been multiplying `opacity_scale` during batch prep and then again in the fragment shader
  - that is now fixed by using effective opacity only for visibility/footprint logic and keeping base opacity in the per-instance payload
- The compute renderer now has the right high-level shape:
  - candidate build on CPU
  - exact projected cull on GPU
  - prefix-sum compaction on GPU
  - global depth sort on GPU
  - final instance reorder on GPU
- This means the product now has two real runtime modes:
  - compute mode on capable Vulkan/Metal/DX12-class backends
  - CPU fallback mode on constrained EGL/GLES-class backends
- Practical implication:
  - more GPU-compute work is still the right direction for high-end backends
  - but we can no longer treat the compute path as universally available
  - backend capability detection and observability are now first-class requirements
- Minimal observability is now in the app side panel:
  - renderer path: `compute` vs `cpu-fallback`
  - renderer tier/backend type from Rerun device caps
  - `max_storage_buffers_per_shader_stage`
  - a note that visible/drawn counts are candidate counts in compute mode until GPU stats plumbing lands

## Recommended next step

1. Use `pixi run bench-reference` as the one true perf target and profile the chair scene.
   - The chair benchmark is now the stable reference asset for performance work.
   - Every performance change should re-run that task and compare `.artifacts/bench/chair_reference.json`.
2. Tune and trim the GPU path using the chair benchmark.
   - The current stable chair reference is about `9.1 ms` CPU submit time for about `154k` visible/drawn splats.
   - The next likely costs are:
     - CPU candidate generation in `src/gaussian_visualizer.rs`
     - per-frame dispatch/bind-group churn in the GPU sort path
     - quad-based overdraw limits in dense views
3. Keep parity checks against Brush active while tuning.
   - The CPU fallback and compute projection now share the same Brush-style footprint math.
   - If parity still lags after the new GPU ordering path, the next likely gap is ordering/blending behavior or exact per-pass staging rather than SH decode or footprint sizing.
4. Keep the CPU fallback healthy, but do not treat it as the main performance path.
   - It is the compatibility path.
   - The main FPS gains should still target the compute-enabled renderer path.

The most important conclusion from the latest runs is that the architecture is now in the right shape: ordered GPU compaction is in place, and the next bottleneck is the remaining CPU ordering plus any parity gaps in the projection math.

## Render regression findings

- We captured the shared `chair_example.json` preset across three viewers:
  - Brush
  - Rerun CPU projection
  - Rerun compute projection
- The broken render was not a loader or camera-preset issue.
- The regression came from the first GPU compaction/sort integration.
  - Brush was correct.
  - Rerun compute with GPU compaction/sort collapsed the chair into a tiny incorrect cluster.
  - Rerun CPU projection remained visually correct.
- We rolled the compute path back to the smallest trustworthy version:
  - CPU still builds and depth-sorts the candidate list.
  - GPU compute now only projects/culls/shades and writes directly into the final instance buffer.
  - No GPU prefix-sum compaction.
  - No GPU radix sort.
  - No indirect draw path.
- After that rollback, the current shared-preset captures show:
  - Rerun CPU is visually correct for the chair scene.
  - Rerun compute is visually close to Rerun CPU again.
  - The remaining disagreement versus Brush is now mostly background/tone/blending rather than gross geometry failure.
- We added an explicit renderer mode switch:
  - `--renderer-path auto`
  - `--renderer-path cpu`
  - `--renderer-path compute`
- We also added a reproducible comparison task:
  - `pixi run compare-chair`
  - outputs under `.artifacts/render_compare/`

## Practical conclusion

- The current stable architecture is:
  - CPU world-space cache and CPU depth ordering
  - GPU compute projection on capable backends
  - CPU fallback on constrained backends
- This is simpler, correct, and fast enough to keep iterating from.
- The earlier attempt to move compaction/sort to GPU was too much change at once for the current parity bar.

## Next step

1. Keep `pixi run compare-chair` as the image-regression gate.
2. Keep `pixi run bench-reference` as the performance gate.
3. Only reintroduce GPU compaction in a narrow incremental step:
   - first compact without changing ordering
   - compare against Brush and CPU mode
   - only then consider GPU ordering/binning again

## Pixi portability learnings

- The first macOS portability pass should not hide fixed commands behind shell wrappers.
- Pixi already supports platform-aware task commands through task templating, so the cleaner split is:
  - fixed example/benchmark tasks live directly in `pixi.toml`
  - thin shell wrappers remain only for passthrough argument-forwarding tasks like `view-ply` / `bench-ply`
  - shell scripts also still make sense for multi-process capture pipelines like `compare-chair`
- `pixi.toml` now targets:
  - `linux-64`
  - `osx-64`
  - `osx-arm64`
- Linux-only native packages were moved under `[target.linux-64.dependencies]`.
- The fixed viewer tasks now choose the backend in Pixi:
  - `vulkan` on Linux
  - `metal` on macOS

## Hugging Face dataset artifact flow

- The chair reference should live in the same Hugging Face dataset repo as the source assets:
  - `pablovela5620/splat-dataset`
- Added Pixi tasks:
  - `pixi run download-chair-reference`
- The default remote path is:
  - `viewer_references/brush_chair_30000steps.ply`
- The default local download target is:
  - `.artifacts/hf_assets/viewer_references/brush_chair_30000steps.ply`
- The simplest shape is also the right one here:
  - use the stock `hf` CLI from `huggingface_hub`
  - keep the download logic directly in `pixi.toml`
  - avoid custom helper code unless the CLI becomes limiting
- The chair reference is still checked into the repo, so `pixi run example-chair` works on a fresh clone without any Hub call.
- The download task is optional convenience, not part of the happy path.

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
- Add macOS support later as a separate portability task:
  - extend `pixi.toml` beyond `linux-64`
  - gate Linux-specific native deps
  - verify `pixi run view-ply` on Apple Silicon / Metal
- The vendored Brush patch for extensionless Nerfstudio frame paths should be preserved until it is upstreamed or replaced.
- For dense high-quality exports, the next matching work should focus on the projected covariance/radius path, opacity tuning, exact camera bridge behavior, and moving per-frame prep to GPU, not on SH decode.
- For dense high-quality exports, the next performance step is still GPU compute for projection/culling/SH/compaction. The current P1 work removes obvious CPU waste, but the chair scene is still fundamentally too heavy for a CPU-prep pipeline.
- The next clean step from here is:
  - port the same Brush-style pixel-space covariance / blur / extent math into `shader/gaussian_project.wgsl`
  - validate compute mode on a backend where the app reports `Renderer path: compute`
  - then move the remaining depth ordering off CPU
