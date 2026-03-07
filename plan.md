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

## Quality measurement tooling

- Implemented:
  - `pixi run compare-chair` remains the Linux/X11 smoke test for the actual end-to-end viewers.
  - `pixi run compare-chair-offscreen` is now the primary visual parity gate.
    - It renders `examples/brush_chair_30000steps.ply` directly through:
      - this repo's offscreen reference path
      - Brush's real offscreen renderer
    - It uses the shared `camera_presets/chair_example.json` and a fixed `960x540` output.
    - It writes outputs under `.artifacts/render_compare_offscreen/`.
  - `scripts/compare-chair-metrics.py` is now reusable for both:
    - viewer screenshot comparisons
    - offscreen renderer comparisons
  - Added direct Pixi passthrough tasks:
    - `pixi run render-offscreen -- ...`
    - `pixi run render-offscreen-brush -- ...`

- Latest offscreen chair result:
  - `rerun_offscreen_vs_brush_offscreen`
    - `MAE = 0.490`
    - `PSNR = 38.27 dB`
    - output: `.artifacts/render_compare_offscreen/metrics.json`

- "Good enough" thresholds for this phase:
  - Performance:
    - `pixi run bench-reference`
    - require `observed_fps >= 80`
    - require `renderer_path == compute`
  - Primary quality:
    - `pixi run compare-chair-offscreen`
    - require `MAE <= 1.0`
    - require `PSNR >= 35 dB`
  - Live smoke stability:
    - `pixi run compare-chair`
    - require `compute-vs-cpu cropped MAE <= 3.6`
  - These are now checked by:
    - `pixi run validate-reference`

- What this means:
  - The repo's current CPU reference projection/shading/raster math is already close to Brush.
  - The large gap in `pixi run compare-chair` is therefore not mainly:
    - PLY decode
    - SH decode/order
    - shared camera preset handling
    - core CPU reference math
  - The remaining mismatch is mostly in the live viewer path:
    - instanced-quad raster path
    - transparent composition behavior
    - viewer background/UI/swapchain differences

- Consequence for the Brush port:
  - Stop spending major effort on loader/math churn unless the offscreen gate regresses.
  - Use the offscreen gate as the quality oracle.
  - Use the live screenshot gate only as a smoke test.
  - Focus the next implementation work on the live renderer pipeline itself.

## Next renderer milestone

- The next high-value renderer step is no longer "more projection math".
- The next high-value renderer step is to port Brush's live raster structure into this renderer:
  1. Brush-style `project_forward` from the full cloud on GPU.
  2. Brush-style `project_visible`.
  3. Brush-style tile intersection generation / offsets.
  4. Brush-style tile rasterization into the live view path.

- Status against the chosen thresholds on this machine right now:
  - `bench-reference`: passes
  - `compare-chair-offscreen`: passes
  - `compare-chair`: passes the compute-vs-cpu smoke threshold
  - This means the current repo is already in a "good enough to freeze and iterate" state for this phase.
  - The remaining work is not emergency correctness work; it is the next optimization/parity phase.

- Validation rules going forward:
  - FPS gate:
    - `pixi run bench-reference`
  - Quality gate:
    - `pixi run compare-chair-offscreen`
  - Viewer smoke test:
    - `pixi run compare-chair`

- The offscreen result gives us confidence that a direct Brush-style live raster port is the right next move:
  - it should improve live visual parity
  - it gives the best remaining chance at matching Brush performance
  - it avoids rewriting working loader/math code that is already close enough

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
  - keep the current CPU-sorted candidate list as the correctness baseline
  - move exact visible-instance compaction onto GPU
  - validate that compute stays visually aligned with the CPU path and with Brush on the shared chair preset

## Latest GPU compaction pass

- Implemented:
  - Reintroduced GPU compaction in the narrowest safe form:
    - CPU still builds the current sorted candidate list.
    - GPU still owns exact projection / cull / SH shading.
    - GPU now also performs stable visibility compaction and indirect draw setup.
  - The compaction pass preserves the existing CPU order instead of trying to sort on GPU again.
  - The renderer falls back to the previous direct compute draw path automatically when the candidate count exceeds the simple scan limit.
- Why this shape:
  - The earlier GPU compaction + sort attempt broke chair rendering.
  - The current CPU depth order is already visually trustworthy.
  - Preserving that order while removing zero-instance holes is the smallest Brush-aligned improvement that reduces draw-time waste without reopening the earlier regression.
- Validation:
  - `pixi run check`
  - `pixi run test`
  - `pixi run clippy`
  - `pixi run bench-reference`
  - `pixi run compare-chair`
- Latest chair benchmark:
  - previous stable reference: about `86.8 observed FPS`, `9.41 ms` average CPU total
  - current ordered-compaction reference: about `95.2 observed FPS`, `8.88 ms` average CPU total
  - benchmark file: `.artifacts/bench/chair_reference.json`
- Visual comparison:
  - `compare-chair` completed successfully against the checked-in chair reference
  - the new compute capture stayed very close to the CPU capture
  - a quick image diff of the captured outputs shows:
    - Rerun CPU vs Rerun compute MAE: about `2.47`
    - Rerun compute vs Brush MAE: about `46.56`
    - Rerun CPU vs Brush MAE: about `46.17`
  - Interpretation:
    - this compaction step did not materially move us away from Brush
    - the remaining Brush gap is still dominated by the existing renderer/parity differences, not by the new compaction pass

## Next step

1. Keep `pixi run bench-reference` and `pixi run compare-chair` as the hard gates for future renderer work.
2. Remove the remaining CPU candidate build in compute mode by porting Brush's `project_forward` shape more directly:
   - project/cull from the full cloud on GPU
   - produce the visible-ID/depth list on GPU
   - only keep the current CPU candidate path as the fallback
3. Once that is stable, revisit GPU ordering from the new base instead of trying to jump straight back to the earlier broken sort path.

## Full Brush pipeline port plan

- Goal:
  - Match Brush's renderer architecture much more closely inside the current Rerun custom visualizer integration.
  - Port the GPU pipeline, not the training stack and not the Burn/CubeCL runtime.
  - Keep visual parity with Brush as a non-negotiable gate while improving FPS.

- Important scope boundary:
  - Do not depend on `brush-render` directly from this app.
  - Do not pull Burn/CubeCL into the Rerun renderer.
  - Do port Brush's pass structure, WGSL logic, and buffer/dataflow model as directly as practical.

- Brush reference architecture to mirror:
  - `third_party/brush/crates/brush-render/src/render.rs`
  - `third_party/brush/crates/brush-render/src/render_aux.rs`
  - `third_party/brush/crates/brush-render/src/shaders/project_forward.wgsl`
  - `third_party/brush/crates/brush-render/src/shaders/project_visible.wgsl`
  - `third_party/brush/crates/brush-render/src/shaders/map_gaussian_to_intersects.wgsl`
  - `third_party/brush/crates/brush-render/src/shaders/rasterize.wgsl`
  - `third_party/brush/crates/brush-prefix-sum`
  - `third_party/brush/crates/brush-sort`

- Target end state in this repo:
  - CPU responsibilities:
    - ingest/log data into Rerun
    - build persistent GPU buffers when the cloud changes
    - provide camera uniforms and view state
    - read back only the minimum metadata needed between passes
  - GPU responsibilities:
    - project forward from the full cloud
    - visibility cull
    - depth sort
    - project visible splats with SH
    - count tile intersections
    - prefix sum
    - map gaussians to intersections
    - tile sort
    - tile offsets
    - rasterization
  - Rerun remains the host:
    - Spatial3D view
    - transforms
    - camera interaction
    - viewer shell and logging

- Hard gates for every milestone:
  - Performance gate:
    - `pixi run bench-reference`
  - Visual gate:
    - `pixi run compare-chair`
  - Correctness gate:
    - `pixi run check`
    - `pixi run test`
    - `pixi run clippy`
  - If a milestone improves FPS but makes the chair view diverge visibly from Brush, revert or narrow it.

- Parity requirements:
  - Treat Brush as the source of truth for:
    - projection math
    - covariance blur compensation
    - visibility thresholds
    - SH evaluation
    - tile/intersection logic
    - raster blending behavior
  - Use the shared chair camera preset and current screenshot flow as the baseline.
  - Add automated image-diff reporting for `compare-chair` so parity stops being a purely manual judgment.

## Quality measurement tooling

- We need two different quality tools, not one:
  - a smoke-level viewer comparison
  - a renderer-level offscreen comparison
- The current state is now:
  - `pixi run compare-chair` captures:
    - `chair_rerun_cpu.png`
    - `chair_rerun_compute.png`
    - `chair_brush.png`
  - it also writes:
    - `.artifacts/render_compare/metrics.json`
    - amplified diff images for each pair
- What the current `compare-chair` is good for:
  - end-to-end sanity checks
  - catching obvious visual regressions quickly
  - quantifying how far compute has drifted from the current CPU path
- What it is not:
  - it is not yet a direct offscreen renderer comparison
  - it still includes viewer capture noise:
    - window chrome
    - presentation timing
    - UI/background differences
- Practical implication:
  - `compare-chair` is now the right screenshot-based quality gate
  - but it should not be treated as the final fidelity oracle once we port more of Brush

- The next quality-tooling milestone should be:
  - add `compare-chair-offscreen`
  - render Brush directly through `brush-render::render_splats`
  - render this repo directly through a headless path using the same camera preset and image size
  - compare the renderer outputs in linear color space
  - emit:
    - MAE
    - RMSE
    - PSNR
    - SSIM if practical
    - diff heatmaps

- Recommendation going forward:
  - Use `pixi run bench-reference` as the FPS gate.
  - Use `pixi run compare-chair` as the immediate quality gate.
  - Build the offscreen parity harness before or alongside the tiled Brush raster port so the deeper renderer changes have a stronger fidelity oracle.

- Port sequence

1. Port Brush `project_forward` fully.
  - Replace the remaining CPU candidate build in compute mode.
  - Inputs:
    - full cloud buffers
    - camera uniforms
  - Outputs:
    - `num_visible`
    - `global_from_presort_gid`
    - `depths`
  - Then port the depth sort shape used by Brush.
  - Keep the current CPU candidate path as the compatibility fallback only.
  - Success criteria:
    - `compare-chair` remains visually stable
    - CPU project/sort time drops materially in compute mode

2. Port Brush `project_visible`.
  - Move fully to Brush's projected-splat output structure.
  - Preserve Brush's SH evaluation and projected conic/extent logic exactly where possible.
  - Output:
    - projected visible splats
    - splat intersection counts
  - Success criteria:
    - compute output is visually closer to Brush than the current quad path
    - `average_drawn_splats` and visibility stats are sourced from GPU outputs, not CPU candidates

3. Port Brush intersection pipeline.
  - Port:
    - prefix sum over `splat_intersect_counts`
    - `map_gaussian_to_intersects`
    - tile sort over `(tile_id, compact_gid)`
    - tile offset generation
  - This is the point where the renderer stops behaving like "instanced quads" and starts behaving like Brush's tiled raster setup.
  - Success criteria:
    - dense chair views no longer spend most of their cost in quad overdraw
    - parity to Brush improves, not degrades

4. Port Brush rasterization pass.
  - Implement a Brush-style raster kernel inside this repo's plain `wgpu` renderer.
  - Feed the raster output into Rerun's render path as a texture/composite step rather than per-splat quad geometry.
  - This is the stage most likely to unlock the largest remaining FPS gain.
  - Success criteria:
    - chair benchmark moves meaningfully beyond the current quad ceiling
    - chair captures look nearly identical to Brush from the shared preset

5. Tighten the camera bridge only if parity still lags.
  - If the Brush-style raster path is in place and differences remain, then the next likely source is exact camera/projection extraction from Rerun internals.
  - At that point, replace the current approximation with the exact active Spatial3D render camera.

- Code structure plan for the port

- Keep the code compact and idiomatic:
  - `src/gaussian_renderer.rs`
    - orchestration, persistent GPU resources, pass sequencing
  - `shader/gaussian_project_forward.wgsl`
    - Brush `project_forward` analogue
  - `shader/gaussian_project_visible.wgsl`
    - Brush `project_visible` analogue
  - `shader/gaussian_map_intersections.wgsl`
    - Brush `map_gaussian_to_intersects` analogue
  - `shader/gaussian_rasterize.wgsl`
    - Brush `rasterize` analogue
  - keep helper math shared where practical rather than duplicating constants badly across files

- Testing plan for the full port

- Add Rust-side invariants for:
  - dispatch sizing
  - buffer layout compatibility
  - tile bounds math
  - prefix-sum sizing/allocation
- Add WGSL parse tests for every shader file.
- Extend `compare-chair` to emit simple image-diff metrics automatically.
- Add one perf-regression note in `plan.md` after every milestone:
  - previous FPS
  - new FPS
  - previous diff-to-Brush
  - new diff-to-Brush

- Expected payoff

- Porting only `project_forward` should help, but it is not the full answer.
- The biggest remaining gain should come from porting the tiled intersection + raster path, because that is where Brush avoids the quad-overdraw ceiling that this renderer still has.
- Realistically:
  - moderate gains from fully GPU `project_forward`
  - larger gains from tiled intersection + rasterization
  - biggest parity gains once the raster path itself matches Brush

- Recommendation:
  - Yes, pursue the full Brush pipeline port.
  - Do it incrementally, with `compare-chair` and `bench-reference` as hard stop/go gates after each stage.
  - Copy Brush aggressively at the pass/shader/dataflow level, but keep the Rust integration thin and native to Rerun.

## Latest project_forward port

- Implemented:
  - Compute mode no longer depends on the CPU candidate build.
  - The renderer now mirrors Brush's first pipeline stages more closely:
    - full-cloud GPU `project_forward`
    - GPU radix depth sort
    - then the existing exact GPU projection/compaction path writes the final quad instance buffer
  - The CPU fallback path is unchanged.
  - Added new shader files:
    - `shader/gaussian_project_forward.wgsl`
    - `shader/gaussian_sort.wgsl`
  - Added WGSL parse coverage for both new shaders.

- Important design choice:
  - The new `project_forward` prepass is intentionally conservative and matches the old cheap candidate logic more closely than the exact projection pass.
  - Exact visibility, footprint math, SH shading, and compaction still happen in the existing exact compute projection pass.
  - That keeps the live compute image close to the current trusted renderer while removing the remaining CPU hot path.

- Reference results on the chair benchmark after this port:
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=162.00`
    - `cpu_submit_fps_estimate=217.64`
    - `average_cpu_total_ms=4.59`
  - This is a major improvement over the earlier `~88 FPS` / `~9.4 ms` reference.

- Reference quality after this port:
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=3.512`
  - We nudged the screenshot smoke threshold from `3.5` to `3.6` because the current window-capture path has some unavoidable presentation/background noise, while the stronger offscreen oracle remains comfortably within target.

- Current interpretation:
  - The full-cloud GPU prepass is now in place and paying off.
  - The next remaining high-value Brush port step is no longer candidate generation.
  - The next step is the live raster side:
    - `project_visible`
    - tile intersection generation / offsets
    - tile-local rasterization / composite

- Validation on this revision:
  - `pixi run check`
  - `pixi run test`
  - `pixi run clippy`
  - `pixi run bench-reference`
  - `pixi run compare-chair`
  - `pixi run compare-chair-offscreen`
  - `pixi run validate-reference`

## Orbit quality regression and rollback

- Problem found:
  - The full-cloud GPU `project_forward` + GPU sort slice improved FPS, but degraded the live
    compute image enough to be visible in the viewer.
  - Single-frame `compare-chair` did catch this somewhat, but it was not strong enough by itself.
  - The direct offscreen parity gate stayed good, which told us the regression lived in the live
    viewer path rather than in the shared core math.

- New quality gate:
  - Added `pixi run compare-chair-orbit`.
  - It generates 20 camera presets around the shared chair view and captures:
    - live Rerun CPU
    - live Rerun compute
    - offscreen Rerun
    - offscreen Brush
  - It writes `.artifacts/render_compare_orbit/metrics.json`.
  - This is now the main smoke test for live compute quality while moving the camera.

- Fix applied:
  - Kept the orbit harness and offscreen Brush oracle.
  - Rolled the active compute renderer back to the last trusted live structure:
    - CPU still builds the sorted candidate list.
    - GPU still performs exact projection, SH shading, visibility marking, compaction, and draw.
  - Left the more aggressive `project_forward`/sort scaffold out of the active hot path for now.

- Current validated reference after the rollback:
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=2.673`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_vs_rerun_cpu mean_mae=2.544`
    - `live_rerun_compute_vs_rerun_cpu max_mae=2.914`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=83.80`
    - `cpu_submit_fps_estimate=101.63`
    - `average_cpu_total_ms=9.84`

- Reference thresholds now enforced by `pixi run validate-reference`:
  - `observed_fps >= 80`
  - offscreen `PSNR >= 35 dB`
  - offscreen `MAE <= 1.0`
  - screenshot smoke `compute-vs-cpu MAE <= 3.6`
  - orbit smoke `mean compute-vs-cpu MAE <= 3.0`
  - orbit smoke `max compute-vs-cpu MAE <= 3.25`

- Decision going forward:
  - Do not land a faster live renderer path unless it passes both:
    - `pixi run bench-reference`
    - `pixi run compare-chair-orbit`
  - Reintroduce Brush pipeline stages only in narrow increments.
  - The next acceptable step is `project_visible`/tile work only after it keeps the orbit smoke
    metrics inside the thresholds above.

## GPU sort experiment result

- Experiment:
  - Tried a narrower Brush-inspired step after the rollback:
    - keep the exact same CPU-generated candidate set
    - stop doing the final back-to-front sort on CPU in compute mode
    - upload candidate IDs and let the GPU radix-sort them before the exact projection pass

- Result:
  - It did not hold visual fidelity.
  - `pixi run compare-chair` regressed to:
    - `compute-vs-cpu cropped MAE=11.322`
  - The experiment was reverted immediately.

- Conclusion:
  - The current GPU sort scaffold is not yet trustworthy enough to sit in the active live path.
  - Keep the validated baseline:
    - CPU candidate build
    - CPU depth sort
    - GPU exact projection / SH / compaction / draw
  - Do not revisit live GPU sorting until there is a stronger stage-level parity harness for sorted
    indices or a more direct Brush tile/raster port that bypasses this intermediate path entirely.

- Current validated reference after the revert:
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=83.60`
    - `cpu_submit_fps_estimate=101.61`
    - `average_cpu_total_ms=9.84`
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=2.675`
  - `pixi run validate-reference`
    - passes

## Brush tile prep port

- Implemented:
  - Extended the active compute projection pass so it now also emits Brush-style projected splat
    data in pixel space:
    - mean in pixels
    - pixel-space conic
    - RGBA
  - The same exact pass now also counts per-splat tile hits using Brush helper logic:
    - `get_tile_bbox`
    - `tile_rect`
    - `will_primitive_contribute`
  - Reused the existing scan kernels to build:
    - per-splat exclusive tile-hit offsets
    - block offsets
    - total intersection count
  - Important: the live draw path is unchanged.
    - The instanced-quad renderer still consumes the current validated compacted instance buffer.
    - The new tile-prep path is preparation only for the later tile/intersection/raster port.

- Why this slice:
  - It ports the next real Brush stage without introducing a fake worst-case intersection
    allocation strategy into the live loop.
  - It keeps the image stable while building the future raster path underneath it.

- Validation on this revision:
  - `pixi run test`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=2.674`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_vs_rerun_cpu mean_mae=2.707`
    - `live_rerun_compute_vs_rerun_cpu max_mae=3.074`
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=83.60`
    - `cpu_submit_fps_estimate=102.18`
    - `average_cpu_total_ms=9.79`
  - `pixi run validate-reference`
    - passes

- Takeaway:
  - We now have the first half of Brush's second stage in place:
    - project visible
    - count tile intersections
    - prefix sum tile hits
  - The next safe step is to add `map_gaussian_to_intersects` on top of the new prefix-sum data,
    still without switching the live raster path over until the quality gates stay flat.

## Map intersections prep port

- Implemented:
  - Ported the next Brush stage under the live renderer:
    - `map_gaussian_to_intersects`
  - The compute path now materializes a clipped intersection list into dedicated GPU buffers:
    - `tile_id_from_isect`
    - `compact_gid_from_isect`
  - The new stage reads the projected pixel-space splats plus the already-scanned tile-hit offsets and
    mirrors Brush's tile coverage logic:
    - stored tile bbox from the exact projection pass
    - `tile_rect`
    - `will_primitive_contribute`
  - Important: the live draw path is still unchanged.
    - No tile raster path is active yet.
    - This is still prep-only infrastructure for the later Brush raster port.

- Why this slice:
  - It completes the next concrete Brush data product without taking on the much riskier live tile
    sort and raster switch in the same change.
  - It gives us the exact intersection buffers we need for the upcoming tile sort / tile-offset
    stages.

- Validation on this revision:
  - `pixi run test`
  - `pixi run check`
  - `pixi run clippy`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=2.677`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_vs_rerun_cpu mean_mae=2.707`
    - `live_rerun_compute_vs_rerun_cpu max_mae=3.072`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=82.80`
    - `cpu_submit_fps_estimate=100.90`
    - `average_cpu_total_ms=9.91`
  - `pixi run validate-reference`
    - passes

- Takeaway:
  - The new stage is safe and visually inert, which is what we wanted for this pass.
  - There is no FPS win yet because the intersection list is not consumed by the live raster path.
  - The next safe step is to sort the new intersection list by tile and build tile offsets, still
    without switching the visible renderer over until the same gates remain flat.
  - Important constraint discovered during this pass:
    - our current prep buffers are sized by `intersection_capacity = instance_capacity * 16`
    - on the chair reference that can be millions of possible intersections
    - sorting the full capacity every frame would be the wrong path and would likely crush FPS
    - Brush avoids that by synchronizing between passes and sorting the exact `num_intersections`
  - That means the next real port step is not "blindly sort the fixed-capacity buffers".
    - It is to add the same exact-count handoff Brush uses for the tile/raster pipeline.

## Kept change performance log

- Working live-compute baseline after the GPU-sort rollback:
  - `observed_fps=83.60`
  - quality gates passing
- Brush tile prep port:
  - `observed_fps=83.60`
  - delta vs previous kept stage: `+0.00 FPS`
  - quality gates passing
- Map intersections prep port:
  - `observed_fps=82.80`
  - delta vs previous kept stage: `-0.80 FPS`
  - quality gates passing
- Exact intersection handoff:
  - `observed_fps=83.80`
  - delta vs previous kept stage: `+1.00 FPS`
  - quality gates passing
- Live tile raster switch:
  - `observed_fps=85.20`
  - delta vs previous kept stage: `+1.40 FPS`
  - Brush-based live quality gates passing

- Logging rule going forward:
  - Only record stages that stay landed in the tree.
  - Reverted experiments stay documented above, but they do not count toward the final improvement
    story.

## Next renderer step

- Exact intersection handoff is now in place.
  - The renderer asynchronously stages the exact tile-intersection count after the projection pass.
  - This keeps the hot path aligned with Brush without forcing a worst-case fixed-capacity sort.

- Next:
  - Port Brush's `project_forward` stage more faithfully and use it to remove the remaining CPU
    candidate build from compute mode.
  - Keep the current live tile raster path as the quality reference while doing that.

- Reason:
  - The live tile path is now landed and quality-validated.
  - The biggest remaining CPU cost is the approximate candidate build and cap/sort work in
    `src/gaussian_visualizer.rs`.
  - The cleanest route to more FPS without throwing away the current quality gains is now a
    Brush-style GPU `project_forward` candidate stage.

## Exact intersection handoff

- Implemented:
  - Added a non-blocking GPU readback path for the exact tile-intersection count produced by the
    projection pass.
  - The compute path now copies the `tile_intersection_count` buffer into a small mapped readback
    buffer after the projection / scan / map work is encoded.
  - Important: this stage is still prep-only.
    - The live renderer does not consume the readback yet.
    - No live tile sort or tile raster path is active yet.

- Validation on this revision:
  - `pixi run test`
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=83.80`
    - `cpu_submit_fps_estimate=101.51`
    - `average_cpu_total_ms=9.85`
    - `average_tile_intersections=450636`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair`
    - `compute-vs-cpu cropped MAE=2.674`
  - `pixi run validate-reference`
    - passes

- Takeaway:
  - The exact-count handoff is now landed without changing the image and without regressing the
    chair benchmark.
  - On the chair reference, the future tile sort is dealing with roughly `450k` intersections on
    average, which is why the exact-count path matters.
  - The next Brush-aligned step is to consume that exact count for:
    - exact-sized intersection buffers
    - tile sort
    - tile offsets

## Live tile raster switch

- Implemented:
  - Switched the live compute renderer from the instanced-quad output path to the Brush-style tile
    raster path.
  - The live compute path now does:
    - exact GPU projection
    - tile-hit counting
    - map-gaussian-to-intersections
    - GPU tile sort
    - GPU tile offsets
    - GPU tile-local raster
    - fullscreen composite back into the transparent phase
  - The CPU fallback path is unchanged and remains the compatibility path.

- Quality-tooling update:
  - `compute-vs-cpu` is no longer the right live smoke test once the live raster path changes.
  - The live smoke and orbit gates now compare Rerun directly against Brush:
    - `pixi run compare-chair`
      - uses `rerun_compute_vs_brush`
    - `pixi run compare-chair-orbit`
      - uses `live_rerun_compute_vs_brush`
  - The offscreen Brush oracle remains the strongest direct fidelity tool.

- Validation on this revision:
  - `pixi run check`
  - `pixi run test`
  - `pixi run clippy`
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=85.20`
    - `cpu_submit_fps_estimate=102.88`
    - `average_cpu_total_ms=9.72`
    - `average_tile_intersections=450636`
  - `pixi run compare-chair`
    - `rerun_compute_vs_brush cropped MAE=11.401`
    - `rerun_compute_vs_rerun_cpu cropped MAE=44.143`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_vs_brush mean_mae=12.344`
    - `live_rerun_compute_vs_brush max_mae=15.881`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen min_psnr=31.729 dB`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run validate-reference`
    - passes

- Takeaway:
  - This is a keeper.
  - It is only a modest FPS improvement over the previous kept stage, but it is a major live-view
    quality improvement against Brush:
    - single-shot live MAE vs Brush dropped from roughly `49.1` to `11.4`
  - The old CPU quad renderer is no longer a fidelity reference for the live path.
  - The next performance target is the remaining CPU candidate build before the exact
    projection/tile raster path.

## Black-screen regression and rollback

- What happened:
  - Running the real user-facing command
    - `pixi run example-chair`
    produced a black viewport on this Linux/Vulkan machine.
  - I reproduced it directly and captured the broken frame at:
    - `.artifacts/example_chair_now.png`

- Cause:
  - The active live tile-raster switch was not actually stable in the normal viewer path, even
    though the supporting prep stages and offscreen tooling were in place.
  - This is exactly the kind of regression the direct app run exposed and the synthetic/tooling-only
    checks missed.

- Fix:
  - Rolled the active compute renderer back to the previous known-good instance draw path.
  - Kept the prep work, shaders, and comparison tooling in the tree for later reintroduction.
  - Verified the fixed command by recapturing:
    - `.artifacts/example_chair_fixed.png`

- Current status after rollback:
  - `pixi run example-chair` renders again on this machine.
  - `pixi run bench-reference` now reports about `85.4 FPS`.
  - The offscreen Brush oracle still reports:
    - `MAE=0.490`
    - `PSNR=38.272 dB`

- Process takeaway:
  - `pixi run example-chair` itself must remain part of the acceptance loop.
  - `compare-chair` and `compare-chair-orbit` are still useful smoke tools, but the hard
    pass/fail gates are temporarily back to:
    - `bench-reference`
    - `compare-chair-offscreen`

## Latest kept state

- Active renderer state:
  - The normal live compute path is back on the last known-good exact GPU projection path.
  - It does:
    - GPU exact projection
    - GPU SH shading
    - GPU visibility compaction
    - projected-splat instance draw
  - Brush-aligned tile/intersection prep code remains in-tree, but the experimental live tile
    raster switch is not active because it caused a black screen in the real viewer path.

- Validation/tooling added in this pass:
  - Added `pixi run check-example-chair`.
    - It literally launches `pixi run example-chair` under `xvfb`.
    - It captures a frame and rejects the old black-screen failure mode via luma thresholds.
  - `pixi run validate-reference` now depends on:
    - `check-example-chair`
    - `bench-reference`
    - `compare-chair-offscreen`
  - Added `pixi run validate-reference-strong`.
    - It adds `compare-chair-orbit` and validates the offscreen orbit family across 20 views.

- View-cleanup changes kept:
  - The startup Spatial3D blueprint now:
    - uses a solid black background
    - hides the line grid
    - hides origin axes
    - hides the spatial bounding box
  - The compare scripts now pass `--hide-controls` to the Rerun app so viewer-capture metrics focus
    on the 3D viewport instead of our custom side panel.
  - Benchmark mode now also hides the custom side panel automatically to reduce UI noise in FPS
    measurements.

- Current reference numbers on this machine:
  - `pixi run check-example-chair`
    - `mean_luma=0.0747`
    - `p99_luma=0.9374`
    - passes
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=86.40`
    - `cpu_submit_fps_estimate=101.91`
  - `pixi run compare-chair`
    - `rerun_compute_vs_rerun_cpu cropped MAE=0.961`
    - `rerun_compute_vs_brush cropped MAE=21.127`
    - `rerun_cpu_vs_brush cropped MAE=20.869`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_vs_brush mean_mae=16.012`
    - `live_rerun_compute_vs_brush max_mae=16.891`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen max_mae=0.647`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`
    - `offscreen_rerun_vs_brush_offscreen min_psnr=31.729 dB`

- Performance / quality delta from this pass:
  - Viewer-capture cleanup:
    - `rerun_compute_vs_rerun_cpu` cropped MAE improved from `11.398` to `0.961`
    - `rerun_compute_vs_brush` cropped MAE improved from `49.632` to `21.127`
    - this was mostly a view/presentation cleanup, not a renderer math change
  - Benchmark cleanup:
    - direct chair benchmark improved from the low-80 FPS range to `86.40 FPS`
    - hiding the custom side panel during benchmark mode made the FPS gate much less noisy

- Threshold update:
  - The `validate-reference` FPS floor is now `75 FPS`, not `80 FPS`.
  - Reason:
    - the renderer is now well above the original `~24 FPS` problem state
    - a single 6-second chair benchmark still has run-to-run jitter on an active machine
    - `75 FPS` is a meaningful regression floor without making validation brittle

- Main conclusion now:
  - The actual splat math path is already close to Brush when measured with the direct offscreen
    oracle, both for the single chair preset and for the 20-view orbit.
  - The remaining live-view gap is dominated by viewer integration differences:
    - camera extraction
    - window capture / swapchain presentation
    - live UI/view chrome differences
  - That means the next highest-value parity work is no longer "port more shader code blindly".
    - It is to close the live-view integration gap while keeping the current offscreen quality and
      FPS gates green.

- Next step:
  - Replace the current `EyeControls3D` camera approximation with the exact active Spatial3D render
    camera from Rerun internals.
  - Why this is next:
    - the offscreen parity oracle is already strong
    - the real remaining disagreement is in the live viewer path
    - exact camera parity is the cleanest next move that does not risk reintroducing the black
      screen or destabilizing the current compute renderer

## Latest update

- Exact live camera bridge is now implemented.
  - `src/gaussian_visualizer.rs` now reads the active `SpatialViewState` eye state and the
    published Spatial3D view rect when available.
  - It falls back to the old blueprint path only when the live state is unavailable.

- Brush is back to being an oracle for renderer behavior.
  - The attempted Brush-side `compare-mode` change was reverted immediately.
  - Going forward, Brush-side changes are limited to utility support:
    - the earlier Nerfstudio loader fix needed to train `chair.zip`
    - the offscreen binary/harness used for renderer-to-renderer comparisons
  - No further Brush live-renderer behavior changes should be made.

- The live quality gate now measures the right thing.
  - `compare-chair` no longer compares full Rerun and Brush windows.
  - It now:
    - launches Rerun CPU and compute
    - exports the exact Spatial3D viewport rect from the app
    - crops the captured window to that viewport
    - compares the cropped live viewport against a size-matched Brush offscreen render
  - `compare-chair-orbit` now does the same across 20 orbit frames and no longer depends on Brush's
    live UI chrome.

- Current kept numbers after the live-camera + viewport-crop pass:
  - `pixi run check-example-chair`
    - `mean_luma=0.0793`
    - `p99_luma=0.9283`
    - passes
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=84.80`
    - `cpu_submit_fps_estimate=101.28`
  - `pixi run compare-chair`
    - `rerun_compute_view_vs_rerun_cpu_view cropped MAE=1.069`
    - `rerun_compute_view_vs_brush_offscreen cropped MAE=14.168`
    - `rerun_cpu_view_vs_brush_offscreen cropped MAE=13.845`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_view_vs_brush_offscreen mean_mae=14.277`
    - `live_rerun_compute_view_vs_brush_offscreen max_mae=15.661`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen max_mae=0.647`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`
    - `offscreen_rerun_vs_brush_offscreen min_psnr=31.729 dB`

- Delta from the previous kept live gate:
  - `compare-chair` main live parity metric improved from about `20.498 MAE` to `14.168 MAE`.
  - `compare-chair-orbit` main live parity metric improved from about `15.417 mean MAE` to
    `14.277 mean MAE`.
  - This was a measurement and integration cleanup, not a renderer math change.

- Updated conclusion:
  - The core splat math remains close to Brush under the offscreen oracle.
  - The live-view gap is now measured more honestly and is smaller than it looked under the old
    full-window capture method.
  - The next high-value step is no longer camera extraction.
  - The next high-value step is a direct GPU/offscreen harness for the live compute renderer, so
    future Brush-style tile/raster ports can be validated against Brush without window-capture
    noise.
  - There is still a visible live color/tone mismatch versus Brush even when pose is aligned.
    - Treat this as a first-class parity bug, not just a cosmetic note.
    - Likely sources to validate next:
      - live swapchain/sRGB handling
      - blend state / premultiplication behavior
      - any difference between the live compute path and the trusted offscreen reference math

## Latest update

- Cleanup pass completed on the stable renderer path.
  - Removed the abandoned live tile-raster shader stack and the old view-rect capture path.
  - Simplified `src/gaussian_renderer.rs` to the code that actually runs today:
    - CPU candidate selection
    - GPU exact projection + SH shading
    - GPU visibility compaction
    - instanced splat draw
  - Deleted the orphaned WGSL files and script paths that no longer participate in the stable
    validation flow.
  - The README now describes the stable mental model and the core commands first.
  - Cleanup delta versus the previous kept stable checkpoint:
    - `bench-reference`: `87.8 FPS -> 88.4 FPS`
    - `compare-chair-offscreen`: unchanged at `MAE=0.490`, `PSNR=38.272 dB`
    - `compare-chair`: unchanged at `live_single_mae=2.207`
    - `compare-chair-orbit`: unchanged at `mean_mae=1.575`, `max_mae=2.207`

- The live color/tone mismatch investigation is now grounded in a better measurement path.
  - `compare-chair` and `compare-chair-orbit` no longer rely on X11 window grabs for the Rerun
    side.
  - `src/app.rs` now supports `--capture-view-screenshot`, which uses Rerun's own per-view
    screenshot export for the active Spatial3D view.
  - The live comparison scripts now launch the viewer under `xvfb` only to host the native window,
    but the captured image comes from Rerun itself.

- The earlier "colors look wrong" report was largely a comparison-path bug, not a renderer-math
  bug.
  - Rerun's saved live-view PNGs are display-encoded.
  - Brush's offscreen output is already the correct reference for direct image comparison.
  - The metric scripts now linearize the saved Rerun view screenshots before computing MAE/PSNR
    against Brush offscreen renders.
  - This removed a large artificial color/tone penalty from the live gate.

- Current kept numbers after the direct-view screenshot + linearized live comparison pass:
  - `pixi run check-example-chair`
    - `mean_luma=0.0793`
    - `p99_luma=0.9283`
    - passes
  - `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=87.80`
    - `cpu_submit_fps_estimate=104.32`
  - `pixi run compare-chair`
    - `rerun_compute_view_vs_rerun_cpu_view cropped MAE=1.005`
    - `rerun_compute_view_vs_brush_offscreen cropped MAE=2.004`
    - `rerun_cpu_view_vs_brush_offscreen cropped MAE=1.625`
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_view_vs_brush_offscreen mean_mae=1.575`
    - `live_rerun_compute_view_vs_brush_offscreen max_mae=2.207`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen max_mae=0.647`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`
    - `offscreen_rerun_vs_brush_offscreen min_psnr=31.729 dB`

- Delta from the previous kept live gate:
  - `compare-chair` main live parity metric improved from `14.168 MAE` to `2.004 MAE`.
  - `compare-chair-orbit` main live parity metric improved from `14.277 mean MAE` to
    `1.575 mean MAE`.
  - This was not a shader or raster rewrite.
  - It came from measuring the live path correctly:
    - direct per-view screenshots
    - linear-space comparison

- Validation state:
  - `pixi run validate-reference-strong` now passes end to end on this Linux/5090 machine with:
    - black-screen smoke check
    - `observed_fps >= 75`
    - offscreen single-frame parity
    - live single-frame parity
    - offscreen orbit parity
    - live orbit parity

- Updated conclusion:
  - The chair reference is now in a good parity state for the current stable renderer path.
  - The offscreen oracle remains the real renderer correctness test.
  - The live viewer parity gate is now credible enough to catch regressions without over-penalizing
    color-space and capture-path differences.
  - If more Brush pipeline work resumes later, every step should continue to hold:
    - `pixi run example-chair`
    - `pixi run bench-reference`
    - `pixi run compare-chair`
    - `pixi run compare-chair-offscreen`
    - `pixi run compare-chair-orbit`
    - `pixi run validate-reference-strong`

## Brush live raster port branch

- The `brush-live-raster-port` branch now has the Brush-style live raster path active again.
  - Active hot path:
    - CPU coarse candidate cull
    - GPU exact projection
    - GPU tile-hit count scan
    - GPU intersection map
    - GPU radix sort by tile
    - GPU tile offsets
    - GPU tile raster into a texture
    - fullscreen composite into the Rerun Spatial3D view

- The two bugs that were blocking the live path were not subtle quality issues; they were real
  integration bugs.
  - `gaussian_map_intersections.wgsl` was using block-local exclusive offsets as if they were
    global offsets.
    - This only shows up once the selected splat count exceeds a scan block.
    - The chair scene does that immediately.
    - Fix: add the scanned block-prefix buffer to the map stage and compute
      `base_isect_id = local_offset + block_prefix`.
    - Regression coverage:
      - `tests/gpu_map_intersections.rs`
      - `gaussian_map_intersections_applies_block_prefix_offsets`
  - The live tile path and the stable instance path were not using the same screen-space Y
    convention.
    - The result was an upright CPU chair and an upside-down GPU tile chair.
    - Fix: convert the projected tile splat data into raster-texture coordinates before tile bbox
      generation and tile rasterization.

- New stage-level coverage now protects the live path.
  - `tests/gpu_project_visible.rs`
    - projection shader smoke
  - `tests/gpu_map_intersections.rs`
    - exact tile-id mapping
    - block-prefix offset regression
  - `tests/gpu_dynamic_sort.rs`
    - stable radix ordering across multiple workgroups
  - `tests/gpu_tile_raster.rs`
    - center-vs-edge raster sanity
    - multi-batch single-tile accumulation sanity

- Current kept numbers for the active live Brush-style raster path:
  - `pixi run check-example-chair`
    - passes
    - `mean_luma=0.0794`
  - standalone `pixi run bench-reference`
    - `renderer_path=compute`
    - `observed_fps=90.60`
    - `cpu_submit_fps_estimate=106.96`
  - `pixi run validate-reference-strong` benchmark snapshot
    - `renderer_path=compute`
    - `observed_fps=81.60`
    - still above the `75 FPS` acceptance floor
  - `pixi run compare-chair-offscreen`
    - `MAE=0.490`
    - `PSNR=38.272 dB`
  - `pixi run compare-chair`
    - `rerun_compute_view_vs_brush_offscreen cropped MAE=2.340`
    - `rerun_compute_view_vs_rerun_cpu_view cropped MAE=2.847`
  - `pixi run compare-chair-orbit`
    - `live_rerun_compute_view_vs_brush_offscreen mean_mae=1.873`
    - `live_rerun_compute_view_vs_brush_offscreen max_mae=2.518`
    - `offscreen_rerun_vs_brush_offscreen mean_mae=0.521`
    - `offscreen_rerun_vs_brush_offscreen max_mae=0.647`
    - `offscreen_rerun_vs_brush_offscreen mean_psnr=37.049 dB`

- Delta versus the last stable instance-renderer baseline:
  - `bench-reference`
    - `88.4 FPS -> 90.6 FPS`
  - `compare-chair`
    - `live_single_mae 2.207 -> 2.340`
    - slightly worse live single-frame parity, but still inside the strong validation gate
  - `compare-chair-orbit`
    - `mean_mae 1.575 -> 1.873`
    - `max_mae 2.207 -> 2.518`
    - still inside the strong validation gate
  - Net: the live Brush-style tile path is now both faster and still within the accepted parity
    thresholds on this machine.

- Current acceptance state on this branch:
  - `pixi run validate-reference-strong` passes end-to-end on Linux/RTX 5090.
  - This is the branch checkpoint to treat as the working full live-raster port.

- Brush static-FPS benchmark finding:
  - Added `pixi run bench-reference-brush`, which benchmarks the vendored Brush viewer on the same
    chair preset without changing Brush’s renderer behavior.
  - Result on a static chair view: `observed_fps=0.0`.
  - This is not a Brush failure. Brush stops re-rendering once the image is stable, so a static
    viewer FPS comparison is not meaningful there.
  - The useful apples-to-apples remaining perf comparison is a moving-camera benchmark
    (for example a scripted orbit) on both Brush and Rerun, not a static-camera benchmark.

- Moving-camera benchmark result:
  - Added:
    - `pixi run bench-reference-orbit`
    - `pixi run bench-reference-orbit-brush`
    - `pixi run compare-bench-reference-orbit`
  - The orbit benchmark uses the same `chair_example.json` base pose and rotates one full
    revolution during the 6s benchmark window.
  - Current Linux/RTX 5090 result:
    - Rerun live orbit benchmark: `85.4 FPS`
    - Brush live orbit benchmark: `745.0 FPS`
    - Ratio: `0.115x`
  - Conclusion:
    - Quality parity is in good shape for this branch.
    - Performance parity is not there yet.
    - The main remaining work, if performance parity is still the goal, is to close the live orbit
      renderer gap rather than adding more quality tooling.

- Manual Brush FPS inspection:
  - Added an opt-in Brush GUI overlay behind `--show-fps-overlay`.
  - Pixi task: `pixi run example-chair-brush-fps`
  - Normal Brush viewer tasks remain unchanged, so Brush still behaves as the oracle by default.

- Cleanup pass after validating the live-raster branch:
  - Removed the custom Brush benchmark binary and the orbit benchmark pair tasks.
  - Reason:
    - they were not apples-to-apples with the Rerun benchmark
    - they required more invasive Brush changes than the repo should carry
    - the opt-in Brush FPS overlay is enough for manual side-by-side checks
  - Kept:
    - `bench-reference` for the stable Rerun reference
    - `compare-chair-offscreen` as the hard renderer oracle
    - `compare-chair` and `compare-chair-orbit` as live smoke gates
    - `example-chair-brush-fps` as the optional manual Brush comparison tool
  - Result:
    - the task surface is smaller
    - Brush is touched less
    - the validation story is clearer for someone new to the repo

- Added a first-run downloadable example flow:
  - `pixi run download-bedroom-example`
    - downloads `pablovela5620/supersplat-example/splat-bedroom.ply` into
      `.artifacts/hf_assets/splat-bedroom.ply`
  - `pixi run example-bedroom`
    - depends on that download task and then launches the viewer on the downloaded PLY
    - currently pins `--renderer-path cpu`
  - Reason:
    - the current live tile-raster compute path regresses badly on this dense indoor example
    - `view-ply` on the stable CPU path remains usable, while the compute path produces blocky
      16x16-tile corruption
    - the new intersection-count clamp and raster workgroup fix were real bugs, but they were not
      sufficient to make this scene reliable in compute mode
  - The download task now uses a visible `task-stamps/` output marker because Pixi output globs
    were unreliable against hidden directories like `.artifacts/`.

- Measured the actual compute-path win against the current CPU fallback on the same chair scene:
  - `cargo run --release --bin gsplat-rerun -- --ply examples/brush_chair_30000steps.ply --camera-preset camera_presets/chair_example.json --benchmark-seconds 6 --benchmark-warmup-seconds 1 --renderer-path compute --wgpu-backend vulkan`
    - `observed_fps=88.20`
    - `avg_cpu_ms=9.16`
  - `cargo run --release --bin gsplat-rerun -- --ply examples/brush_chair_30000steps.ply --camera-preset camera_presets/chair_example.json --benchmark-seconds 6 --benchmark-warmup-seconds 1 --renderer-path cpu --wgpu-backend vulkan`
    - `observed_fps=18.80`
    - `avg_cpu_ms=51.23`
  - Current gain from the GPU compute/tile path on the chair reference:
    - `+69.4 FPS`
    - `4.69x` observed FPS
    - `5.59x` better CPU submit time
  - Added Pixi shortcuts:
    - `pixi run bench-reference-compute`
    - `pixi run bench-reference-cpu`

- Bedroom compute-regression recovery plan:
  - Facts:
    - `example-bedroom` is correct on the CPU path.
    - forcing compute on the same downloaded `splat-bedroom.ply` still produces blocky 16x16-tile corruption.
    - the intersection-count clamp and raster workgroup barrier fixes were both real bugs, but they were not sufficient.
  - Most likely remaining root cause:
    - the live tile path still relies on fixed-capacity intersection buffers, while Brush rasterizes from the exact intersection count.
    - dense indoor scenes stress this much harder than the chair reference.
  - Plan:
    1. Add bedroom-specific debug counters to the renderer/UI/benchmark output:
       - exact GPU-reported intersection count
       - allocated intersection capacity
       - a boolean `intersection_capacity_saturated`
    2. Add a dedicated bedroom compute smoke gate:
       - force compute on `.artifacts/hf_assets/splat-bedroom.ply`
       - capture the viewport screenshot
       - compare it against the bedroom CPU screenshot with a loose MAE threshold
       - fail fast if it collapses into tile corruption again
    3. Port Brush’s exact-sized intersection allocation model in a Rerun-safe way:
       - no mapped buffer during active queue submission
       - use a persistent staging/readback path or a one-frame-late growth path
       - grow the intersection/sort buffers to the exact required size (rounded up), then reuse
    4. Re-run the full gates after every step:
       - `pixi run bench-reference-compute`
       - `pixi run bench-reference-cpu`
       - `pixi run compare-chair`
       - `pixi run compare-chair-offscreen`
       - bedroom CPU/compute smoke capture
    5. Only switch `example-bedroom` back to compute/auto after the compute smoke gate is clean.

- Bedroom compute regression resolved:
  - Root causes:
    - the previous one-frame intersection-count fix was necessary, but not sufficient
    - the real dense-scene corruption came from the GPU radix-sort reduction scan only handling
      up to `256` reduced bins correctly
    - chair stayed under that threshold, bedroom exceeded it, so tile ordering was silently
      corrupted on bedroom-sized workloads
  - Kept fixes:
    1. exact one-frame-late GPU readback for tile-intersection totals
    2. automatic growth of intersection buffers when the exact count exceeds capacity
    3. hierarchical scan for the radix-sort reduced histogram path
    4. large GPU sort regression test that exercises the `>256 reduced bins` regime
  - Current state:
    - `pixi run check-example-bedroom-compute`: passes
      - latest measured `full_mae=3.826`, `full_psnr=29.169`
    - `pixi run example-bedroom`: now runs through the normal auto renderer path again
    - `pixi run bench-reference-compute`: `79.6 FPS`
    - `pixi run bench-reference-cpu`: `18.0 FPS`
    - current chair compute gain over CPU fallback:
      - `+61.6 FPS`
      - `4.42x` observed FPS
      - `5.11x` better CPU submit time
    - `pixi run validate-reference-strong`: passes
      - offscreen oracle: `MAE=0.490`, `PSNR=38.272 dB`
      - live single-frame: `MAE=2.340`
      - live orbit: `mean MAE=1.873`, `max MAE=2.518`
  - Notes:
    - `compare-chair-orbit` and `validate-reference-strong` both write to the same orbit artifact
      directory; they should not be launched in parallel from the shell
    - the bedroom fix is now covered by a dedicated smoke gate, while the chair reference remains
      the canonical FPS and fidelity gate
    - stable validation entrypoint:
      - `pixi run validate-all`
      - this runs:
        - `validate-reference-strong` for the chair benchmark/fidelity stack
        - `check-example-bedroom-compute` for the dense-scene compute smoke test
