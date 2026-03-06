# Plan

## Active goals

1. Add view-dependent SH shading to the custom Gaussian splat renderer.
2. Train and export a higher-quality Brush reference PLY from `chair.zip` for side-by-side comparison.
3. Make Brush and Rerun start from the same deterministic camera pose for visual parity checks.

## Camera alignment plan

- Observation:
  - The remaining comparison problem is mostly startup camera mismatch, not obviously bad splat decode.
  - Fresh captures show our viewer and Brush can render the same asset plausibly, but each app boots into a different default pose.
  - Rerun persisted state is already disabled, so the next step is explicit camera seeding, not more state cleanup.

- Concrete control points:
  - Brush already exposes programmatic camera control through `UiProcess::set_cam_transform`, `UiProcess::set_cam_fov`, and `UiProcess::focus_view`.
  - Rerun's Spatial3D eye can be seeded through blueprint `EyeControls3D` components:
    - `position`
    - `look_target`
    - `eye_up`

- Implementation plan:
  1. Introduce one shared `CameraPreset` model in this repo.
     - Store world-space `position`, `look_target`, `up`, and `fov_y_degrees`.
     - Prefer `position` + `look_target` over trying to transfer internal orbit-controller state.
  2. Add a CLI flag for our viewer, e.g. `--camera-preset <path>`.
     - Load the preset before the first frame.
     - Apply it to the active Spatial3D view via `EyeControls3D` blueprint writes.
  3. Add the same preset support to vendored Brush.
     - Either patch the Brush app directly or add a small repo-local wrapper binary.
     - Apply the preset through `UiProcess::set_cam_transform` and `UiProcess::set_cam_fov`.
  4. Add pixi tasks that launch both viewers with the same asset and the same preset.
     - Example: one preset for the small mask scene and one for the chair scene.
  5. Add a headless capture task under `xvfb`.
     - Capture one screenshot from Brush and one from Rerun using the same preset.
     - Use that as the regression check for future renderer changes.

- Important constraint:
  - The shared preset should be defined in scene/world coordinates, not screen-space or app-specific orbit parameters.
  - That keeps it stable across Brush, Rerun, and any future offline comparison renderer.

## Current status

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
- For the smaller `brush_mask_example_50steps.ply` asset, the latest captures suggest the remaining disagreement is dominated by startup camera mismatch plus some residual shading/projection tuning, not a fully broken splat decode path.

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
- For dense high-quality exports, the next matching work should focus on the projected covariance/radius path and camera bridge, not on SH decode.
