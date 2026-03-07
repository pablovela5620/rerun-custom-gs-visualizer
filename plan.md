# Plan

## Current baseline

- Stable viewer command:
  - `pixi run example-chair`
- Stable validation commands:
  - `pixi run validate-all`
  - `pixi run bench-reference`
  - `pixi run compare-chair`
  - `pixi run compare-chair-offscreen`
  - `pixi run compare-chair-orbit`
  - `pixi run check-example-bedroom-compute`
  - `pixi run compare-sh-fixtures`

### Latest kept metrics

- Chair performance:
  - `bench-reference`: `renderer_path=compute`, `observed_fps=87.2`, `avg_cpu_ms=9.70`
- Chair fidelity:
  - `compare-chair-offscreen`: `MAE=0.490`, `PSNR=38.272 dB`
  - `compare-chair`: live compute vs Brush offscreen `MAE=2.340`
  - `compare-chair-orbit`: live compute vs Brush offscreen `mean MAE=1.873`, `max MAE=2.518`
- Dense-scene compute smoke:
  - `check-example-bedroom-compute`: `MAE=3.826`, `PSNR=29.169 dB`
- SH fixture parity:
  - `sh_dc_only_center`: `MAE=0.020`, `PSNR=63.352 dB`
  - `sh_degree1_pos_x`: `MAE=0.031`, `PSNR=61.978 dB`
  - `sh_degree1_neg_x`: `MAE=0.016`, `PSNR=65.951 dB`
  - `sh_degree2_mixed_center`: `MAE=0.024`, `PSNR=64.218 dB`

## What is already done

- Native Rust app embedding/extending Rerun `0.30.0`
- Custom `GaussianSplats3D` archetype
- Custom visualizer inside `Spatial3DView`
- Working GPU renderer with CPU fallback
- GraphDECO/Brush-style static `.ply` loading
- SH loading and shading
- Debug ellipsoid overlay
- COLMAP sparse overlay
- Shared camera presets for Rerun and Brush
- Cross-platform Pixi flow for Linux and Apple Silicon macOS
- Dense-scene regression coverage via the bedroom example
- Brush-based fidelity oracles:
  - offscreen scene compare
  - orbit compare
  - SH-only fixture compare

## What we know now

### SH is not the remaining problem

- The SH-only fixture oracle is already very tight.
- Offscreen full-scene parity is already very strong.
- The remaining visual difference is not coming from:
  - SH basis order
  - DC decode
  - `f_rest_*` ordering
  - CPU-vs-GPU SH drift

### The remaining gap is in the live compute path

- Live CPU is closer to Brush than live compute.
- The remaining mismatch is small but real.
- The visible symptom is better described as slightly flatter / softer / less deep than Brush, not as a major hue error.

### Dense-scene compute is stable again

- The bedroom scene is a required regression target now.
- `example-bedroom` should keep working in compute mode.

## Hypotheses already tested and rejected

- Early raster quantization in the compute tile path:
  - Tried a float intermediate raster target.
  - It did not improve live parity and reduced performance.
  - Do not keep this change.
- Using the UI alpha discard threshold and effective opacity in the tile raster:
  - It did not improve the live compute-vs-Brush metrics.
  - It slightly hurt the stable baseline.
  - Do not keep this change.

## Active issue

The remaining live-compute mismatch is most likely in projected footprint / coverage / composite behavior, not in SH or PLY decode.

The strongest evidence:

- Live compute vs live CPU is still measurably different.
- Live compute vs Brush is worse than live CPU vs Brush.
- Offscreen CPU reference vs Brush is already strong.

That means the next useful work is not more SH tuning. It is stage-level parity for the live compute renderer.

## Active plan

1. Keep the current stable baseline unchanged.
   - Do not keep renderer changes unless they pass all existing gates.

2. Add a direct CPU-vs-GPU projection parity test.
   - Compare the compute `project_main` outputs against the Rust projection math for a batch of fixed gaussians.
   - Validate:
     - projected center
     - projected radius / extent
     - conic / inverse covariance
     - tile bbox
     - tile hit count
   - Goal:
     - localize whether the remaining live gap is in projection/footprint generation before touching raster/composite again.

3. If projection parity is good, compare the live compute raster stage against the same projected inputs on CPU.
   - Focus on:
     - coverage threshold
     - alpha/transmittance accumulation
     - tile sorting stability
     - final composite behavior

4. Keep the same gates for every kept change.
   - Performance:
     - `pixi run bench-reference`
   - Fidelity:
     - `pixi run compare-chair-offscreen`
     - `pixi run compare-chair`
     - `pixi run compare-chair-orbit`
     - `pixi run compare-sh-fixtures`
   - Stability:
     - `pixi run check-example-chair`
     - `pixi run check-example-bedroom-compute`
     - `pixi run validate-all`

## Hard constraints

- Brush remains the oracle.
- Do not change Brush except for explicitly opt-in local tooling that does not alter its default renderer behavior.
- Do not keep speculative renderer changes that worsen the stable metrics.
- Keep Linux and Apple Silicon macOS usable through Pixi.

## Finish line for this phase

This phase is done when all of the following remain true at the same time:

- `pixi run validate-all` passes
- `bench-reference` stays at the current high-performance baseline or better
- `compare-chair-offscreen` stays inside the current strong offscreen parity band
- the live compute-vs-Brush gap is reduced without regressing the bedroom compute smoke
