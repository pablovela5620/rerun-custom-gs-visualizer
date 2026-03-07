# gsplat-rerun

Thin Gaussian splat viewer built on top of Rerun `0.30.0`.

The repo also includes a small Rerun Python SDK `0.30.0` example that writes the same custom
`GaussianSplats3D` data contract into an `.rrd`, then opens that recording in this custom viewer.

The repo keeps the Rerun-facing shape simple:

`custom archetype -> custom visualizer -> custom renderer`

Inside the renderer, the compute path is Brush-inspired:

- exact GPU projection
- tile intersection build
- tile sort
- tile raster
- final composite

It also keeps a CPU fallback path for backends that cannot run the compute renderer.

## Quick start

Run the main reference scene:

```bash
pixi run example-chair
```

Generate the chair recording from Python and open it in the same custom viewer:

```bash
pixi run example-chair-python
```

Run the dense-scene stress example:

```bash
pixi run example-bedroom
```

Open your own PLY:

```bash
pixi run view-ply -- /absolute/path/to/scene.ply
```

Compare against Brush:

```bash
pixi run view-ply-brush -- /absolute/path/to/scene.ply
```

Pixi will create the environment automatically on first use.

## What it supports

- Static GraphDECO/Brush-style Gaussian `.ply`
- SH shading up to degree 4
- Compute renderer on capable Vulkan/Metal backends
- CPU fallback on constrained backends
- Debug ellipsoid overlay through built-in `Ellipsoids3D`
- Optional COLMAP text sparse overlay

## Architecture

The runtime flow is:

1. `io/*` loads data into `GaussianSet`
2. `GaussianSplats3D` logs it into an in-memory Rerun recording
3. `gaussian_visualizer` queries the archetype inside `Spatial3DView`
4. `gaussian_renderer` runs the compute tile path or CPU fallback
5. The result is composited back into Rerun’s 3D view

For the module map and deeper renderer notes, see [docs/architecture.md](docs/architecture.md).

For the longer-term separation plan toward Python logging and possible upstream Rerun integration,
see [docs/python_splats_plan.md](docs/python_splats_plan.md).

For the concrete Python `.rrd` implementation that works today, see
[docs/python_implementation.md](docs/python_implementation.md).

## Core commands

These are the commands a new engineer usually needs:

```bash
pixi run example-chair
pixi run example-chair-python
pixi run example-bedroom
pixi run view-ply -- /absolute/path/to/scene.ply
pixi run validate-all
```

If you want Brush side-by-side:

```bash
pixi run example-chair-brush
pixi run example-chair-brush-fps
pixi run view-ply-brush -- /absolute/path/to/scene.ply
```

## Dev / research commands

```bash
pixi run check
pixi run test
pixi run fmt
pixi run clippy
pixi run bench-reference
pixi run compare-chair-offscreen
pixi run compare-chair
pixi run compare-chair-orbit
pixi run compare-sh-fixtures
pixi run validate-reference-strong
```

For the full task list:

```bash
pixi task list
```

## Included assets

- [examples/brush_chair_30000steps.ply](examples/brush_chair_30000steps.ply): main performance and fidelity reference
- [examples/brush_mask_example_50steps.ply](examples/brush_mask_example_50steps.ply): smaller checked-in real export
- [examples/synthetic_gaussians.ply](examples/synthetic_gaussians.ply): tiny hand-authored sanity scene
- `example-bedroom`: downloads `pablovela5620/supersplat-example/splat-bedroom.ply` on first use

## Validation

The two important validation commands are:

- `pixi run validate-reference-strong`
- `pixi run validate-all`

For what they run and how the Brush comparisons work, see [docs/validation.md](docs/validation.md).

## Limitations

- Static `.ply` only
- No `.compressed.ply`
- No animated splat timelines
- No COLMAP binary support
- Compute path depends on storage-buffer-capable backends; otherwise the app falls back to CPU
- Exact tonality can still differ slightly from Brush in the live viewer path even when offscreen parity is strong
