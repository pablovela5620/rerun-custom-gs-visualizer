## Python Implementation

This document explains the concrete Python path that already works in this repo today.

It is intentionally about the current implementation, not the longer-term upstream plan in
[python_splats_plan.md](python_splats_plan.md).

### Goal

The Python example does **not** render splats directly from Python.

Instead it:

1. reads a Gaussian `.ply`
2. converts it into the same custom `GaussianSplats3D` component contract used by the Rust app
3. writes that data to a `.rrd`
4. opens the `.rrd` in the native Rust viewer
5. lets the existing Rust custom visualizer + renderer do the rendering

That keeps the Python side simple and lets it reuse the existing renderer unchanged.

### Files involved

- [examples/python_log_chair.py](../examples/python_log_chair.py)
  - Python loader + logger
- [src/gaussian_archetype.rs](../src/gaussian_archetype.rs)
  - source of truth for the custom component names
- [src/app/cli.rs](../src/app/cli.rs)
  - adds `--rrd`
- [src/app/mod.rs](../src/app/mod.rs)
  - loads the external recording into the embedded Rerun viewer

### Runtime flow

The end-to-end flow for:

```bash
pixi run example-chair-python
```

is:

1. Pixi runs [examples/python_log_chair.py](../examples/python_log_chair.py)
2. The script reads `examples/brush_chair_30000steps.ply`
3. The script decodes:
   - centers
   - quaternions
   - scales
   - opacities
   - degree-0 colors
   - optional SH coefficients
4. The script logs those arrays as described component batches into
   `.artifacts/python_rrd/chair_python.rrd`
5. The Rust app launches with `--rrd .artifacts/python_rrd/chair_python.rrd`
6. The embedded Rerun viewer loads that recording
7. The custom `GaussianSplatVisualizer` queries the custom components and hands them to the
   renderer

### Why this works

The important detail is that the Python script logs the **same component descriptors** that the
Rust custom archetype expects.

Those component names are:

- `GaussianSplats3D:centers`
- `GaussianSplats3D:quaternions`
- `GaussianSplats3D:scales`
- `GaussianSplats3D:opacities`
- `GaussianSplats3D:colors`
- `GaussianSplats3D:sh_coefficients`

The Rust visualizer does not care whether those batches came from:

- the Rust PLY loader
- another Rust process
- the Python SDK

It only cares that the recording contains those components with the expected shapes and types.

### Data mapping

The Python script mirrors the Rust PLY loader semantics closely.

#### Centers

- logged as `rerun.components.Translation3D`

#### Quaternions

- source PLY stores rotation as `rot_0..3`
- the loader interprets that as `wxyz`
- Python converts that into `xyzw`
- quaternions are normalized before logging

#### Scales

- source PLY stores `scale_0..2` in log-space
- Python applies `exp(...)`
- logged as `rerun.components.Scale3D`

#### Opacity

- source PLY stores opacity in logit space
- Python applies `sigmoid(...)`
- logged as `rerun.components.Opacity`

#### Colors

- if `f_dc_0..2` are present:
  - treat them as SH degree-0 coefficients
  - convert them to RGB with the same `SH_C0` decode used by Rust
- otherwise if `red/green/blue` are present:
  - use those directly

#### SH coefficients

- when available, Python packs them into a tensor with shape:
  - `[splat, coefficient, channel]`
- logged as `rerun.components.TensorData`

### The important gotcha: app id

The Python recording must use the **same Rerun application id** as the Rust viewer:

- `gsplat-rerun`

That is why [examples/python_log_chair.py](../examples/python_log_chair.py) does:

```python
rr.init("gsplat-rerun", recording_id="python-chair", spawn=False)
```

This matters because the native app sends a startup blueprint that creates the custom Spatial3D
view. If the Python `.rrd` uses a different application id, the viewer treats it as a different app
namespace and the custom view/blueprint does not attach. The result is an empty or black 3D view.

So:

- `application_id` must match the Rust viewer app id
- `recording_id` can be different

### Why the example writes an `.rrd` instead of streaming live

Using an `.rrd` file keeps the boundary clean:

- Python only needs to produce valid logged data
- Rust only needs to consume valid logged data

That makes the path easier to debug and easier to reuse later from notebooks, scripts, or data
pipelines.

### Validation

The Python path now has its own smoke task:

```bash
pixi run check-example-chair-python
```

This does **not** just check that a window opened.

It launches the Rust viewer on the Python-generated `.rrd` and asks Rerun to save a direct
per-view screenshot of the Spatial3D view, then verifies that the result is not blank.

### What this is good for

This path is useful when you want:

- Python to generate splat recordings
- the existing Rust renderer to stay the source of truth
- a minimal bridge toward future first-class Python support

It is not yet the same as an official generated SDK type like:

```python
rr.log("world/splats/main", rr.Splats3D(...))
```

But it proves the core idea:

- Python can log the same splat contract
- the Rust viewer can render it without a separate Python renderer
