# Python Splats Plan

This document describes how to separate the Rerun-facing parts of this repo from the
renderer/shader/compute parts so the Gaussian splat stack can be:

- easier to test in isolation
- easier to upstream into `rerun-io/rerun`
- eventually loggable from Python in a way that could become `rr.log(..., rr.Splats3D(...))`

## Goal

The long-term target is:

- a clean renderer core that does not depend on Rerun view/query internals
- a thin Rerun adapter around that renderer
- a stable splat schema/archetype that could later be code-generated into both Rust and Python

The important distinction is:

- **near-term Python support**: Python logs the same custom components/archetype shape our Rust
  visualizer already understands
- **long-term official support**: Rerun owns the schema, code-generates SDK types, and exposes a
  first-class Python API such as `rr.Splats3D(...)`

## What the repo already has

Today the code is already close to the right shape:

- [scene.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/scene.rs)
  - canonical Gaussian data model
  - loader-normalized `GaussianSet`
  - renderer-facing `RenderGaussianCloud`
- [gaussian_archetype.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_archetype.rs)
  - custom Rerun archetype definition
  - stable component descriptors
- [gaussian_visualizer.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_visualizer.rs)
  - Rerun query layer
  - camera extraction
  - transform lookup
  - candidate set construction
  - handoff to renderer
- [gaussian_renderer/mod.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer/mod.rs)
  - CPU fallback
  - compute/tile path
  - GPU resource management
- [app/](/home/pablo/0Dev/personal/gsplat-rerun/src/app)
  - app glue, loading, benchmarking, capture, UI

That is already the right high-level pipeline:

`schema -> visualizer adapter -> renderer core`

## The boundaries we should make explicit

### 1. Schema / logged data boundary

This is the contract between logging and visualization.

It should answer:

- what components define a splat cloud?
- what are their exact names?
- what are their element types?
- which ones are required vs optional?
- what shape does SH data take?

Today that contract lives in:

- [gaussian_archetype.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_archetype.rs)

Target:

- keep the descriptor names stable and documented
- make this layer independent from the renderer implementation
- treat it as the future cross-SDK contract

### 2. Renderer-core boundary

This is the contract between any front-end adapter and the actual splat renderer.

It should answer:

- what data shape does the renderer consume?
- what camera/projection struct does it need?
- what per-frame controls does it need?
- what outputs/diagnostics does it produce?

Today that contract mostly lives in:

- [scene.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/scene.rs)
- [camera.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/camera.rs)
- [projection.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/projection.rs)
- [sh.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/sh.rs)
- [gaussian_renderer/](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_renderer)

Target:

- renderer core should depend on:
  - `RenderGaussianCloud`
  - `CameraApproximation`
  - renderer settings / limits
- renderer core should not know about:
  - entity paths
  - Rerun query objects
  - blueprint/property systems
  - egui app state

### 3. Rerun adapter boundary

This is the contract between Rerun and the renderer.

It should answer:

- how archetype batches are decoded into a renderer cloud
- how transforms/cameras/visibility are derived from the current view
- how draw data is handed back into Rerun’s rendering pipeline

Today that logic lives mostly in:

- [gaussian_visualizer.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/gaussian_visualizer.rs)

Target:

- keep this layer thin and Rerun-specific
- keep it close to the official custom visualizer example shape
- avoid leaking Rerun view-system details into the renderer core

### 4. App/tooling boundary

This is everything that should *not* be part of the future reusable splat integration:

- native app shell
- CLI
- file loading UI
- benchmarks
- screenshot/oracle tooling

Today that is mostly:

- [app/](/home/pablo/0Dev/personal/gsplat-rerun/src/app)
- [src/bin/offscreen_render.rs](/home/pablo/0Dev/personal/gsplat-rerun/src/bin/offscreen_render.rs)
- `scripts/*`

Target:

- keep this separate from the core reading path
- allow the renderer + adapter to be reused without the local research tooling

## What this means for Python

There are two realistic paths.

### Path A: Python logs the existing custom contract

This is the shortest path.

The idea:

- Python logs the same component descriptors that `GaussianSplats3D` uses today
- the existing Rust visualizer keeps working without needing a new native Python binding first

Based on Rerun’s Python custom-data APIs, Python can already log arbitrary component bundles with
custom descriptors via `AnyValues` / `ComponentDescriptor`, even when there is no generated
first-class archetype yet.

Relevant official docs:

- Rerun Python custom data:
  - https://ref.rerun.io/docs/python/0.26.1/common/custom_data/
- Rerun Python logging entrypoint:
  - https://ref.rerun.io/docs/python/0.22.0/common/logging_functions/

Implication:

- a Python proof-of-concept is plausible without waiting for upstream codegen
- but it would likely look like "log the right custom components", not the ideal final API

### Path B: Official first-class `rr.Splats3D(...)`

This is the long-term clean path.

The idea:

- define splats as an official Rerun archetype/components schema
- let Rerun generate Rust + Python SDK bindings from that schema
- integrate the visualizer/renderer into the official viewer stack

Implication:

- this is the path that can produce a real Python API like:
  - `rr.log("world/splats/main", rr.Splats3D(...))`
- but it requires upstream Rerun schema/codegen work, not just this repo

## Recommended implementation path

### Milestone 1: Freeze the schema contract

Deliverables:

- document the exact component descriptors used by `GaussianSplats3D`
- document expected tensor layout for SH coefficients
- document per-splat array alignment invariants

Why first:

- Python logging and upstreaming both depend on a stable schema contract

### Milestone 2: Make the renderer-core contract explicit

Deliverables:

- one documented renderer input struct set:
  - cloud
  - camera
  - controls
- one documented renderer output struct set:
  - batch submission
  - diagnostics
  - stats

Why:

- this makes the compute/CPU renderer testable without Rerun query machinery

### Milestone 3: Narrow the visualizer into a pure adapter

Deliverables:

- visualizer only:
  - queries Rerun
  - decodes components
  - fetches transforms/camera
  - builds a candidate set
  - submits renderer batches

Why:

- once this boundary is clean, the renderer is much easier to reuse elsewhere

### Milestone 4: Add a Python proof-of-concept without upstream changes

Deliverables:

- a Python example that logs the current custom splat contract
- the Rust viewer renders it through the existing visualizer

Why:

- this proves the data contract is already usable from Python
- it derisks the eventual official archetype work

### Milestone 5: Prepare an upstreamable Rerun proposal

Deliverables:

- short design doc for `rerun-io/rerun`
- proposed official archetype fields
- test/validation story
- clear separation between:
  - schema
  - adapter
  - renderer

Why:

- this is the point where coworkers can judge whether it belongs in the official repo

## What should be tested at each boundary

### Schema tests

- descriptor names are stable
- required/optional components are stable
- SH tensor layout is stable

### Renderer-core tests

- projection math
- SH evaluation
- CPU fallback correctness
- GPU shader/compute pass correctness
- dense-scene compute regressions

### Adapter tests

- archetype batch -> `RenderGaussianCloud`
- transform/camera extraction
- candidate-set generation

### End-to-end tests

- existing validation scripts
- Brush oracle comparisons
- offscreen parity
- bedroom dense-scene smoke

## The main architectural decision

Do **not** start by trying to make Python call directly into the current app layer.

The right direction is:

1. treat the archetype/schema as the public contract
2. treat the renderer as a reusable core
3. treat the visualizer as the Rerun adapter
4. keep the app/tooling outside that boundary

If we do that, then:

- Python proof-of-concept becomes realistic
- an upstream Rerun proposal becomes much clearer
- this repo becomes a thin implementation of a general splat pipeline rather than a one-off app

## Short version

The clean path to Python is:

- first make the custom splat schema stable
- then keep the renderer independent from Rerun
- then use the visualizer as the only Rerun-specific adapter
- then prove Python can log the same schema
- finally upstream the schema so Rerun can generate a real `rr.Splats3D(...)`
