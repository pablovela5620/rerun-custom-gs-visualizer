# Validation

Brush is the visual oracle. The stable validation path keeps both performance and image quality under regression control.

## Main commands

- `pixi run validate-reference-strong`
- `pixi run validate-all`

## What they cover

`validate-reference-strong`:

- black-screen smoke for `example-chair`
- chair benchmark
- offscreen Rerun vs Brush comparison
- live chair screenshot comparison
- live chair orbit comparison
- SH fixture comparison

`validate-all`:

- everything in `validate-reference-strong`
- dense-scene bedroom compute smoke

## Supporting tools

- `pixi run bench-reference`: chair benchmark
- `pixi run compare-chair-offscreen`: direct renderer-to-renderer parity oracle
- `pixi run compare-chair`: single live-view comparison
- `pixi run compare-chair-orbit`: live orbit comparison
- `pixi run compare-sh-fixtures`: SH-only parity tests
- `pixi run check-example-bedroom-compute`: dense-scene compute regression check

## Reference scenes

- `chair`: main performance and fidelity reference
- `bedroom`: dense-scene compute stress scene

## Why the offscreen compare matters

The offscreen comparison is the cleanest fidelity signal because it avoids window chrome, presentation timing, and most screenshot noise. The live comparisons are still important, but they are secondary guardrails around the actual viewer experience.
