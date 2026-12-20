---
name: shader-art
description: Author debug port and check procedural GLSL fragment shaders Shadertoy style with library reuse a checker gate and a measured proof workflow
---

# Shader Art — procedural GLSL authoring

A transcribed procedure for writing, debugging, porting and checking procedural fragment
shaders — Shadertoy `mainImage`, WebGL2 GLSL ES 3.00, and the SkSL / Shadertoy-GLSL effects
`fframes::Shader` runs on the Skia backend. Distilled from gokayfem/shader-skills @ `6b5b79a6`
and gokayfem/glsl-studies @ `fbd8580b` (both MIT; transcribed, never pasted). Verdict +
provenance: riir-refine Research 528 (queue row, nominal Batch 532).

## When to use

- Write, debug, port, optimize or explain a procedural GLSL fragment shader (`.frag`/`.glsl`):
  SDF raymarching, procedural textures, terrain, water, volumetric clouds, generative art,
  lighting, multipass feedback.
- A custom shader effect inside an fframes video (`fframes::Shader` takes images and synced
  video frames as input — green-screen keying, color grading, generative backdrops).
- NOT for optimizing an existing game render stack (draw-call and frame-rate budgets — the
  `optimize-game` skill owns that lane). NOT for authoring WGSL pipelines — the concepts below
  carry over conceptually, but the checker laws are GLSL-specific.

## The procedure

1. **Choose a representation before writing code.** Name the subject, framing, material,
   lighting and motion. Look for a ready study first — the glsl-studies shelf carries ~1,300
   MIT studies by family (skin, ceramics, fluids, terrain, volumes, optics, ...); adapt one
   rather than inventing from zero.
2. **Start from the intended image and the target host.** For a repair, reproduce the failure
   with the ORIGINAL camera and inputs before changing anything. Preserve the user's interface
   — existing uniforms and texture bindings — unless a port requires changing them.
3. **Reuse tested functions over reinventing.** Hashes, noise, SDF primitives, domain
   operators, shading models — know which module each dependency lives in, and keep the
   dependency closure explicit so the result bundles into one file (or the host's pass
   structure).
4. **CHECK — run the gate below.** A shader that fails a check does not ship; fix it or name
   the refusal.
5. **Preview and verify.** Offline viewer or the host harness; read the diagnostics (non-finite
   distances, exhausted steps, missed hits), not just the picture. After every change, inspect
   thin silhouettes, contact points and moving high-contrast edges — the places a budget cut
   or a numerics change shows first.
6. **PROVE perf changes.** Freeze the baseline revision, seed, uniforms, camera, resolution,
   sample pattern and pass order. Warm both programs. Alternate A/B and B/A for at least three
   pairs (more for short or noisy draws); report median, spread, device, backend, and exactly
   what the timer includes. Keep a perf patch only if the benefit repeats above the noise
   floor. For speed-only changes aim for exact output: inspect every difference above a few
   color codes and any coherent edge or flicker — reject regressions even when the average
   looks good.

## The checker gate (transcribed lint laws)

| Check | Law |
|---|---|
| WebGL1-isms | `gl_FragColor` / `texture2D` / `iGlobalTime` are WebGL1 — use `mainImage(out vec4, in vec2)`, `texture()`, `iTime` |
| No `#version` | the host (Shadertoy or the bundler prelude) provides it |
| Sine hash | `fract(sin(x) * k)` and the `43758.5453` constant — the pattern differs across GPUs and degrades at large inputs; use a proper hash (hash12/hash22/hash33 class); when porting, value noise keeps its look |
| smoothstep edges | edges must increase — reversed edges invert the gradient |
| `round()` | implementation-defined at .5 and may return -0.0 — prefer `floor(x + 0.5)` |
| Unbounded loop | a `for` condition with no comparison bound risks a device timeout (TDR) — bound the loop |
| `pow` sign | GLSL ES and WGSL leave `pow(x, y)` undefined for `x < 0`, even `y = 2.0` — use `x*x` for squares; clamp or guard the base otherwise |
| Numerics guards | unit-sign tetrahedral normals with the epsilon applied ONLY to sample offsets; handle a near-zero gradient before normalization; guard zero-length rays, near-parallel intersections, total internal reflection, and every denominator |

## Perf instincts (bound before you beautify)

- **Bound before solving.** Intersect the ray with the active interval first; visit the center
  cell first; order nearby candidates to tighten the current best distance. A lower bound must
  include maximum displacement, radius, motion and blend support. For `smin(a, b, k)` with
  `k > 0`, skip `b` when its lower bound is at least `a + k`; other blends need their own proof.
- **Keep every winner the result needs.** A bevel may depend on second and third neighbors;
  keep their bounds separate from a primary wall cutoff and preserve owner IDs through every
  `continue` (the measured artifact: pruning runners-up once produced a max channel error of
  219).
- **Separate distance from shading.** March, shadow and normal taps usually need distance
  alone; delay IDs, tangent frames, UV derivatives and fine masks until a hit wins.
- **Hoist invariants at their true lifetime.** Compute anchors that do not depend on the sample
  point once per ray or fragment; include every relevant parameter in a cache key. A mutable
  GLSL global is private to one invocation — cross-pixel or cross-frame reuse needs explicit
  host storage.
- **Protect signs and domains.** Compare squared lengths to avoid a square root ONLY under a
  positive threshold; handle the negative case explicitly.
- **Host-level.** Classify each pass by what invalidates its result before sharing it across
  frames; keep silhouettes, depth and critical refraction at output resolution while lowering
  scattering/reflection/bloom passes with depth-aware reconstruction; avoid per-frame
  `finish` and blocking readback (rotate buffers, fence transfers, retrieve completed data
  later); GPU timer queries poll result-available LATE and discard samples after a disjoint
  event — CPU wall time around a queued draw is never GPU execution time.

## WGSL carry-over

The concepts (sample budgets, loop boundedness, derivative safety, numerics guards, pass
invalidation, distance/shading split) transfer to WGSL pipelines; the checker's regexes are
GLSL. The fleet mines WGSL render-pipeline rules in the riir-refine `shader_perf` corpus
(mmorpg-render canvas, riir-shader post/effects are its home consumers) — see riir-refine
Research 528 for the provenance pins and the ranked candidates behind the instincts above.

## Provenance

Procedure transcribed from gokayfem/shader-skills @ `6b5b79a60355a65126fede68501b22306bfc43be`
(MIT — the source's own SKILL.md, `references/frame-budgets.md`, `scripts/glsl_tools.py`
checker) and gokayfem/glsl-studies @ `fbd8580b87b6b29578f3a4a0f9249128a7de64c9` (MIT —
`prompt.md`). Transcribed, never pasted. Related: the `fframes-video` skill (riir-ai) hosts
the `fframes::Shader` surface this skill's trigger covers for video effects.
