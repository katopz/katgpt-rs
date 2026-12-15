---
name: prism-guide
description: Build a Prism-style interactive single HTML explorer for a codebase or technical process with wireframe diagrams, synchronized inspection and playback.
---

Use [the renderer](scripts/render.mjs) with [the template](assets/page.html). Run `node scripts/render.mjs input.json output.html` from this skill. Paths inside the data resolve from the output file.

Supply JSON with a short product `name` and four `views`. Each view has `tab`, `title`, `sub` (short context line), `doc` (relative chapter path), and `steps` (3–8 triples of [short label, explanation, relative source path]). Map views in order to a repeated stack, an exploded operation, a branching decision, and storage tiers. Each step should describe one change to a concrete input, what survives and why. Read the implementation and chapter together. Distinguish optional paths and simulations from shipped defaults. Check links against the checkout.

For visual iteration regenerate a disposable reference fixture first. Compare all four views at 1280×800 and 390×844 to https://axel-labs.com/prism. Preserve the near-black floor grid, projected translucent lattices, lime flow and rose alternatives, smoked inspector and compact transport. Check selected state across the diagram, inspector and scrubber. Fix shared layout or drawing defects in the template, regenerate both outputs and retest. Keep project facts in data. Never hand-patch generated pages.

For an existing generated guide, recover the input with `node scripts/render.mjs --extract output.html > input.json`. Update the JSON and regenerate. Use concise labels (roughly 10 characters), test real content with font loading blocked, and verify that each tab and step remains reachable.

## Visual regression checks

Use [visual.mjs](scripts/visual.mjs) for changes to the shared design. In a fresh scratch directory, set `skill` to the absolute skill directory and `guide` to the generated HTML path. Install the test dependencies there. Set `CHROMIUM_PATH` to an existing Chromium executable or run `npx playwright install chromium`.

```sh
npm install --no-audit --no-fund playwright@1.66.0 pngjs@7.0.0
node "$skill/scripts/visual.mjs" prism reference
node "$skill/scripts/visual.mjs" "$guide" before reference
# Regenerate with the same data after refining the template.
node "$skill/scripts/visual.mjs" "$guide" after reference
node "$skill/scripts/visual.mjs" "$guide" repeat after 0.001
```

Each run requires a new output directory. Keep one fixed set of reference PNGs for the session because Prism animates. For offline regression tests, substitute an approved local HTML fixture for `prism`. The checker selects each tab at both sizes, writes viewport captures, and compares RGB channels against matching files. Inspect the 4× amplified differences alongside `report.json`. The optional final argument sets a per-image ceiling on mean absolute channel error (0–255). Chromium varied by up to 0.00030 per frame in repeated desktop captures of unchanged HTML. The sample ceiling accommodates that noise. Zero checks exact RGB equality under identical content, browser and fonts. Different copy, live data and font fallback affect the score. Review geometry, legibility and interactions separately. Never hide content to improve a score.

Use `diagramOverlap` to separate diagram placement from differences in copy and chrome. The checker sums brightness above the floor in square tiles across the diagram region, then divides the sum of per-tile minima by the sum of maxima. A value of 1 means the two energy maps agree. Different shapes can produce the same tile sums. Pair this measure with whole-frame error and inspect the images. The crops are specific to the two viewports and may include long labels or subtitles.

The four drawings are schematic. The tree shows an accepted prefix followed by pruned alternatives. The storage diagram groups the walkthrough into input, packed state and restored output. Keep step labels short and check that the visual metaphor fits the actual process.

## Motion

Default to visible motion on load. Follow the drawn routes between step changes, with a separate light layer so the wireframe stays cached. Play and Pause control both flow and step progression. Respect reduced motion by starting paused and keeping signals still even during explicit step playback. Keep the guide's reading pace independent of the reference's token rate.

Static captures use reduced motion. For local guides the same checker also reloads with normal motion, samples the diagram twice within a single step on each tab and checks pause and resume. A changing step label alone cannot satisfy that test.

Tab changes animate independently of playback. The selected tab glides for 540 ms, Backbone and Layer X-Ray open or close the stack over 620 ms, and the other views enter over 450 ms. Reduced motion switches immediately. Verify transitions while paused so moving signals cannot mask an instant cut. The checker also interrupts a transition with rapid clicks and checks that the last selection settles.

Backbone and Layer X-Ray refer to the reference tabs. Apply their transition to the first two project views regardless of the project labels.

## Local inference

Use the project name without a Prism logo. Choose views from the project's actual algorithms, including alternatives, opt-in paths and failed gates. Name the measured configuration and link its evidence. Avoid implying that independent techniques execute in series.

Omit `inference` for a schematic guide. To enable the optional word predictor, supply `inference.corpus` (10–8192 words), `inference.source` (relative Rust adapter link) and `inference.module` (trusted, import-free WASM encoded as base64). Build it from reviewed source. Keep the binary inside the generated HTML so it works from disk. For katgpt-rs, run `scripts/build-guide.sh` at the repository root after regenerating the lessons. It extracts the lessons, adds the overview's current capabilities, compiles `scripts/guide_inference.rs` with SIMD128 and regenerates the page.

Use the adapter's scalar interface. Call reset, add_word with dense IDs and Unicode character counts, then fit. Pass infer the final ID, length limit and eight lengths newest first. It returns a KARC length estimate. Read feature indices 0–63, candidate ranks 0–3 (negative means absent), probability by ID and nodes at depths 0–3. Keep corpus replay separate from free input. Explain the in-sample fit, top-eight truncation, length rule and lack of neural verification. Never label schematic values as live measurements.

The visual checker also exercises a real prediction against corpus counts, candidate selection, unknown words and replay on both viewports. Test a restrictive word limit with a known long successor and check that it changes the draft.

### Frozen neural policy

For a project that ships the Moka v1 Go implementation, set `inference.moka` to an object with a relative `source` link and the complete vendored `notice`. The katgpt-rs build script supplies both. Keep this optional for other guides. Show the neural board first, with a switch to the independent word forecast. Preserve board state when switching. The map ranks legal logits including pass. Display the raw value head separately. Never attribute Go scores to word generation.

Use go_play(-1) for reset, 0–80 for board points and 81 for pass. Read go_stone for occupancy and go_logit for legal scores. Nonfinite scores are unavailable. Check the frozen opening, a move, two passes, reset and switching back to the word panel on both screens.
