---
name: prism-guide
description: Build a Prism-style interactive single HTML explorer for a codebase or technical process with wireframe diagrams, synchronized inspection and playback.
---

Use [the renderer](scripts/render.mjs) with [the template](assets/page.html). Run `node scripts/render.mjs input.json output.html` from this skill. Paths inside the data resolve from the output file.

Supply JSON with a short product `name` and four `views`. Each view has `tab`, `title`, `sub` (short context line), `doc` (relative chapter path), and `steps` (3–8 triples of [short label, explanation, relative source path]). Map views in order to a repeated stack, an exploded operation, a branching decision, and storage tiers. Each step should describe one change to a concrete input, what survives and why. Read the implementation and chapter together. Distinguish optional paths and simulations from shipped defaults. Check links against the checkout.

For visual iteration regenerate a disposable reference fixture first. Compare all four views at 1280×800 and 390×844 to https://axel-labs.com/prism. Preserve the near-black floor grid, projected translucent lattices, lime flow and rose alternatives, smoked inspector and compact transport. Check selected state across the diagram, inspector and scrubber. Fix shared layout or drawing defects in the template, regenerate both outputs and retest. Keep project facts in data. Never hand-patch generated pages.

For an existing generated guide, recover the input with `node scripts/render.mjs --extract output.html > input.json`. Update the JSON and regenerate. Use concise labels (roughly 10 characters), test real content with font loading blocked, and verify that each tab and step remains reachable.
