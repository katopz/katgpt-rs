# Research 709 — Qwen-SVG: pure-code multimodal representation, the topologrammar corroboration, and the fill-leaf activation candidate

**Status:** DISTILLED — **Gain** (paradigm-level CORROBORATION of the gram family's
explicit-representation doctrine + actionable filings: the fill-leaf seam's first real
instance → **riir-grams Issue 002**; the topogram→SVG semantic Render impl named as an
sge next step; reconciled with the sibling riir-reframe media lane (proposals 001–002 /
issues 007–008). The owner's direct reading — "use Qwen-SVG to generate maps" — is
split: as PLANNER refused (no game semantics, no weights, no license); as FILL LEAF
adopted in principle, gated on weights+license, activatable today with local
generators. **Owner priority ruling 2026-12-11: Ideogram 4.6-dev is the generator for
us right now** (weights + code + hosted API live today; #1 Rapidata multi-step edit;
4090-fit quantized) — the fill leaf's actionable arm is 0.5, Qwen-SVG stays the gated
Arm 1 (the vector-addressable differentiator WHEN weights land; the format/consumption
lane proceeds independently via reframe). Routing per the owner's law: primitive
research HERE (katgpt-rs), the novel fusion at each repo.)

> **Source:** Zhang, Zhang, Yin, Yan, Xu, Liu, Zheng, Wu, "Qwen-SVG: Unified
> Vision-Language-Audio Generation via Pure Code Representation", Qwen-Image Team,
> **December 2026** — blog https://qwen.ai/blog?id=qwen-svg ; repo
> https://github.com/QwenLM/Qwen-SVG cloned & read this session @
> `1ea5ea7f398d319db6cc0fb7b5c27039849f77bf` — **contains ONLY README.md,
> README.zh-CN.md and the tech-report PDF: NO code, NO weights, NO LICENSE file, no
> HF/ModelScope link, no stated base model or parameter count.** Report fetched and
> text-extracted; decoder spec spot-checked (below).
> **Date:** 2026-12-11
> **Related (fleet):** the gram family map (`riir-ai/.docs/01_orientation/gram_family.md`)
> · the glossary rows topologrammar/topologram/map_grammar · riir-grams Proposal 061
> (the fill-leaf charter) · riir-ai Plan 645 T5 (the deferred LLM fill leg) · sge
> `editor-data/src/map_grammar/` (the act; wire.rs read this session) · sprint!071
> (the counted grammar; WP5–7 decoder/intent DEFERRED) · katgpt-rs Research 708
> (Theta — the complementary pole: implicit latents over weights) · Research 706
> (DEC-signature over the weight lattice) · fframes-video / video-family (the fleet's
> existing code-drawn-video lane — SVG scenes → ffmpeg) · seal-ui-generator (the local
> ComfyUI ×4 art lane) · **riir-reframe proposals 001–002 + issues 007–008** (the
> sibling Qwen-SVG media lane + the Ideogram 4.6-dev generative-edit lane, commit
> `7a1bbfb`, verified on disk).

---

## 1. Paper core (their claims, compressed)

One SVG document carries ALL modalities as explicit, executable code: **CodeImage**
(`<path>` geometry, `<linearGradient>` lighting/material, `<g>` groups with
`data-role="object|part"` + `data-object-id` — every element semantically addressable);
**CodeVideo** (`<animateTransform>` + CSS `@keyframes` — timed transforms over the same
elements); **CodeLanguage** (`<text>` typesetting + `<path>` calligraphy with ink and
stroke-median paths); **CodeAudio** (custom `<cosine>` elements storing quantized
MDCT-derived cosine coefficients + `<band>` noise envelopes, decoded by an in-document
JavaScript synthesizer). Nine task families (NL→Code{Language,Image,Video,Audio} ±
pixel references). The thesis: *"transforming the multimodal world from implicit,
continuous signals into structured code that can be read, edited, composed, and
executed"* — from "perceptual realism" to "semantic unity", from "black-box sampling"
to "controllable creation".

**Release posture (verified on disk):** report + demos only. No weights, no inference
code, no license, no stated base model/size, no serving API. Any USE is gated on a
future weights+terms release; the FORMAT, however, is fully specified — **decoder
spot-check (coordinator, this session; Eq 2 re-transcribed + re-verified against the
report text 2026-12-11):** report confirms N = 512 at 16 kHz (hop N = 512 = 32 ms,
window 2N = 1024 = 64 ms), Eq (2) the MDCT basis
`ψm,k[n] = w[r]·cos[(π/N)(r + ½ + N/2)(k + ½)]` with sine window
`w[r] = sin[(π/2N)(r + ½)]`, r = 0..2N−1 (peak at the window centre), ≤ 16 quantized
coefficients per `bins` run, Eq (3) the coefficient law
`â = sgn(q)·10^(gm/20)·(|q|/9)^(3/2)`. Self-consistency: the basis's instantaneous
frequency is (k+½)·fs/(2N), matching the report's own f_k formula and its k=21 → 336 Hz
figure ((21.5)·(16000/1024) = 335.94) — basis, windowing, quantization grid and
coefficient law verified against the report text (an earlier transcription here
mis-placed the k-shift into the r-term and doubled the sine-window rate; corrected
this session). The riir-reframe lane's "Eqs 1–3 fully specify the decoder" reading is
CORRECT.

## 2. The alignment — why the owner's instinct is right (and where it stops)

Qwen-SVG is the strongest industry validation yet of the fleet's
**explicit-representation doctrine**. The mapping is one-to-one at the paradigm level:

| Qwen-SVG | Fleet analog |
|---|---|
| Pure code over implicit latents; "black-box sampling → controllable creation" | topologrammar: extract a domain's topology+grammar+vocabulary into an explicit **topologram**, generate/heal/lint within it |
| `data-role` / `data-object-id` semantic addressability of every element | map_grammar's triples (`zone:<id>`, family labels, `pose <g> <i>` keyed points); the vocabulary IS the corpus |
| Named groups (`g-bouquet`) = structure you can find and edit | the wire's "refuses by name what it cannot express exactly" — structure over near-miss |
| Renderer separate from representation (browser/JS decodes) | grammaturgy Render seam; seal-render draws from compiled dressing, never the authoring format |
| CodeAudio: explicit codec (quantized cosine coefficients) as DATA | the fleet's codec law: vessel/wire/artb — formats are contracts |
| (the model generates the code; the semantics live in the representation) | "the grammar plans, the leaf fills" |

**Where it stops (honest):** the overlap with **riir-infer Issue 1267's
checkpoint-atlas KG is doctrinal, not mechanical** — the atlas measures IMPLICIT
weight-space geometry precisely because weights carry no explicit structure; Qwen-SVG
argues for explicit structure where the domain is symbolic. The fleet already runs both
books: **measurement where signals are implicit** (DEC signature, census fleet, atlas
KG) and **explicit structure where the domain is symbolic** (topogram, vessel,
book+walk, uigram). Qwen-SVG corroborates the second book and costs the first nothing.
No atlas gate moves.

## 3. The three owner claims, verdicted

**(a) "KG Mesh Geometry aligns with Qwen-SVG"** — TRUE as doctrine (§2), no mechanism
fusion. Corroboration row; the atlas unchanged.

**(b) "mapgram need to revise to align with this style"** — bounded, ADDITIVE only:
1. **Topogram→SVG semantic Render impl** — `map_grammar::seams` already impls the
   grammaturgy `Render` trait; a new impl body emitting an SVG document whose groups
   carry `data-*` attributes MIRRORING our own triple keys (`data-role="zone"`
   `data-zone-id=…`, gates as edges, spawn/giver as role-tagged markers, the walk mask
   as one filled stepped path) gives maps a human-reviewable, element-addressable
   rendering in exactly the Qwen-SVG style. Editor-side, behind the existing
   `map_grammar` feature, zero wire change.
2. **NOT adopted:** free-form Bézier geometry into the wire. The v2/v3 `step` lattice is
   this instance's compression axis (bench 013); tile maps are discrete; the wire's
   exact-expression refusal law is the load-bearing opposite of SVG's free-form
   expressiveness. The style alignment lives in the RENDER, never the carrier.

**(c) "use Qwen-SVG to generate map in our game (GOAT gate quality proof)"** — split:
- **As planner (generate the map itself from a prompt): REFUSED.** The model has zero
  game semantics — walkability, spawn/giver roles, gate/link topology, safe zones, the
  tile vocabulary are invisible to it; its output is free-form vector art, not a step
  lattice; a pretty non-playable picture is not a map. Plus: no weights, no license
  today. This reading stays refused even after weights land.
- **As fill leaf (dress a planned map): ADOPTED IN PRINCIPLE → riir-grams Issue 002.**
  This is the grammaturgy **fill-leaf seam's first real instance** — the charter-only
  seam ("the grammar plans, the leaf fills — the leaf never plans") whose intended
  first consumer (riir-ai Plan 645 T5's LLM leg) was deferred. map_grammar's Generate
  composes the semantic plan (zones, placements, walk mask, families — modelless,
  lint-gated, seeded); the fill leaf emits ONLY a dressing/art sidecar compiled into
  the vessel at pack time; the topogram never moves. **Generator roster (arms):**
  - **Arm 0 (today):** local ComfyUI (seal-ui-generator lane) — raster dressing.
  - **Arm 0.5 (OWNER PRIORITY — the near-term default arm, ruling 2026-12-11):
    Ideogram 4.6-dev** (open weights 2026-12-09, HF gated
    `ideogram-ai/Ideogram-4.6-dev`, code Apache-2.0 at ideogram-oss/ideogram4.6,
    weights NON-COMMERCIAL with a commercial carve-out under $1M annual revenue, nf4
    14 GB / fp8 21 GB fit one 24 GB GPU → the 4090 — per riir-reframe Proposal 001,
    existence-verified via web this session): instruction-based EDIT of a rendered
    dressing frame ("change the terrain mood, keep the layout") is exactly the
    G2-friendly shape — the edit operates on the rendered art, never the plan. Why
    "better right now" is MEASURED, not vibes: #1 on Rapidata's Multi-step Image Edit
    leaderboard (2026-12-08 snapshot, +89 leaderboard SCORE POINTS — 1818 ±29 vs
    Seedream 5.5's 1729 ±26 — beyond both error margins combined); a hosted-API
    fallback exists for zero-GPU runs (its Precise Edit mode
    adds non-open systems — never compared as one model; egress-consented per reframe
    Proposal 001 rung C); output returns at the FIRST reference's size, so a
    dressing-frame edit round-trips at native size. Weights-fit wording: nf4/fp8 fit
    one 24 GB GPU — the WEIGHTS fit; peak VRAM at native-size edits unmeasured (the
    text encoder, VAE and activations ride on top; G4 pins the nf4 build if a cell
    needs the bound). License acceptance = owner click.
  - **Arm 1 (gated): Qwen-SVG** — vector, element-addressable dressing — blocked on
    weights+license (release posture above).

## 4. The fill-leaf GOAT gate (pre-registered; full text in riir-grams Issue 002)

- **G1 validity:** every fill output parses a schema-checked art subset and renders;
  violations refuse loud (the wire's refusal law, carried to the leaf).
- **G2 semantic non-interference:** the topogram bytes before/after the fill are
  IDENTICAL; `riir_hunt_reach::walk` (the playability authority) unchanged; dressing is
  a sidecar compiled at pack — the viewer gains NO SVG runtime.
- **G3 quality (the owner's "quality proof"):** blind pairwise human preference,
  fill vs incumbent dressing vs no-fill baseline, non-inferiority margin 10 pp,
  n ≥ 20 rated maps, every rated map also passing G1+G2. Art quality is human-judged;
  the gate says so instead of laundering it through a proxy metric.
- **G4 cost + placement:** authoring-time only (never the 20 Hz path — envelope-fit
  law); pre-registered budget ≤ 2 min + local-lane cost per map.
- **BLOCKER rows:** Qwen-SVG weights/license absent (Arm 1 stays gated); Ideogram: the
  HF gate ACCEPTED by the owner 2026-12-12 (granted-access — rung A / the 4090
  downloads unblocked non-commercial); the <$1M revenue adjudication remains the open
  owner act for COMMERCIAL use. Cited per the model card as
  `@misc{ideogram-4-6-2026, author={Ideogram AI}, title={{Ideogram 4.6 dev}},
  year={2026}, howpublished={\url{https://ideogram.ai/}}}`.

## 5. Path 0 inventory (per component)

| Component | Modelless analog | Verdict |
|---|---|---|
| SVG document as explicit semantic structure | topogram carrier + the SVG Render impl (§3b) | **adopted modellessly** (render style; no model) |
| `data-*` addressability | our triples already are the vocabulary | covered — the render MIRRORS them |
| CodeVideo keyframes (timed transforms) | fframes-video draws motion in code today | corroboration; the riir-reframe lane owns the evaluator |
| CodeAudio (C-DCT basis + quantization grid) | the decoder is implementable from the report alone (§1 spot-check) | **riir-reframe's lane** (proposal 002) — this note records the verified spec, no duplicate filing |
| The generation MODEL (all nine tasks) | none — model-based, weights absent | gated; fill-leaf arm only (§3c) |

## 6. Prior art + the pinned claim

**Pinned claim:** *the grammaturgy fill-leaf seam's first real instance — a
generator-agnostic dressing leaf over map_grammar's Generate output, gated by semantic
non-interference (byte-identical topogram + unchanged playability authority) and blind
human non-inferiority — is new-to-workspace (the seam is charter-only with zero real
instances per riir-grams Proposal 061 / riir-ai Plan 645 T5), distinguished from
industry's "AI textures over procedural layouts" class by the seam CONTRACT (the leaf
refuses by name, never edits triples) and from Qwen-SVG's own demos by consuming game
semantics the model does not have.*

**§4 searches run this session:** (1) internal-first — workspace `*.md` grep for
`mapgram|map_grammar` (family map, glossary, Proposal 061, Plan 645, sprint!071 all
read) and `svg` across `.research/.plans` (hits: fframes-adjacent lanes, riir-refine
render-domain mining notes — 2D raster renderers, not SVG generation; Research 590
GRAM — none distill Qwen-SVG); (2) the riir-reframe filings (`7a1bbfb`) verified on
disk — proposals 001–002 + issues 007–008 cover the Ideogram lane and the Qwen-SVG
media lane with ZERO overlap with the fill-leaf filing (decoder/renderer vs composer —
§8); (3) Ideogram 4.6-dev existence verified via web (HF model page, ideogram.ai
licensing page, the vendor's own announcement); (4) the report's own related-work
section names the generation priors (DeepSVG, StarVector, diffvg, VAnim;
AnyGPT/Chameleon/Emu3/Transfusion for unified generation) — the class "generated art
over planned layouts" is industry-standard, which is why this filing is issue-tier,
not a novelty claim.

## 7. Per-family fusion map (the artifact requirement)

| family | surface greps actually run | verdict |
|---|---|---|
| **riir-refine** | `svg` over `.research` → render-domain mining notes (tiny-skia/rxi: 2D raster), no SVG-generation distill; the rulewright fixes code, does not render art | **corroboration** — codegram is the same explicit-production doctrine; not-transferable as a surface |
| **riir-rethink** | ESC/decstat/laya serving — no visual/artifact surface; serving decisions never render | **not-transferable** |
| **riir-instinct** | arena heads + EscalateSpec — no rendering surface | **not-transferable** |
| **riir-reflex** | the Compose/abstain contract is exactly what the fill leaf must obey (abstain-or-answer over generated candidates) | **corroboration** — the seam's refusal shape is reflex's abstention law |
| **game (sge/remake/render)** | `map_grammar/` read this session (wire.rs, seams, generate, counted-book state); seal-render consumes NO SVG (canvas compiles vessel dressing) | **PRIMARY** — fill-leaf instance + SVG Render impl; SVG is authoring interchange, compiled at pack, never a runtime format |
| **riir-grams** | Proposal 061 charter (fill-leaf seam charter-only), Plan 645 T5 deferred leg | **fusion home** — riir-grams Issue 002 |
| **riir-reframe** | proposals 001–002 + issues 007–008 verified on disk (`7a1bbfb`): the svg render/animate/C-DCT decoder lane + the Ideogram edit lane | **the renderer service, division of labor** (§8) — a fill-leaf SVG dressing rasterizes through `reframe svg render`; never a cargo dep of the game stack |
| **riir-neuron-db** | vessel/dressing integrity untouched (the fill rides pack-time compilation, BLAKE3 pins hold) | **unaffected**; atlas corollary: render the checkpoint KG as a semantic SVG graph (nice-to-have, no filing) |
| **riir-train** | no weights → no training surface today | **gated** — a dressing adapter for a future released model would Plan here |

## 8. Reconciliation with the sibling reframe lane (division of labor)

The reframe agent filed the same-day Qwen-SVG **media lane** (riir-reframe proposals
001–002, issues 007–008, commit `7a1bbfb`): `reframe svg render|animate|audio` —
resvg static raster, a CSS-keyframes evaluator → per-frame SVG → bounded-ffmpeg,
C-DCT → WAV (decoder implementable from the report alone; spec spot-checked §1), plus
the Ideogram 4.6-dev generative-edit lane. **No duplicate:** reframe is the
DECODER/RENDERER of Qwen-SVG documents; riir-grams Issue 002 is the COMPOSITION
contract (fill-leaf over map_grammar). The composition points, named: (1) a fill-leaf
SVG dressing output rasterizes through `reframe svg render` (or the editor's own
pipeline) before pack; (2) Ideogram enters the fill-leaf roster as generator Arm 0.5
through reframe's lane (the 4090 rung), with its license gate owned by the owner;
(3) fframes embeds reframe-rendered art consumer-side — never a dep of the game or
reframe builds.

## 9. Filing

- **katgpt-rs/.research/709** (this note) — the primitive distillation + doctrine
  corroboration (the owner's routing law: primitive research here, novel fusion at
  each repo).
- **riir-grams/.issues/002** — the fill-leaf first-real-instance candidate with the
  pre-registered GOAT gate (§4), highwater 001→002. LANDED this session through the
  verdict condition: the sibling had left the file UNTRACKED — the issue text landed
  `627ecde` (with the Arm 0.5 owner-priority wording) and the counter bump landed
  `774a6b1` (the allocation's bump rides the commit that lands the allocation).
- **Verdict (delegated-owner, 2026-12-11, session `cf9ba549`, round 1): AGREE.** The
  reviewer independently re-derived the MDCT math (basis, window, hop, the 336 Hz
  figure — all confirmed) and required two conditions + three nits, all executed:
  (1) riir-grams Issue 002's Arm 0.5 wording synced to the owner-priority form and
  committed in the same act (`627ecde`, cited above) — research and issue must not
  disagree about the default arm; (2) the +89 figure named by unit (leaderboard score
  points, 1818 ±29 vs 1729 ±26); (3) the 24 GB read restated as weights-fit with peak
  VRAM unmeasured (text encoder + VAE + activations ride on top; G4 pins the nf4
  build if a bound is ever needed); (4) the "2026-12-08 snapshot" date kept wherever
  the ranking repeats. Refinements this session: the Eq 2 transcription corrected
  (§1, disclosed in-place) + the f_k self-consistency check + the owner priority
  ruling (Status/§3c/§4).
- **riir-reframe proposals 001–002 / issues 007–008** (sibling, already landed
  `7a1bbfb`) — the media + Ideogram lanes; cited, not duplicated.
- **Named next step (not filed here):** the sge-side work (SVG Render impl behind
  `map_grammar`; the editor dressing-fill lane) belongs in seal-sprints per the sge
  filing law, when the owner greenlights the lane.

**Weakest point (named):** the fill leaf's G3 bar is human-judged with n ≥ 20 —
small-sample art preference is noisy, and the fleet has no standing rater panel; if no
raters materialize the gate cannot run and Issue 002 closes instrument-recorded (its
close rule). Second: "generator-agnostic" today means ComfyUI-quality dressing — the
vector-addressable arm (Qwen-SVG) may never ship weights; the Ideogram arm adds edit
quality but its non-commercial-til-$1M clause needs an owner revenue call before any
product use. Third: overlap risk with reframe issue 008 is mitigated by §8's division
of labor but the two lanes must cross-cite when either lands code.
