# Issue 1282: residue from the i298 cargo-refine workspace sweep (leg 5: this repo)

**Status:** OPEN — item 1 triaged ALL-BENIGN 2026-12-23 (row below); item 5 (the 11 manual divergence-class lints) stays the repo lane's open work; items 2–4 disclosures.

**Claimed:** zed-a39a8108@amo, 1797976217, expires 2026-12-24T21:50:17Z
## Sweep receipt

Leg 5 of the riir-refine Issue 298 workspace re-sweep ran `cargo refine .` + `cargo refine fix .` over this repo at `b9ced97a5767` (origin/develop) in an agent-mail worktree (no siblings — the substrate repo), binary `cargo-refine 0.6.0 build 3f1dcbad2f14` (auto-oracle demoted). Landed as `f679a668a` on develop (ff over the in-flight upstream commit; 93 files, kept 165 compile-gated edits, 11 auto-reverted; fmt 93 files; 3,017 files / 28,010 spans; refine 278.8s). Certification complete: cfg-gate escalation verified 9 packages at `--all-features`, zero fell-backs — no uncertified cfg-gated kept edits (the hla/sense/types/pruners posture warnings name packages with no kept gated edits).

## Residue items

1. **31 secret-shaped literals in 22 files** (suggest-only, never auto-fixed; +94 digest-pins adjudicated benign and suppressed) — triage pass wanted; details via `cargo refine scan`.
2. **17,500 allow-by-default clippy-lane edits skipped** (per-lint census in the sweep log `/Users/katopz/.agent-mail/jobs/logs/01a29eba-e011-7582-bf08-f786ecffff3d.log` — doc_markdown×14,487, unreadable_literal×1,460, use_self×254, uninlined_format_args×218, cast_lossless×180, …). Recorded; `--groups` opts in.
3. **oracle-quiet disclosure (report-only):** 81/165 applied edits oracle-file-edit shaped (test/bench files — the 6 redundant_closure reverts in `bench_897_canonical_context_goat.rs` show the gate protecting GOAT-bench files correctly); credited_nonhack = 84/165, Noeri cross-check 84.0000.
4. **Fixer-gap note (report-only):** ~176,857 heuristic citations vs 165 compiled fixes — the known heuristic-citation-vs-visitor gap; `cargo refine --misses` is the queue.
5. **11 reverts of record** (the compile gate's rollback working on this repo's hottest files): tokenizer convex_toast_bridge useless_vec, compose_screen manual_map ×2 (one whole-file), bench_897 redundant_closure ×5, kv radix_prefix redundant_closure, kimi_k3_loop_alignment_probe redundant_closure ×2 — these lint classes need manual treatment on those sites (the documented divergence classes stay manual).

**Lease closed (pass 2):** zed-a39a8108@amo, epoch 1797976217, was expires 2026-12-24T21:50:17Z — item 1 executed same session.

**TRIAGED 2026-12-23T22:3x+07 (zed-a39a8108@amo, item 1's scope): ALL BENIGN — zero real credentials.** `cargo refine scan`: **179 findings in 116 files** (the sweep's 31 = the suggest walk; 1,422 digest-pins suppressed). Class table: fixture digest pins by name ×~40 (ternary_circuit forward/compiled `pins.json` + the four sample fixtures + the emit scripts, `pyramid_612/manifest.json` — a Windows box-state capture, no credentials); Lean `lake-manifest.json` package revs ×9; research-note pinned revs/digests ×~60 (`.research/` repo pins: Theta, Loom, EGM, JetSpecPP, Nestor, Rebalancer, SentencePiece, …); golden digest pins ×~15 (`sigmoid_calibration.rs` maximin-form golden with its re-pin law, `tests/integration.rs` + `examples/sudoku_04` + `examples/decode_01` — the Percepta transformer-vm PUBLIC puzzle fixture cited with the upstream manifest.yaml URL, plus the TETRIS/FLAPPY v3 head anchors); `karc_g1_dh18720.rs` ×4 = doc-comment `CARGO_TARGET_DIR=/tmp/katgpt-g1-dh*` runs (the fs-path b64 class, intake row filed); `.plans/017` ×4 rust-secret-literal on the DDTree token-table lines (`"Go kill Monster 0" → A* → {→,→,↓,↓}` — game-design arrows, content verified benign). ZERO real credentials; egress gate stays fail-closed (P63).
