# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Issue 1276 T1 — `pattern_fit::pattern_direction_into`: DoM pattern-direction
  fit from paired activation sets (ordered-f64 means, f64 normalized direction
  into the caller buffer, zero-alloc; feature `canon_pattern_fit`, opt-in leaf)
- Issue 1276 T2/T3/T4 — `pattern_fit::pattern_filter_consistency_into` (the
  consistency gate `cos(Σ_w·d_fil, Δ)`, streamed — no Gram materialization,
  zero-alloc via `FilterConsistencyScratch`), the `FitKind` anchor enum riding
  every fit artifact (`OlsFilter | Pattern | Pca`, γ = 0/1/∞, `repr(u8)`), and
  the T4 GOAT matrix (round-trip |cos−1| ≤ 1e-12 exact-Σ fixture; clean ≥ 0.95;
  contaminated ≤ 0.5 refusal; G4 `pattern_fit_alloc_check` binary; unarmed
  builds compile the lane to nothing)

## [0.1.0](https://github.com/katopz/katgpt-rs/releases/tag/katgpt-canon-v0.1.0) - 2026-07-31

### Added

- Bench 562 — katgpt-canon GOAT G1/G2/G4 gates (all 17 PASS)
- katgpt-canon API extension for Issue 385 T1 migration
- Proposal 009 P0 — ship katgpt-canon crate (CanonicalIntent + 3 ModelAdapters)

### Fixed

- unbreak `--all-targets` clippy across the workspace

### Other

- *(katgpt-attn-match, katgpt-canon)* simplify dot_8wide to auto-vectorizing loop — 1.26× faster on NEON
- *(canon)* 8-wide FMA dot product for ProcrustesAdapter project_into
