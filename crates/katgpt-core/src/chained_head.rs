//! Fused chained conditional head — the byte-patch output head, fused (Plan 644).
//!
//! The chain-rule head as it ships in the pixel ports (`pixel-rs/src/model.rs`):
//! `p(R,G,B | ctx) = p(R|ctx)·p(G|ctx,R)·p(B|ctx,R,G)` — K chained A-way heads where
//! stage c conditions on every earlier stage's class through per-stage byte
//! embeddings. The staged incumbent builds `h_c = h_0 + Σ_{c'<c} E_{c'}[cls_{c'}]`
//! and runs one `W_c·h_c` per stage (a hidden clone + a per-stage GEMV/GEMM each).
//! The conditioning adds are LINEAR and nothing non-linear sits between them and
//! the head GEMMs, so the fused form (verdict round 1, session fcd94f68) is exact
//! up to fp32 reassociation:
//!
//! ```text
//! logits_c = W_c·h_0 + b_c + Σ_{c'<c} T[c][c'][cls_{c'}]
//! T[c][c'] = W_c · E_{c'}ᵀ            (A×A, PAIR-indexed — K(K−1)/2 tables)
//! ```
//!
//! ONE sample-independent GEMM of the hidden against the stacked `[W_0;…;W_{K−1}]`
//! ((K·A)×h, pre-packed into NEON 4×16 tiles at construction), then sequential
//! A-wide row-gather adds — no hidden clone, no per-stage logit allocation, no
//! h-dimensional work after the GEMM. The MAC total is EQUAL (verdict round 2 —
//! the round-1 "3× MAC cut" retracted); the win is the one wider dispatch, no
//! inter-stage stall, and no per-stage allocations. G2 (≥1.25× at decode) is a
//! PRE-REGISTERED GUESS against the clone-free staged comparator and DEMOTES on a
//! miss (ungoat discipline).
//!
//! Laws this module carries:
//! - **Issue-940 determinism**: every reduction is an ascending fixed order (NEON
//!   lane chains ascending kk; the Gumbel argmax is a strict-`>` first-index scan);
//!   the seeded draw is bit-identical run-to-run on the same arch. Cross-arch
//!   bit-identity is NOT claimed; fused-vs-staged logits agree within the fp32
//!   reassociation band (rel ≤ 1e-5 — T5's bar), never bit-for-bit.
//! - **G4**: zero allocations after construction — every forward writes caller
//!   buffers and [`HeadScratch`]; the packed weights + pair tables are built ONCE
//!   at construction (the build cost counts in G2's cache-fit arm, never in the
//!   hot path).
//! - **Typed bounds**: [`MAX_STAGES`] (8 — fixed staging), [`MAX_ALPHABET`]
//!   (4096 — loud refusal), [`MAX_TABLE_BYTES`] (16 MiB — above it the constructor
//!   returns the typed [`ChainedHeadMode::Staged`] fallback, never a silent ~1.9 GB
//!   table block at K=8/A=4096).
//! - **Freeze/thaw**: the derived tables are BLAKE3-pinned to their input weights
//!   ([`ChainedHead::cached_tables`] / [`ChainedHead::try_new_with_cached_tables`]);
//!   a mismatched cache refuses loud and the caller rebuilds.
//! - **Sampling is exactness, not speed**: Gumbel-max per stage
//!   (`argmax(logits + g)`, `g = −ln(−ln u)`, caller-supplied [`SplitMix64`] stream)
//!   is the exact categorical draw of softmax sampling; softmax exists only inside
//!   the CE instrument.
//! - **Homes**: katgpt-core is the substrate; the zero-dep ports hand-roll the
//!   technique (plan 644 T9, riir-ai issue 1329 row 1 — gated on this plan's G2);
//!   the engine consumes through plan 644 T11 (deferred). The inverse-CDF sampling
//!   arm named optional in plan T3 is deferred with it.

use core::fmt;

/// Fixed staging bound — `K ≤ 8`; above it the constructor refuses loud
/// (plan 644 T1).
pub const MAX_STAGES: usize = 8;

/// Alphabet bound — `A ≤ 4096`; above it the constructor refuses loud.
pub const MAX_ALPHABET: usize = 4096;

/// Typed table-memory bound (verdict round 2) — the fused pair tables above this
/// fall back to [`ChainedHeadMode::Staged`] (or a loud refusal from
/// [`ChainedHead::try_new_fused`]); never a silent ~1.9 GB block at K=8/A=4096.
pub const MAX_TABLE_BYTES: usize = 16 * 1024 * 1024;

/// Which forward the head runs. `Staged` is the typed fallback the constructor
/// returns when the pair tables would exceed [`MAX_TABLE_BYTES`]; the staged
/// comparator itself is available in BOTH modes (it is G2's honest baseline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainedHeadMode {
    /// One stacked GEMM + pair-table row-gathers (tables exist).
    Fused,
    /// Per-stage GEMVs over the conditioned hidden (tables would exceed the
    /// bound; the fused adds are unavailable).
    Staged,
}

impl fmt::Display for ChainedHeadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChainedHeadMode::Fused => f.write_str("fused"),
            ChainedHeadMode::Staged => f.write_str("staged"),
        }
    }
}

/// Typed refusals — every bound and shape mismatch is loud, never a fallback
/// guess (the no-defaults law).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainedHeadError {
    ZeroDimension,
    TooManyStages {
        k: usize,
        max: usize,
    },
    AlphabetTooLarge {
        a: usize,
        max: usize,
    },
    SliceShape {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    HeadCountMismatch {
        weights: usize,
        biases: usize,
        embeddings_plus_one: usize,
    },
    /// The fused tables would exceed [`MAX_TABLE_BYTES`] — returned only by
    /// [`ChainedHead::try_new_fused`]; [`ChainedHead::try_new`] falls back to
    /// [`ChainedHeadMode::Staged`] instead.
    TableMemoryExceeded {
        bytes: usize,
        max: usize,
    },
    /// The adopted cache's table block has the wrong length.
    TableCacheShape {
        expected: usize,
        got: usize,
    },
    /// The adopted cache does not bind to these input weights (or its blob
    /// digest disagrees) — refuse loud; the caller rebuilds.
    TableCacheMismatch {
        expected: [u8; 32],
        got: [u8; 32],
    },
    /// A caller class is outside `[0, A)`.
    ClassOutOfRange {
        stage: usize,
        class: u16,
        alphabet: usize,
    },
    /// A CE target names a row/stage outside the logits.
    TargetOutOfRange {
        row: usize,
        stage: usize,
        rows: usize,
        stages: usize,
    },
    /// A forward whose logits buffer has the wrong length.
    BufferShape {
        expected: usize,
        got: usize,
    },
}

impl fmt::Display for ChainedHeadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChainedHeadError::ZeroDimension => {
                f.write_str("chained_head: degenerate dims (k, a, h must all be ≥ 1)")
            }
            ChainedHeadError::TooManyStages { k, max } => {
                write!(
                    f,
                    "chained_head: k={k} stages exceeds the fixed staging bound MAX_STAGES={max}"
                )
            }
            ChainedHeadError::AlphabetTooLarge { a, max } => {
                write!(f, "chained_head: alphabet a={a} exceeds MAX_ALPHABET={max}")
            }
            ChainedHeadError::SliceShape {
                what,
                expected,
                got,
            } => {
                write!(
                    f,
                    "chained_head: {what} holds {got} floats, expected {expected}"
                )
            }
            ChainedHeadError::HeadCountMismatch {
                weights,
                biases,
                embeddings_plus_one,
            } => write!(
                f,
                "chained_head: {} weights vs {} biases vs {} embeddings (need k, k, and k−1)",
                weights, biases, embeddings_plus_one
            ),
            ChainedHeadError::TableMemoryExceeded { bytes, max } => write!(
                f,
                "chained_head: fused pair tables would hold {bytes} bytes > MAX_TABLE_BYTES={max} \
                 — the typed Staged fallback is the answer, never a silent giant block"
            ),
            ChainedHeadError::TableCacheShape { expected, got } => write!(
                f,
                "chained_head: cached table block holds {got} floats, expected {expected}"
            ),
            ChainedHeadError::TableCacheMismatch { expected, got } => write!(
                f,
                "chained_head: cached tables do not bind to these weights (expected digest {} vs got {}) \
                 — rebuild, never adopt a foreign cache",
                hex16(expected),
                hex16(got)
            ),
            ChainedHeadError::ClassOutOfRange {
                stage,
                class,
                alphabet,
            } => write!(
                f,
                "chained_head: class {class} for stage {stage} is outside the alphabet [0, {alphabet})"
            ),
            ChainedHeadError::TargetOutOfRange {
                row,
                stage,
                rows,
                stages,
            } => write!(
                f,
                "chained_head: CE target (row {row}, stage {stage}) outside the logits ({rows} rows × {stages} stages)"
            ),
            ChainedHeadError::BufferShape { expected, got } => {
                write!(
                    f,
                    "chained_head: logits buffer holds {got} floats, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for ChainedHeadError {}

fn hex16(d: &[u8; 32]) -> String {
    d[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// The house zero-dep deterministic stream (SplitMix64 — the `closure_phase` /
/// `closure_audit` precedent, carried here because the caller SUPPLIES the
/// stream, so the type is part of the API).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 27)
    }

    /// Uniform in the OPEN interval (0, 1) — the +½-lane offset keeps ln(u)
    /// finite (no −inf noise), at 2⁻⁵⁴ granularity no categorical draw can
    /// resolve.
    fn next_unit_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Caller-owned hot-path scratch — sized once when the scratch itself is
/// built (G4: the forwards allocate NOTHING; every buffer here is reused).
#[derive(Debug, Clone)]
pub struct HeadScratch {
    /// h — the staged comparator's conditioned hidden row (ONE reused buffer,
    /// never a clone).
    cond: Vec<f32>,
    /// A — the sampling / CE row (logits + Gumbel noise lands here; the clean
    /// logits stay in the caller's buffer).
    row: Vec<f32>,
    /// 4·h — the NEON A-group packing for the stacked projection.
    ag: Vec<f32>,
}

impl HeadScratch {
    pub fn new(head: &ChainedHead) -> Self {
        Self {
            cond: vec![0.0; head.h],
            row: vec![0.0; head.a],
            ag: vec![0.0; 4 * head.h],
        }
    }
}

/// The derived pair tables + their BLAKE3 binding — the freeze/thaw cache
/// (plan 644 T2: rebuild on weight freeze, verify on thaw). Produced by
/// [`ChainedHead::cached_tables`], adopted by
/// [`ChainedHead::try_new_with_cached_tables`].
#[derive(Debug, Clone, PartialEq)]
pub struct CachedTables {
    /// BLAKE3 over the canonical input weights — the bind the adoption
    /// verifies first.
    pub weights_digest: [u8; 32],
    /// BLAKE3 over (`weights_digest` ‖ the table bits) — the blob integrity
    /// check.
    pub tables_digest: [u8; 32],
    /// The pair tables, flattened in `pairs` order (stage ascending, then
    /// conditioning stage ascending), each A×A row-major.
    pub pair_tables: Vec<f32>,
}

/// The fused chained conditional head (see the module docs for the algebra
/// and the laws).
#[derive(Debug, Clone)]
pub struct ChainedHead {
    k: usize,
    a: usize,
    h: usize,
    mode: ChainedHeadMode,
    /// Stacked `[W_0;…;W_{K−1}]`, row-major ((K·A)×h) — the canonical copy the
    /// staged GEMV rows read.
    stacked: Vec<f32>,
    /// The stacked weights pre-packed into the GEMM tile layout
    /// (construction-time — never rebuilt in the hot path).
    packed: Vec<f32>,
    packed_nb: usize,
    packed_tails: usize,
    /// K·A biases.
    biases: Vec<f32>,
    /// The K−1 per-conditioning-stage byte embeddings (A×h each, row-major,
    /// canonical copy the staged conditioning axpy reads).
    embeddings: Vec<f32>,
    /// Pair tables T[c][c'], A×A each (row = conditioning class, col = stage-c
    /// logit index), flattened in `pairs` order. Empty in Staged mode.
    pair_tables: Vec<f32>,
    /// (stage, cond) per table, stage ascending then cond ascending.
    pairs: Vec<(usize, usize)>,
    /// First pair-table index per stage (prefix over `pairs`), len K+1 — O(1)
    /// hot-path lookup.
    pair_start: [usize; MAX_STAGES + 1],
    weights_digest: [u8; 32],
    tables_digest: [u8; 32],
}

impl ChainedHead {
    /// Builds the head; above the [`MAX_TABLE_BYTES`] bound the tables are
    /// skipped and the head runs [`ChainedHeadMode::Staged`] (the typed
    /// fallback — never a silent giant block).
    ///
    /// `a`/`h` are EXPLICIT — the A×H split is not recoverable from the flat
    /// slice lengths alone (a·h factors many ways), so the split is an
    /// argument and every wrong length refuses loud. `weights`/`biases`: K
    /// slices (A×h row-major / A). `embeddings`: K−1 slices (A×h row-major);
    /// `embeddings[c']` is the E_{c'} that stage c' classes condition LATER
    /// stages through.
    pub fn try_new(
        a: usize,
        h: usize,
        weights: &[&[f32]],
        biases: &[&[f32]],
        embeddings: &[&[f32]],
    ) -> Result<Self, ChainedHeadError> {
        let k = validate_shapes(a, h, weights, biases, embeddings)?;
        let table_bytes = pair_count(k) * a * a * 4;
        let mode = if table_bytes > MAX_TABLE_BYTES {
            ChainedHeadMode::Staged
        } else {
            ChainedHeadMode::Fused
        };
        Self::build(k, a, h, mode, weights, biases, embeddings, None)
    }

    /// The explicit fused posture — refuses with
    /// [`ChainedHeadError::TableMemoryExceeded`] where [`ChainedHead::try_new`]
    /// would fall back to Staged.
    pub fn try_new_fused(
        a: usize,
        h: usize,
        weights: &[&[f32]],
        biases: &[&[f32]],
        embeddings: &[&[f32]],
    ) -> Result<Self, ChainedHeadError> {
        let k = validate_shapes(a, h, weights, biases, embeddings)?;
        let table_bytes = pair_count(k) * a * a * 4;
        if table_bytes > MAX_TABLE_BYTES {
            return Err(ChainedHeadError::TableMemoryExceeded {
                bytes: table_bytes,
                max: MAX_TABLE_BYTES,
            });
        }
        Self::build(
            k,
            a,
            h,
            ChainedHeadMode::Fused,
            weights,
            biases,
            embeddings,
            None,
        )
    }

    /// The freeze/thaw lane: adopt a [`CachedTables`] blob instead of
    /// rebuilding the pair tables. Verifies BOTH binds first — a blob that
    /// does not bind to these input weights (or whose bits fail the blob
    /// digest) refuses [`ChainedHeadError::TableCacheMismatch`] loud; the
    /// caller falls back to [`ChainedHead::try_new`]. The table-memory bound
    /// is checked before any adoption (a cache never widens the bound).
    pub fn try_new_with_cached_tables(
        a: usize,
        h: usize,
        weights: &[&[f32]],
        biases: &[&[f32]],
        embeddings: &[&[f32]],
        cached: &CachedTables,
    ) -> Result<Self, ChainedHeadError> {
        let k = validate_shapes(a, h, weights, biases, embeddings)?;
        let table_bytes = pair_count(k) * a * a * 4;
        if table_bytes > MAX_TABLE_BYTES {
            return Err(ChainedHeadError::TableMemoryExceeded {
                bytes: table_bytes,
                max: MAX_TABLE_BYTES,
            });
        }
        let expected_len = pair_count(k) * a * a;
        if cached.pair_tables.len() != expected_len {
            return Err(ChainedHeadError::TableCacheShape {
                expected: expected_len,
                got: cached.pair_tables.len(),
            });
        }
        let weights_digest = digest_inputs(weights, biases, embeddings, k, a, h);
        if cached.weights_digest != weights_digest {
            return Err(ChainedHeadError::TableCacheMismatch {
                expected: weights_digest,
                got: cached.weights_digest,
            });
        }
        let tables_digest = digest_tables(&weights_digest, &cached.pair_tables);
        if cached.tables_digest != tables_digest {
            return Err(ChainedHeadError::TableCacheMismatch {
                expected: tables_digest,
                got: cached.tables_digest,
            });
        }
        Self::build(
            k,
            a,
            h,
            ChainedHeadMode::Fused,
            weights,
            biases,
            embeddings,
            Some(&cached.pair_tables),
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the build seam mirrors the constructor's five inputs plus the mode/adopt split"
    )]
    fn build(
        k: usize,
        a: usize,
        h: usize,
        mode: ChainedHeadMode,
        weights: &[&[f32]],
        biases: &[&[f32]],
        embeddings: &[&[f32]],
        adopt_tables: Option<&[f32]>,
    ) -> Result<Self, ChainedHeadError> {
        let weights_digest = digest_inputs(weights, biases, embeddings, k, a, h);

        // Canonical stacked weights (row-major (K·A)×h) + the packed tile
        // layout for the fused GEMM — all construction-time.
        let mut stacked = Vec::with_capacity(k * a * h);
        for w in weights {
            stacked.extend_from_slice(w);
        }
        let (packed, packed_nb, packed_tails) = pack_rows(&stacked, h, k * a);
        let mut biases_flat = Vec::with_capacity(k * a);
        for b in biases {
            biases_flat.extend_from_slice(b);
        }
        let mut embeddings_flat = Vec::with_capacity((k - 1) * a * h);
        for e in embeddings {
            embeddings_flat.extend_from_slice(e);
        }

        // Pair tables: T[c][c'] = W_c · E_{c'}ᵀ — for every c' < c
        // (PAIR-indexed: verdict round 2 — stage B needs BOTH E_r·W2ᵀ and
        // E_g·W2ᵀ). Build cost is construction-time and counts in G2's
        // cache-fit arm. Pairs are emitted stage-ascending then cond-
        // ascending, so stage c's pairs occupy a contiguous prefix range.
        // STAGED mode carries no tables and no pairs — the pair bookkeeping
        // is meaningless without them.
        let mut pairs = Vec::new();
        let mut pair_start = [0usize; MAX_STAGES + 1];
        let mut pair_tables = Vec::new();
        if mode == ChainedHeadMode::Fused {
            let mut running = 0usize;
            for (c, slot) in pair_start.iter_mut().enumerate().take(k + 1) {
                *slot = running;
                if c < k {
                    for _cp in 0..c {
                        pairs.push((c, _cp));
                    }
                    running += c;
                }
            }
            match adopt_tables {
                Some(tables) => pair_tables.extend_from_slice(tables),
                None => {
                    let total = pairs.len() * a * a;
                    pair_tables.reserve_exact(total);
                    let mut ag = vec![0.0f32; 4 * h];
                    // Pack each stage's weights ONCE (a stage appears in one
                    // pair per earlier stage — never repack per pair).
                    let mut packed_stages: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(k);
                    for w in weights {
                        packed_stages.push(pack_rows(w, h, a));
                    }
                    for &(c, cp) in &pairs {
                        let start = pair_tables.len();
                        pair_tables.resize(start + a * a, 0.0);
                        let (pw, pnb, ptails) = &packed_stages[c];
                        gemm_nt_packed(
                            embeddings[cp],
                            pw,
                            *pnb,
                            *ptails,
                            a,
                            h,
                            a,
                            &mut ag,
                            &mut pair_tables[start..],
                        );
                    }
                }
            }
        }

        let tables_digest = if mode == ChainedHeadMode::Fused {
            digest_tables(&weights_digest, &pair_tables)
        } else {
            [0; 32]
        };

        Ok(Self {
            k,
            a,
            h,
            mode,
            stacked,
            packed,
            packed_nb,
            packed_tails,
            biases: biases_flat,
            embeddings: embeddings_flat,
            pair_tables,
            pairs,
            pair_start,
            weights_digest,
            tables_digest,
        })
    }

    // ── accessors ──

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn a(&self) -> usize {
        self.a
    }

    pub fn h(&self) -> usize {
        self.h
    }

    pub fn mode(&self) -> ChainedHeadMode {
        self.mode
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    pub fn weights_digest(&self) -> [u8; 32] {
        self.weights_digest
    }

    pub fn tables_digest(&self) -> [u8; 32] {
        self.tables_digest
    }

    /// Logits buffer length for `m` rows (row-major m×(K·A), stage c's block
    /// at `[c·A … (c+1)·A)` within each row).
    pub fn logits_len(&self, m: usize) -> usize {
        m * self.k * self.a
    }

    /// Byte offset of stage `stage`'s block within a logits row.
    pub fn stage_offset(&self, stage: usize) -> usize {
        stage * self.a
    }

    /// The freeze/thaw cache blob (None in Staged mode — no tables exist to
    /// cache).
    pub fn cached_tables(&self) -> Option<CachedTables> {
        if self.mode != ChainedHeadMode::Fused {
            return None;
        }
        Some(CachedTables {
            weights_digest: self.weights_digest,
            tables_digest: self.tables_digest,
            pair_tables: self.pair_tables.clone(),
        })
    }

    // ── forwards ──

    /// The sample-independent part: ONE stacked GEMM + bias into
    /// `logits_out` (m×(K·A)). Available in BOTH modes (the fused ADDS are
    /// what Staged mode lacks).
    pub fn project_unconditioned_into(
        &self,
        hidden: &[f32],
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
    ) -> Result<(), ChainedHeadError> {
        let m = validate_hidden(self, hidden)?;
        let expected = self.logits_len(m);
        if logits_out.len() != expected {
            return Err(ChainedHeadError::BufferShape {
                expected,
                got: logits_out.len(),
            });
        }
        gemm_nt_packed(
            hidden,
            &self.packed,
            self.packed_nb,
            self.packed_tails,
            m,
            self.h,
            self.k * self.a,
            &mut scratch.ag,
            logits_out,
        );
        add_bias_rows(logits_out, &self.biases, m, self.k * self.a);
        Ok(())
    }

    /// Scoring/eval posture (teacher-forced): the full conditioned logits —
    /// `classes` is m·K row-major (`classes[r·K + c]` is stage c's observed
    /// class for row r). Dispatches on [`ChainedHeadMode`]: Fused runs the
    /// stacked GEMM + row-gathers, Staged runs the per-stage GEMV chain.
    pub fn forward_scored_into(
        &self,
        hidden: &[f32],
        classes: &[u16],
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
    ) -> Result<(), ChainedHeadError> {
        match self.mode {
            ChainedHeadMode::Fused => self.fused_scored_into(hidden, classes, scratch, logits_out),
            ChainedHeadMode::Staged => {
                self.forward_staged_scored_into(hidden, classes, scratch, logits_out)
            }
        }
    }

    /// Decode posture (plan 644 T3 `sample_chained`): sequential Gumbel-max
    /// sampling per stage — the exact categorical draw of softmax sampling,
    /// seeded + deterministic. Writes the FINAL conditioned logits (clean,
    /// pre-noise) and the selected classes (m·K row-major) into the caller's
    /// buffers. Dispatches on [`ChainedHeadMode`].
    pub fn sample_chained_into(
        &self,
        hidden: &[f32],
        rng: &mut SplitMix64,
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
        selected_out: &mut [u16],
    ) -> Result<(), ChainedHeadError> {
        match self.mode {
            ChainedHeadMode::Fused => {
                self.fused_decode_into(hidden, rng, scratch, logits_out, selected_out)
            }
            ChainedHeadMode::Staged => {
                self.forward_staged_decode_into(hidden, rng, scratch, logits_out, selected_out)
            }
        }
    }

    /// The clone-free STAGED comparator (plan 644 T2b — G2's honest baseline):
    /// K per-stage GEMVs into the caller's logits, each conditioned hidden
    /// written into ONE reused buffer (`scratch.cond`) — no clones, no
    /// allocations. Available in both modes.
    pub fn forward_staged_scored_into(
        &self,
        hidden: &[f32],
        classes: &[u16],
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
    ) -> Result<(), ChainedHeadError> {
        let m = validate_hidden(self, hidden)?;
        let expected = self.logits_len(m);
        if logits_out.len() != expected {
            return Err(ChainedHeadError::BufferShape {
                expected,
                got: logits_out.len(),
            });
        }
        if classes.len() != m * self.k {
            return Err(ChainedHeadError::SliceShape {
                what: "classes",
                expected: m * self.k,
                got: classes.len(),
            });
        }
        for cls_row in classes.chunks_exact(self.k) {
            for (c, &cls) in cls_row.iter().enumerate() {
                if cls as usize >= self.a {
                    return Err(ChainedHeadError::ClassOutOfRange {
                        stage: c,
                        class: cls,
                        alphabet: self.a,
                    });
                }
            }
        }
        for r in 0..m {
            scratch
                .cond
                .copy_from_slice(&hidden[r * self.h..(r + 1) * self.h]);
            for c in 0..self.k {
                if c > 0 {
                    // cond += E_{c−1}[cls_{c−1}] — ONE reused buffer.
                    let cls = classes[r * self.k + (c - 1)] as usize;
                    let e = &self.embeddings[(c - 1) * self.a * self.h + cls * self.h..][..self.h];
                    for (cv, &ev) in scratch.cond.iter_mut().zip(e) {
                        *cv += ev;
                    }
                }
                let w = &self.stacked[c * self.a * self.h..][..self.a * self.h];
                let b = &self.biases[c * self.a..][..self.a];
                let out = &mut logits_out[r * self.k * self.a + c * self.a..][..self.a];
                for ((ov, wrow), &bv) in out.iter_mut().zip(w.chunks_exact(self.h)).zip(b.iter()) {
                    *ov = dot_row(wrow, &scratch.cond) + bv;
                }
            }
        }
        Ok(())
    }

    /// The staged comparator's decode twin (available in both modes).
    pub fn forward_staged_decode_into(
        &self,
        hidden: &[f32],
        rng: &mut SplitMix64,
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
        selected_out: &mut [u16],
    ) -> Result<(), ChainedHeadError> {
        let m = validate_hidden(self, hidden)?;
        let expected = self.logits_len(m);
        if logits_out.len() != expected {
            return Err(ChainedHeadError::BufferShape {
                expected,
                got: logits_out.len(),
            });
        }
        if selected_out.len() != m * self.k {
            return Err(ChainedHeadError::SliceShape {
                what: "selected",
                expected: m * self.k,
                got: selected_out.len(),
            });
        }
        for r in 0..m {
            scratch
                .cond
                .copy_from_slice(&hidden[r * self.h..(r + 1) * self.h]);
            let sel = &mut selected_out[r * self.k..(r + 1) * self.k];
            for c in 0..self.k {
                let w = &self.stacked[c * self.a * self.h..][..self.a * self.h];
                let b = &self.biases[c * self.a..][..self.a];
                let out = &mut logits_out[r * self.k * self.a + c * self.a..][..self.a];
                for (ov, (wrow, &bv)) in out.iter_mut().zip(w.chunks_exact(self.h).zip(b.iter())) {
                    *ov = dot_row(wrow, &scratch.cond) + bv;
                }
                scratch.row[..self.a].copy_from_slice(out);
                sel[c] = gumbel_argmax(&mut scratch.row[..self.a], rng);
                if c + 1 < self.k {
                    let cls = sel[c] as usize;
                    let e = &self.embeddings[c * self.a * self.h + cls * self.h..][..self.h];
                    for (cv, &ev) in scratch.cond.iter_mut().zip(e) {
                        *cv += ev;
                    }
                }
            }
        }
        Ok(())
    }

    fn fused_scored_into(
        &self,
        hidden: &[f32],
        classes: &[u16],
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
    ) -> Result<(), ChainedHeadError> {
        self.project_unconditioned_into(hidden, scratch, logits_out)?;
        let m = hidden.len() / self.h;
        if classes.len() != m * self.k {
            return Err(ChainedHeadError::SliceShape {
                what: "classes",
                expected: m * self.k,
                got: classes.len(),
            });
        }
        for r in 0..m {
            for c in 0..self.k {
                for t in self.pair_start[c]..self.pair_start[c + 1] {
                    let (_, cp) = self.pairs[t];
                    let cls = classes[r * self.k + cp];
                    if cls as usize >= self.a {
                        return Err(ChainedHeadError::ClassOutOfRange {
                            stage: cp,
                            class: cls,
                            alphabet: self.a,
                        });
                    }
                    let table = &self.pair_tables[t * self.a * self.a..][..self.a * self.a];
                    let row = &mut logits_out[r * self.k * self.a + c * self.a..][..self.a];
                    add_table_row(row, table, cls as usize, self.a);
                }
            }
        }
        Ok(())
    }

    fn fused_decode_into(
        &self,
        hidden: &[f32],
        rng: &mut SplitMix64,
        scratch: &mut HeadScratch,
        logits_out: &mut [f32],
        selected_out: &mut [u16],
    ) -> Result<(), ChainedHeadError> {
        self.project_unconditioned_into(hidden, scratch, logits_out)?;
        let m = hidden.len() / self.h;
        if selected_out.len() != m * self.k {
            return Err(ChainedHeadError::SliceShape {
                what: "selected",
                expected: m * self.k,
                got: selected_out.len(),
            });
        }
        for r in 0..m {
            let mut sel = [0u16; MAX_STAGES];
            for c in 0..self.k {
                for t in self.pair_start[c]..self.pair_start[c + 1] {
                    let (_, cp) = self.pairs[t];
                    let cls = sel[cp] as usize;
                    let table = &self.pair_tables[t * self.a * self.a..][..self.a * self.a];
                    let row = &mut logits_out[r * self.k * self.a + c * self.a..][..self.a];
                    add_table_row(row, table, cls, self.a);
                }
                let stage_row = &mut logits_out[r * self.k * self.a + c * self.a..][..self.a];
                scratch.row[..self.a].copy_from_slice(stage_row);
                sel[c] = gumbel_argmax(&mut scratch.row[..self.a], rng);
            }
            selected_out[r * self.k..(r + 1) * self.k].copy_from_slice(&sel[..self.k]);
        }
        Ok(())
    }

    /// The CE instrument (plan 644 T4) — softmax-based, exact upstream math,
    /// f64 nats. `targets`: (row, stage, class) triples over the CONDITIONED
    /// logits ([`ChainedHead::forward_scored_into`] output with the SAME
    /// classes — the teacher-forced pick semantics).
    pub fn cross_entropy(
        &self,
        logits: &[f32],
        targets: &[(usize, usize, u16)],
        scratch: &mut HeadScratch,
    ) -> Result<f64, ChainedHeadError> {
        let row_len = self.k * self.a;
        if logits.is_empty() || !logits.len().is_multiple_of(row_len) {
            return Err(ChainedHeadError::BufferShape {
                expected: row_len,
                got: logits.len(),
            });
        }
        let rows = logits.len() / row_len;
        let mut nats = 0.0f64;
        for &(row, stage, cls) in targets {
            if row >= rows || stage >= self.k {
                return Err(ChainedHeadError::TargetOutOfRange {
                    row,
                    stage,
                    rows,
                    stages: self.k,
                });
            }
            if cls as usize >= self.a {
                return Err(ChainedHeadError::ClassOutOfRange {
                    stage,
                    class: cls,
                    alphabet: self.a,
                });
            }
            let start = row * row_len + stage * self.a;
            scratch.row[..self.a].copy_from_slice(&logits[start..start + self.a]);
            softmax_inplace(&mut scratch.row[..self.a]);
            let p = scratch.row[cls as usize];
            nats -= (p as f64).ln();
        }
        Ok(nats)
    }
}

// ── math kernels (Issue-940: ascending fixed order everywhere) ──

/// C[M,N] = A[M,K]·W[N,K]ᵀ with W pre-packed (`pack_rows`). NEON 4×16
/// register tiles (the port's tile shape) + 8-wide tail blocks + scalar row
/// remainder; ascending kk, one fused chain per output lane — the pinned
/// reduction order. Cross-arch bit-identity is NOT claimed (the lane chains
/// reassociate vs scalar); run-to-run determinism on one arch holds.
#[allow(
    clippy::too_many_arguments,
    reason = "the GEMM seam mirrors the port's sgemm call shape (packed layout split out)"
)]
fn gemm_nt_packed(
    a: &[f32],
    packed: &[f32],
    nb: usize,
    tails: usize,
    m: usize,
    h: usize,
    n: usize,
    ag: &mut [f32],
    out: &mut [f32],
) {
    debug_assert_eq!(ag.len(), 4 * h);
    debug_assert_eq!(out.len(), m * n);
    out.fill(0.0);
    #[cfg(target_arch = "aarch64")]
    {
        nt_packed_neon(a, packed, nb, tails, m, h, n, ag, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = ag;
        nt_packed_scalar(a, packed, nb, tails, m, h, n, out);
    }
}

/// Packs W (row-major N×K) into the tile layout the GEMM kernel reads:
/// `nb` full 16-column blocks then `ceil((n − nb·16)/8)` 8-column blocks,
/// each block row zero-padded to its block width (padding is never stored —
/// the tail store honors `nw`). Construction-time only.
fn pack_rows(w: &[f32], h: usize, n: usize) -> (Vec<f32>, usize, usize) {
    let nb = n / 16;
    let rem = n - nb * 16;
    let tails = rem.div_ceil(8);
    let mut packed = Vec::with_capacity(nb * h * 16 + tails * h * 8);
    for j in 0..nb {
        for kk in 0..h {
            for cc in 0..16 {
                packed.push(w[(j * 16 + cc) * h + kk]);
            }
        }
    }
    let mut n0 = nb * 16;
    for _ in 0..tails {
        let nw = 8.min(n - n0);
        for kk in 0..h {
            for cc in 0..8 {
                if cc < nw {
                    packed.push(w[(n0 + cc) * h + kk]);
                } else {
                    packed.push(0.0);
                }
            }
        }
        n0 += 8;
    }
    (packed, nb, tails)
}

/// The port's `mk4x16` tile: `acc[r][q] += Σ_kk ap[kk·4 + r] · bp[kk·16 + 4q..]`,
/// ascending kk, ONE fused chain per output lane (the reduction order every
/// caller pins, so loop-nest restructuring around this kernel stays
/// bit-identical).
///
/// # Safety
/// `ap` must hold `4·kn` readable floats, `bp` must hold `16·kn` readable
/// floats (16-lane stride).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mk4x16(
    ap: *const f32,
    bp: *const f32,
    kn: usize,
    acc: &mut [[std::arch::aarch64::float32x4_t; 4]; 4],
) {
    use std::arch::aarch64::*;
    unsafe {
        let [mut r0, mut r1, mut r2, mut r3] = *acc;
        for kk in 0..kn {
            let av = vld1q_f32(ap.add(kk * 4));
            let b = bp.add(kk * 16);
            let bv = [
                vld1q_f32(b),
                vld1q_f32(b.add(4)),
                vld1q_f32(b.add(8)),
                vld1q_f32(b.add(12)),
            ];
            for q in 0..4 {
                r0[q] = vfmaq_laneq_f32::<0>(r0[q], bv[q], av);
                r1[q] = vfmaq_laneq_f32::<1>(r1[q], bv[q], av);
                r2[q] = vfmaq_laneq_f32::<2>(r2[q], bv[q], av);
                r3[q] = vfmaq_laneq_f32::<3>(r3[q], bv[q], av);
            }
        }
        *acc = [r0, r1, r2, r3];
    }
}

/// Tail-block offset in the packed array: `nb` full 16-blocks precede the
/// 8-wide tails.
#[inline(always)]
fn tail_base(nb: usize, jt: usize, h: usize) -> usize {
    nb * h * 16 + jt * h * 8
}

#[cfg(target_arch = "aarch64")]
#[allow(
    clippy::too_many_arguments,
    reason = "the packed-layout split mirrors the shared gemm_nt_packed seam"
)]
fn nt_packed_neon(
    a: &[f32],
    packed: &[f32],
    nb: usize,
    tails: usize,
    m: usize,
    h: usize,
    n: usize,
    ag: &mut [f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let groups = m / 4;
    for g in 0..groups {
        let mm = g * 4;
        for r in 0..4 {
            for (kk, &v) in a[(mm + r) * h..(mm + r + 1) * h].iter().enumerate() {
                ag[kk * 4 + r] = v;
            }
        }
        for j in 0..nb {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
            unsafe {
                mk4x16(
                    ag.as_ptr(),
                    packed[j * h * 16..(j + 1) * h * 16].as_ptr(),
                    h,
                    &mut acc,
                );
            }
            for (r, accr) in acc.iter().enumerate() {
                let dst = &mut out[(mm + r) * n + j * 16..(mm + r) * n + j * 16 + 16];
                for (q, &v) in accr.iter().enumerate() {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                    }
                }
            }
        }
        let mut n0 = nb * 16;
        for jt in 0..tails {
            let nw = 8.min(n - n0);
            let base = tail_base(nb, jt, h);
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 2]; 4] };
            for kk in 0..h {
                let tp = &packed[base + kk * 8..base + kk * 8 + 8];
                let (w0, w1) = unsafe { (vld1q_f32(tp.as_ptr()), vld1q_f32(tp.as_ptr().add(4))) };
                for r in 0..4 {
                    let av = unsafe { vdupq_n_f32(ag[kk * 4 + r]) };
                    acc[r][0] = unsafe { vfmaq_f32(acc[r][0], av, w0) };
                    acc[r][1] = unsafe { vfmaq_f32(acc[r][1], av, w1) };
                }
            }
            for r in 0..4 {
                let dst = &mut out[(mm + r) * n + n0..(mm + r) * n + n0 + nw];
                if nw == 8 {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(dst.as_mut_ptr().add(4), acc[r][1]);
                    }
                } else {
                    let mut t = [0.0f32; 8];
                    unsafe {
                        vst1q_f32(t.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(t.as_mut_ptr().add(4), acc[r][1]);
                    }
                    dst.copy_from_slice(&t[..nw]);
                }
            }
            n0 += 8;
        }
    }
    // Row remainder (m % 4 — covers m=1..3): the packed register-resident
    // GEMV arm (verdict session 34a36959 r1). Per 16-block, FOUR f32x4
    // accumulators held in registers across the whole kk loop; per kk,
    // broadcast a[kk] and vfmaq against the contiguous packed stream; ONE
    // store per block. The old scalar loop read-modify-wrote `orow` inside
    // the kk loop — LLVM cannot prove `orow`/`packed` disjoint, so the
    // accumulator round-tripped memory 64× per block. This arm has NO store
    // inside the kk loop, so the accumulators stay in registers. Same
    // per-lane ascending-kk FMA chain as the tile path above: a row is
    // bit-identical whether it goes through a tile group or this arm.
    for mi in groups * 4..m {
        let arow = &a[mi * h..(mi + 1) * h];
        let orow = &mut out[mi * n..(mi + 1) * n];
        for j in 0..nb {
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); 4];
                for (kk, &a_kk) in arow.iter().enumerate() {
                    let av = vdupq_n_f32(a_kk);
                    let bp = packed.as_ptr().add((j * h + kk) * 16);
                    for (q, acc_q) in acc.iter_mut().enumerate() {
                        *acc_q = vfmaq_f32(*acc_q, av, vld1q_f32(bp.add(q * 4)));
                    }
                }
                let dst = orow.as_mut_ptr().add(j * 16);
                for (q, &acc_q) in acc.iter().enumerate() {
                    vst1q_f32(dst.add(q * 4), acc_q);
                }
            }
        }
        let mut n0 = nb * 16;
        for jt in 0..tails {
            let nw = 8.min(n - n0);
            let base = tail_base(nb, jt, h);
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); 2];
                for (kk, &a_kk) in arow.iter().enumerate() {
                    let av = vdupq_n_f32(a_kk);
                    let tp = packed.as_ptr().add(base + kk * 8);
                    acc[0] = vfmaq_f32(acc[0], av, vld1q_f32(tp));
                    acc[1] = vfmaq_f32(acc[1], av, vld1q_f32(tp.add(4)));
                }
                let dst = orow.as_mut_ptr().add(n0);
                if nw == 8 {
                    vst1q_f32(dst, acc[0]);
                    vst1q_f32(dst.add(4), acc[1]);
                } else {
                    let mut t = [0.0f32; 8];
                    vst1q_f32(t.as_mut_ptr(), acc[0]);
                    vst1q_f32(t.as_mut_ptr().add(4), acc[1]);
                    orow[n0..n0 + nw].copy_from_slice(&t[..nw]);
                }
            }
            n0 += 8;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn nt_packed_scalar(
    a: &[f32],
    packed: &[f32],
    nb: usize,
    tails: usize,
    m: usize,
    h: usize,
    n: usize,
    out: &mut [f32],
) {
    for mi in 0..m {
        let arow = &a[mi * h..(mi + 1) * h];
        let orow = &mut out[mi * n..(mi + 1) * n];
        for j in 0..nb {
            for kk in 0..h {
                let av = arow[kk];
                let prow = &packed[(j * h + kk) * 16..(j * h + kk) * 16 + 16];
                for (cv, &wv) in orow[j * 16..j * 16 + 16].iter_mut().zip(prow) {
                    *cv += av * wv;
                }
            }
        }
        let mut n0 = nb * 16;
        for jt in 0..tails {
            let nw = 8.min(n - n0);
            let base = tail_base(nb, jt, h);
            for kk in 0..h {
                let av = arow[kk];
                let prow = &packed[base + kk * 8..base + kk * 8 + 8];
                for (cv, &wv) in orow[n0..n0 + nw].iter_mut().zip(&prow[..nw]) {
                    *cv += av * wv;
                }
            }
            n0 += 8;
        }
    }
}

/// One dot over `h` — ascending order pinned (the staged GEMV's reduction
/// order; NEON 4-lane fused chains + scalar tail).
fn dot_row(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut acc = unsafe { vdupq_n_f32(0.0) };
        let chunks = x.len() / 4;
        for i in 0..chunks {
            let wv = unsafe { vld1q_f32(w.as_ptr().add(i * 4)) };
            let xv = unsafe { vld1q_f32(x.as_ptr().add(i * 4)) };
            acc = unsafe { vfmaq_f32(acc, wv, xv) };
        }
        let mut sum = unsafe { vaddvq_f32(acc) };
        for i in chunks * 4..x.len() {
            sum += w[i] * x[i];
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        w.iter().zip(x.iter()).map(|(&wv, &xv)| wv * xv).sum()
    }
}

/// Gumbel-max categorical draw: `argmax(logits + g)`, `g = −ln(−ln u)` per
/// class, u from the caller's stream. STRICT `>` scan — first index wins
/// ties (Issue-940's fixed tie rule). Two logs per logit (f64) — exactness,
/// not speed.
fn gumbel_argmax(row: &mut [f32], rng: &mut SplitMix64) -> u16 {
    for v in row.iter_mut() {
        let u = rng.next_unit_open();
        let g = -((-u.ln()).ln());
        *v += g as f32;
    }
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u16
}

/// `out += table[cls·A .. cls·A + A]` — the A-wide row-gather add.
fn add_table_row(out: &mut [f32], table: &[f32], cls: usize, a: usize) {
    let t = &table[cls * a..cls * a + a];
    for (ov, &tv) in out.iter_mut().zip(t) {
        *ov += tv;
    }
}

fn add_bias_rows(out: &mut [f32], biases: &[f32], m: usize, row_len: usize) {
    for row in out.chunks_exact_mut(row_len).take(m) {
        for (ov, &bv) in row.iter_mut().zip(biases) {
            *ov += bv;
        }
    }
}

/// Softmax in place — ascending order, max-subtracted; exists ONLY inside
/// the CE instrument (upstream parity), never in the sampling path.
fn softmax_inplace(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

fn pair_count(k: usize) -> usize {
    k * (k - 1) / 2
}

fn validate_shapes(
    a: usize,
    h: usize,
    weights: &[&[f32]],
    biases: &[&[f32]],
    embeddings: &[&[f32]],
) -> Result<usize, ChainedHeadError> {
    let k = weights.len();
    if k < 1 || a < 1 || h < 1 {
        return Err(ChainedHeadError::ZeroDimension);
    }
    if k > MAX_STAGES {
        return Err(ChainedHeadError::TooManyStages { k, max: MAX_STAGES });
    }
    if a > MAX_ALPHABET {
        return Err(ChainedHeadError::AlphabetTooLarge {
            a,
            max: MAX_ALPHABET,
        });
    }
    if biases.len() != k || embeddings.len() + 1 != k {
        return Err(ChainedHeadError::HeadCountMismatch {
            weights: k,
            biases: biases.len(),
            embeddings_plus_one: embeddings.len() + 1,
        });
    }
    for w in weights {
        if w.len() != a * h {
            return Err(ChainedHeadError::SliceShape {
                what: "weight",
                expected: a * h,
                got: w.len(),
            });
        }
    }
    for b in biases {
        if b.len() != a {
            return Err(ChainedHeadError::SliceShape {
                what: "bias",
                expected: a,
                got: b.len(),
            });
        }
    }
    for e in embeddings {
        if e.len() != a * h {
            return Err(ChainedHeadError::SliceShape {
                what: "embedding",
                expected: a * h,
                got: e.len(),
            });
        }
    }
    Ok(k)
}

fn validate_hidden(head: &ChainedHead, hidden: &[f32]) -> Result<usize, ChainedHeadError> {
    if hidden.is_empty() || !hidden.len().is_multiple_of(head.h) {
        return Err(ChainedHeadError::SliceShape {
            what: "hidden",
            expected: head.h,
            got: hidden.len(),
        });
    }
    Ok(hidden.len() / head.h)
}

/// Canonical input digest — BLAKE3 over the dims + every slice's length and
/// f32-as-bits (LE) content; the freeze/thaw bind (f32-as-bits per the
/// house law, LE for cross-run canonicality).
fn digest_inputs(
    weights: &[&[f32]],
    biases: &[&[f32]],
    embeddings: &[&[f32]],
    k: usize,
    a: usize,
    h: usize,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"katgpt.chained_head.weights.v1");
    hasher.update(&(k as u64).to_le_bytes());
    hasher.update(&(a as u64).to_le_bytes());
    hasher.update(&(h as u64).to_le_bytes());
    for (tag, slices) in [("w", weights), ("b", biases), ("e", embeddings)] {
        hasher.update(tag.as_bytes());
        hasher.update(&(slices.len() as u64).to_le_bytes());
        for s in slices {
            hasher.update(&(s.len() as u64).to_le_bytes());
            for v in s.iter() {
                hasher.update(&v.to_le_bytes());
            }
        }
    }
    hasher.finalize().into()
}

fn digest_tables(weights_digest: &[u8; 32], tables: &[f32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"katgpt.chained_head.tables.v1");
    hasher.update(weights_digest);
    for v in tables {
        hasher.update(&v.to_le_bytes());
    }
    hasher.finalize().into()
}
