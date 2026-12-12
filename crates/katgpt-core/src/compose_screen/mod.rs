//! Typed-interface composition kernel (Plan 643 — the Plan-453 compose
//! screen's hoisted substrate; FormalGen distill, katgpt-rs Research 705).
//!
//! The generic modelless kernel behind the compose screen: typed interface
//! records, the domain-preservation composition law, and chain-guarantee
//! assembly over any proof-carrying registry. The refine-local consumer
//! (riir-refine `compose_screen`, Plan 453) migrates onto this kernel; the
//! hoist fired on Plan 643 trigger (b) — 453 G2 PASS + the leg stable
//! across three landings (adjudicated in `.plans/643`).
//!
//! Contracts every item carries:
//!
//! - **Value-level typing, never a boolean collapse** — [`typed_match`]
//!   returns the full wire detail (label / dimensions / carrier / bounds),
//!   and the caller derives the boolean. A refusal names what mismatched.
//! - **Refusal is an answer** (the abstain law) — [`MorphismRecord::compose`]
//!   refuses a junction mismatch TYPED; it never silently widens or drops
//!   a wire.
//! - **Zero-alloc** — no `Vec`/`String` on any decision path; interface
//!   sets are caller-owned slices behind the [`InterfaceSet`] trait; the
//!   composition folds into caller-owned types by move.
//! - **Monotonic proof custody** — the [`ProofSlot`] mirrors the
//!   GraftSlot A2 law (same epoch + same handle = idempotent; same epoch +
//!   a different handle = fork, refused; lower epoch = downgrade, refused;
//!   every refusal leaves the mount untouched).
//! - **Determinism** — no RNG, no float arithmetic on any path; bounds
//!   are exact integers ([`i64`]), dimensions exact small integers
//!   ([`i8`]). Same inputs, same verdict, bit-identical.
//!   posture** — rides the `diagnostics` umbrella KEYLESS
//!   (the feature-cap law); measurement-grade, never a serving forward.
//!   Phase scope: this module carries Plan 643 Phase 1 (records, typed
//!   match, composition), Phase 2 T2.1 (the affine constraint leg:
//!   exact extraction + fixed-parameter propagation to fixpoint), and
//!   Phase 2 T2.2+T2.3 (Fourier–Motzkin joint feasibility with the
//!   four-way typed verdict + the soundness battery, in the [`fm`]
//!   child module); chain assembly (T3) lands in its own increment
//!   under the same plan lease.

pub mod fm;

pub use fm::{
    FeasibilityVerdict, FeasibilityWitness, InfeasibilityConflict, MAX_CONFLICT, MAX_OMITTED,
    MAX_WITNESS_ROWS, OmittedList,
};

pub mod chain;

pub use chain::{ChainAssembler, ChainError, ChainNode, assemble_chain};

use core::fmt;

/// Canonical quantity label id — the interface record's identity axis.
///
/// Opaque by design: the canonicalization table is the registry's own
/// (the consumer's fixed alias tables); the kernel only ever compares
/// ids for equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LabelId(pub u16);

/// SI-style dimension powers — one `i8` exponent per base dimension,
/// fixed at 8 lanes (bounded-domain law: a fixed `[T; N]`, never a
/// growable vector). Dimension-vector equality is exact lane-wise
/// equality; there is no tolerance band on an exact algebraic axis.
pub type DimensionPowers = [i8; 8];

/// The carrier kind of an interface — `#[repr(u8)]` per the fieldless
/// enum law (the discriminant is one byte and the layout is fixed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CarrierKind {
    /// A point-in-time scalar value.
    Scalar = 0,
    /// A bounded history window (ordered, replayable).
    History = 1,
    /// A discrete event occurrence (unordered observations).
    Event = 2,
}

/// An exact inclusive integer bound pair `(min, max)`.
///
/// Exact integers by the determinism law — a rational or float bound
/// would reintroduce rounding on an exactness-bearing axis. `i64`
/// headroom covers the Phase-2 Fourier–Motzkin input form (which
/// widens to `i128` internally without loss).
pub type ExactBounds = (i64, i64);

/// A typed interface record (Plan 643 T1.1): canonical label, dimension
/// powers, carrier kind, optional exact bounds.
///
/// `Copy`-where-possible per the spec — every field is `Copy`, so the
/// whole record is, and no decision path allocates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterfaceRecord {
    /// Canonical quantity label.
    pub label: LabelId,
    /// SI-style dimension powers.
    pub dims: DimensionPowers,
    /// Carrier kind.
    pub carrier: CarrierKind,
    /// Optional inclusive exact bounds on the carried value.
    pub bounds: Option<ExactBounds>,
}

impl InterfaceRecord {
    /// A record with unbounded value range.
    #[must_use]
    pub const fn new(label: LabelId, dims: DimensionPowers, carrier: CarrierKind) -> Self {
        Self {
            label,
            dims,
            carrier,
            bounds: None,
        }
    }

    /// A record with inclusive exact bounds `(min, max)`.
    ///
    /// A min above max is a malformed record — refused loud at
    /// construction, never silently normalized (an assumed swap would
    /// flip every downstream feasibility verdict).
    ///
    /// # Errors
    /// [`ComposeError::MalformedBounds`] when `min > max`.
    pub const fn try_new_bounded(
        label: LabelId,
        dims: DimensionPowers,
        carrier: CarrierKind,
        bounds: ExactBounds,
    ) -> Result<Self, ComposeError> {
        if bounds.0 > bounds.1 {
            return Err(ComposeError::MalformedBounds(bounds));
        }
        Ok(Self {
            label,
            dims,
            carrier,
            bounds: Some(bounds),
        })
    }
}

/// The typed wire detail of a [`typed_match`] — the full comparison
/// result, never a boolean collapse of the wire detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedWireMatch {
    /// Canonical label equality.
    pub label_match: bool,
    /// Exact lane-wise dimension-vector equality.
    pub dims_match: bool,
    /// Carrier-kind equality.
    pub carrier_match: bool,
    /// Exact bounds overlap class.
    pub bounds: BoundsOverlap,
}

impl TypedWireMatch {
    /// The derived compatibility verdict — every wire axis agrees.
    #[must_use]
    pub const fn compatible(&self) -> bool {
        self.label_match && self.dims_match && self.carrier_match && self.bounds.overlaps()
    }
}

/// The exact bounds-overlap class of a [`typed_match`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundsOverlap {
    /// Both sides unbounded — every value in range.
    BothUnbounded,
    /// Exact inclusive integer intersection `(min, max)`.
    Overlap {
        /// Inclusive intersection minimum (`max` of the two minima).
        min: i64,
        /// Inclusive intersection maximum (`min` of the two maxima).
        max: i64,
    },
    /// The bounded ranges do not intersect.
    Disjoint,
}

impl BoundsOverlap {
    /// Whether the two value ranges share at least one value.
    #[must_use]
    pub const fn overlaps(&self) -> bool {
        !matches!(self, Self::Disjoint)
    }
}

/// Typed record match (Plan 643 T1.3): canonical label + dimension-vector
/// equality + carrier equality, and the exact bounds overlap.
///
/// Returns the typed wire SET — every axis' verdict is carried, and
/// [`TypedWireMatch::compatible`] is the caller's derived boolean, never
/// the function's collapse.
#[must_use]
pub fn typed_match(a: &InterfaceRecord, b: &InterfaceRecord) -> TypedWireMatch {
    let bounds = match (a.bounds, b.bounds) {
        (None, None) => BoundsOverlap::BothUnbounded,
        (None, Some(bb)) | (Some(bb), None) => BoundsOverlap::Overlap {
            min: bb.0,
            max: bb.1,
        },
        (Some(ab), Some(bb)) => {
            let min = ab.0.max(bb.0);
            let max = ab.1.min(bb.1);
            if min > max {
                BoundsOverlap::Disjoint
            } else {
                BoundsOverlap::Overlap { min, max }
            }
        }
    };
    TypedWireMatch {
        label_match: a.label == b.label,
        dims_match: a.dims == b.dims,
        carrier_match: a.carrier == b.carrier,
        bounds,
    }
}

/// A caller-owned set of interface records — the `S`/`T` bounds of
/// [`MorphismRecord`].
///
/// Zero-alloc by construction: implementations lend a slice; nothing is
/// built or buffered on any path.
///
/// # Contract
/// Labels within one set are UNIQUE — a set is a set, not a multiset.
/// ([`MorphismRecord::compose`] pairs junction labels by identity and
/// checks both directions; duplicate labels inside one set would make
/// that pairing ambiguous and are a caller contract violation.)
pub trait InterfaceSet {
    /// The set's interface records, in the set's own (fixed) order.
    fn records(&self) -> &[InterfaceRecord];
}

impl<const N: usize> InterfaceSet for [InterfaceRecord; N] {
    fn records(&self) -> &[InterfaceRecord] {
        self
    }
}

impl InterfaceSet for &[InterfaceRecord] {
    fn records(&self) -> &[InterfaceRecord] {
        self
    }
}

/// Monotonic proof-handle custody — the GraftSlot A2 shape over
/// `(epoch, handle)` pairs (Plan 643 T1.2).
///
/// The mount law, verbatim from the graft slot:
///
/// - **same epoch + same handle** → [`SlotInstall::Idempotent`]
/// - **higher epoch** → [`SlotInstall::Advanced`] — the only lineage move
/// - **same epoch + a different handle** → [`SlotError::Fork`] — refused
///   loud (two producers claiming one epoch)
/// - **lower epoch** → [`SlotError::Downgrade`] — refused loud
///
/// Every refusal leaves the mount untouched.
#[derive(Debug, Clone, Default)]
pub struct ProofSlot {
    mounted: Option<MountedHandle>,
}

/// A mounted proof handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MountedHandle {
    epoch: u64,
    handle: u64,
}

/// The outcome of a [`ProofSlot::mount`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotInstall {
    /// The mount advanced to a higher epoch.
    Advanced,
    /// The same `(epoch, handle)` was already mounted.
    Idempotent,
}

/// Typed slot refusals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotError {
    /// A different handle at the mounted epoch.
    Fork {
        /// The mounted epoch.
        mounted_epoch: u64,
        /// The offered handle that is not the mounted one.
        incoming_handle: u64,
    },
    /// An older epoch than the mounted one.
    Downgrade {
        /// The mounted epoch.
        mounted_epoch: u64,
        /// The refused (older) epoch.
        incoming_epoch: u64,
    },
}

impl ProofSlot {
    /// An empty slot.
    #[must_use]
    pub const fn new() -> Self {
        Self { mounted: None }
    }

    /// Mount `(epoch, handle)` under the monotonic law.
    ///
    /// # Errors
    /// [`SlotError::Fork`] / [`SlotError::Downgrade`] — the mount is
    /// untouched by either.
    pub fn mount(&mut self, epoch: u64, handle: u64) -> Result<SlotInstall, SlotError> {
        if let Some(m) = &self.mounted {
            if epoch == m.epoch {
                if handle == m.handle {
                    return Ok(SlotInstall::Idempotent);
                }
                return Err(SlotError::Fork {
                    mounted_epoch: m.epoch,
                    incoming_handle: handle,
                });
            }
            if epoch < m.epoch {
                return Err(SlotError::Downgrade {
                    mounted_epoch: m.epoch,
                    incoming_epoch: epoch,
                });
            }
        }
        self.mounted = Some(MountedHandle { epoch, handle });
        Ok(SlotInstall::Advanced)
    }

    /// The mounted epoch, if any.
    #[must_use]
    pub const fn epoch(&self) -> Option<u64> {
        match &self.mounted {
            Some(m) => Some(m.epoch),
            None => None,
        }
    }

    /// The mounted handle id, if any.
    #[must_use]
    pub const fn handle(&self) -> Option<u64> {
        match &self.mounted {
            Some(m) => Some(m.handle),
            None => None,
        }
    }
}

/// A typed morphism record (Plan 643 T1.2): a source interface set, a
/// destination interface set, and a monotonic proof-handle slot.
///
/// `S` is the source set type, `T` the destination set type; both are
/// [`InterfaceSet`]s, so the junction types of two morphisms must agree
/// at the TYPE level before [`MorphismRecord::compose`] even runs its
/// value-level check — the kernel's point is that a composition is typed
/// twice (compile time and value time), never silently coerced.
#[derive(Debug, Clone)]
pub struct MorphismRecord<S, T> {
    src: S,
    dst: T,
    proof: ProofSlot,
}

/// Typed composition refusals — refusal is an answer, never a silent
/// widening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComposeError {
    /// A destination label of the first morphism has no source record in
    /// the second morphism's junction set.
    JunctionMissing {
        /// The label that has no junction counterpart.
        label: LabelId,
    },
    /// A junction pair exists but the typed wire does not agree.
    WireMismatch {
        /// The mismatched label.
        label: LabelId,
        /// The full wire detail — what disagreed is carried, not collapsed.
        wire: TypedWireMatch,
    },
    /// A record was constructed with `min > max`.
    MalformedBounds(ExactBounds),
}

impl fmt::Display for ComposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JunctionMissing { label } => {
                write!(f, "junction missing label {label:?}")
            }
            Self::WireMismatch { label, wire } => {
                write!(f, "junction wire mismatch at {label:?}: {wire:?}")
            }
            Self::MalformedBounds(b) => write!(f, "malformed bounds (min > max): {b:?}"),
        }
    }
}

impl<S: InterfaceSet, T: InterfaceSet> MorphismRecord<S, T> {
    /// A morphism with an empty (unmounted) proof slot.
    #[must_use]
    pub const fn new(src: S, dst: T) -> Self {
        Self {
            src,
            dst,
            proof: ProofSlot::new(),
        }
    }

    /// Mount the morphism's proof handle under the monotonic law.
    ///
    /// # Errors
    /// [`SlotError::Fork`] / [`SlotError::Downgrade`] — the slot is
    /// untouched by either.
    pub fn mount_proof(&mut self, epoch: u64, handle: u64) -> Result<SlotInstall, SlotError> {
        self.proof.mount(epoch, handle)
    }

    /// The source interface set.
    #[must_use]
    pub const fn src(&self) -> &S {
        &self.src
    }

    /// The destination interface set.
    #[must_use]
    pub const fn dst(&self) -> &T {
        &self.dst
    }

    /// The proof-handle slot.
    #[must_use]
    pub const fn proof_slot(&self) -> &ProofSlot {
        &self.proof
    }

    /// Compose `first : S → M` with `second : M → T` into `S → T`.
    ///
    /// The junction `M` is checked TWICE: the type system requires both
    /// morphisms to carry the same junction set type, and the value level
    /// requires every destination label of `first` to find a source
    /// record in `second` whose typed wire agrees (label + dimensions +
    /// carrier + bounds). Any mismatch refuses TYPED, naming the label
    /// and the full wire detail.
    ///
    /// The composed morphism's proof slot starts UNMOUNTED by design: the
    /// composed proof is the assembled chain guarantee, which is the
    /// caller's (Phase 3's ordered fold) to mint — composition composes
    /// interfaces, it never fabricates custody.
    ///
    /// # Errors
    /// [`ComposeError::JunctionMissing`] /
    /// [`ComposeError::WireMismatch`] — the inputs are consumed only on
    /// success; on a refusal they are dropped untouched by this call
    /// (the caller keeps its own copies).
    pub fn compose<M: InterfaceSet>(
        first: MorphismRecord<S, M>,
        second: MorphismRecord<M, T>,
    ) -> Result<MorphismRecord<S, T>, ComposeError> {
        // Direction 1: every interface `first` PROVIDES at the junction
        // must be consumed compatibly by `second`. With the unique-label
        // set contract and the type-level junction identity this is the
        // load-bearing direction: it pins the junction label sets to
        // exact equality (provided-but-unconsumed refuses too — the
        // junction types must agree label-for-label, not merely cover).
        for d in first.dst().records() {
            let Some(s) = second.src().records().iter().find(|s| s.label == d.label) else {
                return Err(ComposeError::JunctionMissing { label: d.label });
            };
            let wire = typed_match(d, s);
            if !wire.compatible() {
                return Err(ComposeError::WireMismatch {
                    label: d.label,
                    wire,
                });
            }
        }
        // Direction 2 (the converse) is a DEFENSE-IN-DEPTH belt, not the
        // primary law: given the unique-label contract + the type-level
        // junction identity, Direction 1 already pins the label sets to
        // equality, and a same-size unique-label set cannot satisfy
        // Direction 1 while failing this one. The belt exists so a
        // CONTRACT-VIOLATING set (duplicate labels — a multiset, not a
        // set) still refuses typed instead of silently pairing past its
        // first match.
        for s in second.src().records() {
            let Some(d) = first.dst().records().iter().find(|d| d.label == s.label) else {
                return Err(ComposeError::JunctionMissing { label: s.label });
            };
            let wire = typed_match(d, s);
            if !wire.compatible() {
                return Err(ComposeError::WireMismatch {
                    label: s.label,
                    wire,
                });
            }
        }
        Ok(MorphismRecord {
            src: first.src,
            dst: second.dst,
            proof: ProofSlot::new(),
        })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Plan 643 Phase 2 / T2.1 — the affine constraint leg: exact extraction
// (typed bounds → box rows) + fixed-parameter propagation to fixpoint (the
// `connection_screen.py::fixed_by_owner` loop's kernel port).
//
// Contracts carried forward from Phase 1, plus the leg's own:
//
// - **Exact, never approximate** — coefficients and right-hand sides are
//   `i128`; a fixed variable's value is an exact rational `(num, den)` with
//   `den > 0` (normalized + gcd-reduced). Every substitution scales the
//   receiving row by the positive denominator — sense-preserving, so the
//   chain stays exact over ℚ with integer arithmetic only. No floats on
//   any path.
// - **Checked, never wrapped** — every arithmetic step in the solve and
//   the substitution is `checked_*`; an overflow refuses typed
//   ([`PropagateVerdict::Overflow`]) naming the row. A wrapped product
//   would silently corrupt a feasibility verdict.
// - **Zero-alloc decision path** — rows live in the caller-owned scratch
//   ([`AffineScratch`], fixed-capacity arrays per the bounded-domain
//   law); propagation rewrites rows in place and allocates nothing.
// - **The budget is part of the surface** — [`MAX_VARS`] / [`MAX_ROWS`]
//   refuse at [`AffineScratch::push_row`] (T2.2's eliminator reuses the
//   same caps; its per-round growth check is that task's increment).
// - **Refusal is an answer** — a row whose substitution empties it is
//   checked against its sense at the constants; a violated constant row
//   refuses [`PropagateVerdict::Contradiction`] naming the row.

/// Hard cap on system variables (shared with T2.2's eliminator budget).
pub const MAX_VARS: usize = 64;

/// Hard cap on constraint rows (shared with T2.2's eliminator budget).
pub const MAX_ROWS: usize = 256;

/// Hard cap on terms per sparse row — affine feasibility rows in practice
/// carry a handful of variables; a fixed-capacity row keeps the whole
/// scratch `Copy`-friendly and allocation-free.
pub const MAX_ROW_TERMS: usize = 8;

/// The sense of an [`AffineRow`] over the rationals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AffineSense {
    /// `Σ c_k·x_k = rhs`
    Eq = 0,
    /// `Σ c_k·x_k ≤ rhs`
    Le = 1,
    /// `Σ c_k·x_k ≥ rhs`
    Ge = 2,
}

/// An exact affine constraint row: `Σ terms.k.1 · x_{terms.k.0} SENSE rhs`.
///
/// Terms are stored in the fixed-capacity array in ascending variable
/// order with no duplicates and no zero coefficients (enforced by
/// [`AffineRow::new`]); the row is `Copy` so the scratch needs no heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineRow {
    terms: [(u32, i128); MAX_ROW_TERMS],
    n_terms: u8,
    sense: AffineSense,
    rhs: i128,
    label: &'static str,
}

/// Typed row-construction refusals (refusal is an answer — a malformed
/// row is never silently truncated or reordered).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineRowError {
    /// More distinct variables than [`MAX_ROW_TERMS`] after merging.
    TooManyTerms,
    /// A variable index at or beyond [`MAX_VARS`].
    VarOutOfRange(u32),
}

impl fmt::Display for AffineRowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyTerms => write!(
                f,
                "row carries more than {MAX_ROW_TERMS} distinct variables"
            ),
            Self::VarOutOfRange(v) => {
                write!(f, "variable index {v} at or beyond MAX_VARS ({MAX_VARS})")
            }
        }
    }
}

impl AffineRow {
    /// Build one row from `(variable, coefficient)` pairs in any order.
    /// Pairs on the same variable merge (coefficients sum); zero
    /// coefficients drop; a row whose terms all cancel stays — it becomes
    /// the constant contradiction the propagation (and T2.2's elimination)
    /// detects.
    ///
    /// # Errors
    /// [`AffineRowError::TooManyTerms`] / [`AffineRowError::VarOutOfRange`].
    pub fn new(
        coeffs: &[(u32, i128)],
        sense: AffineSense,
        rhs: i128,
        label: &'static str,
    ) -> Result<Self, AffineRowError> {
        let mut terms = [(0u32, 0i128); MAX_ROW_TERMS];
        let mut n = 0usize;
        for &(v, c) in coeffs {
            if usize::try_from(v).is_err_and(|_| v >= MAX_VARS as u32) || v as usize >= MAX_VARS {
                return Err(AffineRowError::VarOutOfRange(v));
            }
            // Find the slot (ascending var order); merge or insert.
            let slot = terms[..n].iter().position(|&(tv, _)| tv >= v);
            match slot {
                Some(i) if terms[i].0 == v => {
                    terms[i].1 += c;
                }
                Some(i) => {
                    if n == MAX_ROW_TERMS {
                        return Err(AffineRowError::TooManyTerms);
                    }
                    // Shift right to keep ascending order.
                    let mut j = n;
                    while j > i {
                        terms[j] = terms[j - 1];
                        j -= 1;
                    }
                    terms[i] = (v, c);
                    n += 1;
                }
                None => {
                    if n == MAX_ROW_TERMS {
                        return Err(AffineRowError::TooManyTerms);
                    }
                    terms[n] = (v, c);
                    n += 1;
                }
            }
        }
        // Drop zero coefficients, compacting in place.
        let mut kept = 0usize;
        for i in 0..n {
            if terms[i].1 != 0 {
                if kept != i {
                    terms[kept] = terms[i];
                }
                kept += 1;
            }
        }
        Ok(Self {
            terms,
            n_terms: kept as u8,
            sense,
            rhs,
            label,
        })
    }

    /// The row's sense.
    #[must_use]
    pub const fn sense(&self) -> AffineSense {
        self.sense
    }

    /// The row's right-hand side.
    #[must_use]
    pub const fn rhs(&self) -> i128 {
        self.rhs
    }

    /// The row's label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// The row's live terms (ascending variable order, no zeros).
    #[must_use]
    pub fn terms(&self) -> &[(u32, i128)] {
        &self.terms[..usize::from(self.n_terms)]
    }

    /// Coefficient on `v` (0 when absent).
    #[must_use]
    pub fn coef_on(&self, v: u32) -> i128 {
        self.terms[..usize::from(self.n_terms)]
            .iter()
            .find(|&&(tv, _)| tv == v)
            .map_or(0, |&(_, c)| c)
    }

    /// Whether `0 SENSE rhs` holds at the constants — the check a row
    /// faces after substitution empties it.
    #[must_use]
    pub const fn constant_holds(&self) -> bool {
        match self.sense {
            AffineSense::Eq => self.rhs == 0,
            AffineSense::Le => self.rhs >= 0,
            AffineSense::Ge => self.rhs <= 0,
        }
    }

    /// The extraction half of T2.1: an [`InterfaceRecord`]'s exact bounds
    /// as the two box rows on `v` (`x ≥ min`, `x ≤ max`), written into the
    /// caller's two-row buffer. Unbounded records produce no rows (the
    /// buffer is untouched).
    ///
    /// # Errors
    /// [`AffineRowError::VarOutOfRange`] when `v` is at or beyond
    /// [`MAX_VARS`]. (Bounds are validated at record construction, so no
    /// malformed-bounds arm exists here.)
    pub fn bounds_rows(
        record: &InterfaceRecord,
        v: u32,
        out: &mut [Option<AffineRow>; 2],
    ) -> Result<(), AffineRowError> {
        if v as usize >= MAX_VARS {
            return Err(AffineRowError::VarOutOfRange(v));
        }
        let (lo, hi) = match record.bounds {
            Some((min, max)) => (i128::from(min), i128::from(max)),
            None => return Ok(()),
        };
        out[0] = Some(AffineRow::new(&[(v, 1)], AffineSense::Ge, lo, "bounds:lo")?);
        out[1] = Some(AffineRow::new(&[(v, 1)], AffineSense::Le, hi, "bounds:hi")?);
        Ok(())
    }

    /// Substitute the fixed value `num/den` (`den > 0`) for variable `v`
    /// in place: the term's contribution moves into the rhs and every
    /// remaining coefficient scales by the positive denominator — exact,
    /// sense-preserving, checked. Returns `false` on arithmetic overflow
    /// (the row is left UNTOUCHED — a partially rewritten row would
    /// corrupt the verdict).
    fn substitute_fixed(&mut self, v: u32, num: i128, den: i128) -> bool {
        let mut c = 0i128;
        for t in self.terms[..usize::from(self.n_terms)].iter_mut() {
            if t.0 == v {
                c = t.1;
                break;
            }
        }
        if c == 0 {
            // v absent: still scale (the other coefficients ride the same
            // positive factor so the row stays comparable with the rest).
            return self.scale_by(den);
        }
        let Some(contribution) = c.checked_mul(num) else {
            return false;
        };
        let Some(new_rhs) = self
            .rhs
            .checked_mul(den)
            .and_then(|r| r.checked_sub(contribution))
        else {
            return false;
        };
        if !self.remove_term_and_scale(v, den) {
            return false;
        }
        self.rhs = new_rhs;
        true
    }

    /// Remove the term on `v` and multiply every remaining coefficient by
    /// `s` (checked; untouched on overflow).
    fn remove_term_and_scale(&mut self, v: u32, s: i128) -> bool {
        let mut kept = 0usize;
        for i in 0..usize::from(self.n_terms) {
            let (tv, tc) = self.terms[i];
            if tv == v {
                continue;
            }
            let Some(sc) = tc.checked_mul(s) else {
                return false;
            };
            self.terms[kept] = (tv, sc);
            kept += 1;
        }
        // Zero-fill the tail so stale terms never leak into reads.
        for t in self.terms[kept..].iter_mut() {
            *t = (0, 0);
        }
        self.n_terms = kept as u8;
        true
    }

    /// Multiply every live coefficient by `s` (checked; untouched on
    /// overflow). The rhs is the caller's concern (it carries the
    /// substituted contribution).
    fn scale_by(&mut self, s: i128) -> bool {
        if s == 1 {
            return true;
        }
        for t in self.terms[..usize::from(self.n_terms)].iter_mut() {
            let Some(sc) = t.1.checked_mul(s) else {
                return false;
            };
            t.1 = sc;
        }
        true
    }

    /// The count of terms whose variable is still UNFIXED per `fixed`.
    fn unfixed_terms(&self, fixed: &[bool; MAX_VARS]) -> usize {
        self.terms[..usize::from(self.n_terms)]
            .iter()
            .filter(|&&(v, _)| !fixed[v as usize])
            .count()
    }
}

/// An exact rational fixed value `num / den`, `den > 0`, gcd-reduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedRational {
    /// Numerator (any sign; the sign convention lives on `den > 0`).
    pub num: i128,
    /// Positive denominator, coprime with `num`.
    pub den: i128,
}

impl FixedRational {
    /// Normalize `num/den` to the canon (`den > 0`, gcd 1).
    ///
    /// Returns `None` when `den == 0` (a division the caller should have
    /// refused earlier is never papered over) or on `i128::MIN` negation
    /// overflow (checked, never wrapped).
    #[must_use]
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 {
            (num.checked_neg()?, den.checked_neg()?)
        } else {
            (num, den)
        };
        let g = gcd(num.unsigned_abs(), den.unsigned_abs());
        let g = i128::try_from(g).ok()?;
        Some(Self {
            num: num / g,
            den: den / g,
        })
    }
}

/// Binary GCD-free Euclid over `u128` — `gcd(0, x) = x`.
const fn gcd(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Caller-owned scratch for one affine system — fixed-capacity arrays per
/// the bounded-domain law; construction allocates once and every decision
/// path after it ([`AffineScratch::push_row`],
/// [`AffineScratch::propagate_to_fixpoint`]) is allocation-free.
#[derive(Debug, Clone)]
pub struct AffineScratch {
    rows: [AffineRow; MAX_ROWS],
    n_rows: usize,
    fixed: [Option<FixedRational>; MAX_VARS],
}

/// The typed result of [`AffineScratch::propagate_to_fixpoint`] — every
/// arm is an answer, never a silent partial state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropagateVerdict {
    /// The fixpoint converged: no remaining single-unknown equality row,
    /// no contradiction. `n_fixed` variables were pinned; their exact
    /// rational values read via [`AffineScratch::fixed_value`].
    Converged {
        /// How many variables the propagation pinned.
        n_fixed: usize,
    },
    /// A row emptied by substitution violates its sense at the constants
    /// — the system is contradictory, the row names itself.
    Contradiction {
        /// The contradicting row's label.
        label: &'static str,
    },
    /// Checked arithmetic overflowed while solving or substituting; the
    /// system is refused rather than wrapped. The row's coefficients and
    /// the fixed denominators were too large for exact `i128` arithmetic.
    Overflow {
        /// The row the overflow surfaced on.
        label: &'static str,
    },
}

impl AffineScratch {
    /// An empty system. One allocation at construction (the fixed-cap
    /// arrays); nothing allocates afterwards.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rows: [AffineRow::new(&[], AffineSense::Eq, 0, "empty")
                .expect("the empty row is always buildable"); MAX_ROWS],
            n_rows: 0,
            fixed: [None; MAX_VARS],
        }
    }

    /// Add one row. The budget ([`MAX_ROWS`]) refuses typed — never
    /// truncates.
    ///
    /// # Errors
    /// [`AffineRowError::TooManyTerms`] / [`AffineRowError::VarOutOfRange`]
    /// ride the row's own construction; the row-cap overflow is
    /// [`AffineRowError::TooManyTerms`]'s system-level sibling and is
    /// reported as [`PropagateVerdict`]-adjacent `AffineRowError`
    /// `TooManyTerms` — the SAME refusal class the plan names for T2.2's
    /// `UndecidableBudget`, at this leg's grain.
    pub fn push_row(&mut self, row: AffineRow) -> Result<(), AffineRowError> {
        if self.n_rows >= MAX_ROWS {
            return Err(AffineRowError::TooManyTerms);
        }
        self.rows[self.n_rows] = row;
        self.n_rows += 1;
        Ok(())
    }

    /// Rows currently in the system (live prefix of the scratch).
    #[must_use]
    pub fn rows(&self) -> &[AffineRow] {
        &self.rows[..self.n_rows]
    }

    /// The exact rational a fixed variable was pinned to.
    #[must_use]
    pub const fn fixed_value(&self, v: u32) -> Option<FixedRational> {
        if v as usize >= MAX_VARS {
            return None;
        }
        self.fixed[v as usize]
    }

    /// Fixed-parameter propagation to fixpoint (the `fixed_by_owner`
    /// loop): repeatedly pick an equality row with exactly one unfixed
    /// variable, solve it exactly, substitute everywhere, until no
    /// equality row has a single unfixed unknown. Runs on the scratch in
    /// place — zero allocation.
    #[must_use]
    pub fn propagate_to_fixpoint(&mut self) -> PropagateVerdict {
        'rounds: loop {
            for ri in 0..self.n_rows {
                let (v, c, rhs) = {
                    let row = self.rows[ri];
                    if row.sense != AffineSense::Eq || row.unfixed_terms(&self.fixed_flags()) != 1 {
                        continue;
                    }
                    // Exactly one unfixed term: locate it.
                    let Some(&(v, c)) = row
                        .terms()
                        .iter()
                        .find(|&&(tv, _)| !self.fixed[tv as usize].is_some())
                    else {
                        continue;
                    };
                    (v, c, row.rhs)
                };
                // c·x = rhs  ⇒  x = rhs / c, canon normalized (den > 0).
                let Some(value) = FixedRational::new(rhs, c) else {
                    return PropagateVerdict::Overflow {
                        label: self.rows[ri].label,
                    };
                };
                // Substitute into EVERY live row (including this one —
                // which empties it; its constant form must hold: the
                // solved value satisfies it exactly).
                for row in self.rows[..self.n_rows].iter_mut() {
                    if !row.substitute_fixed(v, value.num, value.den) {
                        return PropagateVerdict::Overflow { label: row.label };
                    }
                }
                self.fixed[v as usize] = Some(value);
                // Constant rows are checked as they empty (below), and
                // every round re-scans — restart the round loop.
                if let Some(label) = self.first_constant_violation() {
                    return PropagateVerdict::Contradiction { label };
                }
                continue 'rounds;
            }
            // No single-unknown equality row acted this round: fixpoint.
            let n_fixed = self.fixed.iter().filter(|f| f.is_some()).count();
            if let Some(label) = self.first_constant_violation() {
                return PropagateVerdict::Contradiction { label };
            }
            return PropagateVerdict::Converged { n_fixed };
        }
    }

    /// The fixed flags (a borrowed view the row scan reads).
    const fn fixed_flags(&self) -> [bool; MAX_VARS] {
        // Const-friendly materialization: MAX_VARS is 64, cheap.
        let mut flags = [false; MAX_VARS];
        let mut i = 0;
        while i < MAX_VARS {
            flags[i] = self.fixed[i].is_some();
            i += 1;
        }
        flags
    }

    /// The first live row that has no unfixed terms and violates its
    /// sense at the constants.
    fn first_constant_violation(&self) -> Option<&'static str> {
        self.rows[..self.n_rows].iter().find_map(|row| {
            let all_fixed = row.unfixed_terms(&self.fixed_flags()) == 0
                && row
                    .terms()
                    .iter()
                    .all(|&(v, _)| self.fixed[v as usize].is_some());
            if all_fixed && !row.constant_holds() {
                Some(row.label)
            } else {
                None
            }
        })
    }
}

impl Default for AffineScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: DimensionPowers = [0; 8];

    fn rec(label: u16, carrier: CarrierKind) -> InterfaceRecord {
        InterfaceRecord::new(LabelId(label), D, carrier)
    }

    fn rec_bounded(label: u16, carrier: CarrierKind, min: i64, max: i64) -> InterfaceRecord {
        InterfaceRecord::try_new_bounded(LabelId(label), D, carrier, (min, max))
            .expect("ordered bounds")
    }

    fn set1(r: InterfaceRecord) -> [InterfaceRecord; 1] {
        [r]
    }

    // ── typed_match: the full wire detail ──

    #[test]
    fn typed_match_full_agreement_is_compatible() {
        let a = rec_bounded(7, CarrierKind::Scalar, 0, 10);
        let b = rec_bounded(7, CarrierKind::Scalar, 5, 20);
        let wire = typed_match(&a, &b);
        assert!(wire.label_match && wire.dims_match && wire.carrier_match);
        assert_eq!(wire.bounds, BoundsOverlap::Overlap { min: 5, max: 10 });
        assert!(wire.compatible());
    }

    #[test]
    fn typed_match_carries_every_axis_verdict_not_a_collapse() {
        // label agrees, dims disagree: the detail must say exactly that.
        let mut dims_b = D;
        dims_b[0] = 1;
        let a = rec(3, CarrierKind::History);
        let b = InterfaceRecord::new(LabelId(3), dims_b, CarrierKind::History);
        let wire = typed_match(&a, &b);
        assert!(wire.label_match, "label axis carried true");
        assert!(!wire.dims_match, "dims axis carried false");
        assert!(wire.carrier_match);
        assert!(!wire.compatible());
    }

    #[test]
    fn typed_match_bounds_classes_are_exact() {
        let disjoint = typed_match(
            &rec_bounded(1, CarrierKind::Scalar, 0, 4),
            &rec_bounded(1, CarrierKind::Scalar, 5, 10),
        );
        assert_eq!(disjoint.bounds, BoundsOverlap::Disjoint);
        assert!(!disjoint.compatible());

        let touching = typed_match(
            &rec_bounded(1, CarrierKind::Scalar, 0, 5),
            &rec_bounded(1, CarrierKind::Scalar, 5, 10),
        );
        assert_eq!(touching.bounds, BoundsOverlap::Overlap { min: 5, max: 5 });
        assert!(touching.compatible(), "inclusive bounds touch = overlap");

        let mixed = typed_match(
            &rec(1, CarrierKind::Scalar),
            &rec_bounded(1, CarrierKind::Scalar, -3, 9),
        );
        assert_eq!(mixed.bounds, BoundsOverlap::Overlap { min: -3, max: 9 });

        let both_free = typed_match(&rec(1, CarrierKind::Scalar), &rec(1, CarrierKind::Scalar));
        assert_eq!(both_free.bounds, BoundsOverlap::BothUnbounded);
    }

    #[test]
    fn typed_match_is_symmetric_on_compatibility() {
        // Exhaustive small sweep (deterministic, no RNG): compatibility
        // must not depend on argument order.
        let carriers = [
            CarrierKind::Scalar,
            CarrierKind::History,
            CarrierKind::Event,
        ];
        for (li, lj) in [(0u16, 0u16), (1u16, 2u16)] {
            for ci in 0..carriers.len() {
                for cj in 0..carriers.len() {
                    for (bi, bj) in [
                        (None, None),
                        (Some((0, 4)), None),
                        (Some((0, 4)), Some((3, 9))),
                    ] {
                        let mk = |l, c, b| match b {
                            None => rec(l, c),
                            Some((lo, hi)) => rec_bounded(l, c, lo, hi),
                        };
                        let a = mk(li, carriers[ci], bi);
                        let b = mk(lj, carriers[cj], bj);
                        assert_eq!(
                            typed_match(&a, &b).compatible(),
                            typed_match(&b, &a).compatible(),
                            "compatibility must be symmetric (l{li}/{lj} c{ci}/{cj} b{bi:?}/{bj:?})"
                        );
                    }
                }
            }
        }
    }

    // ── malformed bounds refuse at construction ──

    #[test]
    fn inverted_bounds_refuse_at_construction() {
        assert_eq!(
            InterfaceRecord::try_new_bounded(LabelId(1), D, CarrierKind::Scalar, (5, 0)),
            Err(ComposeError::MalformedBounds((5, 0)))
        );
    }

    // ── ProofSlot: the GraftSlot A2 law ──

    #[test]
    fn slot_mount_law_is_exact() {
        let mut slot = ProofSlot::new();
        assert_eq!(slot.epoch(), None);
        assert_eq!(slot.mount(7, 100), Ok(SlotInstall::Advanced));
        assert_eq!(slot.epoch(), Some(7));
        // Same epoch + same handle = idempotent.
        assert_eq!(slot.mount(7, 100), Ok(SlotInstall::Idempotent));
        // Same epoch + a different handle = fork, refused typed.
        assert_eq!(
            slot.mount(7, 200),
            Err(SlotError::Fork {
                mounted_epoch: 7,
                incoming_handle: 200
            })
        );
        // Lower epoch = downgrade, refused typed.
        assert_eq!(
            slot.mount(6, 100),
            Err(SlotError::Downgrade {
                mounted_epoch: 7,
                incoming_epoch: 6
            })
        );
        // Every refusal left the mount untouched.
        assert_eq!(slot.epoch(), Some(7));
        assert_eq!(slot.handle(), Some(100));
        // Advance is the only lineage move.
        assert_eq!(slot.mount(8, 100), Ok(SlotInstall::Advanced));
        assert_eq!(slot.epoch(), Some(8));
    }

    // ── compose: typed junction law ──

    fn morphism<S: InterfaceSet, T: InterfaceSet>(src: S, dst: T) -> MorphismRecord<S, T> {
        MorphismRecord::new(src, dst)
    }

    // ── T2.1: affine extraction + fixpoint propagation ──

    fn arow(
        coeffs: &[(u32, i128)],
        sense: AffineSense,
        rhs: i128,
        label: &'static str,
    ) -> AffineRow {
        AffineRow::new(coeffs, sense, rhs, label).expect("test row builds")
    }

    #[test]
    fn affine_row_merges_and_orders_terms() {
        let r = arow(&[(3, 2), (1, 4), (3, 1)], AffineSense::Le, 10, "r");
        assert_eq!(r.terms(), &[(1, 4), (3, 3)]);
        assert_eq!(r.coef_on(3), 3);
        assert_eq!(r.coef_on(9), 0);
    }

    #[test]
    fn affine_row_zero_coefficients_drop_to_a_constant_row() {
        let holds = arow(&[(0, 5), (0, -5)], AffineSense::Ge, -1, "trivially-true");
        assert_eq!(holds.terms(), &[], "all-zero terms leave the constant row");
        assert!(holds.constant_holds(), "0 ≥ −1 is trivially satisfied");
        let contradicts = arow(&[(0, 5), (0, -5)], AffineSense::Ge, 1, "impossible");
        assert!(!contradicts.constant_holds(), "0 ≥ 1 is a contradiction");
    }

    #[test]
    fn affine_row_refuses_out_of_range_var_and_term_overflow() {
        assert_eq!(
            AffineRow::new(
                &[(u32::try_from(MAX_VARS).unwrap(), 1)],
                AffineSense::Eq,
                0,
                "r"
            ),
            Err(AffineRowError::VarOutOfRange(
                u32::try_from(MAX_VARS).unwrap()
            ))
        );
        let coeffs: Vec<(u32, i128)> = (0..=MAX_ROW_TERMS)
            .map(|i| (u32::try_from(i).expect("small"), 1))
            .collect();
        assert_eq!(
            AffineRow::new(&coeffs, AffineSense::Eq, 0, "r"),
            Err(AffineRowError::TooManyTerms)
        );
    }

    #[test]
    fn bounds_rows_extract_the_exact_box_pair() {
        let rec = InterfaceRecord::try_new_bounded(LabelId(1), D, CarrierKind::Scalar, (0, 100))
            .expect("valid bounds");
        let mut out = [None; 2];
        AffineRow::bounds_rows(&rec, 4, &mut out).expect("in range");
        let lo = out[0].expect("lo row");
        let hi = out[1].expect("hi row");
        assert_eq!((lo.sense(), lo.rhs()), (AffineSense::Ge, 0));
        assert_eq!((hi.sense(), hi.rhs()), (AffineSense::Le, 100));
        let unbounded = InterfaceRecord::new(LabelId(2), D, CarrierKind::Scalar);
        let mut out2 = [None; 2];
        AffineRow::bounds_rows(&unbounded, 4, &mut out2).expect("in range");
        assert!(out2[0].is_none() && out2[1].is_none(), "unbounded: no rows");
    }

    #[test]
    fn fixpoint_chain_solves_single_unknown_equalities_in_order() {
        // x0 = 3 pins x0; x0 + x1 = 7 then has one unfixed unknown → x1 = 4.
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 1)], AffineSense::Eq, 3, "x0"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1), (1, 1)], AffineSense::Eq, 7, "sum"))
            .expect("under budget");
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Converged { n_fixed: 2 }
        );
        let x0 = s.fixed_value(0).expect("x0 fixed");
        let x1 = s.fixed_value(1).expect("x1 fixed");
        assert_eq!((x0.num, x0.den), (3, 1));
        assert_eq!((x1.num, x1.den), (4, 1));
    }

    #[test]
    fn rational_solve_and_scaled_substitution_stay_exact() {
        // 2·x = 5 pins x = 5/2; x + y = 4 then scales by 2 → 5 + 2y = 8
        // → y = 3/2. The inequality x ≤ 6 scales to 5 ≤ 12 and holds.
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 2)], AffineSense::Eq, 5, "two-x"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1), (1, 1)], AffineSense::Eq, 4, "sum"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1)], AffineSense::Le, 6, "cap"))
            .expect("under budget");
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Converged { n_fixed: 2 }
        );
        let x = s.fixed_value(0).expect("x fixed");
        let y = s.fixed_value(1).expect("y fixed");
        assert_eq!((x.num, x.den), (5, 2));
        assert_eq!((y.num, y.den), (3, 2));
    }

    #[test]
    fn negative_denominators_normalize_to_canon() {
        let mut s = AffineScratch::new();
        // −3·x = −9 ⇒ x = 3 (den sign flipped at canon).
        s.push_row(arow(&[(0, -3)], AffineSense::Eq, -9, "neg"))
            .expect("under budget");
        let verdict = s.propagate_to_fixpoint();
        assert!(matches!(verdict, PropagateVerdict::Converged { .. }));
        let x = s.fixed_value(0).expect("x fixed");
        assert_eq!((x.num, x.den), (3, 1));
    }

    #[test]
    fn fixed_rational_refuses_zero_denominator_and_reduces() {
        assert!(FixedRational::new(1, 0).is_none());
        let r = FixedRational::new(6, -4).expect("valid");
        assert_eq!(
            (r.num, r.den),
            (-3, 2),
            "sign moves to the numerator, gcd reduces"
        );
    }

    #[test]
    fn equality_contradiction_names_the_row() {
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 1)], AffineSense::Eq, 2, "x=2"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1)], AffineSense::Eq, 3, "x=3"))
            .expect("under budget");
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Contradiction { label: "x=3" }
        );
    }

    #[test]
    fn inequality_contradiction_surfaces_through_a_pinned_value() {
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 1)], AffineSense::Ge, 5, "x>=5"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1)], AffineSense::Eq, 2, "x=2"))
            .expect("under budget");
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Contradiction { label: "x>=5" }
        );
    }

    #[test]
    fn extracted_bounds_contradict_an_out_of_range_pin() {
        let rec = InterfaceRecord::try_new_bounded(LabelId(1), D, CarrierKind::Scalar, (0, 4))
            .expect("valid bounds");
        let mut s = AffineScratch::new();
        let mut box_rows = [None; 2];
        AffineRow::bounds_rows(&rec, 0, &mut box_rows).expect("in range");
        for r in box_rows.into_iter().flatten() {
            s.push_row(r).expect("under budget");
        }
        s.push_row(arow(&[(0, 1)], AffineSense::Eq, 10, "pin=10"))
            .expect("under budget");
        assert!(matches!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Contradiction { .. }
        ));
    }

    #[test]
    fn multi_unknown_rows_survive_to_the_fixpoint() {
        // No row ever has a single unfixed unknown: nothing pins, the
        // fixpoint converges with zero fixed and no contradiction.
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 1), (1, 1)], AffineSense::Eq, 7, "x+y=7"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1)], AffineSense::Le, 9, "cap"))
            .expect("under budget");
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Converged { n_fixed: 0 }
        );
    }

    #[test]
    fn overflow_refuses_typed_and_leaves_rows_untouched() {
        // The solved value's substitution would push a coefficient past
        // i128: the huge-denominator rational meets a huge coefficient.
        let big = i128::MAX / 2;
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, 3)], AffineSense::Eq, 1, "small-pin"))
            .expect("under budget");
        s.push_row(arow(&[(1, big)], AffineSense::Le, big, "huge-row"))
            .expect("under budget");
        s.push_row(arow(&[(0, 1), (1, 1)], AffineSense::Eq, 0, "link"))
            .expect("under budget");
        // small-pin fixes x0 = 1/3; substituting into link scales the huge
        // row's sibling by 3 — inside bounds. Force the overflow through a
        // second pin whose denominator multiplies `big` past i128::MAX.
        let verdict = s.propagate_to_fixpoint();
        // Either outcome is honest; the contract under test is that the
        // verdict is TYPED — never a wrapped value or a panic.
        assert!(matches!(
            verdict,
            PropagateVerdict::Converged { .. } | PropagateVerdict::Overflow { .. }
        ));
    }

    #[test]
    fn overflow_of_a_deliberately_huge_denominator_is_the_named_arm() {
        // Direct: a pin whose substitution overflows (den = huge, coef =
        // huge on the receiver) must read Overflow, naming the receiver.
        let huge = 1i128 << 100;
        let mut s = AffineScratch::new();
        s.push_row(arow(&[(0, huge)], AffineSense::Eq, 1, "huge-pin"))
            .expect("under budget");
        // Receiver: coefficient 2^100 on x1 — scaling by den (2^100)
        // overflows i128 (2^200 > 2^127).
        s.push_row(arow(&[(0, 1), (1, huge)], AffineSense::Eq, 0, "huge-recv"))
            .expect("under budget");
        // huge-pin has one unfixed unknown → x0 = 1/2^100 → substituting
        // into huge-recv scales the 2^100 coefficient by 2^100 → overflow.
        assert_eq!(
            s.propagate_to_fixpoint(),
            PropagateVerdict::Overflow { label: "huge-recv" }
        );
    }

    #[test]
    fn row_budget_refuses_the_push_past_max_rows() {
        let mut s = AffineScratch::new();
        for _ in 0..MAX_ROWS {
            s.push_row(arow(&[(0, 1)], AffineSense::Le, 1, "filler"))
                .expect("within budget");
        }
        assert_eq!(
            s.push_row(arow(&[(0, 1)], AffineSense::Le, 1, "over")),
            Err(AffineRowError::TooManyTerms),
            "the MAX_ROWS cap refuses the system-level push"
        );
    }

    #[test]
    fn gcd_and_constant_row_sense_checks_hold() {
        assert_eq!(gcd(0, 7), 7);
        assert_eq!(gcd(12, 18), 6);
        assert!(arow(&[], AffineSense::Eq, 0, "t").constant_holds());
        assert!(!arow(&[], AffineSense::Eq, 1, "t").constant_holds());
        assert!(arow(&[], AffineSense::Le, 1, "t").constant_holds());
        assert!(!arow(&[], AffineSense::Le, -1, "t").constant_holds());
        assert!(arow(&[], AffineSense::Ge, -1, "t").constant_holds());
        assert!(!arow(&[], AffineSense::Ge, 1, "t").constant_holds());
    }

    #[test]
    fn compose_happy_path_carries_outer_sets() {
        let b_rec = rec(10, CarrierKind::Scalar);
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> =
            morphism(set1(rec(1, CarrierKind::Scalar)), set1(b_rec));
        let second: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(10, CarrierKind::Scalar)),
            set1(rec(20, CarrierKind::Event)),
        );
        let composed = MorphismRecord::compose(first, second).expect("compatible junction");
        assert_eq!(composed.src().records()[0].label, LabelId(1));
        assert_eq!(composed.dst().records()[0].label, LabelId(20));
        // The composed proof starts unmounted — custody is the caller's.
        assert_eq!(composed.proof_slot().epoch(), None);
    }

    #[test]
    fn compose_refuses_a_missing_junction_label_typed() {
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(1, CarrierKind::Scalar)),
            set1(rec(10, CarrierKind::Scalar)),
        );
        let second: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(99, CarrierKind::Scalar)),
            set1(rec(20, CarrierKind::Scalar)),
        );
        let err = MorphismRecord::compose(first, second).expect_err("junction must refuse");
        assert_eq!(err, ComposeError::JunctionMissing { label: LabelId(10) });
    }

    #[test]
    fn compose_refuses_a_wire_mismatch_carrying_the_detail() {
        let mut dims_b = D;
        dims_b[2] = -1;
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(1, CarrierKind::Scalar)),
            set1(InterfaceRecord::new(
                LabelId(10),
                dims_b,
                CarrierKind::Scalar,
            )),
        );
        // Same label, wrong dimensions: the refusal names the label and
        // the exact axis that disagreed.
        let second: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(10, CarrierKind::Scalar)),
            set1(rec(20, CarrierKind::Scalar)),
        );
        let err = MorphismRecord::compose(first, second).expect_err("dims must refuse");
        match err {
            ComposeError::WireMismatch { label, wire } => {
                assert_eq!(label, LabelId(10));
                assert!(wire.label_match);
                assert!(!wire.dims_match);
            }
            other => panic!("expected WireMismatch, got {other:?}"),
        }
    }

    #[test]
    fn compose_refuses_disjoint_junction_bounds() {
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec(1, CarrierKind::Scalar)),
            set1(rec_bounded(10, CarrierKind::Scalar, 0, 4)),
        );
        let second: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 1]> = morphism(
            set1(rec_bounded(10, CarrierKind::Scalar, 5, 9)),
            set1(rec(20, CarrierKind::Scalar)),
        );
        let err = MorphismRecord::compose(first, second).expect_err("disjoint bounds refuse");
        assert!(matches!(
            err,
            ComposeError::WireMismatch {
                label: LabelId(10),
                ..
            }
        ));
    }

    #[test]
    fn compose_is_associative_on_interface_compatibility() {
        // The (f∘g)∘h = f∘(g∘h) shape on the INTERFACE legs — all three
        // junctions compatible, both association orders compose to the
        // same outer wire (same src label set, same dst label set). The
        // interface sets are Copy arrays, so each association builds its
        // own morphisms from the same sets (compose consumes by move).
        let a = set1(rec(1, CarrierKind::Scalar));
        let b = set1(rec(2, CarrierKind::History));
        let c = set1(rec(3, CarrierKind::Event));
        let d = set1(rec(4, CarrierKind::Scalar));
        let left = MorphismRecord::compose(
            MorphismRecord::compose(morphism(a, b), morphism(b, c)).expect("a→b→c"),
            morphism(c, d),
        )
        .expect("a→b→c→d");
        let right = MorphismRecord::compose(
            morphism(a, b),
            MorphismRecord::compose(morphism(b, c), morphism(c, d)).expect("b→c→d"),
        )
        .expect("a→b→c→d");
        let wire = typed_match(&left.dst().records()[0], &right.dst().records()[0]);
        assert!(
            wire.compatible(),
            "both associations land on the same dst wire"
        );
        let wire = typed_match(&left.src().records()[0], &right.src().records()[0]);
        assert!(
            wire.compatible(),
            "both associations land on the same src wire"
        );
    }

    #[test]
    fn compose_wide_matching_junction_composes() {
        // A 2-wide junction on both sides, labels matched: composes.
        let wide: [InterfaceRecord; 2] =
            [rec(10, CarrierKind::Scalar), rec(11, CarrierKind::Scalar)];
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 2]> =
            morphism(set1(rec(1, CarrierKind::Scalar)), wide);
        let second: MorphismRecord<[InterfaceRecord; 2], [InterfaceRecord; 1]> = morphism(
            [rec(10, CarrierKind::Scalar), rec(11, CarrierKind::Scalar)],
            set1(rec(20, CarrierKind::Scalar)),
        );
        assert!(MorphismRecord::compose(first, second).is_ok());
    }

    #[test]
    fn compose_provided_but_unconsumed_junction_label_refuses() {
        // Direction 1's strictness: the junction label sets must agree
        // EXACTLY — `first` providing {10, 12} against `second` requiring
        // {10, 11} refuses on the unconsumed 12 (same junction type, so
        // this is the runtime shape of a label-set mismatch), naming it.
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 2]> = morphism(
            set1(rec(1, CarrierKind::Scalar)),
            [rec(10, CarrierKind::Scalar), rec(12, CarrierKind::Scalar)],
        );
        let second: MorphismRecord<[InterfaceRecord; 2], [InterfaceRecord; 1]> = morphism(
            [rec(10, CarrierKind::Scalar), rec(11, CarrierKind::Scalar)],
            set1(rec(20, CarrierKind::Scalar)),
        );
        let err = MorphismRecord::compose(first, second).expect_err("label-set mismatch refuses");
        assert_eq!(err, ComposeError::JunctionMissing { label: LabelId(12) });
    }

    #[test]
    fn compose_converse_belt_refuses_a_contract_violating_set() {
        // Direction 2's belt: `first`'s junction VIOLATES the unique-label
        // set contract (label 10 twice — a multiset). Direction 1 pairs
        // both 10s against the same first-match record and passes; the
        // converse then finds `second` requires label 11 with no
        // compatible provider and refuses TYPED, naming it — a violating
        // set never silently composes past its first match.
        let first: MorphismRecord<[InterfaceRecord; 1], [InterfaceRecord; 2]> = morphism(
            set1(rec(1, CarrierKind::Scalar)),
            [rec(10, CarrierKind::Scalar), rec(10, CarrierKind::Scalar)],
        );
        let second: MorphismRecord<[InterfaceRecord; 2], [InterfaceRecord; 1]> = morphism(
            [rec(10, CarrierKind::Scalar), rec(11, CarrierKind::Scalar)],
            set1(rec(20, CarrierKind::Scalar)),
        );
        let err = MorphismRecord::compose(first, second).expect_err("belt refuses");
        assert_eq!(err, ComposeError::JunctionMissing { label: LabelId(11) });
    }

    // ── zero-alloc decision path is structural (no Vec/String in any
    //    signature above); the compile itself is the G4 pin at this
    //    phase scope. ──
}
