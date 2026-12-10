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
//! - **Instrument posture** — rides the `diagnostics` umbrella KEYLESS
//!   (the feature-cap law); measurement-grade, never a serving forward.
//!   Phase scope: this module carries Plan 643 Phase 1 (records, typed
//!   match, composition); joint feasibility (Fourier–Motzkin, T2) and
//!   chain assembly (T3) land in their own increments under the same
//!   plan lease.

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
