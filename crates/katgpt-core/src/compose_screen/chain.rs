//! Plan 643 T3.1 — the chain-guarantee fold: `assemble_chain` over an
//! ordered node slice.
//!
//! The assembly-vs-search leg of the FormalGen distill (katgpt-rs
//! Research 705): a chain's joint VALUE feasibility is decided by ONE
//! fold over the per-node guarantees into a single affine system, then
//! one [`FeasibilityVerdict`] — never per-pair verdicts stitched by
//! hand. The typed wire legality (labels / dimensions / carriers /
//! bounds overlap) is [`super::MorphismRecord::compose`]'s (Plan 643
//! T1); this fold assumes a type-legal chain and decides the joint
//! value feasibility over it.
//!
//! Contracts:
//!
//! - **Label identity is the join key** — one variable per distinct
//!   [`LabelId`] across the whole chain. A junction's destination
//!   record and the next node's source record share the label, so both
//!   sides' bounds constrain the SAME variable — the value-level
//!   junction identity. (Typed-axis agreement — dims/carrier — is the
//!   typed leg's law; the fold keys on the label alone.)
//! - **Composition-order pinning** (the Issue-940 determinism law) —
//!   nodes fold in slice order, records in record order; a label seen
//!   first takes the earlier variable slot and later occurrences bind
//!   to it (first-index ties). Same inputs, same witness, bit-identical.
//! - **Zero-alloc fold into a caller buffer** — [`ChainAssembler`] is
//!   fixed-capacity stack arrays; the fold writes into the caller's
//!   assembler by `&mut` and allocates nothing. (Tests may allocate;
//!   the kernel decision path may not.)
//! - **Refusal is an answer** — the budget and the honest-omission law
//!   ride the underlying eliminator unchanged
//!   ([`FeasibilityVerdict::UndecidableBudget`] /
//!   [`FeasibilityVerdict::UndecidableNonlinear`]); the fold adds the
//!   label-table-full refusal at its own grain.
//! - **Exact, never approximate; checked, never wrapped** — inherited
//!   from the affine leg wholesale; the fold introduces no arithmetic
//!   of its own beyond the constant `1` bound coefficients.

use super::fm::FeasibilityVerdict;
use super::{
    AffineRow, AffineRowError, AffineScratch, AffineSense, InterfaceRecord, LabelId, MAX_VARS,
    PropagateVerdict,
};

/// One node's domain guarantees in a chain: the interface records whose
/// exact bounds constrain the chain's quantities, with a parallel
/// per-record provenance pair `(lower_row_label, upper_row_label)` —
/// the static text the eliminator's infeasibility certificate may name
/// (the certificate law: refusals name the violated row, never a bare
/// "infeasible").
#[derive(Debug, Clone, Copy)]
pub struct ChainNode<'a> {
    /// The node's interface records (order = this node's fold order).
    pub records: &'a [InterfaceRecord],
    /// Per-record `(lo_label, hi_label)` provenance — same length as
    /// `records`.
    pub provenance: &'a [(&'static str, &'static str)],
}

/// The chain fold's own refusal class (the eliminator's budget and
/// conflict classes ride the [`FeasibilityVerdict`], not this error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainError {
    /// A [`ChainNode`]'s provenance slice does not match its records
    /// slice — a malformed fold input, refused before anything pushes.
    ProvenanceMismatch,
    /// More distinct bounded labels than [`MAX_VARS`] — the label table
    /// is exhausted. (The eliminator's own variable budget would refuse
    /// the same system; this refusal is earlier and names the cause.)
    LabelsExhausted,
    /// A row construction or push refusal (term capacity, variable
    /// range, the row budget at this leg's grain).
    Row(AffineRowError),
}

/// The caller-owned fold buffer: the label table plus the assembled
/// affine scratch. Fixed-capacity, no heap on any path.
#[derive(Debug)]
pub struct ChainAssembler {
    scratch: AffineScratch,
    /// `(LabelId inner, var slot)` in first-intern order.
    labels: [(u16, u32); MAX_VARS],
    n_labels: usize,
}

impl Default for ChainAssembler {
    fn default() -> Self {
        Self::new()
    }
}

impl ChainAssembler {
    /// An empty assembler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            scratch: AffineScratch::new(),
            labels: [(0, 0); MAX_VARS],
            n_labels: 0,
        }
    }

    /// Reset in place — the buffer the fold reuses between chains.
    pub fn reset(&mut self) {
        self.scratch = AffineScratch::new();
        self.labels = [(0, 0); MAX_VARS];
        self.n_labels = 0;
    }

    /// The variable slot a label bound to (`None` when the label never
    /// carried bounds in this chain — unbounded labels are not interned:
    /// they are unconstrained and the caller's own).
    #[must_use]
    pub fn var_of(&self, label: LabelId) -> Option<u32> {
        (0..self.n_labels)
            .find(|&i| self.labels[i].0 == label.0)
            .map(|i| self.labels[i].1)
    }

    /// Distinct bounded labels interned so far.
    #[must_use]
    pub fn labels_interned(&self) -> usize {
        self.n_labels
    }

    /// Constraint rows assembled so far.
    #[must_use]
    pub fn rows_pushed(&self) -> usize {
        self.scratch.rows().len()
    }

    /// Bind `label` to the next free variable slot (first-index law: an
    /// already-interned label keeps its slot).
    ///
    /// # Errors
    /// [`ChainError::LabelsExhausted`] past [`MAX_VARS`] distinct labels.
    pub fn intern(&mut self, label: LabelId) -> Result<u32, ChainError> {
        if let Some(v) = self.var_of(label) {
            return Ok(v);
        }
        if self.n_labels >= MAX_VARS {
            return Err(ChainError::LabelsExhausted);
        }
        let v = self.n_labels as u32;
        self.labels[self.n_labels] = (label.0, v);
        self.n_labels += 1;
        Ok(v)
    }

    /// Fold one record's exact bounds: the two box rows on the label's
    /// variable (`x ≥ min`, `x ≤ max`). An unbounded record contributes
    /// nothing — no rows, no interning.
    ///
    /// Returns the rows pushed (0 or 2).
    ///
    /// # Errors
    /// [`ChainError::LabelsExhausted`] / [`ChainError::Row`].
    pub fn push_record(
        &mut self,
        record: &InterfaceRecord,
        lo_label: &'static str,
        hi_label: &'static str,
    ) -> Result<usize, ChainError> {
        let Some((min, max)) = record.bounds else {
            return Ok(0);
        };
        let v = self.intern(record.label)?;
        let lo = AffineRow::new(&[(v, 1)], AffineSense::Ge, i128::from(min), lo_label)
            .map_err(ChainError::Row)?;
        let hi = AffineRow::new(&[(v, 1)], AffineSense::Le, i128::from(max), hi_label)
            .map_err(ChainError::Row)?;
        self.scratch.push_row(lo).map_err(ChainError::Row)?;
        self.scratch.push_row(hi).map_err(ChainError::Row)?;
        Ok(2)
    }

    /// Fold one caller-authored relation row over already-interned
    /// variable slots (e.g. a pass-through equality between two
    /// quantities). The raw-slot surface is deliberate: the fold's own
    /// rows come from [`ChainAssembler::push_record`]; this is the
    /// escape hatch the fixture batteries and future consumers use for
    /// relations the interface records cannot say.
    ///
    /// # Errors
    /// [`ChainError::Row`].
    pub fn push_relation(
        &mut self,
        coeffs: &[(u32, i128)],
        sense: AffineSense,
        rhs: i128,
        label: &'static str,
    ) -> Result<(), ChainError> {
        let row = AffineRow::new(coeffs, sense, rhs, label).map_err(ChainError::Row)?;
        self.scratch.push_row(row).map_err(ChainError::Row)
    }

    /// Fixed-parameter propagation to fixpoint over the assembled rows
    /// (the affine leg's own; a caller that pushed equality relations
    /// may run it before assembling — the eliminator handles equalities
    /// regardless).
    pub fn propagate(&mut self) -> PropagateVerdict {
        self.scratch.propagate_to_fixpoint()
    }

    /// The joint feasibility verdict over everything folded so far.
    /// `omitted` passes through to the eliminator's honest-omission law
    /// (any named omission ⇒ [`FeasibilityVerdict::UndecidableNonlinear`]).
    #[must_use]
    pub fn assemble(&self, omitted: &[&'static str]) -> FeasibilityVerdict {
        self.scratch.eliminate(omitted)
    }
}

/// The ordered chain fold: reset `out`, fold every node's guarantees in
/// slice order (records in order, first-index label ties), and return
/// the chain's joint feasibility verdict.
///
/// An empty node slice folds to the empty system — vacuously feasible
/// (the eliminator's own empty-system answer).
///
/// # Errors
/// [`ChainError`] — the fold refuses before any partial system is
/// returned as an answer; the verdict only ever reflects a fully
/// folded chain.
pub fn assemble_chain(
    nodes: &[ChainNode<'_>],
    out: &mut ChainAssembler,
) -> Result<FeasibilityVerdict, ChainError> {
    out.reset();
    for node in nodes {
        if node.records.len() != node.provenance.len() {
            return Err(ChainError::ProvenanceMismatch);
        }
        for (record, &(lo_label, hi_label)) in node.records.iter().zip(node.provenance.iter()) {
            out.push_record(record, lo_label, hi_label)?;
        }
    }
    Ok(out.assemble(&[]))
}

#[cfg(test)]
mod tests {
    use super::super::{CarrierKind, DimensionPowers};
    use super::*;

    const D: DimensionPowers = [0; 8];

    fn bounded(label: u16, min: i64, max: i64) -> InterfaceRecord {
        InterfaceRecord::try_new_bounded(LabelId(label), D, CarrierKind::Scalar, (min, max))
            .expect("ordered bounds")
    }

    fn unbounded(label: u16) -> InterfaceRecord {
        InterfaceRecord::new(LabelId(label), D, CarrierKind::Scalar)
    }

    /// Test-only read access to the assembled rows (the pub surface
    /// exposes counts; the box-pair assertions need the rows).
    fn scratch_rows(asm: &ChainAssembler) -> &[AffineRow] {
        asm.scratch.rows()
    }

    #[test]
    fn intern_binds_first_and_keeps_the_slot() {
        let mut asm = ChainAssembler::new();
        let a = asm.intern(LabelId(7)).expect("fits");
        let b = asm.intern(LabelId(9)).expect("fits");
        assert_ne!(a, b);
        assert_eq!(asm.intern(LabelId(7)).expect("fits"), a, "first-index law");
        assert_eq!(asm.labels_interned(), 2);
        assert_eq!(asm.var_of(LabelId(3)), None, "unseen label unbound");
    }

    #[test]
    fn label_table_exhaustion_refuses_typed() {
        let mut asm = ChainAssembler::new();
        for id in 0..MAX_VARS as u16 {
            asm.intern(LabelId(id)).expect("fits");
        }
        assert_eq!(
            asm.intern(LabelId(u16::try_from(MAX_VARS).expect("64 fits u16"))),
            Err(ChainError::LabelsExhausted)
        );
    }

    #[test]
    fn unbounded_record_pushes_nothing_and_interns_nothing() {
        let mut asm = ChainAssembler::new();
        let rec = unbounded(5);
        let pushed = asm
            .push_record(&rec, "n:lo", "n:hi")
            .expect("unbounded is not an error");
        assert_eq!(pushed, 0);
        assert_eq!(asm.rows_pushed(), 0);
        assert_eq!(asm.var_of(LabelId(5)), None);
    }

    #[test]
    fn bounded_record_pushes_the_exact_box_pair() {
        let mut asm = ChainAssembler::new();
        let rec = bounded(5, 3, 12);
        let pushed = asm.push_record(&rec, "n5:lo", "n5:hi").expect("fits");
        assert_eq!(pushed, 2);
        let rows = scratch_rows(&asm);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].sense(), AffineSense::Ge);
        assert_eq!(rows[0].rhs(), 3);
        assert_eq!(rows[0].label(), "n5:lo");
        assert_eq!(rows[1].sense(), AffineSense::Le);
        assert_eq!(rows[1].rhs(), 12);
        assert_eq!(rows[1].label(), "n5:hi");
    }

    #[test]
    fn junction_gap_constrains_one_shared_variable_infeasible() {
        // Node A's dst label 2 ∈ [0,10]; node B's src label 2 ∈ [20,30]
        // — the same quantity, a junction gap: the chain is infeasible.
        let a = [bounded(2, 0, 10)];
        let b = [bounded(2, 20, 30)];
        let nodes = [
            ChainNode {
                records: &a,
                provenance: &[("a2:lo", "a2:hi")],
            },
            ChainNode {
                records: &b,
                provenance: &[("b2:lo", "b2:hi")],
            },
        ];
        let mut asm = ChainAssembler::new();
        let verdict = assemble_chain(&nodes, &mut asm).expect("well-formed chain");
        let FeasibilityVerdict::Infeasible { conflict } = verdict else {
            panic!("a junction gap must be infeasible, got {verdict:?}");
        };
        assert!(!conflict.labels().is_empty(), "certificate non-empty");
        assert_eq!(asm.labels_interned(), 1, "both sides share one variable");
    }

    #[test]
    fn junction_overlap_shares_one_variable_feasible() {
        let a = [bounded(2, 0, 10)];
        let b = [bounded(2, 5, 30)];
        let nodes = [
            ChainNode {
                records: &a,
                provenance: &[("a2:lo", "a2:hi")],
            },
            ChainNode {
                records: &b,
                provenance: &[("b2:lo", "b2:hi")],
            },
        ];
        let mut asm = ChainAssembler::new();
        let verdict = assemble_chain(&nodes, &mut asm).expect("well-formed chain");
        let FeasibilityVerdict::Feasible { witness } = verdict else {
            panic!("an overlapping junction must be feasible, got {verdict:?}");
        };
        // max-lower pick: the shared variable sits in [5,10] → 5.
        let v = asm.var_of(LabelId(2)).expect("bounded label interned");
        let val = witness.value_of(v).expect("bounded vars carry values");
        assert_eq!(val.num, 5);
        assert_eq!(val.den, 1);
    }

    #[test]
    fn provenance_mismatch_refuses_before_anything_pushes() {
        let a = [bounded(2, 0, 10), bounded(3, 0, 10)];
        let nodes = [ChainNode {
            records: &a,
            provenance: &[("a2:lo", "a2:hi")],
        }];
        let mut asm = ChainAssembler::new();
        assert_eq!(
            assemble_chain(&nodes, &mut asm),
            Err(ChainError::ProvenanceMismatch)
        );
        assert_eq!(asm.rows_pushed(), 0, "refusal leaves nothing behind");
    }

    #[test]
    fn empty_chain_is_vacuously_feasible_with_an_empty_witness() {
        let mut asm = ChainAssembler::new();
        let verdict = assemble_chain(&[], &mut asm).expect("well-formed chain");
        let FeasibilityVerdict::Feasible { witness } = verdict else {
            panic!("the empty system is feasible, got {verdict:?}");
        };
        assert!(witness.is_empty());
    }

    #[test]
    fn the_fold_resets_a_polluted_caller_buffer() {
        let mut asm = ChainAssembler::new();
        asm.push_record(&bounded(9, 0, 10), "pre:lo", "pre:hi")
            .expect("fits");
        assert_eq!(asm.rows_pushed(), 2);
        let a = [bounded(2, 0, 10)];
        let nodes = [ChainNode {
            records: &a,
            provenance: &[("a2:lo", "a2:hi")],
        }];
        let verdict = assemble_chain(&nodes, &mut asm).expect("well-formed chain");
        assert!(matches!(verdict, FeasibilityVerdict::Feasible { .. }));
        assert_eq!(
            asm.rows_pushed(),
            2,
            "only the chain's rows remain — the fold resets the buffer"
        );
        assert_eq!(asm.var_of(LabelId(9)), None, "stale labels dropped");
    }

    #[test]
    fn relation_passthrough_participates_in_the_verdict() {
        // t1 ∈ [0,10], t2 ∈ [0,10], t2 = t1 + 5 ⟹ t1 ∈ [0,5]: feasible.
        let mut asm = ChainAssembler::new();
        let r1 = bounded(1, 0, 10);
        let r2 = bounded(2, 0, 10);
        asm.push_record(&r1, "t1:lo", "t1:hi").expect("fits");
        asm.push_record(&r2, "t2:lo", "t2:hi").expect("fits");
        let v1 = asm.var_of(LabelId(1)).expect("interned");
        let v2 = asm.var_of(LabelId(2)).expect("interned");
        asm.push_relation(&[(v2, 1), (v1, -1)], AffineSense::Eq, 5, "rel:t2=t1+5")
            .expect("fits");
        let verdict = asm.assemble(&[]);
        let FeasibilityVerdict::Feasible { witness } = verdict else {
            panic!("t1 ∈ [0,5] is feasible, got {verdict:?}");
        };
        let val = witness.value_of(v1).expect("bounded vars carry values");
        assert!(
            val.num <= 5 * val.den,
            "the relation bound t1 ≤ 5 must hold, got {}/{}",
            val.num,
            val.den
        );
    }

    #[test]
    fn omitted_passthrough_refuses_the_joint_verdict() {
        let mut asm = ChainAssembler::new();
        asm.push_record(&bounded(1, 0, 10), "t1:lo", "t1:hi")
            .expect("fits");
        let verdict = asm.assemble(&["omitted:nonlinear"]);
        let FeasibilityVerdict::UndecidableNonlinear { omitted } = verdict else {
            panic!("any omission refuses the joint verdict, got {verdict:?}");
        };
        assert_eq!(omitted.total(), 1);
    }
}
