//! Fourier–Motzkin joint feasibility over the affine leg (Plan 643 T2.2)
//! and its soundness battery (T2.3).
//!
//! Leg contracts (they extend `compose_screen`'s module contracts):
//!
//! - **Exact, checked, zero-alloc** — the eliminator runs on the caller's
//!   [`AffineScratch`] rows over `i128`/rational arithmetic with every
//!   step `checked_*`; the whole run lives in fixed-capacity stack arrays
//!   and allocates nothing (the G4 canary counts it at zero).
//! - **The budget is the declared envelope** — [`MAX_ROWS`] / [`MAX_VARS`]
//!   cap the row set and variable count; [`MAX_WITNESS_ROWS`] caps the
//!   elimination history the witness extraction keeps. Fourier–Motzkin
//!   can square the constraint set per elimination round (doubly
//!   exponential in the worst case), so every growth past the caps is a
//!   TYPED refusal ([`FeasibilityVerdict::UndecidableBudget`]), never a
//!   truncation. Arithmetic-magnitude overflow and the sparse-row
//!   term-capacity limit fold into the same budget arm — the budget is
//!   the kernel's whole exact-`i128` envelope, and the arm's doc carries
//!   that disclosure per refusal class.
//! - **Honest omission** — constraints outside the affine fragment are
//!   never silently dropped: any non-empty omission list makes the
//!   verdict [`FeasibilityVerdict::UndecidableNonlinear`], naming what
//!   was omitted (the first [`MAX_OMITTED`] labels plus the honest
//!   total — a longer list is counted, never truncated silently).
//! - **Refusal is an answer** — [`FeasibilityVerdict`] is four-way; a
//!   `Feasible` verdict always carries a witness that satisfies every
//!   original row exactly (T2.3's battery pins the plug-in on a
//!   deterministic corpus and cross-checks bounded systems against
//!   exhaustive grid enumeration).
//!
//! Elimination order is pinned (Issue-940 determinism law): lowest live
//! variable index first, first-index ties everywhere, no RNG, no floats.

use core::fmt;

use super::{
    AffineRow, AffineScratch, AffineSense, FixedRational, MAX_ROW_TERMS, MAX_ROWS, MAX_VARS, gcd,
};

/// Cap on the elimination history the witness extraction keeps — the
/// per-round positive/negative row sets are the back-substitution's
/// bounds. A round whose history would exceed the cap refuses the run
/// ([`FeasibilityVerdict::UndecidableBudget`]) — a truncated history
/// would extract a witness soundness cannot certify.
pub const MAX_WITNESS_ROWS: usize = 256;

/// Cap on the omission labels a [`FeasibilityVerdict::UndecidableNonlinear`]
/// verdict carries. Beyond the cap the labels are COUNTED
/// ([`OmittedList::total`]) and the first [`MAX_OMITTED`] are carried —
/// the verdict is undecidable either way (any omission decides it), so
/// the verdict's correctness never depends on the uncarried tail.
pub const MAX_OMITTED: usize = 16;

/// Cap on the conflict labels a [`FeasibilityVerdict::Infeasible`]
/// verdict carries. The violated constant rows are the infeasibility
/// certificate — the first [`MAX_CONFLICT`] (fixed row order) are the
/// shown certificates; more may exist and the count is not promised.
pub const MAX_CONFLICT: usize = 4;

/// A satisfying assignment for the constraint set — exact rational
/// values over the variables that appear in the system (fixed,
/// eliminated, or appearing-but-unconstrained at 0). Variables that
/// appear in no row are absent: they are unconstrained and the caller's
/// own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeasibilityWitness {
    entries: [(u32, FixedRational); MAX_VARS],
    n: usize,
}

impl FeasibilityWitness {
    /// The witness's entry count (ascending variable order).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Whether the witness is empty (the empty system is trivially
    /// feasible; no variable appears in any row).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The exact value the witness assigns `v` (`None` when `v` appears
    /// in no row of the system).
    #[must_use]
    pub fn value_of(&self, v: u32) -> Option<FixedRational> {
        self.entries[..self.n]
            .iter()
            .find(|&&(tv, _)| tv == v)
            .map(|&(_, value)| value)
    }

    /// The entries in ascending variable order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, FixedRational)> + '_ {
        self.entries[..self.n].iter().copied()
    }
}

/// The infeasibility certificate: labels of the violated constant rows
/// the elimination derived (first [`MAX_CONFLICT`] in fixed row order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InfeasibilityConflict {
    labels: [&'static str; MAX_CONFLICT],
    shown: usize,
}

impl InfeasibilityConflict {
    /// The certificate labels (fixed row order).
    #[must_use]
    pub fn labels(&self) -> &[&'static str] {
        &self.labels[..self.shown]
    }
}

impl fmt::Display for InfeasibilityConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "infeasible (")?;
        for (i, label) in self.labels().iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{label}")?;
        }
        write!(f, ")")
    }
}

/// The honest omission ledger: constraints outside the affine fragment.
/// Any omission makes the joint verdict undecidable; the first
/// [`MAX_OMITTED`] labels are carried and [`OmittedList::total`] counts
/// the rest — never a silent truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OmittedList {
    labels: [&'static str; MAX_OMITTED],
    shown: usize,
    total: usize,
}

impl OmittedList {
    /// The carried labels (first [`MAX_OMITTED`]).
    #[must_use]
    pub fn labels(&self) -> &[&'static str] {
        &self.labels[..self.shown]
    }

    /// The honest total — every omitted constraint, carried or counted.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.total
    }
}

impl fmt::Display for OmittedList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "undecidable: {} constraint(s) omitted:", self.total)?;
        for label in self.labels() {
            write!(f, " {label}")?;
        }
        Ok(())
    }
}

/// The typed joint-feasibility verdict — every arm is an answer.
///
/// (The witness variant's size is the fixed-cap law, not an accident:
/// boxing the assignment would allocate on the decision path, which the
/// G4 canary refuses. The size warning is deliberately allowed.)
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeasibilityVerdict {
    /// The joint system is feasible over the rationals; the witness
    /// satisfies every original row exactly.
    Feasible {
        /// The satisfying assignment.
        witness: FeasibilityWitness,
    },
    /// The joint system is infeasible; the conflict names the violated
    /// constant rows the elimination derived.
    Infeasible {
        /// The certificate labels.
        conflict: InfeasibilityConflict,
    },
    /// Constraints outside the affine fragment were omitted — a verdict
    /// over the remaining subset would be unsound, so none is claimed.
    /// The omitted list names what was left out.
    UndecidableNonlinear {
        /// The honest omission ledger.
        omitted: OmittedList,
    },
    /// The run exceeded the declared envelope — [`MAX_ROWS`] row growth
    /// (Fourier–Motzkin squaring), [`MAX_VARS`] variables, the
    /// [`MAX_WITNESS_ROWS`] history cap, the sparse-row term capacity, or
    /// exact-`i128` magnitude. The counts name the system at refusal;
    /// nothing was truncated to reach an answer.
    UndecidableBudget {
        /// Live variable count at the refusal.
        vars: usize,
        /// Live row count at the refusal.
        rows: usize,
    },
}

/// One elimination round's witness-history slice.
#[derive(Debug, Clone, Copy)]
struct FmRound {
    var: u32,
    start: usize,
    end: usize,
}

/// The eliminator's working state — fixed-capacity stack arrays, zero
/// heap on any path.
struct FmState {
    rows: [AffineRow; MAX_ROWS],
    n_rows: usize,
    hist: [AffineRow; MAX_WITNESS_ROWS],
    rounds: [FmRound; MAX_VARS],
    n_rounds: usize,
    n_hist: usize,
}

impl FmState {
    fn new() -> Self {
        Self {
            rows: [AffineRow::new(&[], AffineSense::Eq, 0, "fm-empty")
                .expect("the empty row is always buildable"); MAX_ROWS],
            n_rows: 0,
            hist: [AffineRow::new(&[], AffineSense::Eq, 0, "fm-hist")
                .expect("the empty row is always buildable"); MAX_WITNESS_ROWS],
            rounds: [FmRound {
                var: 0,
                start: 0,
                end: 0,
            }; MAX_VARS],
            n_rounds: 0,
            n_hist: 0,
        }
    }

    fn rows(&self) -> &[AffineRow] {
        &self.rows[..self.n_rows]
    }

    /// The lowest live variable index across all rows (`None` when no
    /// row carries a variable — the constant system).
    fn lowest_var(&self) -> Option<u32> {
        let mut lowest: Option<u32> = None;
        for row in self.rows() {
            for &(v, _) in row.terms() {
                lowest = Some(match lowest {
                    Some(cur) if cur <= v => cur,
                    _ => v,
                });
            }
        }
        lowest
    }

    /// Distinct variables across the live rows (the Budget payload
    /// mid-run).
    fn live_var_count(&self) -> usize {
        count_vars(self.rows())
    }
}

/// Internal failure channel — the driver maps both arms onto the typed
/// verdict.
#[derive(Debug, Clone, Copy)]
enum FmFail {
    Conflict(InfeasibilityConflict),
    Budget { vars: usize, rows: usize },
}

impl AffineScratch {
    /// Fourier–Motzkin joint feasibility over the scratch's rows (all
    /// senses; equalities normalize to their two inequality halves
    /// exactly). `omitted` names constraints the caller could not model
    /// in the affine fragment — any non-empty list refuses the joint
    /// verdict ([`FeasibilityVerdict::UndecidableNonlinear`], the
    /// honest-omission law): a verdict over a subset would be unsound.
    ///
    /// Runs on the caller-owned scratch without mutating it and without
    /// allocating; the eliminator's working state is fixed-capacity
    /// stack arrays. Feasibility is decided over the rationals; a
    /// `Feasible` verdict carries a witness satisfying every original
    /// row exactly. Fixed variables (from
    /// [`AffineScratch::propagate_to_fixpoint`]) participate through
    /// their exact rational values — propagation already substituted
    /// them out of the rows, and the witness reports them alongside the
    /// eliminated ones.
    #[must_use]
    pub fn eliminate(&self, omitted: &[&'static str]) -> FeasibilityVerdict {
        if !omitted.is_empty() {
            let mut labels = [""; MAX_OMITTED];
            let shown = omitted.len().min(MAX_OMITTED);
            labels[..shown].copy_from_slice(&omitted[..shown]);
            return FeasibilityVerdict::UndecidableNonlinear {
                omitted: OmittedList {
                    labels,
                    shown,
                    total: omitted.len(),
                },
            };
        }
        match self.fm_run() {
            Ok(verdict) => verdict,
            Err(FmFail::Conflict(conflict)) => FeasibilityVerdict::Infeasible { conflict },
            Err(FmFail::Budget { vars, rows }) => {
                FeasibilityVerdict::UndecidableBudget { vars, rows }
            }
        }
    }

    fn fm_run(&self) -> Result<FeasibilityVerdict, FmFail> {
        let mut fm = FmState::new();
        let input_vars = count_vars(self.rows());
        // ── normalize every row to `Le` (Ge negates; Eq yields its two
        // inequality halves — the solution set is preserved exactly) ──
        let mut conflicts = ConflictSink::default();
        for row in self.rows() {
            match row.sense() {
                AffineSense::Le => push_normalized(&mut fm, *row, &mut conflicts, input_vars)?,
                AffineSense::Ge => {
                    let negated = negate_row(row, input_vars)?;
                    push_normalized(&mut fm, negated, &mut conflicts, input_vars)?;
                }
                AffineSense::Eq => {
                    push_normalized(&mut fm, *row, &mut conflicts, input_vars)?;
                    let negated = negate_row(row, input_vars)?;
                    push_normalized(&mut fm, negated, &mut conflicts, input_vars)?;
                }
            }
        }
        if let Some(conflict) = conflicts.take() {
            return Err(FmFail::Conflict(conflict));
        }
        // ── elimination rounds ──
        loop {
            let Some(x) = fm.lowest_var() else {
                // Every row is constant and holds: feasible — extract
                // the witness from the recorded history.
                let witness = self.extract_witness(&fm)?;
                return Ok(FeasibilityVerdict::Feasible { witness });
            };
            if fm.n_rounds >= MAX_VARS {
                // Belt: each round retires one distinct variable; more
                // rounds than variables is a kernel invariant break,
                // refused under the budget arm — never a runaway loop.
                return Err(FmFail::Budget {
                    vars: MAX_VARS,
                    rows: fm.n_rows,
                });
            }
            // Record this round's bound rows for the witness
            // back-substitution — BEFORE generation and before any
            // downstream refusal, so a refusal never leaves a partial
            // history behind a claimed answer.
            let start = fm.n_hist;
            for i in 0..fm.n_rows {
                let row = fm.rows[i];
                if row.coef_on(x) != 0 {
                    if fm.n_hist >= MAX_WITNESS_ROWS {
                        return Err(FmFail::Budget {
                            vars: fm.live_var_count(),
                            rows: fm.n_rows,
                        });
                    }
                    fm.hist[fm.n_hist] = row;
                    fm.n_hist += 1;
                }
            }
            fm.rounds[fm.n_rounds] = FmRound {
                var: x,
                start,
                end: fm.n_hist,
            };
            fm.n_rounds += 1;
            eliminate_var(&mut fm, x, &mut conflicts)?;
            if let Some(conflict) = conflicts.take() {
                return Err(FmFail::Conflict(conflict));
            }
        }
    }

    /// Witness back-substitution over the recorded history, in reverse
    /// elimination order. Round `j`'s history rows are exactly the bound
    /// rows on its variable `x_j` in terms of the not-yet-eliminated
    /// variables; by the time `x_j` is assigned, all of those carry
    /// values, and the pair-derived rows of round `j` guarantee the
    /// interval `[max lower, min upper]` is non-empty — picking
    /// `max lower` (or `min upper` when only upper bounds were recorded)
    /// is sound. One-sided rounds (the projection dropped the other
    /// side) pick the side that exists; rows projected away without any
    /// bound on the variable cannot exist — a round is recorded only
    /// when some row mentions its variable.
    fn extract_witness(&self, fm: &FmState) -> Result<FeasibilityWitness, FmFail> {
        let budget = || FmFail::Budget {
            vars: fm.live_var_count(),
            rows: fm.n_rows,
        };
        let mut values: [Option<FixedRational>; MAX_VARS] = [None; MAX_VARS];
        for round in fm.rounds[..fm.n_rounds].iter().rev() {
            let x = round.var;
            let mut max_lower: Option<FixedRational> = None;
            let mut min_upper: Option<FixedRational> = None;
            for row in &fm.hist[round.start..round.end] {
                let c = row.coef_on(x);
                let mut rest = FixedRational { num: 0, den: 1 };
                for &(v, cv) in row.terms() {
                    if v == x {
                        continue;
                    }
                    // An unvalued variable here is unconstrained (its
                    // rows were projection-dropped in an earlier
                    // one-sided round, or it was never eliminated) — it
                    // finalizes at 0 in the assembly below, so its
                    // contribution reads at 0 here, consistently.
                    let val = values[v as usize].unwrap_or(FixedRational { num: 0, den: 1 });
                    let term =
                        FixedRational::new(cv.checked_mul(val.num).ok_or_else(budget)?, val.den)
                            .ok_or_else(budget)?;
                    rest = rat_add(rest, term).ok_or_else(budget)?;
                }
                // bound = (rhs − rest) / c, exact rational.
                let num = row
                    .rhs()
                    .checked_mul(rest.den)
                    .and_then(|t| t.checked_sub(rest.num));
                let Some(num) = num else {
                    return Err(budget());
                };
                let Some(bden) = rest.den.checked_mul(c) else {
                    return Err(budget());
                };
                let Some(bound) = FixedRational::new(num, bden) else {
                    return Err(budget());
                };
                if c > 0 {
                    min_upper = Some(rat_min(min_upper, bound).ok_or_else(budget)?);
                } else {
                    max_lower = Some(rat_max(max_lower, bound).ok_or_else(budget)?);
                }
            }
            values[x as usize] = max_lower.or(min_upper);
        }
        // Assemble the witness in ascending variable order: fixed
        // variables first-class (propagation pinned them), then every
        // variable an original row mentions — eliminated ones carry
        // their back-substituted value, appearing-but-unconstrained ones
        // sit at 0 (their rows were projection-dropped, which proves any
        // value satisfies them at the chosen rest assignment).
        let mut entries = [(0u32, FixedRational { num: 0, den: 1 }); MAX_VARS];
        let mut n = 0usize;
        for (vi, value) in values.iter().enumerate() {
            let v = vi as u32;
            let value = if let Some(fixed) = self.fixed_value(v) {
                fixed
            } else if self.input_row_mentions(v) {
                value.unwrap_or(FixedRational { num: 0, den: 1 })
            } else {
                continue;
            };
            entries[n] = (v, value);
            n += 1;
        }
        Ok(FeasibilityWitness { entries, n })
    }

    /// Whether any input row of the scratch mentions `v`.
    fn input_row_mentions(&self, v: u32) -> bool {
        self.rows().iter().any(|row| row.coef_on(v) != 0)
    }
}

/// Negate one row into its `Le` mirror (`Σ c·x ≥ r` ⇔ `Σ (−c)·x ≤ −r`),
/// checked; `i128::MIN` magnitudes refuse under the budget arm.
fn negate_row(row: &AffineRow, vars_at_refusal: usize) -> Result<AffineRow, FmFail> {
    let budget = || FmFail::Budget {
        vars: vars_at_refusal,
        rows: MAX_ROWS,
    };
    let Some(rhs) = row.rhs().checked_neg() else {
        return Err(budget());
    };
    let mut pairs = [(0u32, 0i128); MAX_ROW_TERMS];
    for (i, &(v, c)) in row.terms().iter().enumerate() {
        let Some(nc) = c.checked_neg() else {
            return Err(budget());
        };
        pairs[i] = (v, nc);
    }
    AffineRow::new(
        &pairs[..row.terms().len()],
        AffineSense::Le,
        rhs,
        row.label(),
    )
    .map_err(|_| budget())
}

/// Push one normalized `Le` row: constant rows are checked (violated
/// constants join the conflict sink, satisfied ones drop as redundant);
/// anything else takes a slot under the row budget.
fn push_normalized(
    fm: &mut FmState,
    row: AffineRow,
    conflicts: &mut ConflictSink,
    vars_at_refusal: usize,
) -> Result<(), FmFail> {
    if row.terms().is_empty() {
        if !row.constant_holds() {
            conflicts.push(row.label());
        }
        return Ok(());
    }
    if fm.n_rows >= MAX_ROWS {
        return Err(FmFail::Budget {
            vars: vars_at_refusal,
            rows: MAX_ROWS,
        });
    }
    fm.rows[fm.n_rows] = row;
    fm.n_rows += 1;
    Ok(())
}

/// Eliminate variable `x` from `fm` in place: bound rows (nonzero
/// coefficient on `x`) are replaced by the pair combinations of their
/// positive and negative sides; rows without `x` carry over. Sound by
/// the Fourier–Motzkin projection theorem.
fn eliminate_var(fm: &mut FmState, x: u32, conflicts: &mut ConflictSink) -> Result<(), FmFail> {
    // Partition the bound rows by coefficient sign.
    let mut p_idx = [0usize; MAX_ROWS];
    let mut n_idx = [0usize; MAX_ROWS];
    let (mut np, mut nn) = (0usize, 0usize);
    for (i, row) in fm.rows().iter().enumerate() {
        let c = row.coef_on(x);
        if c > 0 {
            p_idx[np] = i;
            np += 1;
        } else if c < 0 {
            n_idx[nn] = i;
            nn += 1;
        }
    }
    // The next row set: carried rows first (no `x`), then pair
    // combinations (canon-reduced, deduped).
    let mut next = [AffineRow::new(&[], AffineSense::Le, 0, "fm-next")
        .expect("the empty row is always buildable"); MAX_ROWS];
    let mut n_next = 0usize;
    for row in fm.rows() {
        if row.coef_on(x) == 0 {
            next[n_next] = *row;
            n_next += 1;
        }
    }
    if np > 0 && nn > 0 {
        for &pi in &p_idx[..np] {
            for &ni in &n_idx[..nn] {
                let prow = fm.rows[pi];
                let nrow = fm.rows[ni];
                let cp = prow.coef_on(x);
                let Some(mn) = nrow.coef_on(x).checked_neg() else {
                    return Err(FmFail::Budget {
                        vars: fm.live_var_count(),
                        rows: fm.n_rows,
                    });
                };
                // New row: cp·(n row) + mn·(p row) with the `x` terms
                // cancelling (cp·cn + mn·cp ≡ 0); both multipliers
                // positive, so the `Le` sense is preserved.
                let mut pairs = [(0u32, 0i128); 2 * MAX_ROW_TERMS];
                let Some(k) = merge_terms(prow.terms(), nrow.terms(), x, cp, mn, &mut pairs) else {
                    return Err(FmFail::Budget {
                        vars: fm.live_var_count(),
                        rows: fm.n_rows,
                    });
                };
                let Some(rhs) = cp
                    .checked_mul(nrow.rhs())
                    .and_then(|t| t.checked_add(mn.checked_mul(prow.rhs())?))
                else {
                    return Err(FmFail::Budget {
                        vars: fm.live_var_count(),
                        rows: fm.n_rows,
                    });
                };
                let built =
                    AffineRow::new(&pairs[..k], AffineSense::Le, rhs, "fm:pair").map_err(|_| {
                        FmFail::Budget {
                            vars: fm.live_var_count(),
                            rows: fm.n_rows,
                        }
                    })?;
                // Canon-reduce (divide by the gcd of every magnitude —
                // a positive scaling preserves the sense) and check the
                // constant form. A violated constant names its PARENT
                // rows — the derived row is implied by them, so the
                // original constraints are the certificate.
                let reduced = canon_reduce(&built);
                if reduced.terms().is_empty() {
                    if !reduced.constant_holds() {
                        conflicts.push(prow.label());
                        conflicts.push(nrow.label());
                    }
                    continue;
                }
                if n_next >= MAX_ROWS {
                    return Err(FmFail::Budget {
                        vars: fm.live_var_count(),
                        rows: MAX_ROWS,
                    });
                }
                if next[..n_next].contains(&reduced) {
                    continue;
                }
                next[n_next] = reduced;
                n_next += 1;
            }
        }
    }
    fm.rows = next;
    fm.n_rows = n_next;
    Ok(())
}

/// Merge two sparse term lists (ascending variable order each) into
/// `pairs`, eliminating variable `x` with the positive-multiplier
/// combination `cp·(n terms) + mn·(p terms)`; every product and sum
/// checked. Returns the written pair count; a variable count past the
/// row's term capacity or an arithmetic overflow returns `None`.
fn merge_terms(
    p_terms: &[(u32, i128)],
    n_terms: &[(u32, i128)],
    x: u32,
    cp: i128,
    mn: i128,
    pairs: &mut [(u32, i128)],
) -> Option<usize> {
    let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
    while i < p_terms.len() || j < n_terms.len() {
        let v = match (p_terms.get(i), n_terms.get(j)) {
            (Some(&(pv, _)), Some(&(nv, _))) => pv.min(nv),
            (Some(&(pv, _)), None) => pv,
            (None, Some(&(nv, _))) => nv,
            (None, None) => break,
        };
        let mut coef = 0i128;
        if let Some(&(tv, tc)) = p_terms.get(i) {
            if tv == v && tv == x {
                i += 1;
                continue;
            }
            if tv == v {
                // The p-row term scales by the N row's multiplier —
                // the combination is cp·(n row) + mn·(p row), each row
                // weighted by the OTHER row's x-coefficient magnitude
                // (the x terms then cancel exactly; scaling by the
                // row's own multiplier would silently loosen bounds).
                coef = tc.checked_mul(mn)?;
                i += 1;
            }
        }
        if let Some(&(tv, tc)) = n_terms.get(j) {
            if tv == v && tv == x {
                j += 1;
                continue;
            }
            if tv == v {
                coef = coef.checked_add(tc.checked_mul(cp)?)?;
                j += 1;
            }
        }
        if coef != 0 {
            let slot = pairs.get_mut(k)?;
            *slot = (v, coef);
            k += 1;
        }
    }
    Some(k)
}

/// Divide a row by the gcd of every coefficient and the rhs magnitude —
/// a positive scaling preserves the `Le` sense exactly.
fn canon_reduce(row: &AffineRow) -> AffineRow {
    let mut g = row.rhs().unsigned_abs();
    for &(_, c) in row.terms() {
        g = gcd(g, c.unsigned_abs());
    }
    if g <= 1 {
        return *row;
    }
    let Ok(g) = i128::try_from(g) else {
        return *row;
    };
    let mut pairs = [(0u32, 0i128); MAX_ROW_TERMS];
    for (i, &(v, c)) in row.terms().iter().enumerate() {
        pairs[i] = (v, c / g);
    }
    AffineRow::new(
        &pairs[..row.terms().len()],
        AffineSense::Le,
        row.rhs() / g,
        row.label(),
    )
    .unwrap_or(*row)
}

/// Distinct variables across a row slice.
fn count_vars(rows: &[AffineRow]) -> usize {
    let mut seen = [false; MAX_VARS];
    for row in rows {
        for &(v, _) in row.terms() {
            seen[v as usize] = true;
        }
    }
    seen.iter().filter(|&&s| s).count()
}

/// Conflict-label sink — collects up to [`MAX_CONFLICT`] violated
/// constant-row labels in fixed row order.
#[derive(Default)]
struct ConflictSink {
    labels: [&'static str; MAX_CONFLICT],
    n: usize,
}

impl ConflictSink {
    fn push(&mut self, label: &'static str) {
        if self.n < MAX_CONFLICT && !self.labels[..self.n].contains(&label) {
            self.labels[self.n] = label;
            self.n += 1;
        }
    }

    fn take(&mut self) -> Option<InfeasibilityConflict> {
        if self.n == 0 {
            return None;
        }
        let mut labels = [""; MAX_CONFLICT];
        labels[..self.n].copy_from_slice(&self.labels[..self.n]);
        Some(InfeasibilityConflict {
            labels,
            shown: self.n,
        })
    }
}

/// Exact rational helpers (checked; the callers map overflow onto the
/// budget arm).
fn rat_add(a: FixedRational, b: FixedRational) -> Option<FixedRational> {
    let num = a
        .num
        .checked_mul(b.den)?
        .checked_add(b.num.checked_mul(a.den)?)?;
    let den = a.den.checked_mul(b.den)?;
    FixedRational::new(num, den)
}

fn rat_min(a: Option<FixedRational>, b: FixedRational) -> Option<FixedRational> {
    match a {
        Some(a) => {
            let a_le_b = a.num.checked_mul(b.den)? <= b.num.checked_mul(a.den)?;
            Some(if a_le_b { a } else { b })
        }
        None => Some(b),
    }
}

fn rat_max(a: Option<FixedRational>, b: FixedRational) -> Option<FixedRational> {
    match a {
        Some(a) => {
            let a_ge_b = a.num.checked_mul(b.den)? >= b.num.checked_mul(a.den)?;
            Some(if a_ge_b { a } else { b })
        }
        None => Some(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compose_screen::PropagateVerdict;

    fn row(
        coeffs: &[(u32, i128)],
        sense: AffineSense,
        rhs: i128,
        label: &'static str,
    ) -> AffineRow {
        AffineRow::new(coeffs, sense, rhs, label).expect("test row")
    }

    // ── feasible boxes: witness plug-in ──

    #[test]
    fn fm_feasible_box_witness_satisfies_rows() {
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Ge, 0, "lo"))
            .unwrap();
        s.push_row(row(&[(0, 1)], AffineSense::Le, 4, "hi"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let x = witness.value_of(0).expect("x0 appears");
                // 0 ≤ x ≤ 4 (den > 0 everywhere).
                assert!(x.num >= 0 && x.num <= 4 * x.den);
                assert_eq!(witness.len(), 1);
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_infeasible_bounds_name_the_conflict() {
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Ge, 5, "bounds:lo"))
            .unwrap();
        s.push_row(row(&[(0, 1)], AffineSense::Le, 3, "bounds:hi"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Infeasible { conflict } => {
                let labels = conflict.labels();
                assert!(labels.contains(&"bounds:lo"), "labels: {labels:?}");
                assert!(labels.contains(&"bounds:hi"), "labels: {labels:?}");
            }
            other => panic!("expected Infeasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_fractional_witness_through_eq_normalization() {
        // 2x = 1 → x = 1/2 — the Eq row's two Le halves decide it.
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 2)], AffineSense::Eq, 1, "half"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let x = witness.value_of(0).expect("x0 appears");
                assert_eq!((x.num, x.den), (1, 2), "exact half");
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_single_sided_rows_stay_feasible() {
        // Only an upper bound: the projection drops the row, the witness
        // picks the bound itself.
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Le, 10, "cap"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let x = witness.value_of(0).expect("x0 appears");
                assert!(x.num <= 10 * x.den, "x ≤ 10, got {x:?}");
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_unconstrained_appearing_var_sits_at_zero() {
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Le, 5, "cap0"))
            .unwrap();
        s.push_row(row(&[(0, 1), (1, 1)], AffineSense::Le, 7, "cap01"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let (x0, x1) = (
                    witness.value_of(0).expect("x0 appears"),
                    witness.value_of(1).expect("x1 appears"),
                );
                // Plug-in: x0 ≤ 5 ∧ x0 + x1 ≤ 7 at (x1 = 0).
                assert!(x0.num <= 5 * x0.den);
                assert_eq!((x1.num, x1.den), (0, 1), "unconstrained at 0");
                assert!(x0.num + x1.num <= 7 * x1.den);
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    // ── the budget arms ──

    #[test]
    fn fm_pair_blowup_refuses_budget() {
        // 20 upper + 20 lower bounds on x0 with the varying coefficients
        // spread across x2/x3: every pair row `(i+1)·x2 + (j+1)·x3 ≤ 15`
        // is distinct enough that the 400-pair round cannot fit under
        // MAX_ROWS — the elimination refuses typed.
        let mut s = AffineScratch::new();
        for i in 0..20i128 {
            s.push_row(row(&[(0, 1), (2, i + 1)], AffineSense::Le, 10, "up"))
                .unwrap();
            s.push_row(row(&[(0, -1), (3, i + 1)], AffineSense::Le, 5, "dn"))
                .unwrap();
        }
        match s.eliminate(&[]) {
            FeasibilityVerdict::UndecidableBudget { vars, rows } => {
                assert_eq!(
                    vars, 3,
                    "x0, x2 and x3 live at the refusal (the from-system)"
                );
                assert_eq!(rows, MAX_ROWS);
            }
            other => panic!("expected UndecidableBudget, got {other:?}"),
        }
    }

    #[test]
    fn fm_history_overflow_folds_to_budget() {
        // Round 0 records 32 history rows and generates ~256 distinct
        // rows over x1; round 1's recording alone exceeds
        // MAX_WITNESS_ROWS — the run refuses with the honest counts
        // instead of truncating the history behind a claimed answer.
        let mut s = AffineScratch::new();
        let mut count = 0usize;
        for i in 0..16i128 {
            let p = row(&[(0, 1), (1, 2 + i)], AffineSense::Le, 90 + i, "p");
            let n = row(&[(0, -1), (1, 101 + i)], AffineSense::Le, -(10 + i), "n");
            if s.push_row(p).is_ok() {
                count += 1;
            }
            if s.push_row(n).is_ok() {
                count += 1;
            }
        }
        assert_eq!(count, 32);
        match s.eliminate(&[]) {
            FeasibilityVerdict::UndecidableBudget { .. } => {}
            other => panic!("expected UndecidableBudget (history fold), got {other:?}"),
        }
    }

    #[test]
    fn fm_empty_system_is_trivially_feasible() {
        let s = AffineScratch::new();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                assert!(witness.is_empty(), "no variable appears: {witness:?}");
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    // ── the honest-omission arm ──

    #[test]
    fn fm_any_omission_refuses_the_joint_verdict() {
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Le, 5, "cap"))
            .unwrap();
        match s.eliminate(&["nl:quad"]) {
            FeasibilityVerdict::UndecidableNonlinear { omitted } => {
                assert_eq!(omitted.labels(), ["nl:quad"]);
                assert_eq!(omitted.total(), 1);
            }
            other => panic!("expected UndecidableNonlinear, got {other:?}"),
        }
    }

    #[test]
    fn fm_omission_beyond_cap_counts_and_discloses() {
        let s = AffineScratch::new();
        let labels: Vec<&'static str> = (0..20).map(|_| "omitted").collect();
        match s.eliminate(&labels) {
            FeasibilityVerdict::UndecidableNonlinear { omitted } => {
                assert_eq!(omitted.labels().len(), MAX_OMITTED, "first N carried");
                assert_eq!(omitted.total(), 20, "honest total beyond the cap");
            }
            other => panic!("expected UndecidableNonlinear, got {other:?}"),
        }
    }

    // ── propagation interplay ──

    #[test]
    fn fm_after_propagation_reports_fixed_vars_in_the_witness() {
        let mut s = AffineScratch::new();
        // x0 = 2 pins x0; x1 + x0 ≤ 9 and x1 ≥ 0 remain.
        s.push_row(row(&[(0, 1)], AffineSense::Eq, 2, "pin"))
            .unwrap();
        s.push_row(row(&[(0, 1), (1, 1)], AffineSense::Le, 9, "sum"))
            .unwrap();
        s.push_row(row(&[(1, 1)], AffineSense::Ge, 0, "lo1"))
            .unwrap();
        match s.propagate_to_fixpoint() {
            PropagateVerdict::Converged { n_fixed } => assert_eq!(n_fixed, 1),
            other => panic!("expected Converged, got {other:?}"),
        }
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let x0 = witness.value_of(0).expect("fixed x0 reported");
                assert_eq!((x0.num, x0.den), (2, 1), "the propagated pin");
                let x1 = witness.value_of(1).expect("x1 appears");
                // 0 ≤ x1 ≤ 7 at x0 = 2.
                assert!(x1.num >= 0 && x1.num <= 7 * x1.den);
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    // ── normalization coverage ──

    #[test]
    fn fm_ge_rows_normalize_to_feasibility() {
        // x ≥ 2 ∧ −x ≥ −5 ⟺ 2 ≤ x ≤ 5.
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1)], AffineSense::Ge, 2, "ge-lo"))
            .unwrap();
        s.push_row(row(&[(0, -1)], AffineSense::Ge, -5, "ge-hi"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let x = witness.value_of(0).expect("x0 appears");
                assert!(
                    2 * x.den <= x.num && x.num <= 5 * x.den,
                    "2 ≤ x ≤ 5, got {x:?}"
                );
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_violated_constant_row_is_infeasible_at_normalization() {
        let mut s = AffineScratch::new();
        // 0·x ≤ −1 — a violated constant the normalization catches.
        s.push_row(row(&[], AffineSense::Le, -1, "dead-row"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Infeasible { conflict } => {
                assert_eq!(conflict.labels(), ["dead-row"]);
            }
            other => panic!("expected Infeasible, got {other:?}"),
        }
    }

    #[test]
    fn fm_three_var_system_witness_plugs_in() {
        // x + y ≥ 4, x + z ≤ 6, y ≤ 3, z ≥ 1 — a real 3-variable joint.
        let mut s = AffineScratch::new();
        s.push_row(row(&[(0, 1), (1, 1)], AffineSense::Ge, 4, "xy"))
            .unwrap();
        s.push_row(row(&[(0, 1), (2, 1)], AffineSense::Le, 6, "xz"))
            .unwrap();
        s.push_row(row(&[(1, 1)], AffineSense::Le, 3, "ycap"))
            .unwrap();
        s.push_row(row(&[(2, 1)], AffineSense::Ge, 1, "zlo"))
            .unwrap();
        match s.eliminate(&[]) {
            FeasibilityVerdict::Feasible { witness } => {
                let get = |v: u32| witness.value_of(v).expect("var appears");
                let (x, y, z) = (get(0), get(1), get(2));
                // Exact plug-in over i128 (den > 0 everywhere).
                assert!(
                    x.num * y.den + y.num * x.den >= 4 * x.den * y.den,
                    "x+y ≥ 4"
                );
                assert!(
                    x.num * z.den + z.num * x.den <= 6 * x.den * z.den,
                    "x+z ≤ 6"
                );
                assert!(y.num <= 3 * y.den, "y ≤ 3");
                assert!(z.num >= z.den, "z ≥ 1");
            }
            other => panic!("expected Feasible, got {other:?}"),
        }
    }
}
