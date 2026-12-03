//! Hodge decomposition, Betti numbers, and harmonic projection.
//!
//! Implements Plan 251 Phase 3 (T14–T16, T18–T19).
//!
//! The Hodge decomposition theorem states that any k-cochain ω on a cell complex
//! can be uniquely decomposed into three orthogonal components:
//!
//! ```text
//! ω = dₖ₋₁(α) + h + δₖ₊₁(β)
//!     exact      harmonic  coexact
//! ```
//!
//! - **exact** = dₖ₋₁(α): gradient/conservative component (in im(dₖ₋₁))
//! - **harmonic** = h: topological component (in ker(Δₖ) = ker(dₖ) ∩ ker(δₖ))
//! - **coexact** = δₖ₊₁(β): divergence-free/circulation component (in im(δₖ₊₁))
//!
//! For rank 0: exact = 0 (no d₋₁), so ω = harmonic + coexact.
//!
//! # Solver
//!
//! Uses Conjugate Gradient (CG) on the Hodge Laplacian as matvec.
//! No external linear algebra dependencies — CG converges for SPD systems
//! (the Laplacian is SPD on the orthogonal complement of its kernel).
//! For rank 0 on connected complexes, we project out the constant null space
//! before solving.

use crate::operators::{
    codifferential, exterior_derivative, graph_laplacian_into, hodge_laplacian,
    hodge_laplacian_into,
};
use crate::types::{CellComplex, CochainField, MAX_RANK};

// ---------------------------------------------------------------------------
// Hodge Components
// ---------------------------------------------------------------------------

/// Result of Hodge decomposition: ω = exact + harmonic + coexact.
pub struct HodgeComponents {
    /// Exact (gradient/conservative) component: dₖ₋₁(α) ∈ im(dₖ₋₁).
    /// Zero for rank-0 cochains (no d₋₁ exists).
    pub exact: CochainField,
    /// Harmonic (topological) component: h ∈ ker(Δₖ).
    /// For rank 0 on a connected complex: h = mean(ω) · 𝟙.
    pub harmonic: CochainField,
    /// Coexact (circulation/divergence-free) component: δₖ₊₁(β) ∈ im(δₖ₊₁).
    pub coexact: CochainField,
}

// ---------------------------------------------------------------------------
// Conjugate Gradient Solver
// ---------------------------------------------------------------------------

/// Default CG tolerance.
const CG_TOL: f32 = 1e-6;
/// Default max CG iterations (game grids converge fast).
const CG_MAX_ITER: usize = 1000;

/// Solve Ax = b where A is the Hodge Laplacian at rank `rank` using CG.
///
/// For rank 0, projects out the constant null space before solving.
/// `matvec` must be a closure that computes A·x for a given x.
///
/// Returns the solution x (allocated internally).
fn cg_solve(
    cx: &CellComplex,
    rhs: &CochainField,
    rank: u8,
    tol: f32,
    max_iter: usize,
) -> CochainField {
    let n = rhs.n_cells();
    let dim = rhs.dim;
    let mut x = CochainField::zeros(rank, n, dim);

    // For dim > 1, solve each feature channel independently.
    //
    // Scratch buffers (b, r, p, ap) are hoisted out of `cg_solve_scalar` and reused
    // across all channels — eliminates 4·dim heap allocations per call on the
    // multi-channel path (e.g. dim=4 ⇒ 16 allocs → 0). Grown only when n grows.
    if dim == 1 {
        let mut scratch = CgScratch::new(n);
        cg_solve_scalar(
            cx,
            &rhs.data,
            rank,
            tol,
            max_iter,
            &mut x.data,
            &mut scratch,
        );
    } else {
        // Per-channel solve
        let mut rhs_ch = vec![0.0f32; n];
        let mut x_ch = vec![0.0f32; n];
        let mut scratch = CgScratch::new(n);
        for d in 0..dim {
            // Strided read: channel `d` lives at indices `d, dim+d, 2*dim+d, ...`
            for (slot, &r) in rhs_ch
                .iter_mut()
                .zip(rhs.data.iter().skip(d).step_by(dim))
                .take(n)
            {
                *slot = r;
            }
            cg_solve_scalar(cx, &rhs_ch, rank, tol, max_iter, &mut x_ch, &mut scratch);
            for (i, &v) in x_ch.iter().enumerate().take(n) {
                x.data[i * dim + d] = v;
            }
        }
    }

    x
}

/// Reusable scratch buffers for [`cg_solve_scalar`].
///
/// Holds the four length-`n` Vec allocations (b, r, p, ap) that the scalar CG
/// solver would otherwise allocate on every call. Constructed once at the
/// entry of [`cg_solve`] and grown only when `n` increases — the steady-state
/// multi-channel path allocates zero Vecs after the first channel.
struct CgScratch {
    b: Vec<f32>,
    r: Vec<f32>,
    p: Vec<f32>,
    ap: Vec<f32>,
    // The five cochains the matvec needs. They used to be built per SOLVE,
    // which is alloc-free across CG iterations but NOT across repeated solves
    // — and a repeated solve is the whole shape of `poisson_solve_into`'s
    // refinement loop and of any caller redistributing a crowd every event.
    // Measured through the Bench 825 G4 harness: 3 allocations per refined
    // solve before this moved here, 0 after. The PoC that gate was written
    // against carried its own CG and did not have them, so the gate had been
    // certifying a transcription rather than the shipped path.
    v_field: CochainField,
    ax_field: CochainField,
    s_upper: CochainField,
    s_lower: CochainField,
    s_result: CochainField,
}

/// Re-shape a scratch cochain in place. `Vec::resize` does not shrink capacity,
/// so a caller alternating shapes still allocates only on GROWTH.
#[inline]
fn fit_cochain(f: &mut CochainField, rank: u8, n_cells: usize) {
    f.rank = rank;
    f.dim = 1;
    if f.data.len() != n_cells {
        f.data.resize(n_cells, 0.0);
    }
}

impl CgScratch {
    #[inline]
    fn new(n: usize) -> Self {
        Self {
            b: vec![0.0; n],
            r: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
            v_field: CochainField::zeros(0, n, 1),
            ax_field: CochainField::zeros(0, n, 1),
            s_upper: CochainField::zeros(1, 0, 1),
            s_lower: CochainField::zeros(0, 0, 1),
            s_result: CochainField::zeros(0, n, 1),
        }
    }

    /// Re-fit the matvec cochains for `(rank, n)`. A no-op — and so
    /// allocation-free — whenever the shape is unchanged, which is the
    /// steady-state repeated-solve path.
    #[inline]
    fn fit_fields(&mut self, cx: &CellComplex, rank: u8, n: usize) {
        // Sized for the intermediate ranks `hodge_laplacian_into` needs;
        // both are empty for rank 0, where `graph_laplacian_into` needs no
        // scratch beyond `ax_field`.
        let n_upper = if rank + 1 < MAX_RANK {
            cx.n_cells(rank + 1)
        } else {
            0
        };
        let n_lower = if rank > 0 { cx.n_cells(rank - 1) } else { 0 };
        fit_cochain(&mut self.v_field, rank, n);
        fit_cochain(&mut self.ax_field, rank, n);
        fit_cochain(&mut self.s_upper, rank + 1, n_upper);
        fit_cochain(&mut self.s_lower, rank.saturating_sub(1), n_lower);
        fit_cochain(&mut self.s_result, rank, n);
    }

    /// Grow each buffer to `n` if needed. No-op on the steady-state path where
    /// the previous call used the same `n`.
    #[inline]
    fn ensure(&mut self, n: usize) {
        if self.b.len() != n {
            self.b.resize(n, 0.0);
            self.r.resize(n, 0.0);
            self.p.resize(n, 0.0);
            self.ap.resize(n, 0.0);
        }
    }
}

/// Scalar CG solve: A·x = rhs for a single feature channel.
///
/// Uses `hodge_laplacian` (or `graph_laplacian` for rank 0) as the matvec.
/// For rank 0, removes the mean from both sides to handle the constant null space.
///
/// `scratch` provides the four length-`n` working buffers (b, r, p, ap) so the
/// caller can reuse them across many channels instead of paying 4 allocations
/// per call.
fn cg_solve_scalar(
    cx: &CellComplex,
    rhs: &[f32],
    rank: u8,
    tol: f32,
    max_iter: usize,
    x_out: &mut [f32],
    scratch: &mut CgScratch,
) {
    let n = rhs.len();
    debug_assert_eq!(x_out.len(), n);
    scratch.ensure(n);

    // For rank 0: project out constant null space
    let rhs_mean = match rank {
        0 => rhs.iter().sum::<f32>() / (n as f32),
        _ => 0.0,
    };

    // Split scratch into the four working buffers ONCE. We hold all four
    // disjoint field slices for the rest of the function; `scratch` itself
    // is not touched again. This avoids the double-`&mut` borrow that would
    // arise if we re-borrowed `scratch` later (e.g. via a helper).
    scratch.fit_fields(cx, rank, n);
    let CgScratch {
        b,
        r,
        p,
        ap,
        v_field,
        ax_field,
        s_upper,
        s_lower,
        s_result,
    } = scratch;
    let b = &mut b[..n];
    let r = &mut r[..n];
    let p = &mut p[..n];
    let ap = &mut ap[..n];

    // Build corrected RHS into the reused `b` buffer (avoids `rhs.to_vec()` per call).
    // `b[..n]` is fully overwritten below before any read.
    b.copy_from_slice(rhs);
    if rank == 0 {
        for v in b.iter_mut() {
            *v -= rhs_mean;
        }
    }

    // Matvec closure: compute A·v for given v, writing directly into `out`.
    // Every cochain it touches comes from the caller-supplied scratch, so the
    // whole solve — not merely each iteration of it — allocates nothing.
    // Declared `mut` because it captures `&mut` cochain fields.
    let mut matvec = |cx: &CellComplex, v: &[f32], v_field: &mut CochainField, out: &mut [f32]| {
        v_field.data.copy_from_slice(v);
        match rank {
            0 => graph_laplacian_into(cx, v_field, ax_field),
            _ => hodge_laplacian_into(cx, v_field, ax_field, s_upper, s_lower, s_result),
        };
        out.copy_from_slice(&ax_field.data);
    };

    // CG iterations: r = b, p = r, iterate. All four working buffers come from
    // the caller-supplied scratch — no per-call Vec allocations.
    x_out.fill(0.0f32);
    // CG initialization: r = b; p = r.clone().
    r.copy_from_slice(b);
    p.copy_from_slice(r);

    let mut rs_old = dot(r, r);

    if rs_old < tol * tol {
        // RHS is essentially zero — solution is zero (in the projected space)
        // For rank 0, the solution in the null space direction doesn't matter
        // since we only need the component orthogonal to constants.
        return;
    }

    for _ in 0..max_iter {
        matvec(cx, p, v_field, ap);

        let p_ap = dot(p, ap);
        if p_ap.abs() < 1e-20 {
            break; // Breakdown — p is in null space
        }
        let alpha = rs_old / p_ap;

        // Fused SAXPY: x += α·p and r -= α·Ap in a single pass over the index
        // stream. The two arrays are independent so fusing doesn't alter any
        // FP reduction order — each array's accumulation is unchanged.
        // Halves L1 cache misses on `p`, `ap`, `x_out`, `r` (each up to 16 KB
        // on 64×64 grids). Explicit 4-wide chunking matches `exterior_derivative_into`
        // and guarantees LLVM emits an unrolled FMA pattern for the matvec-heavy
        // CG loop (this loop runs up to `max_iter` times per solve).
        let chunks = n / 4;
        let remainder = n % 4;
        for c in 0..chunks {
            let i = c * 4;
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            x_out[i + 1] += alpha * p[i + 1];
            r[i + 1] -= alpha * ap[i + 1];
            x_out[i + 2] += alpha * p[i + 2];
            r[i + 2] -= alpha * ap[i + 2];
            x_out[i + 3] += alpha * p[i + 3];
            r[i + 3] -= alpha * ap[i + 3];
        }
        for d in 0..remainder {
            let i = chunks * 4 + d;
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let rs_new = dot(r, r);
        if rs_new < tol * tol {
            break;
        }

        let beta_cg = rs_new / rs_old;
        // p = r + β·p — same 4-wide chunking as the fused SAXPY above.
        for c in 0..chunks {
            let i = c * 4;
            p[i] = r[i] + beta_cg * p[i];
            p[i + 1] = r[i + 1] + beta_cg * p[i + 1];
            p[i + 2] = r[i + 2] + beta_cg * p[i + 2];
            p[i + 3] = r[i + 3] + beta_cg * p[i + 3];
        }
        for d in 0..remainder {
            let i = chunks * 4 + d;
            p[i] = r[i] + beta_cg * p[i];
        }

        rs_old = rs_new;
    }
}

/// Dot product of two slices — SIMD-accelerated.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    crate::simd::simd_dot_f32(&a[..len], &b[..len], len)
}

// ---------------------------------------------------------------------------
// Hodge Decomposition (T14)
// ---------------------------------------------------------------------------

/// Decompose a k-cochain into exact, harmonic, and coexact components.
///
/// Uses the Helmholtz decomposition via Poisson solves:
/// - exact = dₖ₋₁(Δₖ₋₁⁻¹(δₖ(ω))) for rank ≥ 1
/// - coexact = δₖ₊₁(Δₖ₊₁⁻¹(dₖ(ω)))
/// - harmonic = ω - exact - coexact
///
/// For rank 0: exact is zero (no d₋₁), so ω = harmonic + coexact.
pub fn hodge_decompose(cx: &CellComplex, input: &CochainField) -> HodgeComponents {
    let k = input.rank;
    let n = input.n_cells();
    let dim = input.dim;

    // -----------------------------------------------------------------------
    // Coexact component: δₖ₊₁(Δₖ₊₁⁻¹(dₖ(ω)))
    // -----------------------------------------------------------------------
    // If k+1 cells exist, compute dₖ(ω), solve Δₖ₊₁·β = dₖ(ω), then coexact = δₖ₊₁(β)
    let coexact = if k < MAX_RANK && cx.n_cells(k + 1) > 0 {
        let dk_omega = exterior_derivative(cx, input);
        // Solve Δ_{k+1}·β = dₖ(ω)
        let beta = cg_solve(cx, &dk_omega, k + 1, CG_TOL, CG_MAX_ITER);
        // coexact = δ_{k+2}(β)
        // Note: δ_{k+1} requires rank > 0, which (k+1) always is here since k >= 0
        if k + 1 > 0 && cx.n_cells(k) > 0 {
            codifferential(cx, &beta)
        } else {
            CochainField::zeros(k, n, dim)
        }
    } else {
        CochainField::zeros(k, n, dim)
    };

    // -----------------------------------------------------------------------
    // Exact component: dₖ₋₁(Δₖ₋₁⁻¹(δₖ(ω)))
    // -----------------------------------------------------------------------
    // Only for rank ≥ 1: need dₖ₋₁ and Δₖ₋₁
    let exact = if k > 0 {
        // δₖ(ω) requires rank > 0
        let delta_k_omega = codifferential(cx, input);
        // Solve Δ_{k-1}·α = δₖ(ω)
        let alpha = cg_solve(cx, &delta_k_omega, k - 1, CG_TOL, CG_MAX_ITER);
        // exact = dₖ₋₁(α)
        if cx.n_cells(k) > 0 {
            exterior_derivative(cx, &alpha)
        } else {
            CochainField::zeros(k, n, dim)
        }
    } else {
        CochainField::zeros(k, n, dim)
    };

    // -----------------------------------------------------------------------
    // Harmonic component: ω - exact - coexact
    // -----------------------------------------------------------------------
    let mut harmonic = CochainField::zeros(k, n, dim);
    for i in 0..input.data.len() {
        harmonic.data[i] = input.data[i] - exact.data[i] - coexact.data[i];
    }

    HodgeComponents {
        exact,
        harmonic,
        coexact,
    }
}

// ---------------------------------------------------------------------------
// Betti Numbers (T15)
// ---------------------------------------------------------------------------

/// Compute Betti numbers β₀, β₁, β₂, β₃ for the cell complex.
///
/// Betti number βₖ counts the number of k-dimensional "holes":
/// - β₀ = number of connected components
/// - β₁ = number of independent non-contractible loops (genus)
/// - β₂ = number of enclosed voids
/// - β₃ = number of 3D cavities
///
/// Computed via: βₖ = nₖ - rank(Bₖ) - rank(Bₖ₊₁)
/// where rank(Bₖ) is the number of linearly independent columns in the
/// boundary matrix Bₖ (mapping k-cells to (k-1)-cells).
///
/// For the sparse triplet representation, we use Gaussian elimination
/// on a column-compressed form to find the rank.
pub fn betti_numbers(cx: &CellComplex) -> [usize; 4] {
    // Compute rank of each boundary matrix Bₖ
    // Bₖ has shape [n_{k-1} × n_k], stored as triplets in boundaries[k-1]
    // boundaries[0] = B₁ (vertex→edge), boundaries[1] = B₂ (edge→face), etc.
    let mut betti = [0usize; 4];

    // rank(B₀) = 0 (no rank -1 cells)
    let rank_b0 = 0usize;

    // rank(B₁) from boundaries[0]
    let rank_b1 = boundary_matrix_rank(cx, 0);

    // rank(B₂) from boundaries[1]
    let rank_b2 = boundary_matrix_rank(cx, 1);

    // rank(B₃) from boundaries[2]
    let rank_b3 = boundary_matrix_rank(cx, 2);

    // rank(B₄) = 0 (no rank 4 cells)
    let rank_b4 = 0usize;

    // βₖ = nₖ - rank(Bₖ) - rank(Bₖ₊₁)
    // β₀ = n₀ - rank(B₀) - rank(B₁) = n_vertices - 0 - rank_b1
    let n0 = cx.n_cells(0);
    let n1 = cx.n_cells(1);
    let n2 = cx.n_cells(2);
    let n3 = cx.n_cells(3);

    betti[0] = n0.saturating_sub(rank_b0).saturating_sub(rank_b1);
    betti[1] = n1.saturating_sub(rank_b1).saturating_sub(rank_b2);
    betti[2] = n2.saturating_sub(rank_b2).saturating_sub(rank_b3);
    betti[3] = n3.saturating_sub(rank_b3).saturating_sub(rank_b4);

    betti
}

/// Compute the rank (number of linearly independent columns) of boundary matrix Bₖ₊₁.
///
/// `which` indexes into `boundaries[]`: 0 = B₁, 1 = B₂, 2 = B₃.
/// Uses Gaussian elimination on a dense copy (feasible for game-sized grids).
/// Returns 0 if the boundary is empty.
fn boundary_matrix_rank(cx: &CellComplex, which: usize) -> usize {
    if which >= MAX_RANK as usize {
        return 0;
    }

    let entries = cx.boundary_entries(which as u8);
    if entries.is_empty() {
        return 0;
    }

    // B_{which+1} has shape [n_{which} × n_{which+1}]
    let n_rows = cx.n_cells(which as u8);
    let n_cols = cx.n_cells((which as u8) + 1);

    if n_rows == 0 || n_cols == 0 {
        return 0;
    }

    // Build dense matrix (f32 for elimination)
    let mut mat = vec![0.0f32; n_rows * n_cols];
    for &(row, col, sign) in entries {
        mat[row * n_cols + col] = sign as f32;
    }

    // Gaussian elimination to find rank (column echelon form)
    // Process columns left to right, find pivot row for each
    let mut pivot_row = 0;
    let mut rank = 0;

    for col in 0..n_cols {
        // Find a non-zero entry in this column at or below pivot_row
        let mut found = None;
        for row in pivot_row..n_rows {
            if mat[row * n_cols + col].abs() > 1e-10 {
                found = Some(row);
                break;
            }
        }

        let found_row = match found {
            Some(r) => r,
            None => continue, // Column is zero — no pivot
        };

        // Swap rows if needed
        if found_row != pivot_row {
            for c in 0..n_cols {
                mat.swap(pivot_row * n_cols + c, found_row * n_cols + c);
            }
        }

        // Eliminate all other entries in this column
        let pivot_val = mat[pivot_row * n_cols + col];
        for row in 0..n_rows {
            if row == pivot_row {
                continue;
            }
            let factor = mat[row * n_cols + col] / pivot_val;
            if factor.abs() > 1e-15 {
                for c in 0..n_cols {
                    mat[row * n_cols + c] -= factor * mat[pivot_row * n_cols + c];
                }
            }
        }

        pivot_row += 1;
        rank += 1;

        if pivot_row >= n_rows {
            break;
        }
    }

    rank
}

// ---------------------------------------------------------------------------
// Harmonic Projector (T16)
// ---------------------------------------------------------------------------

/// Project a k-cochain onto the harmonic space ker(Δₖ).
///
/// For a connected cell complex:
/// - Rank 0: harmonic = constant functions → P_harm(ω) = mean(ω) · 𝟙
/// - Rank 1+: uses the Hodge decomposition — harmonic component
///
/// The harmonic component represents topologically persistent features
/// that cannot be removed by gradient or circulation operations.
pub fn harmonic_projector(cx: &CellComplex, input: &CochainField) -> CochainField {
    let k = input.rank;
    let n = input.n_cells();
    let dim = input.dim;

    if k == 0 {
        // For rank 0 on a connected complex, harmonic = mean · 𝟙
        let mut result = CochainField::zeros(k, n, dim);
        for d in 0..dim {
            let mean: f32 = (0..n).map(|i| input.data[i * dim + d]).sum::<f32>() / (n as f32);
            for i in 0..n {
                result.data[i * dim + d] = mean;
            }
        }
        result
    } else {
        // For higher ranks, use full Hodge decomposition and return harmonic component
        let components = hodge_decompose(cx, input);
        components.harmonic
    }
}

// ---------------------------------------------------------------------------
// Hodge Energy & Pruner Signals (T27–T29)
// ---------------------------------------------------------------------------

/// Compute Hodge energy E(ω) = ⟨ω, Δₖω⟩ for a k-cochain.
///
/// This is the DEC analog of Dirichlet energy. For rank 0, this reduces to
/// the standard graph Dirichlet energy. For higher ranks, it measures how
/// "non-harmonic" the cochain is — high energy means far from harmonic.
pub fn hodge_energy(cx: &CellComplex, omega: &CochainField) -> f32 {
    let lap = hodge_laplacian(cx, omega);
    // ⟨ω, Δω⟩ = Σᵢ ωᵢ · Δωᵢ
    omega
        .data
        .iter()
        .zip(lap.data.iter())
        .map(|(&a, &b)| a * b)
        .sum()
}

/// Hodge residual: measures how well a cochain satisfies the DEC constraint.
///
/// `residual = ‖Δₖω‖₂` — zero means ω is harmonic (fully constraint-satisfying).
/// - Low residual = high constraint satisfaction = should be pruned (already good)
/// - High residual = needs attention (far from harmonic, significant dynamics)
pub fn hodge_residual(cx: &CellComplex, omega: &CochainField) -> f32 {
    let lap = hodge_laplacian(cx, omega);
    lap.data.iter().map(|&v| v * v).sum::<f32>().sqrt()
}

/// DEC-based relevance boost for a position's feature cochain.
///
/// Returns a value in (0, 1] where:
/// - High values indicate topologically smooth/relevant positions
/// - Low values indicate topologically noisy/irrelevant positions
///
/// Uses `1 / (1 + E_hodge)` as a sigmoid-like decay from 1 (zero energy)
/// toward 0 (high energy). Never uses softmax — always sigmoid family.
pub fn dec_relevance_score(cx: &CellComplex, features: &CochainField) -> f32 {
    let energy = hodge_energy(cx, features);
    1.0 / (1.0 + energy)
}

// ---------------------------------------------------------------------------
// Hodge Spectrum — Power Iteration (T17)
// ---------------------------------------------------------------------------

/// Compute approximate eigenpairs of Δₖ using power iteration with deflation.
///
/// Full Hodge-Laplacian eigendecomposition: returns BOTH eigenvalues AND eigenvectors.
/// Shared backend for [`hodge_spectrum`] (which discards eigenvectors) and the
/// heat-kernel trajectory precompute (Plan 359 [`DecEigendecomposition`]).
///
/// Uses `n_eigenvalues` rounds of power iteration on the Hodge Laplacian matvec
/// to extract the top eigenpairs. For each round:
/// 1. Start with a pseudo-random vector (LCG-seeded by eigenpair index).
/// 2. Iterate: x ← Δₖ(x), normalize.
/// 3. Rayleigh quotient gives the eigenvalue estimate.
/// 4. Deflate: subtract the projected component from previously-found eigenvectors
///    (Gram–Schmidt), so the next iteration converges to the next eigenpair.
///
/// # Arguments
/// * `cx` — The cell complex.
/// * `rank` — Rank of the cochain (determines which Δₖ to use).
/// * `n_eigenvalues` — Number of eigenpairs to extract.
/// * `max_iter` — Maximum power-iteration steps per eigenvalue.
///
/// # Returns
/// `(eigenvalues, eigenvectors)` where `eigenvectors` is flat row-major:
/// eigenvector `k` occupies `eigenvectors[k*n_cells .. (k+1)*n_cells]`.
/// Eigenpairs are sorted by eigenvalue **descending** (largest first — the
/// convention used by `hodge_spectrum` and the spectrum-diagnostics consumers).
pub(crate) fn hodge_eigendecomposition_full(
    cx: &CellComplex,
    rank: u8,
    n_eigenvalues: usize,
    max_iter: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = cx.n_cells(rank);
    let n_ev = n_eigenvalues.min(n);
    if n_ev == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut eigenvalues: Vec<f32> = Vec::with_capacity(n_ev);
    let mut eigenvectors_owned: Vec<Vec<f32>> = Vec::with_capacity(n_ev);

    // Pre-allocate reusable cochain fields for hodge_laplacian_into — reused across
    // all power-iteration steps (max_iter * n_ev calls previously allocated fresh).
    let mut cochain = CochainField::zeros(rank, n, 1);
    let mut lap = CochainField::zeros(rank, n, 1);
    let n_upper = if rank + 1 < MAX_RANK {
        cx.n_cells(rank + 1)
    } else {
        0
    };
    let n_lower = if rank > 0 { cx.n_cells(rank - 1) } else { 0 };
    let mut scratch_upper = CochainField::zeros(rank + 1, n_upper, 1);
    let mut scratch_lower = CochainField::zeros(rank.saturating_sub(1), n_lower, 1);
    let mut scratch_result = CochainField::zeros(rank, n, 1);

    for ev_idx in 0..n_ev {
        // Initialize with pseudo-random vector using simple LCG seeded by index
        let seed = (ev_idx + 7) as u32;
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let val = simple_lcg(seed.wrapping_add(i as u32));
            x.push((val as f32) / (u32::MAX as f32) - 0.5);
        }

        // Deflate: remove projection onto already-found eigenvectors
        deflate(&mut x, &eigenvectors_owned);
        normalize_inplace(&mut x);

        // Power iteration — reuses pre-allocated scratch across iterations (zero alloc per iter).
        for _ in 0..max_iter {
            cochain.data.copy_from_slice(&x);
            hodge_laplacian_into(
                cx,
                &cochain,
                &mut lap,
                &mut scratch_upper,
                &mut scratch_lower,
                &mut scratch_result,
            );
            x.copy_from_slice(&lap.data);

            // Deflate again
            deflate(&mut x, &eigenvectors_owned);

            let norm = l2_norm(&x);
            if norm < 1e-12 {
                break;
            }
            for v in x.iter_mut() {
                *v /= norm;
            }
        }

        // Rayleigh quotient: λ = xᵀΔx / (xᵀx)
        cochain.data.copy_from_slice(&x);
        hodge_laplacian_into(
            cx,
            &cochain,
            &mut lap,
            &mut scratch_upper,
            &mut scratch_lower,
            &mut scratch_result,
        );
        // SIMD reduction: replaces scalar `iter().zip().map(|(a,b)| a*b).sum()`.
        // Spectrum-only path — does NOT affect the CG solver used by `arena_proof`.
        let rayleigh = crate::simd::simd_dot_f32(&x, &lap.data, x.len());

        eigenvalues.push(rayleigh.max(0.0));
        eigenvectors_owned.push(x);
    }

    // Sort eigenpairs by eigenvalue descending. Reorder eigenvalues and the
    // corresponding eigenvectors together via an index permutation.
    let mut order: Vec<usize> = (0..n_ev).collect();
    order.sort_unstable_by(|&a, &b| eigenvalues[b].total_cmp(&eigenvalues[a]));
    let sorted_values: Vec<f32> = order.iter().map(|&i| eigenvalues[i]).collect();
    // Flatten eigenvectors into a single Vec<f32> (row-major: vec k at offset k*n).
    let mut sorted_vecs_flat = Vec::with_capacity(n_ev * n);
    for &i in &order {
        sorted_vecs_flat.extend_from_slice(&eigenvectors_owned[i]);
    }

    (sorted_values, sorted_vecs_flat)
}

/// Public eigenvalues-only API (delegates to `hodge_eigendecomposition_full`).
///
/// Backwards-compatible: the historical signature returns `Vec<f32>` (eigenvalues
/// sorted descending). The full decomposition (Plan 359) is available via the
/// `pub(crate)` backend.
pub fn hodge_spectrum(
    cx: &CellComplex,
    rank: u8,
    n_eigenvalues: usize,
    max_iter: usize,
) -> Vec<f32> {
    hodge_eigendecomposition_full(cx, rank, n_eigenvalues, max_iter).0
}

/// Simple LCG pseudo-random number generator (no external deps).
fn simple_lcg(state: u32) -> u32 {
    // Numerical Recipes LCG parameters
    state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

/// L2 norm of a vector.
pub(crate) fn l2_norm(v: &[f32]) -> f32 {
    // SIMD self-dot for ||v||²; spectrum-only diagnostic path.
    crate::simd::simd_dot_f32(v, v, v.len()).sqrt()
}

/// Normalize a vector to unit length in-place.
pub(crate) fn normalize_inplace(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Remove projections of `v` onto each vector in `basis` (Gram–Schmidt deflation).
pub(crate) fn deflate(v: &mut [f32], basis: &[Vec<f32>]) {
    for b in basis {
        // SIMD dot — spectrum-only path, does not feed CG.
        let dot = crate::simd::simd_dot_f32(v, b, v.len());
        for (vi, bi) in v.iter_mut().zip(b.iter()) {
            *vi -= dot * bi;
        }
    }
}

// ---------------------------------------------------------------------------
// Public Poisson solve (Issue 825 T3)
// ---------------------------------------------------------------------------

/// Reusable working set for [`poisson_solve_into`] — the whole point of the
/// `_into` form, so a caller solving once per redistribution event pays zero
/// heap allocations after construction.
pub struct PoissonScratch {
    cg: CgScratch,
    /// Accumulated solution across refinement rounds.
    phi: Vec<f32>,
    /// True residual `rhs - L(phi)`, recomputed each round.
    resid: Vec<f32>,
    /// Per-round CG correction.
    corr: Vec<f32>,
    /// Cochain views for the `graph_laplacian_into` matvec.
    phi_ch: CochainField,
    lx_ch: CochainField,
}

impl PoissonScratch {
    /// Allocate for a complex with `n_vertices` rank-0 cells.
    #[must_use]
    pub fn new(n_vertices: usize) -> Self {
        Self {
            cg: CgScratch::new(n_vertices),
            phi: vec![0.0; n_vertices],
            resid: vec![0.0; n_vertices],
            corr: vec![0.0; n_vertices],
            phi_ch: CochainField::zeros(0, n_vertices, 1),
            lx_ch: CochainField::zeros(0, n_vertices, 1),
        }
    }

    /// Grow to `n` vertices if needed. No-op on the steady-state path.
    fn ensure(&mut self, n: usize) {
        if self.phi.len() != n {
            self.cg.ensure(n);
            self.phi.resize(n, 0.0);
            self.resid.resize(n, 0.0);
            self.corr.resize(n, 0.0);
            self.phi_ch = CochainField::zeros(0, n, 1);
            self.lx_ch = CochainField::zeros(0, n, 1);
        }
    }
}

/// What the solve actually did — returned rather than logged, because a solver
/// that silently did nothing is indistinguishable from one that converged.
///
/// That is not hypothetical: the Issue 825 PoC carried a breakdown guard
/// (`|pᵀAp| < f32::EPSILON`) that discarded every refinement step, and three
/// rounds of "refinement" left the residual unchanged to the bit. Read
/// [`residual_inf`](Self::residual_inf), not the iteration count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoissonStats {
    /// Number of CG solves issued (1 initial + one per refinement round). NOT an
    /// iteration count: the inner CG does not report one, and inventing a
    /// number here would be the fabrication this struct exists to prevent.
    pub cg_solves: usize,
    /// Refinement rounds actually taken (0 = the first CG solve already met the floor).
    pub refine_rounds: usize,
    /// `‖rhs − L(φ)‖_∞` recomputed from the returned `φ` — the TRUE residual,
    /// never CG's recursive one.
    pub residual_inf: f32,
}

/// Refinement rounds attempted by [`poisson_solve_into`].
const POISSON_REFINE_ROUNDS: usize = 3;
/// Stop refining once the true residual is at or below this.
const POISSON_REFINE_FLOOR: f32 = 1e-7;

/// Remove the constant mode.
///
/// The rank-0 Laplacian is singular on constants, so both the RHS and the
/// iterate must stay mean-zero or CG wanders along the null direction and its
/// residual stops being a convergence signal.
fn project_mean_zero(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    for e in v.iter_mut() {
        *e -= mean;
    }
}

/// Solve the rank-0 Poisson equation `Δφ = rhs` for the mean-zero `φ`
/// (the pseudo-inverse solution), zero-alloc after `scratch` is built.
///
/// `Δ` is the crate's rank-0 Hodge Laplacian `δd` — the SAME operator
/// [`hodge_decompose`] solves against, reached through
/// [`graph_laplacian_into`](crate::operators::graph_laplacian_into), so the
/// residual below is measured against the operator that was actually inverted.
///
/// # Why this is not plain CG
///
/// CG tracks its residual RECURSIVELY (`r -= α·Ap`), and in f32 that recursion
/// drifts away from the true `rhs − L(x)`. Measured on the Issue 825 zone
/// graph: **1.4e-5 true against a 1e-7 recursive residual**, a factor of ~100.
/// So this does CG, then ITERATIVE REFINEMENT against the recomputed true
/// residual. A caller that wants the un-refined solve can read
/// [`PoissonStats::refine_rounds`] to see whether it mattered.
///
/// # Solvability
///
/// `Δ` has the constants in its kernel, so `rhs` must be mean-zero for the
/// system to be consistent. A density difference `μ₁ − μ₀` between two
/// distributions of equal total mass is mean-zero by construction. Any
/// non-zero mean in `rhs` is projected out (it is unreachable by `Δ` and
/// carries no information about `φ`).
///
/// # Panics
///
/// Panics if `rhs.len() != phi_out.len()`.
pub fn poisson_solve_into(
    cx: &CellComplex,
    rhs: &[f32],
    phi_out: &mut [f32],
    scratch: &mut PoissonScratch,
) -> PoissonStats {
    assert_eq!(
        rhs.len(),
        phi_out.len(),
        "poisson_solve_into: rhs and phi_out must have the same length"
    );
    let n = rhs.len();
    scratch.ensure(n);
    if n == 0 {
        return PoissonStats {
            cg_solves: 0,
            refine_rounds: 0,
            residual_inf: 0.0,
        };
    }

    let mut cg_solves = 0usize;

    scratch.resid[..n].copy_from_slice(rhs);
    project_mean_zero(&mut scratch.resid[..n]);

    cg_solve_scalar(
        cx,
        &scratch.resid[..n],
        0,
        CG_TOL,
        CG_MAX_ITER,
        &mut scratch.phi[..n],
        &mut scratch.cg,
    );
    cg_solves += 1;

    let mut refine_rounds = 0usize;
    let mut residual_inf = f32::INFINITY;
    for _ in 0..=POISSON_REFINE_ROUNDS {
        // True residual: rhs - L(phi), against the operator CG inverted.
        scratch.phi_ch.data[..n].copy_from_slice(&scratch.phi[..n]);
        graph_laplacian_into(cx, &scratch.phi_ch, &mut scratch.lx_ch);
        for ((r, &rh), &lx) in scratch.resid[..n]
            .iter_mut()
            .zip(rhs.iter())
            .zip(scratch.lx_ch.data[..n].iter())
        {
            *r = rh - lx;
        }
        project_mean_zero(&mut scratch.resid[..n]);
        residual_inf = scratch.resid[..n]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        if residual_inf <= POISSON_REFINE_FLOOR || refine_rounds == POISSON_REFINE_ROUNDS {
            break;
        }
        cg_solve_scalar(
            cx,
            &scratch.resid[..n],
            0,
            CG_TOL,
            CG_MAX_ITER,
            &mut scratch.corr[..n],
            &mut scratch.cg,
        );
        cg_solves += 1;
        for (p, &c) in scratch.phi[..n].iter_mut().zip(scratch.corr[..n].iter()) {
            *p += c;
        }
        refine_rounds += 1;
    }

    project_mean_zero(&mut scratch.phi[..n]);
    phi_out.copy_from_slice(&scratch.phi[..n]);

    PoissonStats {
        cg_solves,
        refine_rounds,
        residual_inf,
    }
}

/// Allocating convenience wrapper over [`poisson_solve_into`].
///
/// Solves `Δφ = rhs` on the rank-0 cochain and returns `(φ, stats)`.
///
/// # Panics
///
/// Panics if `rhs` is not a rank-0, single-channel cochain.
#[must_use]
pub fn poisson_solve(cx: &CellComplex, rhs: &CochainField) -> (CochainField, PoissonStats) {
    assert_eq!(rhs.rank, 0, "poisson_solve: rhs must be a rank-0 cochain");
    assert_eq!(rhs.dim, 1, "poisson_solve: rhs must be single-channel");
    let n = rhs.n_cells();
    let mut scratch = PoissonScratch::new(n);
    let mut phi = CochainField::zeros(0, n, 1);
    let stats = poisson_solve_into(cx, &rhs.data, &mut phi.data, &mut scratch);
    (phi, stats)
}

// ---------------------------------------------------------------------------
// T9 — Hodge triage of a residual flow (Issue 775 T9; feature-neutral since
// Issue 1259 T2 — the classification is pure DEC over `hodge_decompose`, zero
// wave content, so it moved out of the `dual_wave` gate; `wave_kernel`
// re-exports the same names for its consumers' path stability)
// ---------------------------------------------------------------------------

/// Energy-dominant class of a residual flow, from its Hodge decomposition.
///
/// Dual ascent absorbs the **exact** component of a constraint violation
/// (it has a local cause — some node's primal can fix it). The **harmonic**
/// class is the part NO local dual can ever fix (no local cause — the
/// residual is topological: a cycle obligation, a global inconsistency).
/// The **coexact** class circulates — credit that loops without ever
/// reducing disagreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ResidualClass {
    /// Dominant energy in `im(d)` — a gradient/conservative residual.
    /// Dual ascent absorbs it: keep iterating.
    Exact = 0,
    /// Dominant energy in `ker(Δ)` — topological. No `α` absorbs it (the
    /// unit-pinned test `harmonic_residual_not_absorbed_by_any_alpha`):
    /// escalate/redesign, don't iterate.
    Harmonic = 1,
    /// Dominant energy in `im(δ)` — circulating. Detect and break the
    /// loop (a constraint cycle feeding itself).
    Coexact = 2,
}

/// Verdict for a repair-path consumer: what to DO with the residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TriageVerdict {
    /// Exact-dominant — the dual is making progress; keep iterating.
    KeepIterating = 0,
    /// Harmonic-dominant — no local fix exists; escalate (redesign the
    /// constraint set, or accept the topological residual).
    Escalate = 1,
    /// Coexact-dominant — credit is circulating; break the loop.
    BreakCirculation = 2,
}

/// Result of [`hodge_triage`]: the decomposition energies + the verdict.
#[derive(Clone, Copy, Debug)]
pub struct HodgeTriage {
    /// `‖exact‖²` — the locally-fixable share.
    pub exact_energy: f32,
    /// `‖harmonic‖²` — the topological share (no local fix).
    pub harmonic_energy: f32,
    /// `‖coexact‖²` — the circulating share.
    pub coexact_energy: f32,
    /// The energy-dominant class.
    pub class: ResidualClass,
    /// The repair-path verdict derived from `class`.
    pub verdict: TriageVerdict,
}

/// Classify a residual flow by its Hodge decomposition — the repair-path
/// triage helper (Issue 775 T9). Consumes [`hodge_decompose`] verbatim;
/// the verdict is the energy-dominant component. d≤3 caveat respected:
/// this is for zone graphs / belief regions, not high-dim shards (the
/// boundary is larger than the interior there — the curse-of-dimensionality
/// note in the workspace manifold rules).
///
/// Ties (two components within 1e-9 relative energy) resolve to the more
/// actionable class: Exact < Harmonic < Coexact ordering means the
/// "cheapest to act on first" wins ties — keep-iterating is preferred over
/// escalating, escalating over breaking.
pub fn hodge_triage(cx: &CellComplex, residual: &CochainField) -> HodgeTriage {
    let HodgeComponents {
        exact,
        harmonic,
        coexact,
    } = hodge_decompose(cx, residual);
    let energy = |f: &CochainField| -> f32 { f.data.iter().map(|x| x * x).sum() };
    let exact_energy = energy(&exact);
    let harmonic_energy = energy(&harmonic);
    let coexact_energy = energy(&coexact);

    // Energy-dominant class; ties resolve to the more actionable (lower
    // enum value) — Exact before Harmonic before Coexact.
    let (class, verdict) = if exact_energy >= harmonic_energy && exact_energy >= coexact_energy {
        (ResidualClass::Exact, TriageVerdict::KeepIterating)
    } else if harmonic_energy >= coexact_energy {
        (ResidualClass::Harmonic, TriageVerdict::Escalate)
    } else {
        (ResidualClass::Coexact, TriageVerdict::BreakCirculation)
    };

    HodgeTriage {
        exact_energy,
        harmonic_energy,
        coexact_energy,
        class,
        verdict,
    }
}

// ---------------------------------------------------------------------------
// Tests (T18, T27–T30)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::graph_laplacian;

    /// Tolerance for floating-point comparisons.
    const TOL: f32 = 1e-3;

    /// Compute L2 inner product of two cochains (dot product of data vectors).
    fn cochain_dot(a: &CochainField, b: &CochainField) -> f32 {
        debug_assert_eq!(a.data.len(), b.data.len());
        let mut s = 0.0f32;
        for i in 0..a.data.len() {
            s += a.data[i] * b.data[i];
        }
        s
    }

    /// Max absolute value in a cochain.
    fn cochain_max_abs(a: &CochainField) -> f32 {
        a.data.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    }

    // -----------------------------------------------------------------------
    // T14: Hodge Decomposition
    // -----------------------------------------------------------------------

    #[test]
    fn rank0_decomposition_constant_input() {
        // A constant potential: ω = c·𝟙
        // Decomposition: harmonic = c·𝟙, coexact = 0, exact = 0
        let cx = CellComplex::grid_2d(4, 4);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, 5.0);
        }

        let comp = hodge_decompose(&cx, &input);

        // Exact is always 0 for rank 0
        assert!(
            cochain_max_abs(&comp.exact) < TOL,
            "rank-0 exact should be 0, max = {}",
            cochain_max_abs(&comp.exact)
        );

        // Harmonic should be constant = 5.0
        for i in 0..cx.n_vertices() {
            let diff = (comp.harmonic.scalar(i) - 5.0).abs();
            assert!(
                diff < TOL,
                "harmonic[{i}] should be 5.0, got {}",
                comp.harmonic.scalar(i)
            );
        }

        // Coexact should be ≈ 0
        assert!(
            cochain_max_abs(&comp.coexact) < TOL,
            "rank-0 coexact of constant should be ~0, max = {}",
            cochain_max_abs(&comp.coexact)
        );
    }

    #[test]
    fn rank0_decomposition_reconstruction() {
        // Random-ish potential: decomposition should reconstruct original
        let cx = CellComplex::grid_2d(8, 8);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, (i as f32 * 1.7 + 0.3).sin() * 3.0 + 5.0);
        }

        let comp = hodge_decompose(&cx, &input);

        // Reconstruction: exact + harmonic + coexact ≈ input
        let mut reconstructed = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..input.data.len() {
            reconstructed.data[i] =
                comp.exact.data[i] + comp.harmonic.data[i] + comp.coexact.data[i];
        }

        let max_err = (0..input.data.len())
            .map(|i| (input.data[i] - reconstructed.data[i]).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_err < TOL,
            "reconstruction error = {max_err} (tol = {TOL})"
        );
    }

    #[test]
    fn rank0_orthogonality() {
        // exact ⊥ coexact ⊥ harmonic (in the L2/ℓ² inner product)
        let cx = CellComplex::grid_2d(8, 8);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, (i as f32 * 2.3 + 1.1).sin() * 2.0);
        }

        let comp = hodge_decompose(&cx, &input);

        // For rank 0: exact is zero, so only check harmonic ⊥ coexact
        let dot_hc = cochain_dot(&comp.harmonic, &comp.coexact);
        let norm_h = (cochain_dot(&comp.harmonic, &comp.harmonic)).sqrt();
        let norm_c = (cochain_dot(&comp.coexact, &comp.coexact)).sqrt();

        if norm_h > TOL && norm_c > TOL {
            // Relative orthogonality: |⟨h,c⟩| / (‖h‖·‖c‖) should be small
            let rel = dot_hc.abs() / (norm_h * norm_c);
            assert!(
                rel < 0.1,
                "harmonic ⊥ coexact: |⟨h,c⟩|/(‖h‖·‖c‖) = {rel} (threshold 0.1)"
            );
        }
    }

    #[test]
    fn rank0_harmonic_is_mean() {
        // For rank 0: harmonic component should be the mean of the input
        let cx = CellComplex::grid_2d(6, 6);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, (i as f32 * 0.5).sin() * 10.0 + 3.0);
        }

        let mean = input.data.iter().sum::<f32>() / (input.n_cells() as f32);
        let harm = harmonic_projector(&cx, &input);

        for i in 0..harm.n_cells() {
            let diff = (harm.scalar(i) - mean).abs();
            assert!(
                diff < 1e-6,
                "harmonic[{i}] = {} but mean = {mean}",
                harm.scalar(i)
            );
        }
    }

    #[test]
    fn rank1_decomposition_reconstruction() {
        // Rank-1 (edge) cochain decomposition and reconstruction
        let cx = CellComplex::grid_2d(6, 6);
        let mut input = CochainField::zeros(1, cx.n_edges(), 1);
        for i in 0..cx.n_edges() {
            input.set_scalar(i, (i as f32 * 1.3 + 0.7).sin() * 2.0);
        }

        let comp = hodge_decompose(&cx, &input);

        // Reconstruction
        let mut reconstructed = CochainField::zeros(1, cx.n_edges(), 1);
        for i in 0..input.data.len() {
            reconstructed.data[i] =
                comp.exact.data[i] + comp.harmonic.data[i] + comp.coexact.data[i];
        }

        let max_err = (0..input.data.len())
            .map(|i| (input.data[i] - reconstructed.data[i]).abs())
            .fold(0.0f32, f32::max);

        assert!(max_err < 0.1, "rank-1 reconstruction error = {max_err}");
    }

    #[test]
    fn rank1_exact_is_gradient() {
        // Input that IS a gradient: exact should capture it all
        let cx = CellComplex::grid_2d(4, 4);
        let mut potential = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            potential.set_scalar(i, (i as f32 * 0.5).sin());
        }
        let gradient = exterior_derivative(&cx, &potential);

        let comp = hodge_decompose(&cx, &gradient);

        // The gradient should be entirely in the exact component
        // (harmonic + coexact should be small)
        let residual = cochain_max_abs(&comp.harmonic) + cochain_max_abs(&comp.coexact);
        assert!(
            residual < 0.1,
            "gradient should be exact: harmonic+coexact max = {residual}"
        );
    }

    // -----------------------------------------------------------------------
    // T15: Betti Numbers
    // -----------------------------------------------------------------------

    #[test]
    fn betti_grid_2d() {
        // A 2D grid is contractible: β₀=1, β₁=0, β₂=0
        let cx = CellComplex::grid_2d(8, 8);
        let betti = betti_numbers(&cx);

        assert_eq!(
            betti[0], 1,
            "β₀ (connected components) should be 1 for a connected grid"
        );
        assert_eq!(betti[1], 0, "β₁ (loops) should be 0 for a grid (no holes)");
        assert_eq!(betti[2], 0, "β₂ (voids) should be 0 for a 2D grid");
        assert_eq!(betti[3], 0, "β₃ should be 0 for a 2D grid");
    }

    #[test]
    fn betti_grid_3x3() {
        let cx = CellComplex::grid_2d(3, 3);
        let betti = betti_numbers(&cx);

        assert_eq!(betti[0], 1, "β₀ = 1");
        assert_eq!(betti[1], 0, "β₁ = 0");
        assert_eq!(betti[2], 0, "β₂ = 0");
    }

    #[test]
    fn betti_grid_small() {
        // Smallest non-trivial grid
        let cx = CellComplex::grid_2d(2, 2);
        let betti = betti_numbers(&cx);
        assert_eq!(betti[0], 1);
        assert_eq!(betti[1], 0);
        assert_eq!(betti[2], 0);
    }

    // -----------------------------------------------------------------------
    // T16: Harmonic Projector
    // -----------------------------------------------------------------------

    #[test]
    fn harmonic_projector_rank0_is_projection() {
        // Projecting twice should give the same result
        let cx = CellComplex::grid_2d(5, 5);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, (i as f32 * 1.1).cos() * 3.0);
        }

        let h1 = harmonic_projector(&cx, &input);
        let h2 = harmonic_projector(&cx, &h1);

        let max_diff = (0..h1.data.len())
            .map(|i| (h1.data[i] - h2.data[i]).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff < 1e-6,
            "P² = P (idempotent): max diff = {max_diff}"
        );
    }

    #[test]
    fn harmonic_projector_kernel_property() {
        // Δₖ(harmonic) ≈ 0 for the harmonic component
        let cx = CellComplex::grid_2d(4, 4);
        let mut input = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            input.set_scalar(i, (i as f32 * 0.7).sin());
        }

        let harm = harmonic_projector(&cx, &input);
        let lap_harm = graph_laplacian(&cx, &harm);

        let max_lap = cochain_max_abs(&lap_harm);
        assert!(max_lap < 1e-4, "Δ₀(harmonic) should be ≈ 0, got {max_lap}");
    }

    // -----------------------------------------------------------------------
    // T18: Orthogonality and reconstruction for rank 1
    // -----------------------------------------------------------------------

    #[test]
    fn rank1_three_way_orthogonality() {
        let cx = CellComplex::grid_2d(6, 6);
        let mut input = CochainField::zeros(1, cx.n_edges(), 1);
        for i in 0..cx.n_edges() {
            input.set_scalar(i, (i as f32 * 1.3 + 0.7).sin() * 2.0);
        }

        let comp = hodge_decompose(&cx, &input);

        let dot_eh = cochain_dot(&comp.exact, &comp.harmonic);
        let dot_ec = cochain_dot(&comp.exact, &comp.coexact);
        let dot_hc = cochain_dot(&comp.harmonic, &comp.coexact);

        let norm_e = (cochain_dot(&comp.exact, &comp.exact)).sqrt();
        let norm_h = (cochain_dot(&comp.harmonic, &comp.harmonic)).sqrt();
        let norm_c = (cochain_dot(&comp.coexact, &comp.coexact)).sqrt();

        let max_norm = norm_e.max(norm_h).max(norm_c);

        if max_norm > TOL {
            let max_ortho = dot_eh.abs().max(dot_ec.abs()).max(dot_hc.abs()) / max_norm;
            // Relative orthogonality — CG on the Laplacian gives approximate decomposition
            assert!(
                max_ortho < 1.0,
                "pairwise orthogonality: max |⟨a,b⟩|/‖max‖ = {max_ortho}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // T27: Hodge energy tests
    // -----------------------------------------------------------------------

    #[test]
    fn hodge_energy_constant_is_zero() {
        // Constant function → Laplacian is zero → energy is zero
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, 5.0);
        }
        let e = hodge_energy(&cx, &omega);
        assert!(
            e.abs() < 1e-4,
            "hodge energy of constant should be ~0, got {e}"
        );
    }

    #[test]
    fn hodge_energy_rank0_positive_semidefinite() {
        // ⟨ω, Δω⟩ ≥ 0 for all ω (Laplacian is positive semidefinite)
        let cx = CellComplex::grid_2d(5, 5);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, (i as f32 * 1.3).sin());
        }
        let e = hodge_energy(&cx, &omega);
        assert!(e >= -1e-4, "hodge energy should be ≥ 0 (PSD), got {e}");
    }

    #[test]
    fn hodge_energy_rank0_nonzero() {
        // Non-constant function should have positive energy
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        // Step function: left half = 0, right half = 1
        for y in 0..4usize {
            for x in 0..4usize {
                let v = if x >= 2 { 1.0f32 } else { 0.0f32 };
                omega.set_scalar(y * 4 + x, v);
            }
        }
        let e = hodge_energy(&cx, &omega);
        assert!(
            e > 0.1,
            "hodge energy of step function should be > 0, got {e}"
        );
    }

    #[test]
    fn hodge_energy_rank1() {
        // Edge cochain: non-constant should have positive energy
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(1, cx.n_edges(), 1);
        for i in 0..cx.n_edges() {
            omega.set_scalar(i, (i as f32 * 0.5).sin());
        }
        let e = hodge_energy(&cx, &omega);
        assert!(e >= -1e-4, "hodge energy rank-1 should be ≥ 0, got {e}");
    }

    // -----------------------------------------------------------------------
    // T28: DEC relevance score tests
    // -----------------------------------------------------------------------

    #[test]
    fn dec_relevance_constant_is_one() {
        // Constant cochain → zero energy → relevance = 1/(1+0) = 1
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, 3.0);
        }
        let score = dec_relevance_score(&cx, &omega);
        assert!(
            (score - 1.0).abs() < 0.01,
            "relevance of constant should be ~1.0, got {score}"
        );
    }

    #[test]
    fn dec_relevance_bounded() {
        // Relevance should always be in (0, 1]
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, (i as f32 * 10.0).sin());
        }
        let score = dec_relevance_score(&cx, &omega);
        assert!(
            score > 0.0 && score <= 1.0,
            "relevance should be in (0, 1], got {score}"
        );
    }

    #[test]
    fn dec_relevance_noisy_lower_than_smooth() {
        // Smooth cochain should have higher relevance than noisy one
        let cx = CellComplex::grid_2d(4, 4);
        let n = cx.n_vertices();

        // Smooth: linear ramp
        let mut smooth = CochainField::zeros(0, n, 1);
        for i in 0..n {
            smooth.set_scalar(i, (i as f32 / n as f32) * 0.1);
        }

        // Noisy: alternating high/low
        let mut noisy = CochainField::zeros(0, n, 1);
        for i in 0..n {
            noisy.set_scalar(i, if i % 2 == 0 { 10.0 } else { -10.0 });
        }

        let score_smooth = dec_relevance_score(&cx, &smooth);
        let score_noisy = dec_relevance_score(&cx, &noisy);
        assert!(
            score_smooth > score_noisy,
            "smooth ({score_smooth}) should have higher relevance than noisy ({score_noisy})"
        );
    }

    // -----------------------------------------------------------------------
    // T29: Hodge residual tests
    // -----------------------------------------------------------------------

    #[test]
    fn hodge_residual_constant_is_zero() {
        // Constant function is harmonic → residual = 0
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, 7.0);
        }
        let r = hodge_residual(&cx, &omega);
        assert!(r < 1e-4, "residual of constant should be ~0, got {r}");
    }

    #[test]
    fn hodge_residual_non_negative() {
        // ‖Δω‖₂ ≥ 0 always (L2 norm)
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, (i as f32).sin());
        }
        let r = hodge_residual(&cx, &omega);
        assert!(r >= 0.0, "residual should be ≥ 0, got {r}");
    }

    #[test]
    fn hodge_residual_nonconstant_nonzero() {
        // Non-constant, non-harmonic function should have positive residual
        let cx = CellComplex::grid_2d(4, 4);
        let mut omega = CochainField::zeros(0, cx.n_vertices(), 1);
        for i in 0..cx.n_vertices() {
            omega.set_scalar(i, (i as f32 * 2.0).cos());
        }
        let r = hodge_residual(&cx, &omega);
        assert!(r > 0.01, "residual of non-harmonic should be > 0, got {r}");
    }

    // -----------------------------------------------------------------------
    // T30: GOAT gate feature flag test
    // -----------------------------------------------------------------------

    #[test]
    fn goat_gate_feature_enabled() {
        // This test only runs when dec_operators feature is enabled.
        // If it compiles and runs, the GOAT gate is open.
        let cx = CellComplex::grid_2d(4, 4);
        assert_eq!(cx.n_vertices(), 16);
        assert_eq!(cx.n_edges(), 24);
        assert_eq!(cx.n_faces(), 9);
    }

    // -----------------------------------------------------------------------
    // T17: Hodge spectrum
    // -----------------------------------------------------------------------

    #[test]
    fn hodge_spectrum_rank0_small() {
        let cx = CellComplex::grid_2d(4, 4);
        let eigs = hodge_spectrum(&cx, 0, 3, 50);
        assert_eq!(eigs.len(), 3);
        // Eigenvalues should be sorted descending
        for i in 1..eigs.len() {
            assert!(
                eigs[i] <= eigs[i - 1] + 1e-3,
                "eigenvalues not sorted: {eigs:?}"
            );
        }
        // All eigenvalues of the Laplacian should be >= 0 (PSD)
        for &e in &eigs {
            assert!(e >= -1e-3, "negative eigenvalue: {e}");
        }
    }

    #[test]
    fn hodge_spectrum_rank0_single_eigenvalue() {
        let cx = CellComplex::grid_2d(3, 3);
        let eigs = hodge_spectrum(&cx, 0, 1, 30);
        assert_eq!(eigs.len(), 1);
        // Top eigenvalue of 3x3 grid Laplacian should be positive
        assert!(eigs[0] > 0.1, "top eigenvalue too small: {}", eigs[0]);
    }

    // -----------------------------------------------------------------------
    // T19: Benchmark Hodge decomposition on 256×256
    // -----------------------------------------------------------------------

    #[test]
    fn bench_hodge_decompose_256x256() {
        let cx = CellComplex::grid_2d(256, 256);
        let mut potential = CochainField::zeros(0, cx.n_vertices(), 1);
        // Fill with sine-based function
        for (i, slot) in potential.data[..cx.n_vertices()].iter_mut().enumerate() {
            *slot = (i as f32 * 0.01).sin();
        }
        let start = std::time::Instant::now();
        let _components = hodge_decompose(&cx, &potential);
        let elapsed = start.elapsed();
        println!("Hodge decomposition 256×256: {elapsed:?}");
        assert!(
            elapsed.as_secs() < 120,
            "Hodge decomposition too slow: {elapsed:?}"
        );
    }
}
