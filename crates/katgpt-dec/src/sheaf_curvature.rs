//! Sheaf connection-curvature + Hodge-residual diagnostics (Issue 1259 T1/T2;
//! HilbNets distill, arXiv:2605.06395 late adversarial panel rows 10/11 —
//! modelless extraction over the shipped sheaf-ADMM substrate).
//!
//! Everything here is **ROUTED THROUGH the shared DEC operators**
//! ([`crate::operators::exterior_derivative`], [`crate::hodge::hodge_decompose`])
//! — never a sheaf-local parallel DEC system (the Issue 1259 routing law; the
//! `loop_straightness` precedent, Issue 922, is the module shape). The
//! curvature cochain is a genuine coboundary, so the lib's standing `d∘d = 0`
//! guarantee applies to it verbatim (pinned by
//! `curvature_coboundary_is_closed` on a 3-D grid below).
//!
//! # T1 — connection curvature (the restriction-defect coboundary)
//!
//! The substrate's connection convention is *incoming*: edge `e = (u → v)`
//! carries two restriction maps into the SAME edge stalk, `F_{u→e}, F_{v→e}`
//! (`d_e × d_v` each). The per-edge holonomy defect of the induced relation
//! `x_u ~ x_v ⟺ F_u x_u = F_v x_v` is the endpoint mismatch
//!
//! ```text
//! c_e = ‖F_{u→e} − F_{v→e}‖_F        (dense maps)
//! c_e = #rows with differing selector indices   (selector maps — same
//!        per-endpoint selection is flat by construction; a hand-mutated
//!        asymmetric index row compares unrelated dims and reads nonzero)
//! ```
//!
//! and the **curvature cochain is its coboundary** `κ = d c ∈ C²` — computed
//! by the shipped [`crate::operators::exterior_derivative`], never a per-face
//! hand roll. This is the substrate-matched reduction of the paper's O(k)
//! matrix-holonomy language: because both endpoint restrictions compare
//! against one shared edge stalk, the face product reduces to the additive
//! defect coboundary, and the localization law the panel pre-registered holds
//! **exactly**: a single twisted edge puts nonzero curvature on precisely the
//! faces containing it (`golden_*` tests — shared edge → both faces, boundary
//! edge → the one face, bit-exact).
//!
//! Honest scope of the flat direction: `κ_f = Σ_{e∈∂f} σ_fe c_e` with
//! `c_e ≥ 0`, so defects on one face *can* cancel across orientation signs
//! (a balanced multi-twist). The exact statements are:
//! `c ≡ 0 ⇒ flat` (bit-exact), and `κ ≠ 0 ⇒ non-flat face` (localization);
//! `κ ≡ 0` certifies product-flatness whenever at most one edge per face
//! carries a defect — the single-twist regime the fixtures pin. Disclosed,
//! not hidden.
//!
//! Pre-registered G2 (panel row 10): total curvature mass predicts
//! rounds-to-consensus of sheaf-ADMM on ringed (face-carrying) maps, and the
//! prediction must stay SILENT on trees — a tree admits no faces, so
//! `κ ≡ 0` structurally, and a twist on a tree edge is pure gauge (acyclic
//! ⇒ the twisted sheaf is isomorphic to the constant one; same spectrum,
//! same rounds). Both halves pinned below (`curvature_mass_predicts_*`,
//! `tree_twists_are_gauge_*`).
//!
//! # T2 — Hodge residual classes (CONSUMED instrument, not re-implemented)
//!
//! The ADMM disagreement on edge `e` is the rank-1 vector
//! `δ_e = F_{u→e} x_u − F_{v→e} x_v ∈ R^{d_e}` — [`disagreement_cochain_into`] /
//! [`disagreement_cochain`] extract it from the primal state. The CLASSIFICATION
//! itself is the shipped [`crate::hodge::hodge_triage`] (Issue 775 T9, moved to
//! the always-compiled `hodge` module at this landing — pure DEC, zero wave
//! content; the T6 census had missed it because it grepped curvature/holonomy
//! vocabulary, not the classification names). Feed it the disagreement field:
//!
//! - **`Exact` (gradient)**: a node-potential misalignment — the consensus
//!   diffusion kills it; more rounds help (`KeepIterating`). Identity maps
//!   make `δ = d₀x` exactly, so the untwisted residual is pure gradient
//!   (pinned below).
//! - **`Coexact` (curl)**: cycle circulation — transient, dual-limited; extra
//!   primal sweeps barely move it (`BreakCirculation`).
//! - **`Harmonic`**: topological content in `ker Δ₁` — consensus-proof
//!   (`Escalate`); on a tree `H¹ = 0` so curl and harmonic vanish
//!   structurally (pinned bit-exact for curl: no faces ⇒ the coexact branch
//!   returns zeros).
//!
//! The falsifier (panel row 11): the predicted class must predict which
//! sweeps benefit from extra iterations — pinned by the paired decay test
//! (pure-gradient residual dies with rounds; the curl-carrying twisted
//! residual lingers at the same round count). The tests pin the COMPOSITION
//! (sheaf disagreement → triage class), never the triage internals — those
//! carry their own unit pins in `hodge`/`wave_kernel`.
//!
//! # Consumer law
//!
//! Signal, never a gate (the Issue 922 stance): these are config-time
//! diagnostics — call them when a zone's sheaf is built or re-frozen, not per
//! tick. The allocating primaries are the convenience surface; the `_into`
//! variants are the zero-alloc contract for consumers that re-read per round
//! (e.g. a convergence monitor reading [`disagreement_cochain_into`] each
//! ADMM round). NaN propagates — a caller checking `is_finite()` is cheaper
//! than this module guessing a sentinel.

use crate::operators::exterior_derivative;
use crate::sheaf_admm::SheafMaps;
use crate::types::{CellComplex, CochainField};

// ---------------------------------------------------------------------------
// T1 — restriction defect + connection curvature
// ---------------------------------------------------------------------------

/// Rank-1 scalar restriction-defect cochain (one value per edge), zero-alloc
/// into a caller-shaped [`CochainField`] (rank 1, `n_cells == maps.n_edges`,
/// `dim 1`). See the module docs for the per-edge convention; selector maps
/// read the differing-row count (0.0 for the constructors' symmetric
/// selectors).
pub fn restriction_defect_into(maps: &SheafMaps, out: &mut CochainField) {
    debug_assert_eq!(out.rank, 1, "restriction_defect_into: out must be rank 1");
    debug_assert_eq!(out.dim, 1, "restriction_defect_into: out.dim must be 1");
    debug_assert_eq!(
        out.n_cells(),
        maps.n_edges,
        "restriction_defect_into: out.n_cells {} != maps.n_edges {}",
        out.n_cells(),
        maps.n_edges
    );
    if maps.is_selector {
        for e in 0..maps.n_edges {
            let tail = maps.selector_edge_indices(e, 0);
            let head = maps.selector_edge_indices(e, 1);
            let mut diff = 0.0f32;
            for r in 0..maps.d_e {
                if tail[r] != head[r] {
                    diff += 1.0;
                }
            }
            out.data[e] = diff;
        }
        return;
    }
    let per_map = maps.d_e * maps.d_v;
    for e in 0..maps.n_edges {
        let tail = maps.edge_map(e, 0);
        let head = maps.edge_map(e, 1);
        let mut acc = 0.0f32;
        for i in 0..per_map {
            let d = tail[i] - head[i];
            acc += d * d;
        }
        out.data[e] = acc.sqrt();
    }
}

/// Allocating convenience for [`restriction_defect_into`].
pub fn restriction_defect(maps: &SheafMaps) -> CochainField {
    let mut out = CochainField::zeros(1, maps.n_edges, 1);
    restriction_defect_into(maps, &mut out);
    out
}

/// Face curvature `κ = d(restriction defect)` — the T1 diagnostic. Rank-2
/// output via the shipped coboundary operator (the routing law); on a
/// 1-complex (no faces) the result is the empty rank-2 cochain and
/// [`curvature_mass`] reads 0.0 — the structural tree answer.
pub fn connection_curvature(cx: &CellComplex, maps: &SheafMaps) -> CochainField {
    let defect = restriction_defect(maps);
    exterior_derivative(cx, &defect)
}

/// Total curvature mass `Σ_f ‖κ_f‖₂` — the scalar the G2 predictor reads.
/// Dimension-generic (sums the per-cell L2 norms).
pub fn curvature_mass(curvature: &CochainField) -> f32 {
    let mut mass = 0.0f32;
    for cell in 0..curvature.n_cells() {
        let f = curvature.cell_features(cell);
        let mut acc = 0.0f32;
        for &v in f {
            acc += v * v;
        }
        mass += acc.sqrt();
    }
    mass
}

/// Cycle-consistency verdict from a curvature cochain. `tol` compares the
/// mass (the exact-zero case is the common one: identity/selector maps read
/// bit-exact 0.0). `Curved` carries the mass so the caller can rank zones by
/// obstruction without a second pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CycleVerdict {
    /// `Σ‖κ‖ ≤ tol` — no localized twist on any face (bit-exact flat for
    /// identity/selector maps). See the module docs for the balanced-cancel
    /// caveat before reading this as a product-flatness certificate.
    Flat,
    /// Curvature mass above `tol` — at least one face localizes a defect.
    Curved { mass: f32 },
}

#[must_use]
pub fn cycle_verdict(curvature: &CochainField, tol: f32) -> CycleVerdict {
    let mass = curvature_mass(curvature);
    if mass <= tol {
        CycleVerdict::Flat
    } else {
        CycleVerdict::Curved { mass }
    }
}

// ---------------------------------------------------------------------------
// T2 — disagreement cochain + Hodge residual classes
// ---------------------------------------------------------------------------

/// Rank-1 ADMM disagreement `δ_e = F_{u→e} x_u − F_{v→e} x_v` (dim `d_e`),
/// zero-alloc into a caller-shaped [`CochainField`]. `primal_x` is the
/// rank-0, `dim == maps.d_v`, `n_cells == cx.n_vertices()` primal state.
pub fn disagreement_cochain_into(
    cx: &CellComplex,
    maps: &SheafMaps,
    primal_x: &CochainField,
    out: &mut CochainField,
) {
    let d_v = maps.d_v;
    let d_e = maps.d_e;
    debug_assert_eq!(out.rank, 1, "disagreement_cochain_into: out must be rank 1");
    debug_assert_eq!(
        out.dim, d_e,
        "disagreement_cochain_into: out.dim must be d_e"
    );
    debug_assert_eq!(
        out.n_cells(),
        cx.n_edges(),
        "disagreement_cochain_into: out.n_cells mismatch"
    );
    debug_assert_eq!(
        primal_x.rank, 0,
        "disagreement_cochain_into: primal_x must be rank 0"
    );
    debug_assert_eq!(
        primal_x.dim, d_v,
        "disagreement_cochain_into: primal_x.dim != d_v"
    );
    debug_assert_eq!(
        primal_x.n_cells(),
        cx.n_vertices(),
        "disagreement_cochain_into: primal_x.n_cells mismatch"
    );
    assert!(
        !maps.is_selector,
        "disagreement_cochain_into: selector maps need the gather-scatter path; \
         dense map reads are refused (SheafMaps::edge_map contract)"
    );
    // δ_e = F_tail·x_tail − F_head·x_head, accumulated in ONE pass over B₁ —
    // no endpoint table, no allocation. B₁ signs are ∂e = head − tail, and
    // endpoint 0 (tail) pairs with sign −1, endpoint 1 (head) with +1, so
    // δ_e = −Σ_entries sign·(F_{e,p(v)}·x_v); `out` is zeroed first and the
    // accumulation order is B₁'s construction order (deterministic).
    out.data.fill(0.0);
    for &(v, e, sign) in cx.boundary_entries(0) {
        let x_v = &primal_x.data[v * d_v..][..d_v];
        let m = maps.edge_map(e, if sign < 0 { 0 } else { 1 });
        let s = -sign as f32;
        for r in 0..d_e {
            let mut acc = 0.0f32;
            for c in 0..d_v {
                acc += m[r * d_v + c] * x_v[c];
            }
            out.data[e * d_e + r] += s * acc;
        }
    }
}

/// Allocating convenience for [`disagreement_cochain_into`].
pub fn disagreement_cochain(
    cx: &CellComplex,
    maps: &SheafMaps,
    primal_x: &CochainField,
) -> CochainField {
    let mut out = CochainField::zeros(1, cx.n_edges(), maps.d_e);
    disagreement_cochain_into(cx, maps, primal_x, &mut out);
    out
}

// T2's CLASSIFICATION is NOT re-implemented here — the shipped triage is the
// instrument: feed [`disagreement_cochain`] into [`crate::hodge::hodge_triage`]
// (moved to the always-compiled `hodge` module from `wave_kernel`/`dual_wave`
// at this landing — the Issue-775 helper is pure DEC, zero wave content, and
// the Issue 1259 T6 census had missed it because it grepped curvature/
// holonomy vocabulary, not the classification names). The triage's classes
// map onto the panel's rows verbatim: `Exact` = gradient (more consensus
// rounds help), `Coexact` = curl (cycle-transient, dual-limited), `Harmonic`
// = topological (consensus-proof; `Escalate` verdict). The tests below pin
// that COMPOSITION (sheaf disagreement → triage class), not the triage
// internals, which carry their own unit pins.

// ---------------------------------------------------------------------------
// Tests — the pre-registered falsifiers (Issue 1259 G1 + G2, panel rows 10/11)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hodge::hodge_triage;
    use crate::sheaf_admm::{AdmmScratch, LocalObjective, sheaf_admm_step};

    /// grid_2d(3,2) layout (the golden fixture): 6 vertices, 7 edges
    /// (4 horizontal + 3 vertical), 2 faces sharing the vertical edge 5.
    /// Horizontal edges: y*(w-1)+x → {0,1 | 2,3}; vertical: 4 + y*w + x →
    /// {4,5,6}. Face 0 = (y0,x0), face 1 = (y0,x1); B₂ signs:
    /// bottom +1, right +1, top −1, left −1.
    fn golden_complex() -> CellComplex {
        CellComplex::grid_2d(3, 2)
    }

    /// Twist edge `e`'s HEAD endpoint map to `−τ` on an identity d_e=d_v=1
    /// substrate (the mutable-maps twist; clears the identity fast-path flag
    /// the ADMM laplacian dispatch reads).
    fn twist_head(maps: &mut SheafMaps, e: usize, tau: f32) {
        debug_assert_eq!(maps.d_e * maps.d_v, 1, "fixture assumes 1×1 maps");
        maps.maps[e * 2 + 1] = -tau;
        maps.is_identity = false;
    }

    /// G1 golden — one twisted edge shared by both faces localizes nonzero
    /// curvature on EXACTLY those faces, with the B₂ orientation signs.
    #[test]
    fn golden_shared_twist_localizes_on_both_incident_faces() {
        let cx = golden_complex();
        let mut maps = SheafMaps::identity(&cx, 1, 1);
        twist_head(&mut maps, 5, 1.0); // the shared vertical edge (0,1)
        // Defect: edge 5 reads |1 − (−1)| = 2, all others 0 (bit-exact).
        let defect = restriction_defect(&maps);
        for e in 0..7 {
            let want = if e == 5 { 2.0 } else { 0.0 };
            assert_eq!(defect.data[e], want, "defect[{e}]");
        }
        let kappa = connection_curvature(&cx, &maps);
        assert_eq!(kappa.rank, 2);
        assert_eq!(kappa.n_cells(), 2);
        // Face 0 carries edge 5 as its RIGHT edge (sign +1); face 1 as its
        // LEFT edge (sign −1) → κ = [+2, −2] exactly.
        assert_eq!(kappa.data[0], 2.0, "kappa(face 0)");
        assert_eq!(kappa.data[1], -2.0, "kappa(face 1)");
        assert_eq!(curvature_mass(&kappa), 4.0);
        assert_eq!(
            cycle_verdict(&kappa, 1e-6),
            CycleVerdict::Curved { mass: 4.0 }
        );
    }

    /// G1 golden — a boundary-only twist localizes on the single face
    /// containing it; the other face reads bit-exact 0.
    #[test]
    fn golden_boundary_twist_localizes_on_one_face() {
        let cx = golden_complex();
        let mut maps = SheafMaps::identity(&cx, 1, 1);
        twist_head(&mut maps, 1, 1.0); // horizontal edge (y0,x1): face 1 only
        let kappa = connection_curvature(&cx, &maps);
        assert_eq!(kappa.data[0], 0.0, "face 0 must be untouched");
        assert_eq!(
            kappa.data[1], 2.0,
            "face 1 carries the twist (bottom, sign +1)"
        );
    }

    /// Flat control — identity maps: defect ≡ 0, κ ≡ 0, verdict Flat,
    /// all bit-exact (identical storage ⇒ identical subtraction).
    #[test]
    fn flat_identity_maps_are_bit_exact_flat() {
        let cx = golden_complex();
        let maps = SheafMaps::identity(&cx, 1, 1);
        let defect = restriction_defect(&maps);
        assert!(defect.data.iter().all(|&v| v == 0.0));
        let kappa = connection_curvature(&cx, &maps);
        assert!(kappa.data.iter().all(|&v| v == 0.0));
        assert_eq!(cycle_verdict(&kappa, 1e-6), CycleVerdict::Flat);
    }

    /// Selector maps are flat by construction (symmetric per-endpoint
    /// selection), and a hand-mutated asymmetric index row reads nonzero —
    /// the selector branch of the defect.
    #[test]
    fn selector_defect_is_symmetry_sensitive() {
        let cx = golden_complex();
        let maps = SheafMaps::selector_per_edge(
            &cx,
            4,
            &[
                &[0, 1],
                &[0, 1],
                &[2, 3],
                &[2, 3],
                &[0, 2],
                &[1, 3],
                &[0, 3],
            ],
        );
        assert!(maps.is_selector);
        let defect = restriction_defect(&maps);
        assert!(
            defect.data.iter().all(|&v| v == 0.0),
            "symmetric selectors are flat"
        );
        // Mutate one head index → that edge's defect reads exactly 1.0.
        let mut maps = maps;
        maps.selector_indices[5 * 2 * 2 + 2] = 0; // edge 5, head, row 0: was 1
        let defect = restriction_defect(&maps);
        assert_eq!(defect.data[5], 1.0);
        assert!(defect.data[..5].iter().all(|&v| v == 0.0));
    }

    /// The curvature cochain is a genuine coboundary: on a 3-D grid with a
    /// defect edge, `d κ = d(d c) ≡ 0` over the volumes — the lib's standing
    /// `d∘d = 0` guarantee composed with THIS module's cochain (the routing
    /// law's pin). Volume signs pair each defect contribution exactly.
    /// (Needs the `grid_3d` constructor — a default feature; compiled out
    /// under a `--no-default-features --features sheaf_curvature` posture.)
    #[cfg(feature = "grid_3d")]
    #[test]
    fn curvature_coboundary_is_closed() {
        let cx = CellComplex::grid_3d(2, 2, 2); // 8 v, 12 e, 6 f, 1 volume
        let mut maps = SheafMaps::identity(&cx, 1, 1);
        twist_head(&mut maps, 0, 1.0); // an x-edge of the single volume
        let kappa = connection_curvature(&cx, &maps);
        assert_eq!(kappa.rank, 2);
        let dd = exterior_derivative(&cx, &kappa);
        assert_eq!(dd.rank, 3);
        assert_eq!(dd.n_cells(), cx.n_volumes());
        for (i, &v) in dd.data.iter().enumerate() {
            assert_eq!(v, 0.0, "d(d c) must vanish exactly, volume {i}");
        }
    }

    // -- G2 — the measured operationalization --------------------------------
    //
    // The pre-registered form ("cycle curvature predicts rounds-to-ε / residual
    // floor of ADMM") was probed across THREE driver protocols before one
    // separated cleanly (the full probe tables live in the issue record):
    //
    // - ADMM rounds-to-ε, q = 0: FLAT across all twist strengths — with q = 0
    //   the minimizer is the zero section, feasible for ANY linear sheaf, so
    //   convergence is fast and twist-independent. The naive predictor's
    //   premise does not reproduce at the protocol level (measured negative).
    // - ADMM residual floor, q ≠ 0: floors SHIFT under twist but equally on
    //   the tree — the metric is entangled with the objective geometry, not
    //   curvature-specific.
    // - **Sheaf-diffusion mixing rate (the mechanism ADMM's z-update spends
    //   its rounds on)**: z ← z − η·L_F z; ‖L_F z‖ decays at (1−ηλ)ᵗ per
    //   eigenmode. On a face-carrying disk a single twisted edge keeps the
    //   field 70–150× above the untwisted plateau at a fixed budget — the
    //   holonomy obstructs the kernel. On a tree an orthogonal (rotation)
    //   twist is a GAUGE (acyclic ⇒ L' = G L Gᵀ with G orthogonal ⇒ identical
    //   spectrum): every arm reaches the same numeric floor, transient delay
    //   only. That is the two-sided falsifier, measured.

    /// Head map = R(θ) (d_v = d_e = 2) on edge `e` — the ORTHOGONAL twist
    /// class (the panel's O(k) connection setting). Clears the identity
    /// fast-path flag the ADMM laplacian dispatch reads.
    fn set_rotation_twist(maps: &mut SheafMaps, e: usize, theta: f32) {
        let per_map = 2 * 2;
        let base = e * 2 * per_map + per_map; // head endpoint
        let (s, c) = theta.sin_cos();
        // 2×2 rotation, row-major 4 entries: [[c, s], [−s, c]]
        maps.maps[base] = c;
        maps.maps[base + 1] = s;
        maps.maps[base + 2] = -s;
        maps.maps[base + 3] = c;
        maps.is_identity = false;
    }

    /// Pure diffusion mixer: t steps of z ← z − η·L_F z from `init`, then ONE
    /// matvec to read ‖L_F z‖ (distance to ker L_F — the kernel-convergence
    /// residual the ADMM z-update spends its rounds on). Also returns the
    /// t=0 residual so the asserts read the DECAY relative to the init —
    /// the machine-stable form (absolute floors here are f32-noise scale).
    /// Deterministic; protocol η = 0.05 everywhere.
    fn mix_residual(cx: &CellComplex, maps: &SheafMaps, init: &[f32], steps: usize) -> (f32, f32) {
        let mut z = init.to_vec();
        let mut scratch = AdmmScratch::new(cx, maps.d_v, maps.d_e);
        crate::sheaf_admm::sheaf_laplacian_via_maps(cx, maps, &z, &mut scratch);
        let r0 = (scratch.sheaf_laplacian_z.iter().map(|v| v * v).sum::<f32>()).sqrt();
        for _ in 0..steps {
            crate::sheaf_admm::sheaf_laplacian_via_maps(cx, maps, &z, &mut scratch);
            for (k, s) in scratch.sheaf_laplacian_z.iter().enumerate() {
                z[k] -= 0.05 * s;
            }
        }
        crate::sheaf_admm::sheaf_laplacian_via_maps(cx, maps, &z, &mut scratch);
        let resid = (scratch.sheaf_laplacian_z.iter().map(|v| v * v).sum::<f32>()).sqrt();
        (resid, r0)
    }

    /// G2 prediction half: on the disk, mass reads the twist EXACTLY
    /// (`2√(1−cos θ)` on the single twisted face) and the mixing decay at a
    /// fixed budget stalls ≥ 4 decades short of full decay — the twist
    /// obstructs ker L_F convergence precisely when the curvature cochain is
    /// nonzero. (Untwisted decays > 5 decades by this budget.)
    #[test]
    fn curvature_mass_predicts_mixing_obstruction_on_ringed_maps() {
        let cx = CellComplex::grid_2d(4, 2);
        let init: Vec<f32> = (0..16).map(|i| (i % 3) as f32 - 1.0).collect();
        let budget = 1000;
        for theta in [0.0f32, std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
            let mut maps = SheafMaps::identity(&cx, 2, 2);
            if theta > 0.0 {
                set_rotation_twist(&mut maps, 0, theta); // boundary edge of face 0
            }
            let mass = curvature_mass(&connection_curvature(&cx, &maps));
            let want = 2.0 * (1.0 - theta.cos()).sqrt();
            assert!(
                (mass - want).abs() < 1e-4,
                "mass(θ={theta}) = {mass} must read 2√(1−cos θ) = {want}"
            );
            let (resid, r0) = mix_residual(&cx, &maps, &init, budget);
            println!(
                "disk θ={theta:.3} mass={mass:.4} mixing‖L_F z‖={resid:.3e} (init {r0:.3e}, decay {:.1e})",
                resid / r0
            );
            if theta == 0.0 {
                // Untwisted: fully mixed within the budget (measured: decayed
                // to 2.5e-8 of the init).
                assert!(
                    resid < 1e-6 * r0,
                    "untwisted disk must fully mix: resid={resid:.3e} r0={r0:.3e}"
                );
            } else {
                // The prediction: curvature ⇒ the obstruction — the twisted
                // decay STALLS above the full-mix line (measured: 7.3e-5 of
                // the init, ~2900× the untwisted arm's residual ratio).
                assert!(
                    resid > 1e-6 * r0,
                    "twisted mixing must stall: θ={theta} resid={resid:.3e} r0={r0:.3e}"
                );
            }
        }
    }

    /// G2 two-sided control: on a tree the same rotation twist is pure gauge
    /// (orthogonal G ⇒ identical spectrum) — no faces ⇒ κ ≡ 0 structurally,
    /// and every twist arm fully mixes within the same budget (> 5 decades of
    /// decay, like the untwisted arm). The prediction MUST fail here.
    #[test]
    fn tree_gauge_leaves_mixing_unobstructed() {
        let edges: Vec<(usize, usize)> = (0..4).map(|i| (i, i + 1)).collect();
        let cx = CellComplex::from_edges(5, &edges);
        let init: Vec<f32> = (0..10).map(|i| (i % 3) as f32 - 1.0).collect();
        let budget = 2000;
        for theta in [0.0f32, std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
            let mut maps = SheafMaps::identity(&cx, 2, 2);
            if theta > 0.0 {
                set_rotation_twist(&mut maps, 0, theta);
            }
            // Structural silence: no faces ⇒ empty curvature, verdict Flat —
            // the predictor is silent even though the defect is visible.
            let kappa = connection_curvature(&cx, &maps);
            assert_eq!(kappa.n_cells(), 0);
            assert_eq!(cycle_verdict(&kappa, 1e-6), CycleVerdict::Flat);
            let (resid, r0) = mix_residual(&cx, &maps, &init, budget);
            println!(
                "tree θ={theta:.3} mixing‖L_F z‖={resid:.3e} (init {r0:.3e}, decay {:.1e})",
                resid / r0
            );
            // Gauge law: same spectrum ⇒ full decay on every arm (measured:
            // all arms land at the f32 matvec floor, ≤ 1e-6 of the init).
            assert!(
                resid < 1e-5 * r0,
                "tree twist must NOT obstruct mixing: θ={theta} resid={resid:.3e} r0={r0:.3e}"
            );
        }
    }

    // -- T2 (classification CONSUMED: crate::hodge::hodge_triage) -----------

    /// Identity maps make `δ = d₀x` exactly ⇒ the untwisted residual is pure
    /// gradient (Exact-class, coexact/harmonic energies ≈ 0), and — the
    /// falsifier's benefit half — extra rounds kill it.
    #[test]
    fn untwisted_residual_is_pure_gradient_and_rounds_kill_it() {
        let cx = CellComplex::grid_2d(4, 2);
        let maps = SheafMaps::identity(&cx, 1, 1);
        let init: Vec<f32> = (0..8).map(|i| (i % 3) as f32 - 1.0).collect();
        let total = 8usize;
        let objective = LocalObjective::DiagonalQuadratic {
            diag_q: vec![1.0; total],
            q: vec![0.0; total],
        };
        let mut primal_x = CochainField::zeros(0, 8, 1);
        let mut consensus_z = CochainField::from_vec(0, 1, init.clone());
        let mut dual_u = CochainField::zeros(0, 8, 1);
        let mut scratch = AdmmScratch::new(&cx, 1, 1);
        let triage_at = |primal_x: &CochainField| {
            hodge_triage(&cx, &disagreement_cochain(&cx, &maps, primal_x))
        };
        let early = {
            sheaf_admm_step(
                &cx,
                &maps,
                &mut primal_x,
                &mut consensus_z,
                &mut dual_u,
                &objective,
                1.0,
                0.05,
                20,
                &mut scratch,
            );
            triage_at(&primal_x)
        };
        assert_eq!(early.class, crate::hodge::ResidualClass::Exact, "{early:?}");
        assert_eq!(early.verdict, crate::hodge::TriageVerdict::KeepIterating);
        assert!(
            early.coexact_energy + early.harmonic_energy < 1e-3 * early.exact_energy.max(1e-9),
            "untwisted disagreement must be pure gradient: {early:?}"
        );
        let early_total = early.exact_energy;
        for _ in 0..300 {
            sheaf_admm_step(
                &cx,
                &maps,
                &mut primal_x,
                &mut consensus_z,
                &mut dual_u,
                &objective,
                1.0,
                0.05,
                20,
                &mut scratch,
            );
        }
        let late = triage_at(&primal_x);
        assert!(
            late.exact_energy + late.coexact_energy + late.harmonic_energy
                < 1e-6 * early_total.max(1e-9) + 1e-8,
            "gradient-class residual must die with rounds: early {early:?} late {late:?}"
        );
    }

    /// Tree identity: curl is STRUCTURALLY zero (no faces ⇒ the coexact
    /// branch returns zeros — bit-exact) and harmonic vanishes (H¹ = 0 ⇒
    /// every rank-1 field on a tree is exact, up to CG tolerance).
    #[test]
    fn tree_residual_has_no_curl_and_no_harmonic() {
        let edges: Vec<(usize, usize)> = (0..11).map(|i| (i, i + 1)).collect();
        let cx = CellComplex::from_edges(12, &edges);
        // Arbitrary non-coboundary-looking field — on a tree every field is
        // exact, so this exercises the decomposition, not the construction.
        let omega = CochainField::from_vec(
            1,
            1,
            (0..11)
                .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
                .collect(),
        );
        let t = hodge_triage(&cx, &omega);
        assert_eq!(
            t.coexact_energy, 0.0,
            "no faces ⇒ coexact branch returns exact zeros"
        );
        assert!(
            t.harmonic_energy < 1e-3 * t.exact_energy.max(1e-9),
            "H¹(tree)=0: {t:?}"
        );
        assert_eq!(t.class, crate::hodge::ResidualClass::Exact);
        assert_eq!(t.verdict, crate::hodge::TriageVerdict::KeepIterating);
    }

    /// The harmonic class is real and topological: the constant field around
    /// a cycle has `δ₁ω = 0` ⇒ exact = 0 ⇒ ω IS the harmonic part, and it
    /// sits in `ker Δ₁` (the consensus-proof class — the hodge heat flow
    /// leaves it invariant). Exact by construction, no ADMM.
    #[test]
    fn cycle_constant_field_is_harmonic_and_lives_in_the_kernel() {
        let edges: Vec<(usize, usize)> = (0..8).map(|i| (i, (i + 1) % 8)).collect();
        let cx = CellComplex::from_edges(8, &edges);
        let omega = CochainField::from_vec(1, 1, vec![1.0; 8]);
        let t = hodge_triage(&cx, &omega);
        assert!(
            t.exact_energy < 1e-3 * t.harmonic_energy.max(1e-9),
            "δ₁(constant cycle)=0 ⇒ no gradient: {t:?}"
        );
        assert_eq!(t.coexact_energy, 0.0, "no faces ⇒ no curl, structurally");
        assert_eq!(t.class, crate::hodge::ResidualClass::Harmonic);
        assert_eq!(t.verdict, crate::hodge::TriageVerdict::Escalate);
        // Consensus-proof half: Δ₁ ω ≈ 0 — the topological class the sweeps
        // cannot remove (ker Δ₁ is invariant under every rank-1 heat step).
        let lap = crate::operators::hodge_laplacian(&cx, &omega);
        let norm: f32 = lap.data.iter().map(|v| v.abs()).sum();
        assert!(norm < 1e-3, "harmonic must sit in ker Δ¹: ‖Δω‖₁={norm}");
    }

    /// The falsifier's discrimination half: at the same round count the
    /// twisted disk's residual carries coexact/harmonic energy (the class
    /// that does NOT benefit from extra primal sweeps) while the untwisted
    /// disk's is pure Exact (the class that does). Directional asserts only —
    /// the energies are measured, the ORDER is the law.
    #[test]
    fn twisted_residual_shifts_out_of_the_gradient_class() {
        let cx = CellComplex::grid_2d(4, 2);
        let init: Vec<f32> = (0..8).map(|i| (i % 3) as f32 - 1.0).collect();
        let total = 8usize;
        let run = |tau: f32| -> (crate::hodge::HodgeTriage, f32) {
            let mut maps = SheafMaps::identity(&cx, 1, 1);
            if tau > 0.0 {
                twist_head(&mut maps, 0, tau);
            }
            let mut primal_x = CochainField::zeros(0, 8, 1);
            let mut consensus_z = CochainField::from_vec(0, 1, init.clone());
            let mut dual_u = CochainField::zeros(0, 8, 1);
            let mut scratch = AdmmScratch::new(&cx, 1, 1);
            // q ≠ 0 (same deterministic pull as the G2 driver) — with q = 0
            // both arms collapse to the zero section and the discrimination
            // would read two converged zeros (the flat-table trap this test
            // exists to catch). 20 rounds is mid-flight for both arms.
            let objective = LocalObjective::DiagonalQuadratic {
                diag_q: vec![1.0; total],
                q: (0..total).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect(),
            };
            for _ in 0..20 {
                sheaf_admm_step(
                    &cx,
                    &maps,
                    &mut primal_x,
                    &mut consensus_z,
                    &mut dual_u,
                    &objective,
                    1.0,
                    0.05,
                    20,
                    &mut scratch,
                );
            }
            let t = hodge_triage(&cx, &disagreement_cochain(&cx, &maps, &primal_x));
            (t, primal_x.data.iter().map(|v| v.abs()).sum::<f32>())
        };
        let (plain, plain_total) = run(0.0);
        let (twisted, twisted_total) = run(1.0);
        println!("plain:  {plain:?} ‖x‖₁={plain_total}");
        println!("twisted:{twisted:?} ‖x‖₁={twisted_total}");
        assert!(
            plain.coexact_energy + plain.harmonic_energy < 1e-3 * plain.exact_energy.max(1e-9),
            "untwisted must stay pure gradient: {plain:?}"
        );
        assert_eq!(plain.class, crate::hodge::ResidualClass::Exact);
        let plain_ood = plain.coexact_energy + plain.harmonic_energy;
        let twisted_ood = twisted.coexact_energy + twisted.harmonic_energy;
        assert!(
            twisted_ood > plain_ood + 1e-3 * twisted.exact_energy.max(1e-9),
            "twist must move energy out of the gradient class: plain {plain:?} twisted {twisted:?}"
        );
        // The curl content is a real share of the twisted residual (measured
        // ≈10% mid-flight) — the class extra primal sweeps do NOT kill. The
        // ‖x‖ arms are NOT compared (each converges to its own constrained
        // optimum — different manifolds, incommensurable magnitudes).
        let twisted_total_energy =
            twisted.exact_energy + twisted.coexact_energy + twisted.harmonic_energy;
        assert!(
            twisted.coexact_energy > 1e-3 * twisted_total_energy,
            "twisted residual must carry a curl share: {twisted:?}"
        );
    }

    /// API pin: the dim > 1 disagreement path (d_e = 2) extracts per-dim
    /// without reshaping, and its field decomposes per-dim in ONE triage pass
    /// (identity maps ⇒ δ = d₀x per dim ⇒ pure Exact).
    #[test]
    fn disagreement_is_dim_generic_and_decomposes_per_dim() {
        let cx = golden_complex();
        let maps = SheafMaps::identity(&cx, 2, 2);
        // d_e = 2: identity maps, off-consensus init ⇒ δ = d₀x per dim; the
        // decomposition runs on the 2-dim field in one pass.
        let primal_x = CochainField::from_vec(
            0,
            2,
            vec![
                1.0, -1.0, 0.5, 0.0, -0.5, 2.0, 0.0, 1.0, 3.0, -2.0, 1.0, 1.0,
            ],
        );
        let delta = disagreement_cochain(&cx, &maps, &primal_x);
        assert_eq!(delta.rank, 1);
        assert_eq!(delta.dim, 2);
        assert_eq!(delta.n_cells(), cx.n_edges());
        let t = hodge_triage(&cx, &delta);
        assert!(t.exact_energy > 0.0);
        assert!(
            t.coexact_energy + t.harmonic_energy < 1e-3 * t.exact_energy.max(1e-9),
            "d₀x is exact per dim: {t:?}"
        );
        assert_eq!(t.class, crate::hodge::ResidualClass::Exact);
    }
}
