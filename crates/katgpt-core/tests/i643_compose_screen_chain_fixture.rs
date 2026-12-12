#![cfg(feature = "diagnostics")]
//! Plan 643 T3.2 — the golden chain fixture: an 8-node registry, all
//! 2–4-node chains enumerated and assembled, count + verdict stability
//! pinned (the FormalGen 8-node registry reproduction, our own
//! numbers).
//!
//! The registry (all carriers `Scalar`, zero dimension powers):
//!
//! | node | src | dst |
//! |---|---|---|
//! | N0 | t1 [0,100] | t2 [0,10] |
//! | N1 | t1 [0,100] | t3 [20,30] |
//! | N2 | t2 [0,12] | t4 [0,5] |
//! | N3 | t2 [15,20] | t4 [0,5] |
//! | N4 | t2 [0,12] | t3 [0,5] |
//! | N5 | t3 [0,8] | t5 [0,1] |
//! | N6 | t3 [0,8] | t5 [2,3] |
//! | N7 | t5 [0,1] | t6 [0,1] |
//!
//! Hand-derived graph law (pinned below, never re-derived by the
//! asserts): composition edges are `dst.label == src.label` — 9 edges —
//! giving **17 chains**: 9 two-node, 6 three-node, 2 four-node; **9
//! feasible, 8 infeasible**. Every infeasible chain carries exactly one
//! disjoint junction (a gap the wire level refuses too — with pure box
//! guarantees the value verdict and the typed verdict coincide, and the
//! fixture pins that equivalence). t4 is produced but never consumed;
//! t6 is consumed by nothing.
//!
//! Pins:
//!
//! 1. **Census** — the enumerated chain counts per length match the
//!    hand table (9 / 6 / 2, total 17), in the canonical DFS order the
//!    golden table pins.
//! 2. **Golden verdict table** — every enumerated chain's assembled
//!    verdict matches the hand-derived class.
//! 3. **Box-satisfaction** — every feasible chain's witness satisfies
//!    every bounded record of every node in the chain exactly.
//! 4. **Exact witness + slot pins** — the label→slot first-intern order
//!    and the max-lower witness picks for two representative chains.
//! 5. **Determinism** — every chain assembles twice bit-identically
//!    (verdict + witness equality).
//! 6. **Grouping invariance** (order preserved) — the four-node chain
//!    folds identically under three node groupings.
//! 7. **Rename invariance** — the whole registry renumbered (+100)
//!    preserves every verdict class.
//! 8. **Budget stay-inside** — no chain reaches an `Undecidable` arm.
//! 9. **Certificates + the typed/value equivalence** — every infeasible
//!    chain names at least one violated row, and verdict class ==
//!    typed-wire compatibility per chain.
//!
//! ⛔ The exact certificate LABELS of the infeasible chains are
//! deliberately not pinned: the eliminator's pair-derivation order
//! chooses which original rows survive to the constants, and that order
//! is the kernel's own — the battery pins non-emptiness and the
//! verdict classes; tightening is the run phase's call, never a
//! pre-staged guess.

use katgpt_core::compose_screen::{
    BoundsOverlap, CarrierKind, ChainAssembler, ChainNode, DimensionPowers, FeasibilityVerdict,
    FeasibilityWitness, InterfaceRecord, LabelId, assemble_chain, typed_match,
};

const D: DimensionPowers = [0; 8];

/// One registry node: `(src, dst)` interface records, both bounded.
#[derive(Debug, Clone, Copy)]
struct Node {
    src: InterfaceRecord,
    dst: InterfaceRecord,
}

fn bounded(label: u16, min: i64, max: i64) -> InterfaceRecord {
    InterfaceRecord::try_new_bounded(LabelId(label), D, CarrierKind::Scalar, (min, max))
        .expect("ordered bounds")
}

/// The fixture registry, in canonical node order.
fn registry() -> [Node; 8] {
    [
        // N0: t1 → t2, the clean root.
        Node {
            src: bounded(1, 0, 100),
            dst: bounded(2, 0, 10),
        },
        // N1: t1 → t3 HIGH — a dst-side gap source ([20,30] vs [0,8]).
        Node {
            src: bounded(1, 0, 100),
            dst: bounded(3, 20, 30),
        },
        // N2: t2 → t4; t4 has no consumer.
        Node {
            src: bounded(2, 0, 12),
            dst: bounded(4, 0, 5),
        },
        // N3: t2 HIGH — a src-side gap ([15,20] vs N0's [0,10]).
        Node {
            src: bounded(2, 15, 20),
            dst: bounded(4, 0, 5),
        },
        // N4: t2 → t3 LOW — the bridge node (clean on both wires).
        Node {
            src: bounded(2, 0, 12),
            dst: bounded(3, 0, 5),
        },
        // N5: t3 → t5 LOW.
        Node {
            src: bounded(3, 0, 8),
            dst: bounded(5, 0, 1),
        },
        // N6: t3 → t5 HIGH — a dst-side gap against N7 ([2,3] vs [0,1]).
        Node {
            src: bounded(3, 0, 8),
            dst: bounded(5, 2, 3),
        },
        // N7: t5 → t6, the sink.
        Node {
            src: bounded(5, 0, 1),
            dst: bounded(6, 0, 1),
        },
    ]
}

/// The per-node `(src, dst)` record pairs, caller-owned storage the
/// [`ChainNode`] slices borrow from.
fn pairs(reg: &[Node; 8]) -> [[InterfaceRecord; 2]; 8] {
    let mut out = [[reg[0].src, reg[0].dst]; 8];
    for (slot, node) in out.iter_mut().zip(reg.iter()) {
        *slot = [node.src, node.dst];
    }
    out
}

/// Composition edges: `nodes[i].dst.label == nodes[j].src.label`
/// (ascending neighbor order). Derived from the registry, so the count
/// asserts double as graph pins.
fn adjacency(reg: &[Node; 8]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); 8];
    for (i, ni) in reg.iter().enumerate() {
        for (j, nj) in reg.iter().enumerate() {
            if ni.dst.label == nj.src.label {
                adj[i].push(j);
            }
        }
    }
    adj
}

/// All chains of 2..=4 nodes, deterministic order (ascending starts,
/// ascending neighbors, depth-first). Node-distinct by construction:
/// the registry graph is acyclic on label identity (every dst label is
/// strictly "later" than its src label in the t1→…→t6 layering), so no
/// path can revisit a node and no visited set is needed.
fn enumerate_chains(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut chains = Vec::new();
    for start in 0..8usize {
        let mut path = vec![start];
        dfs(adj, start, &mut path, &mut chains);
    }
    chains
}

fn dfs(adj: &[Vec<usize>], cur: usize, path: &mut Vec<usize>, chains: &mut Vec<Vec<usize>>) {
    if path.len() >= 2 {
        chains.push(path.clone());
    }
    if path.len() == 4 {
        return;
    }
    for &next in &adj[cur] {
        path.push(next);
        dfs(adj, next, path, chains);
        path.pop();
    }
}

/// Per-node static provenance — the row labels the eliminator's
/// certificate may name (`n<i>:{src|dst}:{lo|hi}`). Literals, never
/// runtime-formatted: the row-label law wants `&'static str` on every
/// path, fixtures included.
fn node_provenance(i: usize) -> &'static [(&'static str, &'static str); 2] {
    const P0: [(&str, &str); 2] = [("n0:src:lo", "n0:src:hi"), ("n0:dst:lo", "n0:dst:hi")];
    const P1: [(&str, &str); 2] = [("n1:src:lo", "n1:src:hi"), ("n1:dst:lo", "n1:dst:hi")];
    const P2: [(&str, &str); 2] = [("n2:src:lo", "n2:src:hi"), ("n2:dst:lo", "n2:dst:hi")];
    const P3: [(&str, &str); 2] = [("n3:src:lo", "n3:src:hi"), ("n3:dst:lo", "n3:dst:hi")];
    const P4: [(&str, &str); 2] = [("n4:src:lo", "n4:src:hi"), ("n4:dst:lo", "n4:dst:hi")];
    const P5: [(&str, &str); 2] = [("n5:src:lo", "n5:src:hi"), ("n5:dst:lo", "n5:dst:hi")];
    const P6: [(&str, &str); 2] = [("n6:src:lo", "n6:src:hi"), ("n6:dst:lo", "n6:dst:hi")];
    const P7: [(&str, &str); 2] = [("n7:src:lo", "n7:src:hi"), ("n7:dst:lo", "n7:dst:hi")];
    match i {
        0 => &P0,
        1 => &P1,
        2 => &P2,
        3 => &P3,
        4 => &P4,
        5 => &P5,
        6 => &P6,
        _ => &P7,
    }
}

/// The chain nodes of `path`, borrowing `pair_storage` (which must
/// outlive the returned slice elements — the callers keep it in scope).
fn chain_nodes<'a>(
    pair_storage: &'a [[InterfaceRecord; 2]; 8],
    path: &[usize],
) -> Vec<ChainNode<'a>> {
    path.iter()
        .map(|&i| ChainNode {
            records: &pair_storage[i],
            provenance: node_provenance(i),
        })
        .collect()
}

/// Assemble one chain (fresh assembler, fresh pair storage).
fn assemble(reg: &[Node; 8], path: &[usize]) -> FeasibilityVerdict {
    let pair_storage = pairs(reg);
    let nodes = chain_nodes(&pair_storage, path);
    let mut asm = ChainAssembler::new();
    assemble_chain(&nodes, &mut asm).expect("fixture chains are well-formed")
}

/// Re-fold one chain to read the label→slot map (the fold is
/// deterministic, so the slots match the assembly that produced the
/// verdict).
fn refold_slots(reg: &[Node; 8], path: &[usize]) -> ChainAssembler {
    let pair_storage = pairs(reg);
    let nodes = chain_nodes(&pair_storage, path);
    let mut asm = ChainAssembler::new();
    let _ = assemble_chain(&nodes, &mut asm);
    asm
}

/// Whether every adjacent junction of `path` is typed-compatible (the
/// wire level's own answer for the chain).
fn every_junction_typed_compatible(reg: &[Node; 8], path: &[usize]) -> bool {
    path.windows(2)
        .all(|w| typed_match(&reg[w[0]].dst, &reg[w[1]].src).compatible())
}

/// Witness satisfaction over a feasible chain: every bounded record of
/// every node in the chain is satisfied by the witness exactly
/// (den-normalized integer compare; the witness den > 0 invariant).
fn witness_satisfies_chain(
    reg: &[Node; 8],
    path: &[usize],
    asm: &ChainAssembler,
    witness: &FeasibilityWitness,
) {
    for &i in path {
        for rec in [reg[i].src, reg[i].dst] {
            let Some((lo, hi)) = rec.bounds else {
                continue;
            };
            let v = asm
                .var_of(rec.label)
                .unwrap_or_else(|| panic!("bounded label {:?} interned", rec.label));
            let val = witness
                .value_of(v)
                .unwrap_or_else(|| panic!("bounded var {v} carries a witness value"));
            let scaled = val.num;
            assert!(
                i128::from(lo) * val.den <= scaled && scaled <= i128::from(hi) * val.den,
                "witness {}/{} violates t{} ∈ [{}, {}]",
                val.num,
                val.den,
                rec.label.0,
                lo,
                hi
            );
        }
    }
}

/// The hand-derived golden verdict table, in enumeration order. `true`
/// = feasible.
const GOLDEN: [(&[usize], bool); 17] = [
    (&[0, 2], true),
    (&[0, 3], false),
    (&[0, 4], true),
    (&[0, 4, 5], true),
    (&[0, 4, 5, 7], true),
    (&[0, 4, 6], true),
    (&[0, 4, 6, 7], false),
    (&[1, 5], false),
    (&[1, 5, 7], false),
    (&[1, 6], false),
    (&[1, 6, 7], false),
    (&[4, 5], true),
    (&[4, 5, 7], true),
    (&[4, 6], true),
    (&[4, 6, 7], false),
    (&[5, 7], true),
    (&[6, 7], false),
];

// ── 1. census ──

#[test]
fn chain_census_matches_the_hand_table() {
    let reg = registry();
    let adj = adjacency(&reg);
    let chains = enumerate_chains(&adj);
    assert_eq!(chains.len(), 17, "total chains: 9 + 6 + 2");
    let per_len = |n: usize| chains.iter().filter(|c| c.len() == n).count();
    assert_eq!(per_len(2), 9, "two-node chains");
    assert_eq!(per_len(3), 6, "three-node chains");
    assert_eq!(per_len(4), 2, "four-node chains");
    // The enumeration order is the DFS order the golden table pins.
    for (chain, (expected_path, _)) in chains.iter().zip(GOLDEN.iter()) {
        assert_eq!(*chain, *expected_path, "enumeration order is canonical");
    }
}

// ── 2. golden verdict table ──

#[test]
fn every_chain_verdict_matches_the_golden_table() {
    let reg = registry();
    for (path, feasible) in GOLDEN.iter() {
        let verdict = assemble(&reg, path);
        match verdict {
            FeasibilityVerdict::Feasible { .. } => {
                assert!(*feasible, "chain {path:?} reads Feasible");
            }
            FeasibilityVerdict::Infeasible { .. } => {
                assert!(!*feasible, "chain {path:?} reads Infeasible");
            }
            other => panic!("chain {path:?} must stay decided, got {other:?}"),
        }
    }
}

// ── 3. box-satisfaction ──

#[test]
fn feasible_witnesses_satisfy_every_bounded_record() {
    let reg = registry();
    for (path, feasible) in GOLDEN.iter() {
        if !*feasible {
            continue;
        }
        let verdict = assemble(&reg, path);
        let FeasibilityVerdict::Feasible { witness } = verdict else {
            panic!("golden says feasible, got {verdict:?}");
        };
        let asm = refold_slots(&reg, path);
        witness_satisfies_chain(&reg, path, &asm, &witness);
    }
}

// ── 4. exact witness + slot pins ──

#[test]
fn first_intern_slots_and_max_lower_picks_are_pinned() {
    let reg = registry();
    // Chain [0,2]: labels fold t1, t2, t4 → slots 0, 1, 2; every bound
    // has min 0 → the max-lower picks are all zero.
    let verdict = assemble(&reg, &[0, 2]);
    let FeasibilityVerdict::Feasible { witness } = verdict else {
        panic!("golden says feasible, got {verdict:?}");
    };
    let asm = refold_slots(&reg, &[0, 2]);
    let t1 = asm.var_of(LabelId(1)).expect("t1 interned");
    let t2 = asm.var_of(LabelId(2)).expect("t2 interned");
    let t4 = asm.var_of(LabelId(4)).expect("t4 interned");
    assert_eq!((t1, t2, t4), (0, 1, 2), "first-intern slot order");
    for v in [t1, t2, t4] {
        let val = witness.value_of(v).expect("carries a value");
        assert_eq!((val.num, val.den), (0, 1), "max-lower pick is 0");
    }
    // Chain [4,6]: t5 ∈ [2,3] (N6's dst) → the pick is the lower 2.
    let verdict = assemble(&reg, &[4, 6]);
    let FeasibilityVerdict::Feasible { witness } = verdict else {
        panic!("golden says feasible, got {verdict:?}");
    };
    let asm = refold_slots(&reg, &[4, 6]);
    let t5 = asm.var_of(LabelId(5)).expect("t5 interned");
    let val = witness.value_of(t5).expect("carries a value");
    assert_eq!((val.num, val.den), (2, 1), "max-lower picks the bound 2");
}

// ── 5. determinism ──

#[test]
fn every_chain_assembles_bit_identically_twice() {
    let reg = registry();
    for (path, _) in GOLDEN.iter() {
        let a = assemble(&reg, path);
        let b = assemble(&reg, path);
        assert_eq!(a, b, "chain {path:?} is deterministic");
    }
}

// ── 6. grouping invariance (order preserved) ──

#[test]
fn grouping_invariance_preserves_the_verdict_and_witness() {
    let reg = registry();
    let path = [0usize, 4, 5, 7];
    let pair_storage = pairs(&reg);

    // Flatten the record + provenance sets per grouping. The label
    // introduction order is identical in all three groupings (nodes in
    // chain order either way), so slots, verdict and witness must all
    // agree exactly.
    let mut rec_all: Vec<InterfaceRecord> = Vec::new();
    let mut prov_all: Vec<(&'static str, &'static str)> = Vec::new();
    for &i in &path {
        rec_all.extend_from_slice(&pair_storage[i]);
        let p = node_provenance(i);
        prov_all.push(p[0]);
        prov_all.push(p[1]);
    }
    let mut rec_ab: Vec<InterfaceRecord> = Vec::new();
    let mut prov_ab: Vec<(&'static str, &'static str)> = Vec::new();
    for &i in &path[..2] {
        rec_ab.extend_from_slice(&pair_storage[i]);
        let p = node_provenance(i);
        prov_ab.push(p[0]);
        prov_ab.push(p[1]);
    }
    let mut rec_cd: Vec<InterfaceRecord> = Vec::new();
    let mut prov_cd: Vec<(&'static str, &'static str)> = Vec::new();
    for &i in &path[2..] {
        rec_cd.extend_from_slice(&pair_storage[i]);
        let p = node_provenance(i);
        prov_cd.push(p[0]);
        prov_cd.push(p[1]);
    }

    // A nested fn, not a closure: closure parameter type annotations
    // with placeholder lifetimes are the one spot rustc historically
    // quibbles about; elision on a fn signature is always legal.
    fn fold(nodes: &[ChainNode<'_>]) -> FeasibilityVerdict {
        let mut asm = ChainAssembler::new();
        assemble_chain(nodes, &mut asm).expect("well-formed")
    }

    let singles: [ChainNode<'_>; 4] = [
        ChainNode {
            records: &pair_storage[0],
            provenance: node_provenance(0),
        },
        ChainNode {
            records: &pair_storage[4],
            provenance: node_provenance(4),
        },
        ChainNode {
            records: &pair_storage[5],
            provenance: node_provenance(5),
        },
        ChainNode {
            records: &pair_storage[7],
            provenance: node_provenance(7),
        },
    ];
    let a = fold(&singles);
    let b = fold(&[
        ChainNode {
            records: &rec_ab,
            provenance: &prov_ab,
        },
        ChainNode {
            records: &rec_cd,
            provenance: &prov_cd,
        },
    ]);
    let c = fold(&[ChainNode {
        records: &rec_all,
        provenance: &prov_all,
    }]);
    assert_eq!(a, b, "grouping (A)+(B)+(C)+(D) vs (A,B)+(C,D)");
    assert_eq!(a, c, "grouping (A)+(B)+(C)+(D) vs (A,B,C,D)");
}

// ── 7. rename invariance ──

#[test]
fn label_renumbering_preserves_every_verdict_class() {
    let reg = registry();
    let shifted: [Node; 8] = core::array::from_fn(|i| shift(&reg[i]));
    for (path, feasible) in GOLDEN.iter() {
        let verdict = assemble(&shifted, path);
        match verdict {
            FeasibilityVerdict::Feasible { .. } => {
                assert!(*feasible, "renamed chain {path:?} reads Feasible");
            }
            FeasibilityVerdict::Infeasible { .. } => {
                assert!(!*feasible, "renamed chain {path:?} reads Infeasible");
            }
            other => panic!("renamed chain {path:?} undecided: {other:?}"),
        }
    }
}

fn shift(node: &Node) -> Node {
    let (src_lo, src_hi) = node.src.bounds.expect("fixture records are bounded");
    let (dst_lo, dst_hi) = node.dst.bounds.expect("fixture records are bounded");
    Node {
        src: bounded(node.src.label.0 + 100, src_lo, src_hi),
        dst: bounded(node.dst.label.0 + 100, dst_lo, dst_hi),
    }
}

// ── 8 + 9. certificates, budget stay-inside, the typed/value
//    equivalence ──

#[test]
fn infeasible_chains_carry_certificates_and_match_the_wire_level() {
    let reg = registry();
    for (path, feasible) in GOLDEN.iter() {
        let wire_ok = every_junction_typed_compatible(&reg, path);
        assert_eq!(
            *feasible, wire_ok,
            "with pure box guarantees the value verdict and the typed wire verdict coincide for {path:?}"
        );
        if *feasible {
            continue;
        }
        let verdict = assemble(&reg, path);
        let FeasibilityVerdict::Infeasible { conflict } = verdict else {
            panic!("golden says infeasible, got {verdict:?}");
        };
        assert!(
            !conflict.labels().is_empty(),
            "chain {path:?} names at least one violated row"
        );
    }
    // And a gap junction really is disjoint at the wire level — the
    // overlap class names itself.
    let gapped = typed_match(&reg[0].dst, &reg[3].src);
    assert_eq!(
        gapped.bounds,
        BoundsOverlap::Disjoint,
        "n0.dst t2 [0,10] vs n3.src t2 [15,20]"
    );
}
