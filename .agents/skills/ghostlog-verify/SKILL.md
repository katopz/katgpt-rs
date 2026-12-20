---
name: ghostlog-verify
description: Agentic refinement verification for existing Rust code - port a component unchanged into a Verus proof crate, record every effect into a permission-gated ghost log, prove StateMatch and IOMatch, compose all nodes into one run of a TLA-style spec and inherit its safety proof. Use when asked to formally verify a Rust component against a protocol spec, when finite-sample spec-match tests are not enough, before binding a consensus or protocol change that tests alone cannot settle, or when the owner names ghost-log verification, ReFlex or flexible refinement.
---

# ghostlog-verify — the flexible-refinement verification lane

The procedure for proving that an existing Rust component refines a formal spec — without
rewriting the code and without reading the whole proof. Source of the method: ReFlex
(github.com/reflex-prover/reflex, MIT, pin `c7f6215aba402981b3d754dd486fe4e33db06de3`,
re-clone and re-pin at every use). Transcribed as procedure; never paste source text into
proof crates. Fleet doctrine reference: `grammar-not-answers` (riir-reflex) governs the
leakage side — the no-assume and negative-control rules below are that doctrine in proof form.

## When to use / not use

**Use:** a distributed or protocol-shaped Rust surface (consensus, replication, transport
state machine, commit loop, wire layer) whose correctness rests on finite-sample tests today;
a spec exists or can be written from an RFC/paper/model; the cost of a silent protocol bug
justifies hours of agentic proof work.

**Do not use:** pure-CPU perf or lint questions (the rulewright's lanes); surfaces with no
protocol semantics (a cache is not a state machine); liveness claims (the method proves
safety only — say so and stop); quick one-file checks (a spec-match test is cheaper).

**Fleet-scope law (recorded verdict, riir-refine Research 541):** Verus proof crates live
inside ONE private repo's `.proofs/` at a time (first pilot: riir-chain issue 195). Never a
public-repo proof crate; never a fleet-wide convention change until a pilot's gate passes and
pays its pre-registered kill bar.

## The five laws (hold in every phase)

1. **The port changes no logic.** Change only what the verifier rejects; every differing
   line goes in the case's `port-audit.md` with why it preserves behavior. Keep module
   structure, function boundaries, control flow, update order, error handling. Never merge
   functions or serialize interleaved code to make a proof easier.
2. **The spec stays abstract.** It describes the protocol, not the code — no action per Rust
   function, no weakened guard because a path is hard to prove. Report every spec change with
   its reason BEFORE making it.
3. **No shortcuts.** No `assume`, no `admit`, no `external_body` on protocol logic, no
   vacuous contract. A trusted boundary is allowed ONLY for code outside the component
   (network, disk, clock, codec) and each one is listed with what it promises and who
   provides it.
4. **A failed proof is information.** Diagnose before changing anything. If the code can
   violate the spec: keep the failed obligation, reproduce it on the UNMODIFIED upstream with
   a test, record a finding. A new `requires` the real caller cannot establish is a scope
   change — say so.
5. **Report what ran.** Every result names the commit, the command, the verifier version,
   the verified/error counts and the exit code. A targeted run is called a targeted run.

## The pipeline (what you are building)

```
existing Rust ── port, logic unchanged ──▶ verifier-clean Rust
                     │ ghost records at each effect, permission BEFORE the first record
                     ▼
 concrete state + real I/O ◀── StateMatch / IOMatch ──▶ ghost log
                     │ every log segment = one enabled spec action
                     ▼
        per-node spec execution ──(run model: per-call + per-packet premises)──▶
                     ▼
        distributed spec execution ──▶ the spec's safety proof ──▶ safety properties
```

The ghost log is the core move: before a step's first effect, the proof fixes a
**permission** naming the spec action, its writes in order, and its messages; every recorded
write and message afterwards must be the next one the permission allows. Replay the log to
get the spec state (StateMatch); the messages the host actually sent/received are the ones in
the log (IOMatch). The logs of all nodes compose into one behavior of the distributed spec,
so the spec's safety proof — written once — applies to the real system.

## Phases (each ends in a check — do not advance past a failing check; commit at each phase end)

0. **Calibrate.** Install the pinned verifier version + matching toolchain; run the toy
   example and confirm its verified/error counts; read one finished case end to end and copy
   its shape (one-action-at-a-time → delta-rs style; two-endpoint → quinn style; interleaved
   actions → tickets). *Check:* the toy verifies with YOUR verifier binary.
1. **State the claim.** One sentence: which entry points, at which pinned revision, satisfy
   which properties, under which assumptions. Pin upstream (lock file + fetch script).
   *Check:* the sentence exists. **Ask the person** to confirm boundary + properties.
2. **Spec + safety proof.** Spec modules under a protocol namespace (reuse an existing
   protocol spec when one exists — Raft, TCP, QUIC, Percolator, Kademlia); prove the safety
   properties over the spec's behaviors; model-check first when a proof keeps failing (a
   counterexample is cheaper than a stuck proof). Write `spec.md`: every action's source and
   every place the spec differs from it. *Check:* spec verifies, zero `assume`/`admit`, the
   safety theorem stated over raw `init`/`next` with no hidden constraint. **Ask the person**
   to review the spec — a proof cannot check that the theorem is the one wanted.
3. **Port.** Copy the component in keeping file/function names; smallest changes that the
   verifier accepts, each ledgered; shims for out-of-component dependencies promising only
   what the real dependency gives; prove panic freedom, bounds, overflow as you go;
   differential tests port-vs-upstream on the same inputs. *Check:* port verifies with no
   ghost log yet; differential tests pass; every differing line ledgered.
4. **StateMatch.** Define the view from concrete state to spec state and the coupling
   `view(c) == replay(log)` plus representation invariants (compaction, snapshots, caches).
   Put the log behind a handle — a tracked ghost-state field inside a wrapper type so no
   code path can assign it. Write the field-mapping table. *Check:* the field lints accept;
   the constructor establishes the invariant.
5. **Record effects.** One entry point at a time down its call chain: build the permission
   (action label, post state, writes in order, messages) BEFORE the first record; prove it is
   one enabled spec action; record each write and message; close the segment. A shared helper
   states in its contract which writes it records and in what order; interleaved effects use
   tickets. *Check:* every public entry point requires and ensures the invariant and states
   how the log grew; the module verifies at default resource limits.
6. **The I/O boundary.** Every message leaving/entering the component routes through an
   interface whose precondition is "this message is recorded"; receipts recorded where bytes
   arrive; the two host-side records kept as history ghosts; IOMatch proven both directions
   inside the invariant; storage/restart bound (what is durable, which log prefix a restart
   may resume from). *Check:* the I/O boundary lint accepts; no send site bypasses an
   interface.
7. **Compose the top theorem.** Instantiate the run model and prove
   `theorem_exec_<case>`: any run of the nodes, under premises about single calls and single
   packets only, is a behavior of the distributed spec — so Phase 2's safety holds of it.
   List every premise in `host-contract.md` with who must establish it. *Check:* the top
   theorem verifies; its premises mention only the host and environment, never a fact about
   the protocol's own state.
8. **Evidence + handoff.** Negative controls (each MUST make verification fail): a send with
   no record; a record for a different message; a segment certified without what its action
   needs; `assert(false)` at the end of the top theorem. Script them. Verify the WHOLE crate,
   not only the case. Run local CI. Write `findings.md` (each with its upstream witness),
   `verification-summary.md`, and the case row in the tracking table. *Check:* whole crate
   zero errors; all negative controls rejected.

## When to stop and ask a person

- The component boundary or properties are unclear (Phase 1).
- The spec needs a change admitting more behavior or changing what is observed.
- A proof failure looks like a REAL upstream defect — report the witness before fixing.
- A premise would have to go on the host that the real host does not obviously satisfy.
- The same obligation failed after several different attempts — say what was tried.

Do NOT stop for ordinary proof work: missing lemmas, triggers, loop invariants, resource limits.

## The kill bar (pre-registered per pilot — any one fires ⇒ record NEGATIVE, demote in the same commit)

1. A negative control fails to fail — the proof is vacuous.
2. The top theorem needs `external_body`/`assume` on protocol logic (host/environment
   contracts are the only lawful trusted surface).
3. The port ledger exceeds ~15% of ported lines — the "changes no logic" law is not holding.
4. Closing an obligation requires admitting behavior the real system does not have —
   spec-gaming (the grammar-not-answers violation class).

Standing pilots carry the caps in their issues (riir-chain issue 195: one system, ≤ 42 h wall,
kill-or-NEGATIVE recorded in the verdict note of record).

## Final report shape (every pilot lands with this)

```
Case, upstream revision, proof-crate commit
Claim (one sentence)
Top theorem: name, file, premises
Spec: source, actions, properties, every change from its source
Port: lines kept verbatim / adapted, ledger rows
Trusted: each contract, what it promises, who provides it
Outside the scope: features and paths not covered
Findings: each with the failed obligation and the upstream witness
Verification: command, verifier version, verified/errors, exit code, wall time
Negative controls: how many, all rejected or not
Open obligations
```

## Fleet mapping (where this lane applies)

- **riir-chain** — catchup quorum runtime vs `QuorumDeterminism.lean`; the QuePaxa shadow
  decision loop (issue 195 is the recorded pilot unit).
- **riir-infer (riir-infer-dist)** — the plan-623 stage/handshake/resume/kill state machine;
  the measured wire laws become theorem premises + proven invariants.
- **riir-net (riir-ai) + mmorpg-remake lite-promote** — the drain-deadline and
  first-accept-wins/epoch-conflict laws, test-gated today.
- **The upgrade this lane is:** the fleet's `*_spec_match.rs` tests pair Rust against Lean
  specs on finite samples; a refinement proof covers ALL behaviors. Both stay — static Lean
  theorems + finite-sample pairs + (piloted) full-behavior proofs are three tiers, not rivals.

Provenance: procedure transcribed from reflex-prover/reflex `docs/ghost-log/agent-playbook.md`
@ `c7f6215aba402981b3d754dd486fe4e33db06de3` (MIT); method lineage IronFleet → AutoMan →
tla-rs → ReFlex; verdict + toolchain scope of record: riir-refine Research 541 (gate session
`d9b927a6-45bb-4b4d-84ac-4543355a18c6`); pilot unit: riir-chain issue 195.
