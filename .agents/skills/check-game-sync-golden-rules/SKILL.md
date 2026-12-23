---
name: check-game-sync-golden-rules
description: Audits the game-sync golden rules contract (riir-ai .docs/01_orientation/game_sync_golden_rules.md R1-R12 + the GAP table) against the landed code across the workspace, and audits every consumer of the game-sync wire lanes for protocol conformance — run when touching game-sync/combat/hero-lane/wire code, when a consumer adopts a wire lane, when a golden-rules question comes up, or quarterly as a hygiene gate.
---

# Game-Sync Golden Rules Check

The contract is [`game_sync_golden_rules.md`](../../riir-ai/.docs/01_orientation/game_sync_golden_rules.md)
(RATIFIED 2026-11-30) — every game-sync outcome lane (PvE monster blows, hero
blows, PvP claim pricing, loot, pet exchange, fishing, crafting, gacha,
settlement), not PvP alone. The doc is authoritative and wins on any conflict;
this skill is the audit that keeps landed code and every wire-lane consumer
honest against it.

`mmorpg-remake` is a workspace alias — resolve on-disk names with
`scripts/repo_alias.py` (katgpt-rs) before running its examples.

## What this owns

The twelve rules R1–R12 and the GAP table (GAP-A…G, GAP-B2, GAP-H) are the
contract; one line each:

| Rule | The law |
|---|---|
| R1 | The authority prices every outcome number — windows PREDICT through the public pure function (`SeededRolls`), the authority's answer replaces the prediction; the combat rule book never rolls |
| R2 | Outcome secrecy is scoped to rolls no window pairs with (the `AuthorityRollKey`) — keyed secrecy holds only on a boot that installed the key; an unarmed authority pricing for real REFUSES loud |
| R3 | No participant may know an outcome before committing the action — rolls are never pubkey- or signature-seeded (Ed25519 signatures are not a VRF) |
| R4 | A client-supplied hash is never a pricing input — the only allowed shape is a predicted-outcome hash as an abnormality signal; the committed nonce (R11) is the carve |
| R5 | Actions are tick-bound and replay-proof — session-key signature + seq, effective tick at receipt inside a bounded lag window, outside refused AND counted (Backdate) |
| R6 | Commit-reveal is the Glacial lane, never the hot path — `FairRng` is the model, never pulled onto 20 Hz |
| R7 | Adaptive validation is tiered and the core never skips — the skip seed is a SERVER SECRET (`ValidationSkipSeed`); substrate-complete, NOT armed by any boot today (the all-full incumbent) |
| R8 | Signals are raw, escalation is laddered, bans are quorum-decided — `CheatSignal` → `EscalationPolicy` ladders → `BanDecisionBridge` pillar quorum |
| R9 | The authority itself is auditable — BLAKE3(key) committed at boot, revealed at epoch end, rotated per epoch; a mismatch raises the integrity signal and refuses that epoch's pricing |
| R10 | Choke never lowers validation tier — sync degrades by dropping freshness, never by skipping checks |
| R11 | Neither party alone controls a grindable roll — the desk committed-nonce lane (commit → pin → reveal → receipt); the hero-blow lane takes the lighter server-nonce salt binding (1276 T-C) |
| R12 | The press-outcome lane — every client-sendable mutating frame is a classified commitment (`Press` or `Claim`), the answer carries applied tick + outcome, the reconciler counts it (issue 1370) |

The GAP table is the doc's own ledger of where code has not caught up — same
IDs in doc + issues + plan. This skill reads it as the contract's second half
and re-verifies each row's LANDED claims.

## The verdict discipline

Three verdicts per check, never pooled, never folded:

| Verdict | Meaning |
|---|---|
| **CONFORMS** | the check ran and the code matches the rule |
| **DRIFT** | the check ran and found a violation — file it (see Filing) |
| **BLIND** | the check could not run (sibling absent, feature not compiled, fixture missing) — never reads as CONFORMS |

Every run prints a **coverage ledger** — one row per R rule, one per GAP row,
one per consumer surface. A rule or surface absent from the ledger is UNSEEN,
never clean. A green run carrying BLIND rows is a PARTIAL verdict, reported
as one.

## The checks

| # | Check | Rules | What proves it |
|---|---|---|---|
| a | Keyed-roll seams | R2 R4 / GAP-E | every production caller of a desk/roll seed passes a keyed roll — guard layer 63 is the standing watch; re-grep the `KeyedRoll`/`KeyedSeed` seams for new caller-seed sites (a production caller on a raw seed is DRIFT; the six dormant books stay OFFLINE until the seam lands with their first caller) |
| b | Unarmed-boot refusal | R2 | the keyed pricing refusal posture (`fdaa990e2` + `ad18775f`) — an unarmed-connected authority refuses keyed pricing; a rig declares itself with the unarmed override; every unarmed boot prints the loud named-posture warning |
| c | Press-outcome lane | R12 (issue 1370) | every client-sendable mutating frame in riir-game-sdk `sender_gate` classifies `Commitment::Press` (HCMD v8 pred) or `Commitment::Claim` (combat_claim BLAKE3) — never `None` without a documented honest reason; HCMD v8 carries pred; HCAK v8 carries applied_tick + outcome; the reconciler counts outcome_matched/mismatch/unproven; the watch's drive is sigmoid over the rate (no fixed-count judgement) |
| d | Lag gate | R5 | presses outside the lag window refused AND counted (the live `Backdate` ladder) — PROMOTE-ONLY under `RIIR_INTENT_LAG_GATE=1`, `CORRECTION_BACKDATE=5` (`14f4a0cae`) |
| e | Replay | R5 | seq reuse refused (`ReplayWindow`) — every action carries a sequence number, no replay |
| f | Digest law | R4 | the state digest is state-only — never a pricing input, never the roll outcome; grep every `outcome_digest` call site for a pricing-side reader |
| g | Consumer conformance | R1 R12 | every `IntentOutbox` drain site calls the press-lane flush; every HSTA drain goes through `read_own_row`/reconciler (no private hero-state paths); every consumer that freezes HCMD builds pred from its OWN executor row, never the HSTA echo |
| h | The retired watch stays retired | R4 | no code resurrects a roll-outcome prediction hash — the hero-blow predicted-hash watch retired with the 1276 T-C nonce binding (the crit-rate abnormality signal is the KEPT secondary watch, report-only) |

## How to run

```bash
# substrate lanes (from /Users/kat/git/riir-ai) — hero wire, press lane, outcome counts
CARGO_TARGET_DIR=/tmp/gsr-audit cargo test -p riir-games-mmorpg hero_wire
CARGO_TARGET_DIR=/tmp/gsr-audit cargo test -p riir-games-mmorpg hero_press_lane
CARGO_TARGET_DIR=/tmp/gsr-audit cargo test -p riir-games-mmorpg --lib outcome

# the sender-gate bypass test (from /Users/kat/git/riir-game-sdk) — a frame must never send unclassified
CARGO_TARGET_DIR=/tmp/gsr-audit cargo test -p riir-games-cluster sender_gate

# greps — scope to src trees, never target/
grep -rn 'KeyedRoll\|KeyedSeed' /Users/kat/git/riir-ai/crates/*/src --include='*.rs'
grep -rn 'IntentOutbox' /Users/kat/git/riir-ai/crates/*/src /Users/kat/git/riir-game-sdk/crates/*/src /Users/kat/git/seal-remake/crates/*/src --include='*.rs'
grep -rn 'outcome_digest' /Users/kat/git/riir-ai/crates/*/src --include='*.rs'

# claim-lease freshness for the R12 lane itself (from /Users/kat/git/riir-ai)
py /Users/kat/git/katgpt-rs/scripts/claim_lease_check.py --item 1370
```

Read exits UNPIPED (the boundary-guard lesson applies). A red lane names the
check and the rule it reds.

## Consumer surfaces to sweep

| Surface | Repo | Conformance means |
|---|---|---|
| `peer_boot` rig peers | riir-ai | rig peers drain through the same press-lane flush; the rig declares its unarmed posture per R2 (never prices silently predictable rolls) |
| `hero_lane` (window) | seal-remake seal-view | hero presses go out classified (HCMD v8 pred built from the local executor row); outcomes consumed via `read_own_row`/reconciler — no private hero-state read |
| `bot_host` | seal-remake seal-view | bot presses and strikes classify through the same sender gate — a bot frame never bypasses it; friendly claims refused |
| `quest_sim` | seal-remake seal-view | local-only boots carry the claim slot DISARMED and say so; connected boots route claims through the gate |
| `presence` | seal-remake seal-view | AVTD presence frames are non-mutating — no commitment needed and none smuggled; no outcome state rides presence |
| `bot_shopper` | seal-remake seal-view | buy/use presses ride the runtime use path (`use_from_bag`) classified like a player press — never a private heal |
| `party_panel` | seal-remake seal-view | party ops ride `party_ops` under `run` — no private roll path beside the lane |
| seal-tactics | (issue 011 T3, future consumer) | when it adopts a wire lane it inherits the same gate — check conformance AT adoption, not after |
| game-core desk lanes | mmorpg-remake | every wired book's `KeyedRoll` seam landed in the commit that first wired a production caller; dormant books OFFLINE |

## Filing

A DRIFT verdict files an issue in the OWNING repo (riir-ai for substrate
lanes, the consumer repo for its surface), following the doc's gap-table
discipline — the same ID in the doc, the issue, and the plan. The gap-table
row lands in the SAME commit as the fix (issue closes → row removed together,
the boundary-guard shape). A fix without its row, or a row without an open
issue, is contract rot — report it as DRIFT on the contract itself.

## Standing triggers

- Before merging any lane touching `hero_wire` / `hero_press_lane` / combat
  claims / `sender_gate`.
- When a new consumer arms a wire lane (the consumer-surface row is added in
  the same commit).
- Quarterly as a hygiene gate — re-run the coverage ledger end to end.

**The doc is the authority** — `riir-ai/.docs/01_orientation/game_sync_golden_rules.md`
wins on any conflict with this skill.
