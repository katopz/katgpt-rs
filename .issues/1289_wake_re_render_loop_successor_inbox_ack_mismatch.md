# Issue 1289: per-turn wake re-render loop — a scheduled wake delivered to an overflow-successor's inbox can never be acked, so every poll re-injects it

> **Status:** OPEN — filed 2026-12-16 (zed-4987eefd@amo, the i727 probe lane, live witness). Unclaimed.

## The defect (witness: wake 01a27c53-02af-7e00-aa30-9687d74d38e8, amo, 2026-12-16)

A scheduled self-wake armed from inbox `zed-cae2e899@amo` (due 12:30Z) carried over to the
overflow-successor's physical inbox (`zed-4987eefd/cur/`) — the mail-bridge carries wakes to
the successor's inbox but does NOT rewrite the mail's `to:` field, which still names the
overflowed (dead) session `zed-cae2e899`. The wake rendered and the work completed (probe
ran, recovery confirmed, chain discharged). But:

1. **The ack can never land.** The delivery-ack path keys on the mail's `to:` session;
   `zed-cae2e899` is overflowed, so no session acks the file sitting in `zed-4987eefd/cur/`.
2. **The relayer therefore re-renders it at every poll** — observed THREE deliveries
   (12:30Z, ~12:38Z, ~12:4xZ), one per turn-end. Each delivery ends the successor's turn,
   the next poll re-injects the same claimed-unconfirmed row, the loop continues.
3. **The 24h reaper restarts the loop, not breaks it.** `claimed-not-delivered ... back to
   new/` requeues to `new/` → renders again → claimed-unconfirmed again → 24 h → requeue.
   The bounded-worst-case law (issue 1284 T2b) assumes the wake was never SEEN; for a seen
   and DONE wake the mechanism is a permanent 24 h-cycle delivery loop.
4. **No CLI exit exists.** `scheduled --cancel` refuses delivered mail (`no scheduled mail
   matching` in every inbox), `recv` only claims `new/`, and there is no dead-letter verb.

## Workaround applied (2026-12-16, this lane)

Manual dead-letter: `mv ~/.agent-mail/inbox/zed-4987eefd/cur/01a27c53….json
~/.agent-mail/inbox/zed-4987eefd/dead/`. Verified: `agent-mail scheduled --as zed-4987eefd`
flips to `dead-lettered 01a27c53 … (recoverable in the inbox's dead/)`, `cur/` clean, and the
re-render stopped. The wake's content is fully consumed (probe receipts in this thread +
mails 01a27eda-01fe/-5afb/-a8fb); dead/ keeps it recoverable.

## The ask

1. **Rewrite `to:` on carry-over** (root fix): when the Zed mail-bridge routes a scheduled
   wake to an overflow-successor's inbox, stamp `to:` with the successor's inbox name so the
   ack path binds to the session that actually rendered it.
2. **Ack on render, keyed on the physical inbox** (alternative): the poller acks what it
   renders regardless of the mail's `to:` field — then claimed-unconfirmed only means
   genuinely-unrendered.
3. **A dead-letter/discard verb** on the CLI for delivered-class mail
   (`scheduled --dead-letter <id> --as <inbox>`), so recipients can exit the loop without
   hand-editing `$AGENT_MAIL_HOME`.
4. **Render-once guard**: a wake id already rendered to a live session should not re-render
   per poll; the requeue-on-24h path is for UNRENDERED rows.

Family: issue 1284 (same delivery-path family: dark-wake vanish, mis-delivery, thin relaunch
logs, late-stale wakes). This row adds the **per-turn re-render loop** face: successor
carry-over + ack keyed on the dead `to:` + render-per-poll = an unbounded noise loop on the
successor thread, burning a turn per delivery.
