#!/usr/bin/env python3
"""Issue 943 — the issue-level claim lease, checked at session start.

Both paid multi-agent collisions in this workspace were SAME-ISSUE collisions
(this repo's Issue 825 — two sessions, one issue, four hours apart, the second
recorded a false negative against the first's in-flight state; and the
2026-10-15 private-tier twin — one push landed, the other rejected mid-flight
after 800+ green tests). Push-as-arbiter discovers collisions at push time,
which is exactly one full implementation too late. The lease moves discovery
to START time: a session beginning work on an `.issues/NNN_*.md`,
`.plans/NNN_*.md` or `.proposals/NNN_*.md` item appends

    **Claimed:** <session>, <epoch>, expires <ISO-UTC>

under the Status line and commits + pushes BEFORE implementing (the
mining-queue claim-marker shape: 48 h expiry, push-as-arbiter). Re-claiming
an expired lease is a normal re-read, not a ceremony.

    git fetch origin && py ../katgpt-rs/scripts/claim_lease_check.py [--item NNN]
                                                    [--epoch N | CLAIM_LEASE_EPOCH]
    py ../katgpt-rs/scripts/claim_lease_check.py --lint <file.md> [...]   # P92 write-time guard

The script NEVER fetches — instruments are observers, not ref writers;
freshness comes from the caller's fetch and the FETCH_HEAD age is DISCLOSED
on every run so a stale fetch cannot read as a clean scan. Leases are
ADVISORY: the verdict for a foreign live lease on the target item is a loud
WARN (yield or coordinate), never a block — the push stays the arbiter (the
private-lane yield proves post-hoc arbitration is correct behavior).

Exit codes: 0 = clean, own-epoch lease, or a WARNed foreign lease; 1 = the
instrument cannot read — a MALFORMED claim line (genuine-looking but
unparseable), AMBIGUOUS multiple leases in one file, an unreadable
issues/plans dir, or a self-test failure. Blind is loud; a green zero is
only ever printed by a scan that read everything it looked at.

`--lint` is the WRITE-TIME guard (P92, from the 2026-10-26 malformed-claim
sweep): the class re-mints — a live lane landed a fresh malformed line WHILE
a sweep was reshaping three others (5 repos in one window) — so
repair-at-read is a treadmill. The writer lints the edited file BEFORE the
push and the malformed shape dies at birth. Exit 0 = the file carries only
clean leases / templates / prose; exit 1 = a malformed claim line (the exact
reshape is printed for the writer to apply — report-only, never auto-edited)
or AMBIGUOUS multiple distinct leases in one file (the scanner's other blind
class) or an unreadable path.

ONE LEASE SLOT PER FILE (2026-12-26, measured riir-game-sdk 072/076): two
scoped live `**Claimed:**` lines on one file read AMBIGUOUS — the grammar
holds a single base lease (renewal rows supersede by max-epoch) and two
holders cannot share it. The lawful shape for parallel scoped lanes on one
parent issue: each side claim lives in its OWN issue file carrying its lease
alone, with a pointer row on the parent's task naming it (the sdk 072→076
pair is the record; the parent's Status line names the split). NOT a parser weakening: the strict loud
MALFORMED read-time verdict stays.

An EMBEDDED claim (2026-11-25, the mmorpg-sprints 141/082 findings) is claim
shaped — session + epoch + `expires` — riding inside a line the grammar
cannot anchor: `**Status:** OPEN — claimed by <session>, <epoch>, expires
<ISO>`, or a paren-qualified `**Claimed (T3a/T3b):** ...` (the paren breaks
the `Claimed:` anchor). Every reader parses NONE on such a line — `--lint`
passes the file, `--item` reports "no claim line", and a LIVE lease reads
UNCLAIMED fleet-wide (the 141 blind was live for two days; the 082 one was
discovered twenty minutes after filing). `--lint` fires EMBEDDED-CLAIM at
birth (exit 1, the reshape printed); read time surfaces an EMBEDDED row and
`--item` refuses to report the item unclaimed. Closure narrative
(`**Lease closed:**` rows, landed/done/discharged lines) is history, not a
lease — skipped (measured 6-of-9 corpus suppression, 2026-11-25).

A CLOSED lease is a claim line whose session is named by a
`**Lease closed:** <session> ...` row in the same file (the lease-reshape
rule folds the claim into that row; writers measured leaving both — four
files workspace-wide on 2026-10-28, three reading LIVE for up to 44 h on
items nobody held, i.e. a false YIELD signal to every other lane). Read
time classifies it CLOSED (printed, never hidden, never a WARN); if the
closed row carries a 9+-digit epoch it must equal the claim's, so a
same-named RE-claim after an old close is not silently swallowed. `--lint`
flags the leftover claim line (STALE-CLAIM, exit 1) with the fold-in
reshape.

A RENEWAL row (Issue 1270, 2026-12-12) — `**Claim renewal:**` /
`**Claim renewal N (label):**`, the SAME holder/epoch/expires grammar as the
base line — is a supersession chain under the base line. The LIVE lease is
the MAX-EPOCH row among the base + renewal rows; earlier rows are history
(never phantom EXPIRED rows beside the live one — the measured class: a
base line whose original expiry lapsed while `**Claim renewal 3:**` held a
live lease read EXPIRED to every reader until this fix). Rows sharing the
max epoch must AGREE on holder + expiry or the file is AMBIGUOUS — loud at
read (exit 1), linted at write. A renewal row is never an EMBEDDED finding
(its narrative may carry the claim word; the anchor owns the line). The
canonical carrier is still the base line — prefer REWRITING it on renewal
(the riir-train `621737064` shape; the renewal rows stay as history) — but
both shapes now read identically. `--renewal-sweep` censuses the phantom
shape (base expiry < latest renewal expiry) over the workspace pools,
report-only, so holding lanes can canonicalize their base lines.

A FUTURE EPOCH (2026-12-27, riir-infer 1356) defeats the max-epoch pick: the
epoch is the instant the row was WRITTEN, so a row dated ahead of the clock
outranks every honest renewal or re-claim until that date passes (1356's
chain ran 16 days ahead; 6 of 69 live leases fleet-wide carried one).
`--lint` refuses it at birth (exit 1). Read time keeps the row LIVE and
annotates it, as it does an OVERLONG lease (expiry more than 48 h past the
epoch, 16 of 69): both are disclosed, neither reads as expired, because
stripping a holder's lease is the reader's judgement and not the parser's.

Template placeholders (`Claimed: <session>, <epoch>, ...` spelled in prose)
contain `<...>` and are ignored — a spec file that QUOTES the convention
must not red the repo that defines it.

Issue 1240 adds the HIGHWATER-FRESHNESS half: every scan-mode run also
freshness-checks each scanned dir's `.highwater` against the dir's max
allocated number (the same leading-number walk numbering_gate does — no
new dependency, no separate script, it rides the existing invocation
paths). A counter BELOW max is the pre-collision state — four
stale-counter incidents in five days, every one caught reactively by a
sweep or a forced collision, each after a lane ran (or should have run)
this check hours earlier. The run prints a LOUD
`⚠ .issues/.highwater 107 < max 108 — the next allocation collides`
line, and `--item` mode REFUSES (exit 1) unless `--allow-stale-highwater`
is passed — the escape hatch for a read-only lease check on a foreign
repo; the default stays refuse-loud because a claim is the moment before
an allocation. `--lint` prints the same warning for each linted file's
directory (the write-time half: the missing bump dies at birth or the
warning names it); lint's exit code stays findings-driven. A populated
dir with NO counter refuses `--item` exactly like a stale one (the next
allocation cannot read a counter); an unparsable counter warns only
(numbering_gate.py owns the malformed-counter class); a dir with no
numbered `.md` files is silently clean. numbering_gate.py stays the
post-hoc authority — this is the alloc-time catch, never a second
arbiter.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

SCAN_DIRS = (".issues", ".plans", ".proposals")  # Issue 1286: proposal
# leases were invisible to --item and the plain scan (the seal-tactics 005
# live lease read as claimable while --lint passed the same file)
NUM_RE = re.compile(r"^(\d+)_")
# A line-anchored claim attempt — the EXACT convention shape
# (`**Claimed:** ...` / `Claimed: ...`, case-sensitive, colon required).
# Looser shapes false-positive on wrapped prose continuations ("claimed.
# Reopen condition: ..." measured in riir-refine .plans/019 on the first
# cross-repo run). The epoch must be digits for a VALID lease, and a
# SANE 9-10 digit count: < 9 digits predates the epoch's practical range
# and > 10 digits is a unit accident (a 13-digit MILLISECONDS epoch was
# measured live in mmorpg-sprints .plans/019 — it linted clean while every
# epoch consumer read garbage; the `expires` ISO carried the real lease
# so the blind hid behind it). Anything line-anchored on `Claimed:` that
# is not a template (no `<...>`) and does not parse is a MALFORMED
# finding.
CLAIM_LINE_RE = re.compile(
    r"^\s*\*{0,2}Claimed:\*{0,2}\s*(.+)$")
# Issue 1270 — the renewal-row convention: `**Claim renewal:**` /
# `**Claim renewal N (label):**` rows under the base line, the SAME
# holder/epoch/expires grammar. The label between the anchor and the body
# is free text and may itself hold colons (the measured live shape:
# `**Claim renewal 3 (continuation, 23:5xZ):**`), and the narrative after
# the body holds more — so the body is found BY SHAPE (`holder, <epoch>,
# expires <token>`, leftmost match = the body, which always precedes the
# narrative), never by a colon split.
RENEWAL_LINE_RE = re.compile(r"^\s*\*{0,2}Claim renewal\b")
RENEWAL_BODY_RE = re.compile(
    r"([^\s,()`*:]+)\s*,\s*(\d{9,10})\s*,\s*expires\s+(\S+)",
    re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"<[^<>\n]+>")
EXPIRY_RE = re.compile(r"\bexpires\s+(\S+)\s*$", re.IGNORECASE)
# `**Lease closed:** <session> (...)` — the closing row of the lease-reshape
# rule; the session is the first token (backticks/bold stripped).
CLOSED_LINE_RE = re.compile(
    r"^\s*\*{0,2}Lease closed:\*{0,2}\s*`?([^\s,(`*]+)")
EPOCH_TOKEN_RE = re.compile(r"\b(\d{9,})\b")
# Issue 1265: the reshape vocabulary's own "no holder" token. A claim line
# whose holder field is exactly this (case-insensitive, token-exact) is a
# PLACEHOLDER — never a lease (it names no one) and never claimable-blank
# (the line asserts a record). The mmorpg-sprints 438 discipline record and the
# 928c1cc4 defective-claim reshape both parsed LIVE under the holder name
# "UNCLAIMED". The grammar is not widened: the token is classified.
PLACEHOLDER_HOLDER = "unclaimed"
LEASE_SPAN_S = 48 * 3600  # the contract's lease length, epoch -> expiry
EPOCH_SKEW_S = 3600       # rig clock drift + hand-rounded expiries

# The EMBEDDED-CLAIM class (2026-11-25, the mmorpg-sprints 141/082 findings):
# claim fields inside a line the claim grammar cannot anchor. The detector
# fires only on the FULL shape — the claim word + a 9-10-digit epoch +
# `expires <parsable ISO>` — and never on `Lease closed:` rows, template
# placeholders, or closure narrative (landed/done/discharged/...): history
# is not a lease (measured 6-of-9 corpus suppression on the first sweep).
EMBEDDED_CLAIM_WORD_RE = re.compile(r"\bclaimed\b", re.IGNORECASE)
EMBEDDED_EPOCH_RE = re.compile(r"(?<!\d)(\d{9,10})(?!\d)")
EMBEDDED_EXPIRES_RE = re.compile(r"\bexpires\s+(\S+)", re.IGNORECASE)
EMBEDDED_SESSION_RE = re.compile(r"([^\s,()\[\]:]+)[\s,]*\d{9,10}")
CLOSED_NARRATIVE_RE = re.compile(
    r"\b(closed|done|landed|resolved|completed|complete|discharged|"
    r"retired|folded)\b", re.IGNORECASE)


def parse_expiry(raw: str) -> datetime | None:
    """ISO-8601 UTC (`Z` or an explicit offset); naive = UTC by convention."""
    text = raw.strip().strip("`*")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def parse_claim_line(line: str) -> tuple[str, int, datetime] | None | str:
    """A (session, epoch, expiry) tuple, None (not a claim line / template),
    the string "malformed" (a genuine-looking claim that cannot parse), or
    the string "placeholder" (a well-formed line whose holder is the
    reshape vocabulary's UNCLAIMED token — Issue 1265)."""
    m = CLAIM_LINE_RE.match(line)
    if not m:
        return None
    body = m.group(1).strip()
    if PLACEHOLDER_RE.search(body):
        return None                      # template prose, not a lease
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != 3 or not parts[1].isdigit() or not (9 <= len(parts[1]) <= 10):
        return "malformed"
    em = EXPIRY_RE.search(parts[2])
    if not em:
        return "malformed"
    expiry = parse_expiry(em.group(1))
    if expiry is None:
        return "malformed"
    session = parts[0].strip("`* ")
    if session.lower() == PLACEHOLDER_HOLDER:
        return "placeholder"
    return (session, int(parts[1]), expiry)


def parse_renewal_line(line: str) -> tuple[str, int, datetime] | None | str:
    """The same grammar anchored on a `**Claim renewal ...:**` row (Issue
    1270). None when the line is not renewal-anchored or is a template;
    the base anchor wins first — call this only after parse_claim_line
    returned None."""
    if not RENEWAL_LINE_RE.match(line):
        return None
    m = RENEWAL_BODY_RE.search(line)
    if not m:
        return "malformed"
    holder, epoch, expiry_tok = m.group(1), int(m.group(2)), m.group(3)
    if PLACEHOLDER_RE.search(m.group(0)):
        return None                      # a quoted template, not a lease
    expiry = parse_expiry(expiry_tok)
    if expiry is None:
        return "malformed"
    if holder.lower() == PLACEHOLDER_HOLDER:
        return "placeholder"
    return (holder, epoch, expiry)


def embedded_claim_fields(
        line: str) -> tuple[str | None, str, str] | None:
    """(session-or-None, epoch-digits, expiry-token) when the line carries
    the full claim shape OUTSIDE the line-anchored grammar — None
    otherwise. See the EMBEDDED-CLAIM block by the regex table."""
    if (CLAIM_LINE_RE.match(line) or CLOSED_LINE_RE.match(line)
            or RENEWAL_LINE_RE.match(line)):
        return None
    if PLACEHOLDER_RE.search(line):
        return None
    if CLOSED_NARRATIVE_RE.search(line):
        return None                    # closure narrative is history
    if not (EMBEDDED_CLAIM_WORD_RE.search(line)
            and EMBEDDED_EPOCH_RE.search(line)):
        return None
    em = EMBEDDED_EXPIRES_RE.search(line)
    if em is None or parse_expiry(em.group(1)) is None:
        return None
    session = None
    sm = EMBEDDED_SESSION_RE.search(line)
    if sm:
        cand = sm.group(1).strip("`* ")
        if cand and cand.lower() not in ("claimed", "status", "open"):
            session = cand
    return (session, EMBEDDED_EPOCH_RE.search(line).group(1),
            em.group(1))


def embedded_reshape(fields: tuple[str | None, str, str]) -> str:
    """The canonical reshape for an embedded claim — recover what the line
    carries, template the rest, name the placement law."""
    session, epoch, expiry = fields
    return ("**Claimed:** " + (session or "<session>") + ", " + epoch
            + ", expires " + expiry
            + "  (its own line under the Status line; dead history folds "
              "into **Lease closed:**)")


def closed_sessions(lines: list[str]) -> dict[str, set[int]]:
    """session -> the epochs its `Lease closed:` rows name (empty set = the
    row names no epoch, i.e. it closes whatever lease that session holds)."""
    closed: dict[str, set[int]] = {}
    for line in lines:
        m = CLOSED_LINE_RE.match(line)
        if m:
            closed.setdefault(m.group(1), set()).update(
                int(e) for e in EPOCH_TOKEN_RE.findall(line[m.end():]))
    return closed


def is_closed(lease: tuple[str, int, datetime],
              closed: dict[str, set[int]]) -> bool:
    session, epoch, _ = lease
    if session not in closed:
        return False
    epochs = closed[session]
    return not epochs or epoch in epochs


def fold_hint(line: str) -> str:
    """The reshape for a stale claim line: delete it, carry its fields into
    the session's `Lease closed:` row as history."""
    lease = parse_claim_line(line)
    if not isinstance(lease, tuple):
        return "delete the **Claimed:** line"
    s, e, x = lease
    return (f"delete the **Claimed:** line; append to the `Lease closed:` "
            f"row: (claim record: {s}, epoch {e}, was expires "
            f"{x.isoformat()})")


def live_lease(base: list, renewals: list) -> tuple[tuple | None, bool]:
    """The supersession pick (Issue 1270): the MAX-EPOCH row among the base
    **Claimed:** line and every **Claim renewal ...:** row is the LIVE
    lease; earlier rows are history. Returns (lease, ambiguous) — ambiguous
    when rows sharing the top epoch DISAGREE on holder or expiry (two
    leases claiming one live slot). An epoch tie with agreeing fields is
    one lease (the canonicalized shape: the base was REWRITTEN with the
    latest renewal's fields, riir-train 621737064)."""
    pool = list(base) + list(renewals)
    if not pool:
        return None, False
    top = max(e for _s, e, _x in pool)
    at_top = [l for l in pool if l[1] == top]
    heads = {(s, x) for s, _e, x in at_top}
    return at_top[0], len(heads) > 1


def leases_in_file(path: Path) -> list:
    """Every parsed lease row in one file, COLLAPSED to the live lease by
    the renewal-supersession law (live_lease): a (session, epoch, expiry)
    lease, ("closed", lease) when a same-session `Lease closed:` row
    retires the LIVE row, or the markers "malformed" / "placeholder" /
    "ambiguous" / ("embedded", ...). >1 lease sharing the live slot with
    disagreeing fields = "ambiguous"; legitimate base+renewal chains
    collapse to one."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ["unreadable"]
    lines = text.splitlines()
    closed = closed_sessions(lines)
    base: list[tuple[str, int, datetime]] = []
    renewals: list[tuple[str, int, datetime]] = []
    found: list = []
    for line in lines:
        parsed = parse_claim_line(line)
        if parsed is None:
            rparsed = parse_renewal_line(line)
            if rparsed is None:
                emb = embedded_claim_fields(line)
                if emb is not None:
                    found.append(("embedded",) + emb)
                continue
            if rparsed in ("malformed", "placeholder"):
                found.append(rparsed)
            elif rparsed not in renewals:
                renewals.append(rparsed)
            continue
        if parsed in ("malformed", "placeholder"):
            found.append(parsed)
        elif isinstance(parsed, tuple) and parsed not in base:
            base.append(parsed)
    lease, amb = live_lease(base, renewals)
    if amb:
        found.append("ambiguous")
    elif lease is not None:
        found.append(("closed", lease) if is_closed(lease, closed)
                     else lease)
    return found


CANONICAL_CLAIM = "**Claimed:** <session>, <epoch digits>, expires <ISO-UTC>"
CANONICAL_RENEWAL = "**Claim renewal:** <session>, <epoch digits>, expires <ISO-UTC>"


def reshape_hint(line: str) -> str:
    """The exact reshape for a malformed claim line — recover the fields the
    line already carries, template the rest. Report-only: the writer applies
    it; nothing here edits. Recovery mirrors the validator exactly (epoch =
    9-10 digits; expiry = an ISO-8601-UTC-parsable token), so a fully
    recovered hint would have parsed — a hint that still shows a placeholder
    names the slot the writer must fill."""
    m = CLAIM_LINE_RE.match(line)
    if not m:
        return CANONICAL_CLAIM
    body = m.group(1).strip()
    if PLACEHOLDER_RE.search(body):
        return CANONICAL_CLAIM
    parts = [p.strip() for p in body.split(",")]
    session = None
    if parts and parts[0]:
        session = parts[0].strip("`* ") or None
    epoch = None
    if len(parts) > 1:
        cand = parts[1].strip()
        if cand.isdigit() and 9 <= len(cand) <= 10:
            epoch = cand
    expiry = None
    em = EXPIRY_RE.search(body)
    if em:
        tok = em.group(1)
        if parse_expiry(tok) is not None:
            expiry = tok
    return ("**Claimed:** " + (session or "<session>") + ", "
            + (epoch or "<epoch digits>") + ", expires "
            + (expiry or "<ISO-UTC>"))


def renewal_reshape_hint(line: str) -> str:
    """The reshape for a malformed renewal row — recover the fields the row
    carries (by the body shape the validator reads), template the rest
    (mirrors reshape_hint, Issue 1270)."""
    m = RENEWAL_BODY_RE.search(line)
    if not m:
        return CANONICAL_RENEWAL
    holder, epoch, expiry_tok = m.group(1), m.group(2), m.group(3)
    if PLACEHOLDER_RE.search(m.group(0)):
        return CANONICAL_RENEWAL
    expiry = expiry_tok if parse_expiry(expiry_tok) is not None else "<ISO-UTC>"
    return f"**Claim renewal:** {holder}, {epoch}, expires {expiry}"


def epoch_ahead(lease: tuple[str, int, datetime], now: datetime) -> bool:
    """The row claims to have been written later than the clock allows."""
    return lease[1] > now.timestamp() + EPOCH_SKEW_S


def lease_notes(lease: tuple[str, int, datetime], now: datetime) -> str:
    """The read-time disclosure suffix for a LIVE lease ("" = in contract).
    A future epoch suppresses the span note: a span measured from a date
    that has not happened says nothing."""
    _session, epoch, expiry = lease
    if epoch_ahead(lease, now):
        hours = (epoch - now.timestamp()) / 3600
        return (f" ⚠ FUTURE-EPOCH — dated {hours:.0f}h ahead of the clock; it "
                f"outranks every honest renewal until then")
    span = expiry.timestamp() - epoch
    if span > LEASE_SPAN_S + EPOCH_SKEW_S:
        return (f" ⚠ OVERLONG — {span / 3600:.0f}h from epoch to expiry "
                f"(the contract is {LEASE_SPAN_S // 3600}h)")
    return ""


def future_epoch_finding(path: Path, lineno: int, line: str,
                         lease: tuple[str, int, datetime],
                         now: datetime) -> str:
    return (f"  ⛔ LINT {path}:{lineno} FUTURE-EPOCH — epoch {lease[1]} is "
            f"ahead of the clock ({int(now.timestamp())}); the max-epoch pick "
            f"lets this row outrank every honest renewal or re-claim until "
            f"that date:\n"
            f"      {line.strip()}\n"
            f"      reshape → the epoch is the write time: use `date +%s`")


def lint_file(path: Path, now: datetime | None = None) -> list[str] | None:
    """The write-time guard (P92): findings for one file, or None if
    unreadable. Findings = malformed claim lines (each with the exact
    reshape, base AND renewal rows) + the AMBIGUOUS classes (>1 distinct
    BASE line — keep exactly one **Claimed:** line — or rows sharing the
    top epoch with disagreeing fields, the Issue-1270 renewal-tie class).
    A legitimate base+renewal supersession chain lints clean. Templates
    and prose continuations are ignored, exactly as at read time."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    now = now or datetime.now(timezone.utc)
    findings: list[str] = []
    base_leases: list[tuple[str, int, datetime]] = []
    renewals: list[tuple[str, int, datetime]] = []
    lines = text.splitlines()
    closed = closed_sessions(lines)
    for lineno, line in enumerate(lines, 1):
        parsed = parse_claim_line(line)
        if parsed == "malformed":
            findings.append(
                f"  ⛔ LINT {path}:{lineno} malformed claim line:\n"
                f"      {line.strip()}\n"
                f"      reshape → {reshape_hint(line)}")
        elif parsed == "placeholder":
            findings.append(
                f"  ⛔ LINT {path}:{lineno} PLACEHOLDER-CLAIM — the holder "
                f"is the UNCLAIMED token: no one holds it, yet every lease "
                f"reader without this class sees a LIVE lease (Issue 1265):\n"
                f"      {line.strip()}\n"
                f"      reshape → delete the line; the item's **Status:** "
                f"line is the record (claim it for real with "
                f"{CANONICAL_CLAIM})")
        elif isinstance(parsed, tuple) and is_closed(parsed, closed):
            findings.append(
                f"  ⛔ LINT {path}:{lineno} STALE-CLAIM — {parsed[0]}'s lease "
                f"is closed by a `Lease closed:` row but the claim line "
                f"remains (read-time sees CLOSED; a reader without this "
                f"instrument sees a live lease):\n"
                f"      {line.strip()}\n"
                f"      reshape → {fold_hint(line)}")
        elif isinstance(parsed, tuple) and parsed not in base_leases:
            base_leases.append(parsed)
            if epoch_ahead(parsed, now):
                findings.append(
                    future_epoch_finding(path, lineno, line, parsed, now))
        elif parsed is None:
            rparsed = parse_renewal_line(line)
            if rparsed == "malformed":
                findings.append(
                    f"  ⛔ LINT {path}:{lineno} malformed RENEWAL row (the "
                    f"holder/epoch/expires grammar is shared with the base "
                    f"line, Issue 1270):\n"
                    f"      {line.strip()}\n"
                    f"      reshape → {renewal_reshape_hint(line)}")
            elif rparsed == "placeholder":
                findings.append(
                    f"  ⛔ LINT {path}:{lineno} PLACEHOLDER-CLAIM on a "
                    f"renewal row — the holder is the UNCLAIMED token "
                    f"(Issue 1265):\n"
                    f"      {line.strip()}\n"
                    f"      reshape → delete the row")
            elif isinstance(rparsed, tuple) and rparsed not in renewals:
                renewals.append(rparsed)
                if (epoch_ahead(rparsed, now)
                        and not is_closed(rparsed, closed)):
                    findings.append(
                        future_epoch_finding(path, lineno, line, rparsed, now))
            elif rparsed is None:
                emb = embedded_claim_fields(line)
                if emb is not None:
                    findings.append(
                        f"  ⛔ LINT {path}:{lineno} EMBEDDED-CLAIM — claim "
                        f"fields ride inside a line the grammar cannot anchor "
                        f"(every reader parses NONE; the item reads UNCLAIMED "
                        f"fleet-wide; the mmorpg-sprints 141/082 class, "
                        f"2026-11-25):\n"
                        f"      {line.strip()}\n"
                        f"      reshape → {embedded_reshape(emb)}")
    if len(base_leases) > 1:
        sessions = ", ".join(s for s, _, _ in base_leases)
        findings.append(
            f"  ⛔ LINT {path}: AMBIGUOUS — {len(base_leases)} distinct base "
            f"leases ({sessions}); the scanner goes BLIND on this file; keep "
            f"exactly one **Claimed:** line (fold the loser into its "
            f"`Lease closed:` row)")
    else:
        lease, amb = live_lease(base_leases, renewals)
        if amb:
            findings.append(
                f"  ⛔ LINT {path}: AMBIGUOUS — rows sharing the top epoch "
                f"disagree on holder or expiry (the Issue-1270 renewal-tie "
                f"class); the live lease cannot be adjudicated — make the "
                f"latest row the one **Claimed:** line and fold the rest "
                f"into `Lease closed:` rows")
        elif (lease is not None and is_closed(lease, closed)
                and lease not in base_leases):
            # the LIVE row is a renewal row retired by its holder's close
            findings.append(
                f"  ⛔ LINT {path}: STALE-CLAIM — the live lease (a renewal "
                f"row, epoch {lease[1]}) is closed by a `Lease closed:` row "
                f"but the row remains; fold it into the close")
    return findings


def classify(repo: Path, now: datetime) -> tuple[list[dict], list[str]]:
    """(rows, blind). rows: live + expired + malformed, per file."""
    rows: list[dict] = []
    blind: list[str] = []
    for d in SCAN_DIRS:
        base = repo / d
        if not base.is_dir():
            continue
        try:
            files = sorted(base.glob("*.md"))
        except OSError as exc:
            blind.append(f"{d}: unreadable ({exc})")
            continue
        for f in files:
            for lease in leases_in_file(f):
                rel = f"{d}/{f.name}"
                if lease == "unreadable":
                    blind.append(f"{rel}: unreadable")
                elif lease == "malformed":
                    rows.append({"file": rel, "state": "MALFORMED",
                                 "session": "?", "epoch": None, "expiry": None})
                elif lease == "placeholder":
                    rows.append({"file": rel, "state": "PLACEHOLDER",
                                 "session": None, "epoch": None,
                                 "expiry": None})
                elif lease == "ambiguous":
                    rows.append({"file": rel, "state": "AMBIGUOUS",
                                 "session": None, "epoch": None,
                                 "expiry": None})
                elif lease[0] == "closed":
                    session, epoch, expiry = lease[1]
                    rows.append({"file": rel, "state": "CLOSED",
                                 "session": session, "epoch": epoch,
                                 "expiry": expiry})
                elif isinstance(lease, tuple) and lease[0] == "embedded":
                    _tag, session, epoch, expiry = lease
                    rows.append({"file": rel, "state": "EMBEDDED",
                                 "session": session, "epoch": None,
                                 "expiry": None})
                else:
                    session, epoch, expiry = lease
                    state = "LIVE" if expiry > now else "EXPIRED"
                    rows.append({"file": rel, "state": state,
                                 "session": session, "epoch": epoch,
                                 "expiry": expiry,
                                 "note": (lease_notes(lease, now)
                                          if state == "LIVE" else "")})
    return rows, blind


def fetch_head_age(repo: Path) -> tuple[int | None, str]:
    """(seconds since the last fetch landed, note). Reads FETCH_HEAD's mtime
    in the per-worktree git dir, then the common dir. Never fetches."""
    candidates: list[Path] = []
    for flag in ("--git-dir", "--git-common-dir"):
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", flag],
                             capture_output=True, encoding="utf-8",
                             errors="replace")
        # Issue 1242: on a non-UTF-8 console (the Thai-locale Windows box
        # class) git's own localized output can carry non-UTF-8 bytes; an
        # errors-mode decode is the defense, and a None stdout (reader-thread
        # death) is a typed skip, never an unguarded read.
        if out.stdout is None:
            continue
        if out.returncode == 0 and out.stdout.strip():
            candidates.append(Path(out.stdout.strip()) / "FETCH_HEAD")
    for fh in candidates:
        try:
            age = int(time.time() - fh.stat().st_mtime)
            return age, str(fh)
        except OSError:
            continue
    return None, "no FETCH_HEAD on record"


def target_rows(rows: list[dict], item: str) -> list[dict]:
    """Rows whose filename stem carries the item number."""
    picked = []
    for r in rows:
        m = NUM_RE.match(os.path.basename(r["file"]))
        if m and m.group(1) == item:
            picked.append(r)
    return picked


def highwater_check(d: Path) -> dict:
    """Issue 1240 — the highwater-freshness verdict for one numbered dir:
    `clean` (silent), `stale` (counter < max — the pre-collision state),
    `missing` (numbered files but no counter), `unparsable`, `blind`. Max
    is the leading number across the dir's `*.md` files PLUS its numbered
    DIRECT children that are directories (Issue 1252 — the reflex bench-208
    class: a numbered dir landed un-bumped was invisible to the .md-only
    walk). Numbered non-md FILES stay out — plan-tagged working artifacts,
    the same boundary numbering_gate drew (its DIR_CENSUS_EXCLUDED / non-md
    reasoning)."""
    out: dict = {"dir": str(d), "verdict": "clean", "hw": None, "top": None}
    try:
        entries = list(d.iterdir())
    except OSError as exc:
        out["verdict"] = "blind"
        out["why"] = str(exc)
        return out
    top = None
    for e in entries:
        m = NUM_RE.match(e.name)
        if m and (e.name.endswith(".md") or e.is_dir()):
            n = int(m.group(1))
            if top is None or n > top:
                top = n
    if top is None:
        return out                   # no numbered files — nothing to compare
    out["top"] = top
    try:
        raw = (d / ".highwater").read_text(encoding="utf-8").strip()
    except OSError:
        out["verdict"] = "missing"
        return out
    try:
        hw = int(raw)
    except ValueError:
        out["verdict"] = "unparsable"
        out["hw"] = raw
        return out
    out["hw"] = hw
    if hw < top:
        out["verdict"] = "stale"
    return out


def highwater_line(row: dict) -> str | None:
    """The loud warning for a non-clean freshness verdict; None = silent."""
    v = row["verdict"]
    if v == "clean":
        return None
    d = row["dir"]
    if v == "stale":
        return (f"⚠ {d}/.highwater {row['hw']} < max {row['top']} — the next "
                f"allocation collides; bump the counter in the same commit "
                f"as your allocation")
    if v == "missing":
        return (f"⚠ {d} has numbered files through {row['top']} but NO "
                f".highwater — the next allocation cannot read a counter; "
                f"create it at {row['top']}")
    if v == "unparsable":
        return (f"⚠ {d}/.highwater unparsable ({row['hw']!r}) — cannot "
                f"freshness-check; numbering_gate.py owns the "
                f"malformed-counter class")
    return f"✗ BLIND — {d}: cannot list ({row.get('why', '?')})"


def scan_highwater(repo: Path) -> list[dict]:
    """Freshness rows for the repo's scanned dirs (existing paths only)."""
    rows = []
    for dname in SCAN_DIRS:
        d = repo / dname
        if d.is_dir():
            rows.append(highwater_check(d))
    return rows


def selftest() -> list[str]:
    """Parse + boundary arms over synthetic lines; runs on EVERY invocation.
    An instrument whose own grammar is unasserted must not print verdicts."""
    fails: list[str] = []
    now = datetime(2026, 10, 16, 0, 0, 0, tzinfo=timezone.utc)
    live = parse_claim_line(
        "**Claimed:** zed-idle-943, 1792085272, expires 2099-01-01T00:00:00Z")
    if not (isinstance(live, tuple) and live[0] == "zed-idle-943"
            and live[1] == 1792085272
            and parse_expiry("2099-01-01T00:00:00Z") == live[2]):
        fails.append(f"bold claim line did not parse: {live!r}")
    plain = parse_claim_line(
        "Claimed: lane-b, 1792000000, expires 2099-01-01T00:00:00+00:00")
    if not isinstance(plain, tuple):
        fails.append(f"plain claim line did not parse: {plain!r}")
    template = parse_claim_line(
        "Claimed: <session>, <epoch>, expires <UTC>")
    if template is not None:
        fails.append("a template placeholder line parsed as a lease — spec "
                     "files quoting the convention would red their own repo")
    # the measured false-positive: a wrapped-prose continuation line starting
    # with a lowercase "claimed." (riir-refine .plans/019, first cross-repo
    # run). Case-sensitivity + the required colon are the defense — assert
    # both spellings stay None.
    for prose in ("claimed. Reopen condition: real-use misses",
                  "Claimed. Reopen condition: real-use misses"):
        if parse_claim_line(prose) is not None:
            fails.append(f"prose continuation parsed as a lease: {prose!r}")
    # Issue 1265: the UNCLAIMED holder token is a PLACEHOLDER, never a
    # lease — the mmorpg-sprints 438 shape (future expiry) and the 928c1cc4
    # defective-claim reshape (past expiry), any case, bold or bare.
    for ph in ("**Claimed:** UNCLAIMED, 1796861700, "
               "expires 2026-12-16T23:55:00+00:00",
               "Claimed: unclaimed, 1796861700, expires 2020-01-01T00:00:00Z",
               "**Claimed:** `Unclaimed`, 1796861700, "
               "expires 2099-01-01T00:00:00Z"):
        if parse_claim_line(ph) != "placeholder":
            fails.append(f"a placeholder holder read as "
                         f"{parse_claim_line(ph)!r}: {ph}")
    # token-exact: a session that merely CONTAINS the word stays a lease
    near = parse_claim_line(
        "Claimed: unclaimed-sweeper@amo, 1796861700, "
        "expires 2099-01-01T00:00:00Z")
    if not isinstance(near, tuple):
        fails.append(f"a session containing 'unclaimed' lost its lease: "
                     f"{near!r}")
    # the 1356 class: a future epoch and an overlong span are annotated on
    # a LIVE lease, and neither fires inside the skew allowance.
    t0 = int(now.timestamp())

    def note(ahead_s: int, span_s: int) -> str:
        ep = t0 + ahead_s
        return lease_notes(("s", ep, datetime.fromtimestamp(
            ep + span_s, timezone.utc)), now)
    for why, got, want in (
            ("in contract", note(0, LEASE_SPAN_S), ""),
            ("inside the skew", note(EPOCH_SKEW_S,
                                     LEASE_SPAN_S + EPOCH_SKEW_S), ""),
            ("epoch past the skew", note(EPOCH_SKEW_S + 1, 0), "FUTURE-EPOCH"),
            ("span past the skew", note(0, LEASE_SPAN_S + EPOCH_SKEW_S + 1),
             "OVERLONG"),
            ("future epoch hides its span", note(EPOCH_SKEW_S + 1, 10**7),
             "FUTURE-EPOCH")):
        if (want not in got) if want else got:
            fails.append(f"lease_notes {why}: want {want!r}, got {got!r}")
    with tempfile.TemporaryDirectory() as td:
        repo_f = Path(td)
        (repo_f / ".issues").mkdir()
        ff = repo_f / ".issues" / "1356_future.md"
        honest = f"**Claimed:** s, {t0 - 60}, expires 2099-01-01T00:00:00Z\n"
        ahead = f"s, {t0 + 10**6}, expires 2099-01-02T00:00:00Z\n"
        for why, body, want_n in (
                ("honest base", honest, 0),
                ("future base", "**Claimed:** " + ahead, 1),
                ("future renewal", honest + "**Claim renewal 1:** " + ahead, 1),
                ("future renewal, closed",
                 honest.replace(" s,", " r,") + "**Claim renewal 1:** " + ahead
                 + f"**Lease closed:** s, {t0 + 10**6}\n", 0)):
            ff.write_text(body, encoding="utf-8")
            got_l = [h for h in lint_file(ff, now) or []
                     if "FUTURE-EPOCH" in h]
            if len(got_l) != want_n:
                fails.append(f"lint {why}: want {want_n} FUTURE-EPOCH, "
                             f"got {got_l}")
        ff.write_text("**Claimed:** " + ahead, encoding="utf-8")
        frow = classify(repo_f, now)[0][0]
        if frow["state"] != "LIVE" or "FUTURE-EPOCH" not in warn_line(
                frow, "1356", None):
            fails.append(f"a future-epoch lease must stay LIVE and say so: "
                         f"{frow}")
    for bad in ("Claimed: a, notanumber, expires 2099-01-01T00:00:00Z",
                "Claimed: a, 12345678, expires maybe-tomorrow",
                "Claimed: a, 12345678",
                "Claimed: a, 12345678, expires 2099-01-01, extra",
                "Claimed: a, 1234567890123, expires 2099-01-01T00:00:00Z"):
        if parse_claim_line(bad) != "malformed":
            fails.append(f"a broken claim read as {parse_claim_line(bad)!r}: "
                         f"{bad}")
    # the epoch-length ceiling: a 13-digit MILLISECONDS epoch measured live
    # (mmorpg-sprints .plans/019, 2026-11-12) linted clean and read as year
    # ~56844 garbage in every epoch consumer; the floor/ceiling pair is the
    # defense. 10 digits stays legal until year 2286.
    ms_epoch = parse_claim_line(
        "Claimed: a, 1794434493971, expires 2099-01-01T00:00:00Z")
    if ms_epoch != "malformed":
        fails.append(f"a milliseconds epoch parsed as a lease: {ms_epoch!r}")
    ten_digit = parse_claim_line(
        "Claimed: a, 1794434493, expires 2099-01-01T00:00:00Z")
    if not isinstance(ten_digit, tuple):
        fails.append(f"a 10-digit epoch refused: {ten_digit!r}")
    # The EMBEDDED-CLAIM class (2026-11-25, the mmorpg-sprints 141/082
    # findings): claim fields inside a line the grammar cannot anchor read
    # as NO lease everywhere — a LIVE lease blind. Fires only on the full
    # shape; closure narrative, Lease closed: rows, templates, prose
    # without an epoch, and unparsable expiries stay clean.
    emb_fire = embedded_claim_fields(
        "**Status:** OPEN — claimed by zed-b945ffa5@m3, 1795616100, "
        "expires 2026-11-27T04:00Z")
    if not (isinstance(emb_fire, tuple) and emb_fire[0] == "zed-b945ffa5@m3"
            and emb_fire[1] == "1795616100"):
        fails.append(f"the 141 embedded shape did not fire: {emb_fire!r}")
    paren = embedded_claim_fields(
        "**Claimed (T3a/T3b):** t3ab@m3, 1795607351, "
        "expires 2026-11-27T11:49:11Z")
    if not (isinstance(paren, tuple) and paren[0] == "t3ab@m3"):
        fails.append(f"the paren-qualified claim did not fire: {paren!r}")
    for clean_line, why in (
            ("**Status:** COMPLETE 2026-10-20 — **Claimed:** s, "
             "1792658400, expires 2026-10-22T18:20+07 — discharged.",
             "closure narrative fired"),
            ("**Lease closed (folded):** s, 1795534816, was expires "
             "2026-11-26T15:40:16Z", "a Lease closed row fired"),
            ("Claimed: <session>, <epoch>, expires <UTC>",
             "a template fired"),
            ("claimed. Reopen condition: real-use misses",
             "prose without a lease fired"),
            ("**Status:** Claimed: a, 1793800175, expires someday",
             "an unparsable expiry fired")):
        if embedded_claim_fields(clean_line) is not None:
            fails.append(f"{why}: {clean_line!r}")
    boundary = parse_claim_line(
        "Claimed: a, 123456789, expires 2026-10-16T00:00:00Z")
    if not (isinstance(boundary, tuple)
            and boundary[2] <= now):
        fails.append("an expiry equal to `now` must classify expired (>)")
    # scan/classify arms over a temp tree, including the Issue-825 shape.
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / ".issues").mkdir()
        (repo / ".issues" / "825_two_sessions_one_issue.md").write_text(
            "**Status:** Open\n"
            "**Claimed:** session-a, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "body\n", encoding="utf-8")
        (repo / ".issues" / "900_old.md").write_text(
            "Claimed: session-c, 1780000000, expires 2020-01-01T00:00:00Z\n",
            encoding="utf-8")
        rows, blind = classify(repo, now)
        if blind:
            fails.append(f"clean fixture reported blind: {blind}")
        by_file = {r["file"]: r for r in rows}
        a = by_file.get(".issues/825_two_sessions_one_issue.md")
        if not a or a["state"] != "LIVE" or a["session"] != "session-a":
            fails.append(f"the live lease misclassified: {a}")
        o = by_file.get(".issues/900_old.md")
        if not o or o["state"] != "EXPIRED":
            fails.append(f"the expired lease misclassified: {o}")
        if target_rows(rows, "825") != [a]:
            fails.append("target_rows missed the item-numbered file")
        if target_rows(rows, "999"):
            fails.append("target_rows matched a foreign number")
    # P92 lint arms — the write-time guard shares the read-time grammar.
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        clean = d / "clean.md"
        clean.write_text(
            "# t\n**Status:** Open\n"
            "**Claimed:** s1, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "Claimed: <session>, <epoch>, expires <UTC>\n"
            "claimed. prose continuation\n", encoding="utf-8")
        if lint_file(clean) != []:
            fails.append(f"lint flagged a clean file: {lint_file(clean)}")
        broken = d / "broken.md"
        broken.write_text(
            "Claimed: s2, notanumber, expires someday\n"
            "**Claimed:** s3, 12345678, expires 2099-01-01T00:00:00Z\n",
            encoding="utf-8")
        bf = lint_file(broken)
        if bf is None or len(bf) != 2:
            fails.append(f"lint missed malformed lines: {bf}")
        elif "reshape → **Claimed:** s2," not in bf[0]:
            fails.append(f"the reshape lost the recoverable session: {bf[0]}")
        if lint_file(d / "nope.md") is not None:
            fails.append("lint invented findings for a missing file")
        ambig = d / "ambig.md"
        ambig.write_text(
            "**Claimed:** a, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "**Claimed:** b, 1790000001, expires 2099-01-01T00:00:00Z\n",
            encoding="utf-8")
        af = lint_file(ambig)
        if not af or "AMBIGUOUS" not in af[0]:
            fails.append(f"lint missed the ambiguous pair: {af}")
        # Issue 1265: a placeholder holder lints loud, never pairs into an
        # AMBIGUOUS count beside a real lease, and reads PLACEHOLDER (not
        # LIVE) at read time.
        ph = d / "ph.md"
        ph.write_text(
            "**Claimed:** real@amo, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "**Claimed:** UNCLAIMED, 1796861700, "
            "expires 2099-01-01T00:00:00Z\n", encoding="utf-8")
        pf = lint_file(ph) or []
        if len(pf) != 1 or "PLACEHOLDER-CLAIM" not in pf[0]:
            fails.append(f"lint missed the placeholder holder: {pf}")
        if "placeholder" not in leases_in_file(ph):
            fails.append(f"read time lost the placeholder: {leases_in_file(ph)}")
        # the closed-lease arms (2026-10-28): a same-session closed row
        # retires the claim (no epoch, or the matching epoch); a closed row
        # naming a DIFFERENT epoch must NOT swallow a re-claim; another
        # session's close must not retire this lease.
        cl = d / "closed.md"
        cl.write_text(
            "**Claimed:** s4, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "**Lease closed:** s4 (landed same session)\n", encoding="utf-8")
        cf = lint_file(cl)
        if not cf or "STALE-CLAIM" not in cf[0] or "epoch 1790000000" not in cf[0]:
            fails.append(f"lint missed the stale claim: {cf}")
        if leases_in_file(cl) != [("closed", parse_claim_line(
                "Claimed: s4, 1790000000, expires 2099-01-01T00:00:00Z"))]:
            fails.append(f"closed lease not retired: {leases_in_file(cl)}")
        for body, why in (
                ("**Lease closed:** s4, 1780000000 (an OLD lease)\n",
                 "a close naming another epoch swallowed a re-claim"),
                ("**Lease closed:** s5 (someone else)\n",
                 "another session's close retired this lease")):
            cl.write_text(
                "**Claimed:** s4, 1790000000, expires 2099-01-01T00:00:00Z\n"
                + body, encoding="utf-8")
            got = leases_in_file(cl)
            if not (len(got) == 1 and isinstance(got[0], tuple)
                    and got[0][0] == "s4"):
                fails.append(f"{why}: {got}")
            if lint_file(cl) != []:
                fails.append(f"{why} (lint): {lint_file(cl)}")
        cl.write_text(
            "**Claimed:** `s4`, 1790000000, expires 2099-01-01T00:00:00Z\n"
            "**Lease closed:** `s4`, 1790000000 — done\n", encoding="utf-8")
        if not (leases_in_file(cl) and leases_in_file(cl)[0][0] == "closed"):
            fails.append(f"matching-epoch backticked close not retired: "
                         f"{leases_in_file(cl)}")
        hint = reshape_hint("Claimed: lane-x, 1792085272, expires soon")
        if hint != "**Claimed:** lane-x, 1792085272, expires <ISO-UTC>":
            fails.append(f"reshape hint wrong: {hint!r}")
        # Issue 1270 renewal-supersession arms — the T2 fixture pair plus
        # the two shapes measured live on riir-train i705 (the canonicalized
        # epoch-tie rewrite 621737064, and a renewal row with a narrative
        # that would trip the embedded detector without the anchor
        # exclusion).
        with tempfile.TemporaryDirectory() as td2:
            repo2 = Path(td2)
            (repo2 / ".issues").mkdir()
            # (a) the phantom shape: base lapsed, a later-epoch renewal
            # holds the live lease — ONE LIVE row, never a phantom EXPIRED
            # beside it, and the expiry named is the RENEWAL's.
            (repo2 / ".issues" / "700_renew.md").write_text(
                "**Claimed:** s1, 1790000000, expires 2020-01-01T00:00:00Z\n"
                "**Claim renewal:** s1, 1790000100, "
                "expires 2099-01-01T00:00:00Z\n", encoding="utf-8")
            # (b) a PAST latest renewal adjudicates EXPIRED by ITS expiry,
            # never the base's (the T2 second direction).
            (repo2 / ".issues" / "701_past_renew.md").write_text(
                "**Claimed:** s2, 1790000000, expires 2099-01-01T00:00:00Z\n"
                "**Claim renewal 2 (wake):** s2, 1790000200, "
                "expires 2020-01-01T00:00:00Z\n", encoding="utf-8")
            # (c) the canonicalized i705 shape: the base was REWRITTEN with
            # renewal-3's fields — epoch tie with agreeing fields, earlier
            # renewals history — ONE live lease, never ambiguous.
            (repo2 / ".issues" / "702_canon.md").write_text(
                "**Claimed:** s3, 1790000300, expires 2099-01-01T00:00:00Z\n"
                "**Claim renewal:** s3, 1790000100, "
                "expires 2020-01-01T00:00:00Z\n"
                "**Claim renewal 3 (continuation, 23:5xZ):** s3, 1790000300, "
                "expires 2099-01-01T00:00:00Z\n", encoding="utf-8")
            rows2, blind2 = classify(repo2, now)
            if blind2:
                fails.append(f"renewal fixtures reported blind: {blind2}")
            by_file2 = {r["file"]: r for r in rows2}
            a = by_file2.get(".issues/700_renew.md")
            if (not a or a["state"] != "LIVE" or a["session"] != "s1"
                    or a["epoch"] != 1790000100):
                fails.append(f"renewal supersession misclassified: {a}")
            if any(r["file"].endswith("700_renew.md")
                   and r["state"] == "EXPIRED" for r in rows2):
                fails.append("the phantom EXPIRED row survived beside a "
                             "live renewal")
            p = by_file2.get(".issues/701_past_renew.md")
            if (not p or p["state"] != "EXPIRED"
                    or p["expiry"] != parse_expiry("2020-01-01T00:00:00Z")):
                fails.append(f"the past latest renewal lost the verdict: {p}")
            c = by_file2.get(".issues/702_canon.md")
            if not c or c["state"] != "LIVE" or c["epoch"] != 1790000300:
                fails.append(f"the canonicalized epoch-tie misclassified: {c}")
            # lint: legitimate chains lint clean; the renewal-tie conflict
            # is AMBIGUOUS; a broken renewal row lints loud with the
            # renewal reshape; a renewal narrative holding the claim word
            # never fires the embedded detector.
            for fname in ("700_renew.md", "701_past_renew.md",
                          "702_canon.md"):
                lf = lint_file(repo2 / ".issues" / fname)
                if lf:
                    fails.append(f"lint flagged a legitimate chain "
                                 f"({fname}): {lf}")
            tie = repo2 / ".issues" / "703_tie.md"
            tie.write_text(
                "**Claimed:** s4, 1790000400, expires 2099-01-01T00:00:00Z\n"
                "**Claim renewal:** s5, 1790000400, "
                "expires 2098-01-01T00:00:00Z\n", encoding="utf-8")
            tf = lint_file(tie)
            if not tf or "AMBIGUOUS" not in tf[0]:
                fails.append(f"lint missed the renewal-tie conflict: {tf}")
            tie_rows, _ = classify(repo2, now)
            if "AMBIGUOUS" not in {r["state"] for r in tie_rows
                                   if r["file"].endswith("703_tie.md")}:
                fails.append("read time missed the renewal-tie conflict")
            broken_r = repo2 / ".issues" / "704_broken_renew.md"
            broken_r.write_text(
                "**Claimed:** s6, 1790000000, expires 2099-01-01T00:00:00Z\n"
                "**Claim renewal:** s6, notanumber, expires someday\n",
                encoding="utf-8")
            brf = lint_file(broken_r)
            if not brf or "RENEWAL" not in brf[0]:
                fails.append(f"lint missed the broken renewal row: {brf}")
            br_rows, _ = classify(repo2, now)
            if "MALFORMED" not in {r["state"] for r in br_rows
                                   if r["file"].endswith("704_broken_renew.md")}:
                fails.append("read time lost the malformed renewal row")
            narrative = embedded_claim_fields(
                "**Claim renewal (claimed after fold):** s7, 1790000000, "
                "expires 2099-01-01T00:00:00Z")
            if narrative is not None:
                fails.append(f"a renewal-anchored row fired the embedded "
                             f"detector: {narrative!r}")
    # Issue 1240 arms — the highwater-freshness half. Two fixture arms per
    # the ask (counter-fresh = silent; counter-stale = warning + the
    # --item exit), plus the missing-counter twin. The EXIT arms spawn the
    # script itself; the nest guard stops the recursion (each child runs
    # this same selftest on every invocation).
    if os.environ.get("CLAIM_LEASE_SELTEST_NEST") != "1":
        import subprocess as sp
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / ".issues"
            d.mkdir()
            (d / "107_old.md").write_text("x\n", encoding="utf-8")
            (d / "108_new.md").write_text("x\n", encoding="utf-8")
            (d / ".highwater").write_text("107\n", encoding="utf-8")
            row = highwater_check(d)
            if row["verdict"] != "stale" or row["hw"] != 107 or row["top"] != 108:
                fails.append(f"stale counter not detected: {row}")
            line = highwater_line(row)
            if not (line and "107" in line and "108" in line
                    and "bump the counter" in line):
                fails.append(f"the stale warning lost its numbers: {line!r}")
            (d / ".highwater").write_text("108\n", encoding="utf-8")
            fresh = highwater_check(d)
            if fresh["verdict"] != "clean" or highwater_line(fresh) is not None:
                fails.append(f"a fresh counter reported stale: {fresh}")
            (d / ".highwater").unlink()
            if highwater_check(d)["verdict"] != "missing":
                fails.append("a missing counter misclassified: "
                             f"{highwater_check(d)}")
            (d / "no_numbers.md").write_text("x\n", encoding="utf-8")
            if highwater_check(d)["verdict"] != "missing":
                fails.append("an unnumbered file changed the max walk: "
                             f"{highwater_check(d)}")
            (d / ".highwater").write_text("107\n", encoding="utf-8")
            # Issue 1252: a numbered DIRECTORY above the counter is the
            # reflex bench-208 class — the freshness walk must see it.
            (d / "999_evidence").mkdir()
            row_d = highwater_check(d)
            if row_d["verdict"] != "stale" or row_d["top"] != 999:
                fails.append(f"dir-class allocation missed by the walk: {row_d}")
            (d / "999_evidence").rmdir()
            # and a numbered non-md FILE stays OUT (plan-tagged artifacts)
            (d / "998_lane.sh").write_text("x\n", encoding="utf-8")
            if highwater_check(d)["top"] == 998:
                fails.append("non-md file leaked into the freshness walk")
            script = str(Path(__file__).resolve())
            # Issue 1242: PYTHONIOENCODING pins the nested child's stdout to
            # UTF-8 regardless of the console locale (the Thai-locale Windows
            # box printed ✓/✗/⚠ as cp874 and the parent's reader thread died
            # decoding — stdout came back None and the unguarded read
            # crashed); errors="replace" makes the parent's decode survive
            # any byte class. Both halves are the corpus's documented
            # child-encoder + decode defense.
            env = dict(os.environ, CLAIM_LEASE_SELTEST_NEST="1",
                       PYTHONIOENCODING="utf-8")

            def run(*extra: str) -> tuple[bool, int, str]:
                proc = sp.run([sys.executable, script, *extra], cwd=str(td),
                              env=env, capture_output=True, encoding="utf-8",
                              errors="replace")
                if proc.stdout is None:
                    # Reader-thread death for any other reason: a LOUD typed
                    # failure the selftest reports, never a TypeError crash,
                    # never a silent pass.
                    return False, proc.returncode, (
                        "nested run lost stdout (reader-thread death — the "
                        "console-locale decode class, Issue 1242)")
                return True, proc.returncode, proc.stdout

            ok, rc, out = run("--item", "108")
            if not ok:
                fails.append(f"--item: {out}")
            elif rc != 1 or "REFUSED" not in out:
                fails.append(f"--item did not refuse on the stale counter: "
                             f"rc={rc} "
                             f"out={out[-400:]!r}")
            ok, rc, out = run("--item", "108", "--allow-stale-highwater")
            if not ok:
                fails.append(f"--allow-stale-highwater: {out}")
            elif rc != 0 or "collides" not in out:
                fails.append(f"--allow-stale-highwater lost the warning or "
                             f"the pass: rc={rc} "
                             f"out={out[-400:]!r}")
            ok, rc, out = run()
            if not ok:
                fails.append(f"plain scan: {out}")
            elif rc != 0 or "collides" not in out:
                fails.append(f"plain scan lost the stale warning: "
                             f"rc={rc} "
                             f"out={out[-400:]!r}")
            # Issue 1286 — the proposal-scope arm: a proposal-only lease
            # (no .issues/.plans claim on that number) is LIVE to --item
            # and to the plain scan, and a fresh .proposals counter is
            # silent.
            prop_repo = Path(td) / "prop_repo"
            (prop_repo / ".proposals").mkdir(parents=True)
            (prop_repo / ".proposals" / "005_engine.md").write_text(
                "# x\n**Status:** accepted\n"
                "**Claimed:** session-f, 1790000000, "
                "expires 2099-01-01T00:00:00Z\n", encoding="utf-8")
            (prop_repo / ".proposals" / ".highwater").write_text(
                "5\n", encoding="utf-8")
            ok, rc, out = run("--item", "005", str(prop_repo))
            if not ok:
                fails.append(f"--item proposal: {out}")
            elif rc != 0 or "LIVE-LEASED" not in out or "session-f" not in out:
                fails.append(f"--item missed the proposal-only lease: "
                             f"rc={rc} out={out[-400:]!r}")
            ok, rc, out = run(str(prop_repo))
            if not ok:
                fails.append(f"plain scan proposal: {out}")
            elif rc != 0 or "1 live" not in out:
                fails.append(f"plain scan missed the proposal lease: "
                             f"rc={rc} out={out[-400:]!r}")
    return fails


def prove_fires() -> list[str]:
    """The Issue-825 pair must fire: the second session's posture (no epoch,
    a different epoch) WARNS on a live foreign lease; the lease-holder's own
    epoch is clean; expired is clean; malformed is loud. Temp trees, no
    mocks. Fixture named for the recorded two-session account (AGENTS.md,
    the Issue-825 block)."""
    fails: list[str] = []
    now = datetime.now(timezone.utc)

    def plant(root: Path) -> Path:
        repo = root / "fixture"
        (repo / ".issues").mkdir(parents=True)
        (repo / ".issues" / "825_two_sessions_one_issue.md").write_text(
            "# Issue 825 — the recorded two-session collision shape\n"
            "**Status:** Open\n"
            "**Claimed:** session-a, 1790000000, expires 2099-01-01T00:00:00Z\n",
            encoding="utf-8")
        return repo

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # (1) THE fixture: session B starts work with no epoch knowledge —
        # the posture the second 825 session actually stood in.
        repo = plant(root)
        rows, blind = classify(repo, now)
        if blind or not rows:
            fails.append(f"fixture scan broken: rows={rows} blind={blind}")
        hit = target_rows(rows, "825")
        if not hit or hit[0]["state"] != "LIVE":
            fails.append(f"the 825 fixture lease did not classify LIVE: {hit}")
        elif hit[0]["session"] == "session-b":
            fails.append("fixture mislabelled — the holder must be session-a")
        warn = (f"⚠ WARN: item 825 is LIVE-LEASED by session-a "
                f"(epoch 1790000000, expires 2099-01-01T00:00:00+00:00)")
        rendered = warn_line(hit[0], "825", None)
        if "session-a" not in rendered or "LIVE-LEASED" not in rendered:
            fails.append(f"warn line lost the holder: {rendered!r}")
        # (2) own epoch → clean posture, no warn.
        own = warn_line(hit[0], "825", 1790000000)
        if "WARN" in own:
            fails.append(f"the holder's own epoch warned: {own!r}")
        # (3) expired → re-claim posture is clean.
        expired = {"file": ".issues/900_old.md", "state": "EXPIRED",
                   "session": "session-c", "epoch": 1780000000,
                   "expiry": parse_expiry("2020-01-01T00:00:00Z")}
        line = warn_line(expired, "900", None)
        if "WARN" in line or "EXPIRED" not in line:
            fails.append(f"expired posture misrendered: {line!r}")
        # (4) malformed is loud — a genuine-looking broken claim must land
        # in the blind set (exit 1), never in a silent pass.
        (repo / ".issues" / "901_broken.md").write_text(
            "Claimed: session-d, notanumber, expires someday\n",
            encoding="utf-8")
        rows2, blind2 = classify(repo, now)
        if "MALFORMED" not in {r["state"] for r in rows2}:
            fails.append(f"the malformed claim did not surface: {rows2}")
        # (4b) the P92 write-time lint sees the same class at birth —
        # the guard that lets the writer catch it BEFORE the push.
        lint_hits = lint_file(repo / ".issues" / "901_broken.md")
        if not lint_hits:
            fails.append("the write-time lint saw nothing on the malformed "
                         "fixture")
        if lint_file(repo / ".issues" / "825_two_sessions_one_issue.md") != []:
            fails.append("the write-time lint flagged a valid lease")
        # (4c) the EMBEDDED-CLAIM class: the scan surfaces it, --item can
        # see it, and the write-time lint fires on birth.
        (repo / ".issues" / "902_embedded.md").write_text(
            "**Status:** OPEN — claimed by session-e, 1790000000, "
            "expires 2099-01-01T00:00:00Z\n", encoding="utf-8")
        rows3, blind3 = classify(repo, now)
        emb_rows = [r for r in rows3 if r["state"] == "EMBEDDED"]
        if not emb_rows or emb_rows[0]["session"] != "session-e":
            fails.append(f"the embedded claim did not surface: {rows3}")
        if not lint_file(repo / ".issues" / "902_embedded.md"):
            fails.append("the write-time lint saw nothing on the embedded "
                         "fixture")
        emb_warn = warn_line({"file": ".issues/902_embedded.md",
                              "state": "EMBEDDED", "session": "session-e",
                              "epoch": None, "expiry": None}, "902", None)
        if "EMBEDDED" not in emb_warn:
            fails.append(f"the embedded warn line lost its verdict: "
                         f"{emb_warn!r}")
        # (4d) Issue 1286 — a proposal-only lease is LIVE to the plain scan
        # and to --item: the seal-tactics 005 shape that read as claimable
        # while --lint passed the same file.
        (repo / ".proposals").mkdir(parents=True)
        prop = repo / ".proposals" / "005_engine.md"
        prop.write_text(
            "# 005 — the engine proposal\n"
            "**Status:** accepted\n"
            "**Claimed:** session-f, 1790000000, expires 2099-01-01T00:00:00Z\n",
            encoding="utf-8")
        prows, pblind = classify(repo, now)
        if pblind:
            fails.append(f"the proposal fixture went blind: {pblind}")
        phit = target_rows(prows, "005")
        if not phit or phit[0]["state"] != "LIVE" or phit[0]["session"] != "session-f":
            fails.append(f"the proposal-only lease did not classify LIVE: {phit}")
        if ".proposals/005_engine.md" not in phit[0]["file"]:
            fails.append(f"the proposal row lost its dir: {phit[0]['file']!r}")
        pwarn = warn_line(phit[0], "005", None)
        if "LIVE-LEASED" not in pwarn or "session-f" not in pwarn:
            fails.append(f"the proposal warn line lost the holder: {pwarn!r}")
        if lint_file(prop) != []:
            fails.append("the write-time lint flagged a valid proposal lease")
        # (5) fetch-age on a real (tiny) git repo vs a bare dir.
        import subprocess as sp
        shared = root / "shared.git"
        sp.run(["git", "init", "-q", "-b", "main", "--bare", str(shared)],
               check=True, capture_output=True)
        clone = root / "clone"
        sp.run(["git", "clone", "-q", str(shared), str(clone)],
               check=True, capture_output=True)
        age, where = fetch_head_age(clone)
        if age is None:
            fails.append("a fetched clone reported no FETCH_HEAD age")
        age_none, _ = fetch_head_age(root)
        if age_none is not None:
            fails.append("a non-git dir reported a FETCH_HEAD age")
    return fails


def warn_line(row: dict, item: str, own_epoch: int | None) -> str:
    """The one-line verdict for the target item — the session's yield signal."""
    if row["state"] == "LIVE":
        if own_epoch is not None and row["epoch"] == own_epoch:
            return (f"✓ item {item}: YOUR live lease "
                    f"(epoch {row['epoch']}, expires {row['expiry'].isoformat()})")
        return (f"⚠ WARN: item {item} is LIVE-LEASED by {row['session']} "
                f"(epoch {row['epoch']}, expires {row['expiry'].isoformat()}) "
                f"— read {row['file']}, coordinate or yield; the push stays "
                f"the arbiter{row.get('note', '')}")
    if row["state"] == "EXPIRED":
        return (f"— item {item}: lease EXPIRED "
                f"({row['session']}, expired {row['expiry'].isoformat()}) — "
                f"re-claiming is a normal re-read, not a ceremony")
    if row["state"] == "EMBEDDED":
        return (f"⛔ item {item}: an EMBEDDED claim (fields inside prose, "
                f"no line-anchored **Claimed:** line) — the lease cannot "
                f"be adjudicated; `--lint {row['file']}` prints the "
                f"reshape")
    if row["state"] == "PLACEHOLDER":
        return (f"⛔ item {item}: a PLACEHOLDER claim (holder UNCLAIMED) — "
                f"no one holds the lease, but the line is not a claim "
                f"either; read the item's Status line before working, and "
                f"`--lint {row['file']}` prints the reshape (Issue 1265)")
    if row["state"] == "CLOSED":
        return (f"— item {item}: lease CLOSED by its holder ({row['session']}, "
                f"epoch {row['epoch']}; the claim line was not reshaped — "
                f"`--lint {row['file']}` prints the fold-in)")
    if row["state"] == "AMBIGUOUS":
        return (f"⛔ item {item}: AMBIGUOUS leases on {row['file']} — rows "
                f"sharing the top epoch disagree (or the base line is "
                f"duplicated); the live lease cannot be adjudicated — "
                f"`--lint {row['file']}` names the rows")
    return (f"⚠ WARN: item {row['file']} carries a MALFORMED claim line — "
            f"cannot adjudicate; fix the line (session, epoch digits, "
            f"expires ISO-UTC)")


def renewal_phantom(path: Path) -> tuple[datetime, tuple, int] | None:
    """(base_expiry, top_renewal_lease, top_lineno) when the file's BASE
    line expires BEFORE the latest renewal row — the Issue-1270 phantom
    shape: the canonical (pre-T1) checker read EXPIRED on the base while a
    later renewal row held a live lease. Multiple base lines take the LAST
    one in file order (the most recent rewrite). None otherwise."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    base_expiry: datetime | None = None
    base_lineno = 0
    renewals: list[tuple[tuple, int]] = []
    for lineno, line in enumerate(lines, 1):
        parsed = parse_claim_line(line)
        if isinstance(parsed, tuple):
            base_expiry = parsed[2]
            base_lineno = lineno
            continue
        rparsed = parse_renewal_line(line)
        if isinstance(rparsed, tuple):
            renewals.append((rparsed, lineno))
    if base_expiry is None or not renewals:
        return None
    top, top_lineno = max(renewals, key=lambda t: t[0][1])
    if base_expiry < top[2]:
        return (base_expiry, top, top_lineno)
    return None


def renewal_sweep_population(root=None):
    """The population derivation `renewal_sweep` walks — the standard contract-repo
    walk (repo_alias.is_contract_repo_dir over the workspace), extracted so the
    population_sync_gate registry can assert it against the other predicates
    (the issue-848 extraction law: extraction IS the repair). `root` overrides
    the workspace for the synthetic-workspace arms. Names pass through the
    alias codec like every predicate — the CONTRACT spelling is what the pins
    are keyed on."""
    script_dir = Path(__file__).resolve().parent
    workspace = Path(root) if root is not None else script_dir.parent.parent
    sys.path.insert(0, str(script_dir))
    import repo_alias  # noqa: E402
    return [workspace / n for n in repo_alias.apply(
        d.name for d in workspace.iterdir()
        if repo_alias.is_contract_repo_dir(d)
    )]


def renewal_sweep(repo_args: list[str]) -> int:
    """Issue 1270 T3 — census the phantom-expiry class over the workspace
    pools: files whose base-line expiry precedes the latest renewal row's
    expiry. REPORT-ONLY (exit 0 with findings; exit 1 only on a blind
    walk): with the T1 supersession read landed, the checker already
    adjudicates these files correctly — the census is the signal for the
    holding lanes to canonicalize their base lines (the riir-train
    621737064 rewrite shape), and either fix stops the class."""
    script_dir = Path(__file__).resolve().parent
    workspace = script_dir.parent.parent
    sys.path.insert(0, str(script_dir))
    try:
        import repo_alias  # noqa: E402
    except ImportError as exc:
        print(f"✗ renewal-sweep REFUSED: repo_alias unimportable ({exc})")
        return 1
    if repo_args:
        repos = []
        for name in repo_args:
            cand = workspace / repo_alias.disk(name)
            repos.append((name, cand if cand.is_dir() else Path(name)))
    else:
        repos = [(d.name, d) for d in renewal_sweep_population()]
    present = [(n, p) for n, p in repos if p.is_dir()]
    absent = len(repos) - len(present)
    if not present:
        print("✗ renewal-sweep BLIND — zero repos opened (population "
              f"{len(repos)}, all absent on this box)")
        return 1
    findings = 0
    print(f"=== renewal-phantom census (Issue 1270 T3) ===")
    print(f"population: {len(repos)} repo(s), {len(present)} present, "
          f"{absent} absent on this box (disclosed)")
    for name, repo in present:
        repo_findings = 0
        for d in SCAN_DIRS:
            base = repo / d
            if not base.is_dir():
                continue
            try:
                files = sorted(base.glob("*.md"))
            except OSError:
                continue
            for f in files:
                hit = renewal_phantom(f)
                if hit is None:
                    continue
                base_expiry, (session, epoch, expiry), lineno = hit
                print(f"  {name}/{d}/{f.name}:{lineno}  base expires "
                      f"{base_expiry.isoformat()} < renewal {session} "
                      f"epoch={epoch} expires {expiry.isoformat()}")
                repo_findings += 1
        findings += repo_findings
    print(f"files with base expiry < latest renewal expiry: {findings} "
          f"over {len(present)} repo(s)")
    if findings:
        print("fix: rewrite the base **Claimed:** line with the latest "
              "renewal's fields (the riir-train 621737064 shape) — the "
              "renewal rows stay as history; the T1 supersession read "
              "already adjudicates the file correctly either way")
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    argv = sys.argv[1:]
    args: list[str] = []
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        if a in ("--item", "--epoch"):
            skip_next = True          # the flag's VALUE is not a positional
            continue
        if not a.startswith("--"):
            args.append(a)
    item = None
    if "--item" in argv:
        i = argv.index("--item")
        if i + 1 < len(argv):
            item = argv[i + 1]
    own_epoch: int | None = None
    if "--epoch" in argv:
        i = argv.index("--epoch")
        if i + 1 < len(argv) and argv[i + 1].isdigit():
            own_epoch = int(argv[i + 1])
    elif os.environ.get("CLAIM_LEASE_EPOCH", "").isdigit():
        own_epoch = int(os.environ["CLAIM_LEASE_EPOCH"])

    if "--prove-fires" in sys.argv:
        fails = prove_fires()
        if fails:
            print("✗ claim_lease_check prove-fires FAILED — the instrument "
                  "cannot see its own class:")
            for f in fails:
                print(f"    {f}")
            return 1
        print("✓ prove-fires PASS — the Issue-825 pair (second session's "
              "posture) WARNS on a live foreign lease; the holder's own epoch "
              "is clean; expired re-claims clean; malformed is loud; "
              "FETCH_HEAD age resolves on a fetched clone and only there")
        return 0

    if "--self-test" in sys.argv:
        fails = selftest()
        if fails:
            print("✗ claim_lease_check SELFTEST FAILED:")
            for f in fails:
                print(f"    {f}")
            return 1
        print("✓ selftest PASS")
        return 0

    fails = selftest()
    if fails:
        print("✗ claim_lease_check SELFTEST FAILED — instrument untrustworthy:")
        for f in fails:
            print(f"    {f}")
        return 1

    if "--lint" in sys.argv:
        paths: list[str] = []
        skip_next = False
        for a in argv:
            if skip_next:
                skip_next = False
                continue
            if a in ("--item", "--epoch"):
                skip_next = True          # the flag's VALUE is not a path
                continue
            if not a.startswith("--"):
                paths.append(a)
        if not paths:
            print("usage: claim_lease_check.py --lint <file.md> [more.md ...]")
            return 1
        findings_total = 0
        hw_seen: set = set()
        for p in paths:
            path = Path(p)
            if not path.exists():
                print(f"✗ lint {path}: no such file")
                findings_total += 1
                continue
            hits = lint_file(path)
            if hits is None:
                print(f"✗ lint {path}: unreadable")
                findings_total += 1
                continue
            for h in hits:
                print(h)
            if hits:
                findings_total += len(hits)
            else:
                print(f"✓ lint {path}: clean")
            # Issue 1240 — the write-time freshness half: the linted file's
            # enclosing numbered dir. Warning only; lint's exit stays
            # findings-driven (the ask scopes the refusal to --item mode).
            hw_dir = path.resolve().parent
            if hw_dir not in hw_seen:
                hw_seen.add(hw_dir)
                line = highwater_line(highwater_check(hw_dir))
                if line:
                    print(line)
        if findings_total:
            print(f"✗ lint: {findings_total} finding(s) — fix before the "
                  f"push: a malformed claim line makes the read-time check "
                  f"BLIND for every lane in that repo; a stale claim line "
                  f"reads as a LIVE lease to any reader without the "
                  f"closed-row rule")
            return 1
        return 0

    if "--renewal-sweep" in sys.argv:
        return renewal_sweep(args)

    if len(args) > 1:
        print("usage: claim_lease_check.py [repo] [--item NNN] "
              "[--epoch N] [--allow-stale-highwater] | --lint <file.md> "
              "[...] | --renewal-sweep [repo ...] | --prove-fires "
              "| --self-test")
        return 1
    repo = Path(args[0]).resolve() if args else Path.cwd()
    if not repo.is_dir():
        print(f"✗ BLIND — repo path does not exist: {repo}")
        return 1

    now = datetime.now(timezone.utc)
    rows, blind = classify(repo, now)
    age, where = fetch_head_age(repo)
    if age is None:
        print("⚠ fetch: no FETCH_HEAD on record — run `git fetch origin` "
              "first; a scan without a fresh fetch can read stale leases "
              "as absent")
    else:
        mark = "⚠" if age > 86400 else "·"
        print(f"{mark} fetch: FETCH_HEAD age {age // 3600}h{age % 3600 // 60:02d}m "
              f"({where})")
    hw_rows = scan_highwater(repo)
    for hw in hw_rows:
        line = highwater_line(hw)
        if line:
            print(line)
        if hw["verdict"] == "blind":
            blind.append(f"{hw['dir']}: cannot list ({hw.get('why', '?')})")
    live = [r for r in rows if r["state"] == "LIVE"]
    expired = [r for r in rows if r["state"] == "EXPIRED"]
    bad = [r for r in rows if r["state"] == "MALFORMED"]
    closed = [r for r in rows if r["state"] == "CLOSED"]
    embedded = [r for r in rows if r["state"] == "EMBEDDED"]
    placeholder = [r for r in rows if r["state"] == "PLACEHOLDER"]
    ambiguous = [r for r in rows if r["state"] == "AMBIGUOUS"]
    print(f"claim_lease_check {repo.name}: {len(live)} live, {len(expired)} "
          f"expired, {len(closed)} closed-unreshaped, {len(bad)} malformed, "
          f"{len(embedded)} embedded, {len(placeholder)} placeholder claim "
          f"line(s)"
          + (f", {len(ambiguous)} ambiguous" if ambiguous else "")
          + (f", target item {item}" if item else ""))
    for r in expired:
        print(f"  EXPIRED  {r['file']}  {r['session']} epoch={r['epoch']} "
              f"(was {r['expiry'].isoformat()}) — re-claim is a normal re-read")
    for r in closed:
        print(f"  CLOSED   {r['file']}  {r['session']} epoch={r['epoch']} — "
              f"a same-session `Lease closed:` row retires it; claim line "
              f"not reshaped (--lint prints the fold-in)")
    for r in live:
        left = r["expiry"] - now
        hours = int(left.total_seconds()) // 3600
        print(f"  LIVE     {r['file']}  {r['session']} epoch={r['epoch']} "
              f"expires={r['expiry'].isoformat()} ({hours}h left)"
              f"{r['note']}")
    for r in bad:
        print(f"  ⛔ MALFORMED {r['file']} — a claim-shaped line that cannot "
              f"parse (want `**Claimed:** session, <epoch digits>, expires "
              f"<ISO-UTC>`); cannot adjudicate")
    for r in placeholder:
        print(f"  ⚠ PLACEHOLDER {r['file']} — holder is the UNCLAIMED token: "
              f"neither a lease nor blank (--lint prints the reshape; "
              f"Issue 1265)")
    for r in embedded:
        print(f"  ⛔ EMBEDDED  {r['file']} — claim fields inside prose (no "
              f"line-anchored **Claimed:** line); the lease cannot be "
              f"adjudicated (--lint prints the reshape)")
    for r in ambiguous:
        print(f"  ⛔ AMBIGUOUS {r['file']} — leases sharing the live slot "
              f"disagree (Issue 1270); adjudication would be arbitrary "
              f"(--lint names the rows)")
    verdict = ""
    if item is not None:
        hit = target_rows(rows, item)
        if not hit:
            verdict = (f"— item {item}: no claim line on any file numbered "
                       f"{item} (no lease is not a license — the "
                       "dual-allocation + fresh-mtime checks still apply)")
        elif any(r["state"] == "EMBEDDED" for r in hit):
            verdict = warn_line(hit[0], item, own_epoch)
        else:
            verdict = warn_line(hit[0], item, own_epoch)
        print(verdict)
    allow_stale = "--allow-stale-highwater" in sys.argv
    if (item is not None and any(r["verdict"] in ("stale", "missing")
                                 for r in hw_rows) and not allow_stale):
        print("✗ REFUSED — a stale or missing highwater above is the "
              "pre-collision state: a claim is the moment before an "
              "allocation, and the next allocation would collide. Bump the "
              "counter in the same commit as your allocation, or pass "
              "--allow-stale-highwater for a read-only lease check on a "
              "foreign repo.")
        return 1
    if blind:
        print("✗ BLIND — the instrument could not read:")
        for b in blind:
            print(f"    {b}")
        return 1
    if bad:
        print("✗ BLIND — a MALFORMED claim line cannot be adjudicated live "
              "vs expired; fix the line and re-run")
        return 1
    if embedded:
        print("✗ BLIND — an EMBEDDED claim line cannot be adjudicated (the "
              "item it names reads UNCLAIMED to every lane); --lint names "
              "the file and the reshape")
        return 1
    if ambiguous:
        print("✗ BLIND — AMBIGUOUS leases on one file cannot be adjudicated "
              "(rows sharing the top epoch disagree, or the base line is "
              "duplicated); --lint names the rows")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
