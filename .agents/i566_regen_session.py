#!/usr/bin/env python3
"""Regenerate the 566 probe SESSION + PROVISIONED_AT rows in both provision files
(the identities and pins are stable; a fresh trial needs a fresh session + stamp).
Prints nothing secret."""
import secrets, time, pathlib

session = secrets.token_bytes(16).hex()
now_ms = int(time.time() * 1000)
for name in ("probe_receiver.vars", "probe_sender.vars"):
    p = pathlib.Path("/tmp/i566-probe") / name
    lines = p.read_text().splitlines()
    out = []
    for ln in lines:
        if ln.startswith("SEAL_AUTHORITY_PROBE_SESSION="):
            out.append(f"SEAL_AUTHORITY_PROBE_SESSION={session}")
        elif ln.startswith("SEAL_AUTHORITY_PROBE_PROVISIONED_AT="):
            out.append(f"SEAL_AUTHORITY_PROBE_PROVISIONED_AT={now_ms}")
        else:
            out.append(ln)
    p.write_text("\n".join(out) + "\n")
    p.chmod(0o600)
print(f"session={session} provisioned_at={now_ms}")
