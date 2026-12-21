#!/usr/bin/env python3
"""Generate the sprint!566 R2c probe identities (receiver + sender) + session.

Ed25519 seed (32 bytes) -> public key via openssl. Writes a mode-700 scratch
dir under /tmp with the two provision files + a summary. The seeds are SECRET:
the receiver file rides --secrets-file on the CF press, the sender rows ride
bmo's DEV_VARS file; neither is ever committed or printed by the pipeline.
"""
import os, secrets, subprocess, sys, json, time

OUT = "/tmp/i566-probe"
os.makedirs(OUT, mode=0o700, exist_ok=True)

def ed25519_pair():
    seed = secrets.token_bytes(32)
    p = subprocess.run(
        ["openssl", "pkeyutl", "-derive", "-pubin", "-inkey", "/dev/stdin"],
        input=b"", capture_output=True)
    # Simpler: use openssl to build the key from raw seed via PKCS8 DER.
    # Ed25519 seed == the 32-byte private key; PKCS8 wraps it. Build DER:
    #   302e020100300506032b657004220420 || seed
    der = bytes.fromhex("302e020100300506032b657004220420") + seed
    key_pem = subprocess.run(
        ["openssl", "pkey", "-inform", "DER", "-outform", "PEM"],
        input=der, capture_output=True, check=True).stdout
    pub = subprocess.run(
        ["openssl", "pkey", "-pubout", "-outform", "DER"],
        input=key_pem, capture_output=True, check=True).stdout
    # Ed25519 DER pubkey: 302a300506032b6570032100 || 32-byte raw
    raw_pub = pub[-32:]
    return seed, raw_pub

def hx(b): return b.hex()

rx_seed, rx_pub = ed25519_pair()
tx_seed, tx_pub = ed25519_pair()
session = secrets.token_bytes(16)
now_ms = int(time.time() * 1000)

RECEIVER_INSTANCE = "do-e4521738b7eed98b"   # mainnet singleton DO id (observed)
RECEIVER_REMOTE = "wss://rivet-bkk.sealmax.online"   # the sender's (Rivet) public wss
SENDER_INSTANCE = "do-3054310f1f855896"     # bmo Rivet sender instance id
SENDER_REMOTE = "wss://blue.sealmax.online"  # the receiver's public wss

recv = f"""SEAL_AUTHORITY_PROBE_SESSION={hx(session)}
SEAL_AUTHORITY_PROBE_IDENTITY={hx(rx_seed)}
SEAL_AUTHORITY_PROBE_PEER_PIN={hx(tx_pub)}
SEAL_AUTHORITY_PROBE_REMOTE={RECEIVER_REMOTE}
SEAL_AUTHORITY_PROBE_PROVISIONED_AT={now_ms}
SEAL_AUTHORITY_PROBE_INSTANCE={RECEIVER_INSTANCE}
SEAL_AUTHORITY_PROBE_ROLE=receiver
"""
send = f"""SEAL_AUTHORITY_PROBE_SESSION={hx(session)}
SEAL_AUTHORITY_PROBE_IDENTITY={hx(tx_seed)}
SEAL_AUTHORITY_PROBE_PEER_PIN={hx(rx_pub)}
SEAL_AUTHORITY_PROBE_REMOTE={SENDER_REMOTE}
SEAL_AUTHORITY_PROBE_PROVISIONED_AT={now_ms}
SEAL_AUTHORITY_PROBE_INSTANCE={SENDER_INSTANCE}
SEAL_AUTHORITY_PROBE_ROLE=sender
"""
# the DEV_VARS appends (bmo) — SEND=1 + the receipt path; no ROLE (sender posture
# is SEND=1; the receiver file carries ROLE=receiver, the sender's ROLE row is
# still written by probe_provision.sh expectations — keep the file's 7-key shape
# for the sender too, with ROLE=sender)
p_recv = os.path.join(OUT, "probe_receiver.vars")
p_send = os.path.join(OUT, "probe_sender.vars")
for path, body in ((p_recv, recv), (p_send, send)):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o600)

summary = {
    "session": hx(session),
    "receiver_pub": hx(rx_pub),
    "sender_pub": hx(tx_pub),
    "provisioned_at_ms": now_ms,
    "receiver_instance": RECEIVER_INSTANCE,
    "sender_instance": SENDER_INSTANCE,
    "files": [p_recv, p_send],
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
os.chmod(os.path.join(OUT, "summary.json"), 0o600)
print(json.dumps(summary, indent=1))
