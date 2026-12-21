#!/bin/bash
# Append the 566 R2c attempt-2 sender probe rows to bmo's federation.vars (DEV_VARS).
# The identity seed is copied from the 0600 probe file; nothing prints.
set -euo pipefail
VARS="$HOME/.riir-rivet/nodes/bmo/seal-mainnet/federation.vars"
IDENT=$(grep '^SEAL_AUTHORITY_PROBE_IDENTITY=' /tmp/i566-probe/probe_sender.vars | cut -d= -f2)
{
  echo ""
  echo "# 566 R2c attempt 2 — the sender probe rows (strip after the exchange)"
  echo "SEAL_AUTHORITY_PROBE_SESSION=8891df7c5b63bf24f0627f388b970537"
  echo "SEAL_AUTHORITY_PROBE_IDENTITY=$IDENT"
  echo "SEAL_AUTHORITY_PROBE_PEER_PIN=ed4995a94e731c40a0bddca939ae6390a0e18799a34fdb2c1874d823be8d684c"
  echo "SEAL_AUTHORITY_PROBE_REMOTE=wss://blue.sealmax.online"
  echo "SEAL_AUTHORITY_PROBE_PROVISIONED_AT=1797865720591"
  echo "SEAL_AUTHORITY_PROBE_INSTANCE=do-3054310f1f855896"
  echo "SEAL_AUTHORITY_PROBE_ROLE=sender"
  echo "SEAL_AUTHORITY_PROBE_SEND=1"
} >> "$VARS"
chmod 600 "$VARS"
echo "rows now: $(grep -c SEAL_AUTHORITY_PROBE "$VARS")"
