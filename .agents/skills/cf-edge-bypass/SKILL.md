---
name: cf-edge-bypass
description: Audit the fleet for the Cloudflare shared-edge bypass class — an attacker's free-account Worker reaches an origin (or a Worker) from Cloudflare's own IPs, skipping our zone's WAF, Access, bot and rate-limit rules. Use when adding or changing a wrangler config, a self-hosted origin, a tunnel, an IP allowlist, a per-IP or per-ASN limiter, or any code that trusts CF-Connecting-IP, cf.asn or Cloudflare IP ranges, and for a periodic edge-trust sweep.
---

# Cloudflare shared-edge bypass audit

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

**The class.** Cloudflare's egress IPs (and ASN 13335) are shared by every
Cloudflare customer, including an attacker who signed up this morning. A
control that answers "did this come from Cloudflare?" never answers "did this
come through MY zone?". Three spellings of the same defect:

1. **Origin IP allowlist as the auth boundary** — origin accepts Cloudflare
   ranges only, so a foreign Worker `fetch(origin)` walks past our WAF/Access/
   rate limits; our dashboard stays quiet.
2. **Zone-level controls on a hostname that has a twin** — a Worker with a
   custom domain also answers on `*.workers.dev` / preview URLs, which skip the
   zone's WAF custom rules, rate-limiting rules and Access apps.
3. **Identity keyed on Cloudflare-shared values** — per-IP / per-ASN limiters
   reading `CF-Connecting-IP` / `request.cf.asn`. A cross-zone Worker
   subrequest arrives with the Worker egress IP and `cf.asn = 13335`, shared
   with every Worker-proxied caller AND legitimate WARP / Private Relay users.
   It is not a bypass (it collapses the attacker into one bucket) but it is an
   availability lever: the attacker exhausts the shared bucket and locks out
   every legitimate user in it.

Not a bug in Cloudflare — documented behaviour. The repair is always "prove it
came through OUR account", never "prove it came from Cloudflare".

## GOAT posture (what a passing surface looks like)

- **No public origin port at all**: Workers / Durable Objects / Containers
  (reachable only through a binding), Spectrum → Worker origin, or a
  `cloudflared` tunnel with the server bound to loopback.
- **Self-hosted origin**: tunnel + Cloudflare Access, and the origin verifies
  `Cf-Access-Jwt-Assertion` itself (RS256 only, JWKS from
  `https://<team>/cdn-cgi/access/certs`, `iss` pinned, `aud` pinned to THIS
  app, `exp` required, identity allowlist). Reference implementation:
  `riir-reframe/crates/reframe-serve/src/auth.rs` + loopback refusal in
  `config.rs`.
- **If an origin must stay IP-reachable**: keep the IP allowlist AND add
  Authenticated Origin Pulls with a per-zone (OWN) certificate — the default
  AOP cert is shared by every customer and proves nothing.
- **Security lives in the Worker code**, not in zone rules, OR `workers_dev =
  false` + `preview_urls = false` set explicitly whenever a zone rule/Access
  app is load-bearing.
- **Shared-egress-aware limiters**: a request carrying the `CF-Worker` header
  (set by Cloudflare on Worker subrequests, not overridable by the Worker) is
  keyed by that header's zone value or refused on routes no Worker client needs;
  ASN 13335 never shares a bucket with ordinary residential ASNs.

## Run the sweep

Run from `~/git` (zsh: use arrays — `for r in $REPOS` does NOT word-split).
Read-only throughout; never print secret values.

### Step 1 — inventory every Cloudflare surface

```bash
cd ~/git
repos=(${(f)"$(ls -d */.git | sed 's|/.git||')"})
for r in $repos; do git -C $r ls-files | grep -E 'wrangler\.(toml|jsonc?)$' | sed "s|^|$r/|"; done
```

For each config record: `name` per env, `routes`/`custom_domain`,
`workers_dev`, `preview_urls`, `[[containers]]`, outbound `fetch` targets.

### Step 2 — find every non-Worker origin

```bash
for r in $repos; do git -C $r grep -nIiE 'cloudflared|cfargotunnel|origin_?(ip|host|url)|proxied *= *true|ips-v4|ips-v6|173\.245\.48|103\.21\.244|authenticated.origin|mtls_certificates|0\.0\.0\.0:' -- '*.rs' '*.js' '*.ts' '*.toml' '*.jsonc' '*.yaml' '*.yml' '*.sh' '*.tf' '*.conf' 2>/dev/null | sed "s|^|$r/|" | cut -c1-200; done
```

Every hit that is a real listener → classify: tunnel+loopback (pass if JWT
verified at origin), public bind behind CF (FINDING unless AOP-own-cert or
Access-JWT verified), Tailscale-only (out of class).

### Step 3 — find every edge-trust read

```bash
for r in $repos; do git -C $r grep -nIiE 'cf-connecting-ip|x-forwarded-for|x-real-ip|true-client-ip|cf\.asn|\.asn\(\)|cf-worker|cf-access-jwt' -- '*.rs' '*.js' '*.ts' 2>/dev/null | sed "s|^|$r/|" | cut -c1-200; done
```

For each read decide: is it an AUTH input (finding if spoofable or shared),
a limiter key (check the 13335 / `CF-Worker` collapse — spelling 3), or a
log field (out of class). `x-forwarded-for`/`x-real-ip` as identity is always
a finding behind Cloudflare (client-controlled).

### Step 4 — workers.dev / preview twins

For each Worker with a custom route: if `workers_dev`/`preview_urls` is unset
or true, list which controls the zone provides (WAF custom rules, rate-limit
rules, Access apps). Zone-level reads need `CLOUDFLARE_OPS_API_TOKEN`
(mmorpg-remake `.env`, read scopes only; "Invalid API Token" = rolled, report it,
do not hunt for another). If every control is in-Worker code → pass, note it.

### Step 5 — optional live negative test (own endpoints only)

The decisive test from the advisory: from a Worker in a DIFFERENT account, call
our origin / our workers.dev twin and assert refusal. Only against our own
endpoints, low volume (≤ 10 requests), GET/health routes or the refused route.
Never `@product@-devnet.gist.rs` (down on purpose). Record the command + status in
the report.

## Report

Per surface one row: `surface | exposure (none/tunnel/public/twin) | trust
input | verdict (pass / finding / hardening)`. Findings go to the OWNING repo's
`.issues/` (next `.highwater` number, unclaimed, status line 2nd), never fixed
inline during the sweep. Severity = marginal capability over the prerequisite
(a free CF account): bypass of an auth gate = high; limiter-bucket collapse
(DoS of a shared bucket) = low.

## Baseline (2026-12-10 sweep, m3)

| surface | exposure | verdict |
|---|---|---|
| mmorpg-remake edge + authority Container, riir-chain edge-wallet(+container)/audit-drain, riir-deployer control-do/uring-probe, riir-refine housekeeping (token-gated) / dashboard (public by owner call), reflex-site, riir-reframe site, riir-shader showcase | Workers/DO/Containers, no public origin | pass (class 1 N/A) |
| mmorpg-sprints plan 077 inbound TCP | Spectrum → Worker origin | pass |
| riir-reframe `reframe-serve` | cloudflared + loopback + Access JWT (aud/iss pinned) | pass — the reference |
| riir-chain `edge_roundtrip_node` example | dev-only, tunnel, never public bind | pass |
| workers.dev twins (mmorpg-remake devnet/mainnet explicit, others default) | all auth/limits in Worker code; no zone rule found load-bearing | pass (zone rules not read — no API read this run) |
| riir-dapps kat-service `/account/claim` limiter | per-IP + per-ASN on `CF-Connecting-IP` / `cf.asn` | **hardening — riir-dapps Issue 171** (13335 bucket collapse) |
