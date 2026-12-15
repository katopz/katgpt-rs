#!/usr/bin/env bash
# Rebuild the self-contained guide from its embedded lessons and the overview.
# Requires the pinned Rust toolchain with wasm32-unknown-unknown and Node.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/kat-guide.XXXXXXXX")
# The completion sentinel (the full_gate pattern): on macOS bash 3.2 a
# `set -u` abort or an eval syntax error enters the EXIT trap with $? already
# 0, so a cleanup whose last command succeeds would make the abort exit 0 —
# a premature death must never read as a pass.
BUILD_GUIDE_COMPLETED=0
cleanup() {
    st=$?
    rm -rf "$work"
    if [ "$BUILD_GUIDE_COMPLETED" != "1" ] && [ "$st" = "0" ]; then
        echo "✗ build-guide ABORTED mid-run while reporting success — it did not reach" >&2
        echo "  its own last line, so it verified NOTHING past the error above." >&2
        exit 1
    fi
    exit "$st"
}
trap cleanup EXIT
export CARGO_TARGET_DIR="$work/build" RUSTFLAGS="-C target-feature=+simd128"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_OPT_LEVEL=s CARGO_PROFILE_DEV_PANIC=abort
target=wasm32-unknown-unknown
lib="$CARGO_TARGET_DIR/$target/debug"
cargo build --locked -j3 --target "$target" --lib \
  -p katgpt-moka-wasm \
  -p katgpt-core -p katgpt-types -p katgpt-speculative --features katgpt-speculative/bigram_markov
rustc --edition 2024 --crate-type cdylib --target "$target" \
  -C opt-level=s -C panic=abort -C strip=symbols -C target-feature=+simd128 \
  -L "dependency=$CARGO_TARGET_DIR/debug/deps" -L "dependency=$lib/deps" \
  --extern "katgpt_core=$lib/libkatgpt_core.rlib" --extern "katgpt_types=$lib/libkatgpt_types.rlib" \
  -L "crate=$lib/deps" --extern serde --extern serde_json --extern katgpt_nn \
  --extern "katgpt_speculative=$lib/libkatgpt_speculative.rlib" \
  scripts/guide_inference.rs -o "$work/guide.wasm"
renderer=.agents/skills/prism-guide/scripts/render.mjs
node "$renderer" --extract .docs/index.html > "$work/data.json"
node - "$work" <<'JS'
const fs = require("node:fs");
const dir = process.argv[2];
const file = dir + "/data.json";
const data = JSON.parse(fs.readFileSync(file, "utf8"));
const overview = fs.readFileSync(".docs/01_orientation/overview.md", "utf8");
const section = overview.match(/^## Current Capabilities\s+([\s\S]+?)^## Module Structure/m);
if (!section) throw Error("Missing overview capabilities");
const lessons = data.views.flatMap(v => v.steps.map(row => row[1]));
data.inference = {
  module: fs.readFileSync(dir + "/guide.wasm").toString("base64"),
  corpus: [...lessons, section[1].replace(/\([^)]*\)/g, " ").replace(/\s+/g, " ")].join(" "),
  source: "../scripts/guide_inference.rs",
  moka: {source:"../crates/katgpt-moka-wasm/src/moka.rs",
    notice:fs.readFileSync("crates/katgpt-pruners/assets/moka/NOTICE.md","utf8") },
};
fs.writeFileSync(file, JSON.stringify(data));
JS
node "$renderer" "$work/data.json" .docs/index.html
BUILD_GUIDE_COMPLETED=1  # the last line — see the sentinel note above
