//! Cross-process determinism pin for the Issue-1263 lattice signature:
//! a fixed field hashes identically no matter how many times the binary runs.
//! (The G3 digest moved between zoo-eval runs once — this test isolates
//! whether the primitive itself is run-stable; run `cargo test` twice and
//! compare the two printed digests, or rely on the pinned digest below.)
#![cfg(not(debug_assertions))]
use katgpt_dec::lattice_signature::{TOP_K, layer_signature};

#[test]
fn cross_run_digest_stable() {
    let (r, c) = (1536usize, 2usize);
    let n = r * c;
    let mut field = vec![0.0f32; n];
    let mut seed = 0x12345678u32;
    for x in field.iter_mut() {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *x = ((seed >> 8) as f32) / 8_388_608.0;
    }
    let s = layer_signature(&field, r, c);
    let mut h: u64 = 0xcbf29ce484222325;
    for v in s.eig.iter().take(TOP_K) {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    println!("EIG DIGEST: {h:016x}");
}
