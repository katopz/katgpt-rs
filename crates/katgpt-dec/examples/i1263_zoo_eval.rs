//! Issue 1263 — the DEC-signature zoo eval (Theta released eval zoos).
//!
//! Reads `.raw/i1263_zoo/` (final checkpoint per model trajectory — the
//! gated corpus is the zoo's MODELS, not its every-epoch checkpoints),
//! computes four retrieval arms over the 40 checkpoints:
//!
//! - **DEC** — the [`katgpt_dec::lattice_signature`] pooled fingerprint
//!   (22-dim), Issue-1263 primitive.
//! - **FLOOR** — Theta's published training-free baseline: the mean raw
//!   256-weight token (256-dim), cosine NN. The gate bar (self-measured,
//!   never the quoted 89.5/86.0).
//! - **STATS** — a T1.1-class per-tensor aggregate-stat vector (rms/mean/
//!   std/max pooled, 8-dim), the falsifier-(a) comparator.
//! - **DEC+STATS** — the concatenation, the complement test.
//!
//! Labels: family = architecture (gpt2 / vit / resnet18, 3-way — the G1
//! primary), domain = lm vs vision (2-way, secondary). Leave-one-out cosine
//! NN over the other 39. Paired verdicts: McNemar exact on the DEC-vs-FLOOR
//! discordant pairs; the falsifiers run as written in the issue.
//!
//! G3: run twice — the printed signatures must be bit-identical (the run
//! writes a digest line for that pin).
//!
//! Run: `cargo run --release -p katgpt-dec --example i1263_zoo_eval -- <zoo_root>`
//! (defaults to `<repo>/.raw/i1263_zoo`).

use katgpt_dec::lattice_signature::{
    LayerSignature, SIGNATURE_DIMS, lattice_field_into, layer_signature, pool_signature,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Hand-rolled safetensors reader (F32 only — the zoos ship plain F32 state
// dicts; anything else refuses loud). katgpt-dec stays zero-dep; the header
// parser is a tiny JSON subset reader (the safetensors header shape only).
// ---------------------------------------------------------------------------

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Clone, Debug)]
enum JValue {
    Str(String),
    Num(f64),
    Arr(Vec<JValue>),
    Obj(BTreeMap<String, JValue>),
}

impl JValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            JValue::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JValue::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JValue]> {
        match self {
            JValue::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn get(&self, k: &str) -> Option<&JValue> {
        match self {
            JValue::Obj(m) => m.get(k),
            _ => None,
        }
    }
}

struct JParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn object(&mut self) -> Result<JValue, String> {
        self.ws();
        if self.s.get(self.i) != Some(&b'{') {
            return Err(format!("expected '{{' at {}", self.i));
        }
        self.i += 1;
        let mut m = BTreeMap::new();
        self.ws();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JValue::Obj(m));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.s.get(self.i) != Some(&b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.value()?;
            m.insert(k, v);
            self.ws();
            match self.s.get(self.i) {
                Some(&b',') => {
                    self.i += 1;
                }
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JValue::Obj(m));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
    fn value(&mut self) -> Result<JValue, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(&b'{') => self.object(),
            Some(&b'"') => Ok(JValue::Str(self.string()?)),
            Some(&b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(JValue::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(&b',') => {
                            self.i += 1;
                        }
                        Some(&b']') => {
                            self.i += 1;
                            return Ok(JValue::Arr(a));
                        }
                        _ => return Err(format!("bad array at {}", self.i)),
                    }
                }
            }
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(
                        self.s[self.i],
                        b'-' | b'.' | b'0'..=b'9' | b'e' | b'E' | b'+'
                    )
                {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "bad number")?;
                t.parse::<f64>()
                    .map(JValue::Num)
                    .map_err(|e| format!("num '{t}': {e}"))
            }
            None => Err("unexpected end".into()),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.ws();
        if self.s.get(self.i) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let start = self.i;
        while self.i < self.s.len() && self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
            }
            self.i += 1;
        }
        let t = std::str::from_utf8(&self.s[start..self.i])
            .map_err(|_| "bad string")?
            .to_string();
        self.i += 1;
        Ok(t)
    }
}

fn read_safetensors(path: &Path) -> Result<Vec<(String, Tensor)>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err(format!("{}: too short", path.display()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if 8 + header_len > bytes.len() {
        return Err(format!("{}: header out of range", path.display()));
    }
    let s = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| format!("{}: header utf8: {e}", path.display()))?;
    let mut p = JParser {
        s: s.as_bytes(),
        i: 0,
    };
    let root = p.object()?;
    let entries = match &root {
        JValue::Obj(m) => m,
        _ => return Err(format!("{}: header not an object", path.display())),
    };
    let mut out: Vec<(String, Tensor)> = Vec::new();
    for (name, spec) in entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype = spec
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{}: {name}: no dtype", path.display()))?;
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        let off: Vec<usize> = spec
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .ok_or_else(|| format!("{}: {name}: no offsets", path.display()))?;
        if off.len() != 2 {
            return Err(format!("{}: {name}: bad offsets", path.display()));
        }
        let lo = 8 + header_len + off[0];
        let hi = 8 + header_len + off[1];
        if hi > bytes.len() || lo > hi {
            return Err(format!("{}: {name}: offsets out of range", path.display()));
        }
        let raw = &bytes[lo..hi];
        // F32 direct; F16 widened (deterministic IEEE half→single widening,
        // the exact-mantissa/exponent shift — bit-deterministic); I64 narrowed
        // through f64 (the zoos' only I64 is BN `num_batches_tracked`, small
        // counts — an inexact cast refuses loud instead of rounding silently).
        let data: Vec<f32> = match dtype {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "I64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    let v = i64::from_le_bytes(*c);
                    let f = v as f64;
                    if f as i64 != v {
                        panic!(
                            "{}: {name}: I64 value {v} not exactly representable",
                            path.display()
                        );
                    }
                    f as f32
                })
                .collect(),
            other => {
                return Err(format!(
                    "{}: {name}: dtype {other} unsupported",
                    path.display()
                ));
            }
        };
        out.push((name.clone(), Tensor { shape, data }));
    }
    // BTreeMap iteration is sorted — the pinned (Issue-940) tensor order.
    Ok(out)
}

/// IEEE binary16 → binary32 widening (exact by construction: the half's
/// mantissa shifts left, the exponent re-biases; subnormals handled).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h & 0x7c00) >> 10;
    let man = h & 0x03ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalize
            let mut e = 0u32;
            let mut m = man;
            while m & 0x0400 == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x03ff;
            let biased = 127u32 - 15 - e + 1;
            sign | (biased << 23) | ((m as u32) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | ((man as u32) << 13) // inf / nan
    } else {
        sign | ((exp as u32 + 127 - 15) << 23) | ((man as u32) << 13)
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// Arms
// ---------------------------------------------------------------------------

/// Token-row shape for a tensor: `[d0, rest...]` → rows d0, width prod(rest);
/// 1-D → one row.
fn rows_width(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0].max(1)),
        _ => {
            let w: usize = shape[1..].iter().product::<usize>().max(1);
            (shape[0], w)
        }
    }
}

struct CheckpointArms {
    dec: [f32; SIGNATURE_DIMS],
    floor: Vec<f32>, // 256-dim mean raw token
    stats: [f32; 8],
    n_params: usize,
}

fn compute_arms(tensors: &[(String, Tensor)]) -> CheckpointArms {
    let mut layers: Vec<LayerSignature> = Vec::with_capacity(tensors.len());
    let mut field: Vec<f32> = Vec::new();
    let mut floor = vec![0.0f32; 256];
    let mut floor_tok = 0usize;
    let mut n_params = 0usize;
    let mut st_rms = 0.0f32;
    let mut st_mean = 0.0f32;
    let mut st_std = 0.0f32;
    let mut st_maxmean = 0.0f32;
    let mut tk_mean = 0.0f32;
    let mut tk_std = 0.0f32;
    for (name, t) in tensors {
        let _ = name; // order is the sort order; name unused beyond that
        let (rows, width) = rows_width(&t.shape);
        let (r, c) = lattice_field_into(&t.data, rows, width, &mut field);
        layers.push(layer_signature(&field, r, c));

        // Floor: raw 256-weight tokens, mean-pooled over every token of the
        // checkpoint (Theta's raw-token-mean posture).
        let mut acc = vec![0.0f64; 256];
        let mut ntok = 0usize;
        for chunk in t.data.chunks(256) {
            for (i, w) in chunk.iter().enumerate() {
                acc[i] += *w as f64;
            }
            ntok += 1;
        }
        for (a, v) in floor.iter_mut().zip(acc.iter()) {
            *a += (*v / ntok as f64) as f32;
        }
        floor_tok += 1;

        // Stats arm: per-tensor aggregates (sequential ascending folds).
        let n = t.data.len();
        let mut mean = 0.0f32;
        let mut absmax_mean = 0.0f32;
        let mut sumsq = 0.0f32;
        for w in &t.data {
            mean += *w;
            absmax_mean += w.abs();
            sumsq += *w * *w;
        }
        mean /= n as f32;
        absmax_mean /= n as f32;
        let rms = (sumsq / n as f32).sqrt();
        let mut var = 0.0f32;
        for w in &t.data {
            let d = *w - mean;
            var += d * d;
        }
        st_rms += rms;
        st_mean += mean;
        st_std += (var / n as f32).sqrt();
        st_maxmean += absmax_mean;
        // token-field stats (mean |w| per token — its mean + std per tensor)
        let fm = field.iter().sum::<f32>() / field.len() as f32;
        let mut fv = 0.0f32;
        for x in &field {
            let d = *x - fm;
            fv += d * d;
        }
        tk_mean += fm;
        tk_std += (fv / field.len() as f32).sqrt();
        n_params += n;
    }
    let nt = tensors.len() as f32;
    let mut stats = [0.0f32; 8];
    stats[0] = st_rms / nt;
    stats[1] = st_mean / nt;
    stats[2] = st_std / nt;
    stats[3] = st_maxmean / nt;
    stats[4] = tk_mean / nt;
    stats[5] = tk_std / nt;
    stats[6] = (st_std - st_rms) / nt; // spread-minus-rms texture proxy
    stats[7] = n_params as f32 / nt; // mean tensor size
    let _ = floor_tok;

    let mut dec = [0.0f32; SIGNATURE_DIMS];
    pool_signature(&layers, &mut dec);
    CheckpointArms {
        dec,
        floor,
        stats,
        n_params,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        dot += a[i] as f64 * b[i] as f64;
        na += a[i] as f64 * a[i] as f64;
        nb += b[i] as f64 * b[i] as f64;
    }
    (dot / ((na.sqrt() * nb.sqrt()) + 1e-30)) as f32
}

// ---------------------------------------------------------------------------
// Eval
// ---------------------------------------------------------------------------

struct Sample {
    #[allow(dead_code)] // carried for the record tables / future zoo-level reads
    zoo: &'static str,
    family: &'static str, // gpt2 | vit | resnet18
    domain: &'static str, // lm | vision
    arms: CheckpointArms,
}

fn nn_pick(vecs: &[Vec<f32>], i: usize) -> usize {
    let mut best = -f32::INFINITY;
    let mut bj = 0usize;
    for j in 0..vecs.len() {
        if i == j {
            continue;
        }
        let s = cosine(&vecs[i], &vecs[j]);
        if s > best {
            best = s;
            bj = j;
        }
    }
    bj
}

fn family_hits(samples: &[Sample], vecs: &[Vec<f32>]) -> Vec<bool> {
    (0..samples.len())
        .map(|i| samples[i].family == samples[nn_pick(vecs, i)].family)
        .collect()
}

fn domain_hits(samples: &[Sample], vecs: &[Vec<f32>]) -> Vec<bool> {
    (0..samples.len())
        .map(|i| samples[i].domain == samples[nn_pick(vecs, i)].domain)
        .collect()
}

fn wilson(k: usize, n: usize) -> (f64, f64) {
    let z = 1.959963985f64;
    let p = k as f64 / n as f64;
    let d = 1.0 + z * z / n as f64;
    let c = p + z * z / (2.0 * n as f64);
    let r = z * ((p * (1.0 - p) / n as f64) + (z * z / (4.0 * (n * n) as f64))).sqrt();
    ((c - r) / d, (c + r) / d)
}

/// Exact two-sided binomial p (the McNemar exact test over discordant pairs).
fn binom_two_sided(k: usize, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let k = k.min(n - k);
    let mut logc = vec![0.0f64; n + 1];
    for i in 1..=n {
        let prev = logc[i - 1];
        logc[i] = prev + ((n - i + 1) as f64 / i as f64).ln();
    }
    let mut psum = 0.0f64;
    let mut csum = 0.0f64;
    for (i, lc) in logc.iter().enumerate() {
        let c = lc.exp();
        csum += c;
        if i <= k || i >= n - k {
            psum += c;
        }
    }
    (psum / csum).min(1.0)
}

fn rank_avg(v: Vec<f64>) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| v[*a].partial_cmp(&v[*b]).unwrap());
    let mut r = vec![0.0f64; v.len()];
    let mut i = 0usize;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

fn main() {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".raw/i1263_zoo"));
    let zoos: [(&str, &str, &str); 4] = [
        ("eval-zoo-gpt2-lm1b", "gpt2", "lm"),
        ("eval-zoo-vit-cifar10", "vit", "vision"),
        ("eval-zoo-resnet18-cifar10", "resnet18", "vision"),
        ("eval-zoo-resnet18-cifar100", "resnet18", "vision"),
    ];
    let mut samples: Vec<Sample> = Vec::new();
    let mut load_errs: Vec<String> = Vec::new();
    let per_ckpt_digests = std::env::var("I1263_PER_CKPT").is_ok();
    let per_layer_digests = std::env::var("I1263_PER_LAYER").is_ok();
    let mut sign_secs = 0.0f64;
    let mut n_sign = 0usize;
    let t_all = std::time::Instant::now();
    for (zoo, family, domain) in zoos {
        for m in 0..10usize {
            let p = root
                .join(zoo)
                .join("models")
                .join(format!("model_{m:02}"))
                .join("final.safetensors");
            match read_safetensors(&p) {
                Ok(tensors) => {
                    let t0 = std::time::Instant::now();
                    if per_layer_digests {
                        let mut field: Vec<f32> = Vec::new();
                        for (ti, (name, t)) in tensors.iter().enumerate() {
                            let (rows, width) = rows_width(&t.shape);
                            let (r, c) = lattice_field_into(&t.data, rows, width, &mut field);
                            let ls = layer_signature(&field, r, c);
                            let mut h: u64 = 0xcbf29ce484222325;
                            for x in ls.eig.iter() {
                                for b in x.to_le_bytes() {
                                    h ^= b as u64;
                                    h = h.wrapping_mul(0x100000001b3);
                                }
                            }
                            println!("LAYER {zoo} {m:02} {ti:03} {name} {}x{} {h:016x}", r, c);
                        }
                    }
                    let arms = compute_arms(&tensors);
                    sign_secs += t0.elapsed().as_secs_f64();
                    n_sign += 1;
                    if per_ckpt_digests {
                        let mut h: u64 = 0xcbf29ce484222325;
                        for x in arms.dec.iter() {
                            for b in x.to_le_bytes() {
                                h ^= b as u64;
                                h = h.wrapping_mul(0x100000001b3);
                            }
                        }
                        println!("CKPT {zoo} model_{m:02} {h:016x} params={}", arms.n_params);
                    }
                    samples.push(Sample {
                        zoo,
                        family,
                        domain,
                        arms,
                    });
                }
                Err(e) => load_errs.push(e),
            }
        }
    }
    println!(
        "loaded {} checkpoints ({:.1}s wall incl. I/O)",
        samples.len(),
        t_all.elapsed().as_secs_f32()
    );
    for e in &load_errs {
        println!("  LOAD-ERR: {e}");
    }
    if samples.len() < 40 {
        println!("REFUSAL: corpus incomplete ({}/40)", samples.len());
        std::process::exit(2);
    }

    // G2: the SIGNATURE pass only (single-threaded; the harness's file I/O is
    // not the primitive's cost — the load wall printed above includes it).
    let per_ckpt = sign_secs / n_sign.max(1) as f64;
    let mean_params =
        samples.iter().map(|s| s.arms.n_params).sum::<usize>() as f64 / samples.len() as f64;
    let g2_s_per_25m = per_ckpt * (25_000_000.0 / mean_params);
    println!(
        "G2: {:.3}s per checkpoint ({:.0} mean params) => {:.3}s per 25M-param equivalent (bar <= 2.0s)",
        per_ckpt, mean_params, g2_s_per_25m
    );

    let dec_vecs: Vec<Vec<f32>> = samples.iter().map(|s| s.arms.dec.to_vec()).collect();
    let floor_vecs: Vec<Vec<f32>> = samples.iter().map(|s| s.arms.floor.clone()).collect();
    let stats_vecs: Vec<Vec<f32>> = samples.iter().map(|s| s.arms.stats.to_vec()).collect();
    let mut cat_vecs: Vec<Vec<f32>> = Vec::new();
    // Concat protocol: per-block unit-L2 BEFORE concatenation — cosine of a
    // concat is block-scale-weighted, so a raw concat lets the larger-magnitude
    // block dominate (measured: 8-dim stats magnitudes swamped the 22-dim DEC
    // block and flipped ten ceiling ties). Equal block weight is the fair
    // complement protocol; the raw-concat read is disclosed in the record.
    for s in &samples {
        let mut v = s.arms.dec.to_vec();
        let n1: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-30);
        for x in v.iter_mut() {
            *x /= n1;
        }
        let mut st = s.arms.stats.to_vec();
        let n2: f32 = st.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-30);
        for x in st.iter_mut() {
            *x /= n2;
        }
        v.extend_from_slice(&st);
        cat_vecs.push(v);
    }

    let arms: [(&str, &Vec<Vec<f32>>); 4] = [
        ("DEC", &dec_vecs),
        ("FLOOR", &floor_vecs),
        ("STATS", &stats_vecs),
        ("DEC+STATS", &cat_vecs),
    ];

    println!("\n== family (3-way architecture, n=40) ==");
    for (name, vecs) in arms {
        let hits = family_hits(&samples, vecs);
        let h = hits.iter().filter(|x| **x).count();
        let (lo, hi) = wilson(h, samples.len());
        println!(
            "  {name:<10} {h}/{} = {:.3}  Wilson95 [{:.3}, {:.3}]",
            samples.len(),
            h as f64 / samples.len() as f64,
            lo,
            hi
        );
    }

    println!("\n== domain (2-way lm/vision, n=40) ==");
    for (name, vecs) in arms {
        let hits = domain_hits(&samples, vecs);
        let h = hits.iter().filter(|x| **x).count();
        let (lo, hi) = wilson(h, samples.len());
        println!(
            "  {name:<10} {h}/{} = {:.3}  Wilson95 [{:.3}, {:.3}]",
            samples.len(),
            h as f64 / samples.len() as f64,
            lo,
            hi
        );
    }

    // Paired DEC vs FLOOR (family): McNemar exact over discordant pairs.
    let dh = family_hits(&samples, &dec_vecs);
    let fh = family_hits(&samples, &floor_vecs);
    let mut b01 = 0usize;
    let mut b10 = 0usize;
    for i in 0..samples.len() {
        if fh[i] && !dh[i] {
            b01 += 1;
        }
        if dh[i] && !fh[i] {
            b10 += 1;
        }
    }
    let p = binom_two_sided(b10.min(b01), b10 + b01);
    println!(
        "\n== paired DEC vs FLOOR (family) ==\n  discordant: dec-only {b10}, floor-only {b01}; McNemar exact p = {:.4}",
        p
    );

    // Falsifier (a): complement — paired (DEC+STATS) vs STATS (family).
    let ch = family_hits(&samples, &cat_vecs);
    let sh = family_hits(&samples, &stats_vecs);
    let mut c10 = 0usize;
    let mut c01 = 0usize;
    for i in 0..samples.len() {
        if ch[i] && !sh[i] {
            c10 += 1;
        }
        if sh[i] && !ch[i] {
            c01 += 1;
        }
    }
    let pc = binom_two_sided(c10.min(c01), c10 + c01);
    println!(
        "\n== falsifier (a): complement ==\n  (DEC+STATS)-only {c10}, STATS-only {c01}; McNemar exact p = {:.4} — gain survives => complement live; vanishes => dies",
        pc
    );

    // Falsifier (b): size control — Spearman(DEC distance, |Δparams|).
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for i in 0..samples.len() {
        for j in (i + 1)..samples.len() {
            let d = 1.0 - cosine(&samples[i].arms.dec, &samples[j].arms.dec) as f64;
            let ds = (samples[i].arms.n_params as f64 - samples[j].arms.n_params as f64).abs();
            pairs.push((d, ds));
        }
    }
    let r1 = rank_avg(pairs.iter().map(|p| p.0).collect());
    let r2 = rank_avg(pairs.iter().map(|p| p.1).collect());
    let n = r1.len() as f64;
    let (mut mr1, mut mr2) = (0.0, 0.0);
    for i in 0..r1.len() {
        mr1 += r1[i];
        mr2 += r2[i];
    }
    mr1 /= n;
    mr2 /= n;
    let (mut num, mut d1, mut d2) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..r1.len() {
        num += (r1[i] - mr1) * (r2[i] - mr2);
        d1 += (r1[i] - mr1).powi(2);
        d2 += (r2[i] - mr2).powi(2);
    }
    let rho = num / (d1.sqrt() * d2.sqrt());
    println!(
        "\n== falsifier (b): size control ==\n  Spearman(DEC distance, |dp params|) = {rho:+.4} over {} pairs — near 1 => signature tracks size; small/0 => structure beyond size",
        pairs.len()
    );

    // G3 digest: fold every signature's bits into one line (deterministic
    // order) — run twice, must match.
    let mut digest: u64 = 0xcbf29ce484222325;
    for s in &samples {
        for b in s.arms.dec.iter() {
            for byte in b.to_le_bytes() {
                digest ^= byte as u64;
                digest = digest.wrapping_mul(0x100000001b3);
            }
        }
    }
    println!("\nG3 digest (FNV-1a over the 40 pooled signatures): {digest:016x}");

    println!(
        "\nparam sizes: gpt2={} resnet={} vit={}",
        samples
            .iter()
            .find(|s| s.family == "gpt2")
            .unwrap()
            .arms
            .n_params,
        samples
            .iter()
            .find(|s| s.family == "resnet18")
            .unwrap()
            .arms
            .n_params,
        samples
            .iter()
            .find(|s| s.family == "vit")
            .unwrap()
            .arms
            .n_params
    );
}
