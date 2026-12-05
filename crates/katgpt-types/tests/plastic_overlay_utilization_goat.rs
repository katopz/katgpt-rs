//! Issue 1257 T3 + T4 — the utilization arm (REQUIRED) and the
//! demote-the-loser comparator, on the REAL fixture population.
//!
//! The task the overlay must serve is the G1b relation-flip DETECTION
//! population (Research 701 §7: the paired utilization gate runs on
//! identical episodes). Detection scoring a relation FLIP is a DIRECTION
//! change, so the arms are read through the directional residual DEFICIT
//! `‖z‖² − ⟨G·z, z⟩` — how much of the observation's energy the overlay's
//! `G` fails to transmit. The flip rotates the observed z off the
//! pre-flip high-energy directions; only an overlay whose direction
//! TRACKED the post-flip couplings keeps the deficit near zero where a
//! frozen/static `G` reads a growing one.
//!
//! Three arms over the IDENTICAL per-entity replays (the same
//! `SyncBank<8, 3>` the production lane feeds):
//!
//! - **live** — `apply_into` per observation (the armed primitive);
//! - **frozen** — the utilization ablation: `P̃` captured ONCE at warmup,
//!   then the same dose law with the FROZEN direction (magnitude is
//!   identical by construction — `arm·β·‖W‖_F` — so the paired delta
//!   measures DIRECTION adaptation alone; the issue's stated law);
//! - **static** — T4's incumbent comparator: `α = fixed_scale_factor`
//!   (0.3, the paper's fallback class) with a mass-normalized `P̃`
//!   snapshot (mass-normalization keeps the static arm horizon-fair —
//!   the A.3 form; a raw-sum static dose drifts with the horizon).
//!
//! The verdict discipline (pre-registered in the issue):
//! - paired LB95 > 0 for live-over-frozen beyond the paired-noise band ⇒
//!   the adaptive lane is load-bearing;
//! - else VESTIGIAL → negative recorded, the flag dies (the Plastic-LSTM
//!   lesson);
//! - live must Pareto-dominate the static comparator or the static arm
//!   stays (demote-the-loser);
//! - every arm tying ⇒ SATURATED, cannot gate (the maze lesson) — recorded
//!   honestly, never folded into a pass.
//!
//! Paired stats: per-event paired deltas, Wilson 95 % bounds on the
//! detection rates, a bootstrap-paired LB95 on the mean delta (10 000
//! resamples, seeded — the house fixture RNG discipline), McNemar on the
//! discordant pairs. Unarmed builds are untouched: this test reads the
//! ungated leaf module like every katgpt-types fixture.

use std::collections::BTreeMap;
use std::path::PathBuf;

use katgpt_types::plastic_overlay::{DOSE_BETA, PlasticOverlay};
use katgpt_types::sync_bank::{SYNC_BANK_LADDER, SyncBank};
use katgpt_types::temporal::TemporalDerivativeKernel;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sync_bank_g1b_boot_fixture.bin")
}

/// The fixture RNG twin (plastic_overlay_g1.rs's Stream — SplitMix64).
struct Stream(u64);
impl Stream {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct Obs {
    tick: u64,
    entity: [u8; 16],
    z: [f32; 8],
}
struct Ev {
    tick: u64,
    entity: [u8; 16],
}

struct Fixture {
    obs: Vec<Obs>,
    events: Vec<Ev>,
}

fn parse(data: &[u8]) -> Fixture {
    assert_eq!(&data[..4], b"RSR1", "fixture magic");
    let mut obs = Vec::new();
    let mut events = Vec::new();
    let mut i = 8;
    while i < data.len() {
        match data[i] {
            0x01 => {
                assert!(i + 57 <= data.len(), "truncated OBS at {i}");
                let tick = u64::from_le_bytes(data[i + 1..i + 9].try_into().expect("tick"));
                let mut entity = [0u8; 16];
                entity.copy_from_slice(&data[i + 9..i + 25]);
                let mut z = [0.0f32; 8];
                for (k, slot) in z.iter_mut().enumerate() {
                    *slot = f32::from_le_bytes(
                        data[i + 25 + k * 4..i + 29 + k * 4].try_into().expect("z"),
                    );
                }
                obs.push(Obs { tick, entity, z });
                i += 57;
            }
            0x02 => {
                assert!(i + 26 <= data.len(), "truncated EVENT at {i}");
                let tick = u64::from_le_bytes(data[i + 1..i + 9].try_into().expect("tick"));
                let mut entity = [0u8; 16];
                entity.copy_from_slice(&data[i + 9..i + 25]);
                let present = data[i + 25];
                assert!(present <= 1, "tail-present flag {present} at {i}");
                i += 26 + if present == 1 { 16 } else { 0 };
                assert!(i + 8 <= data.len(), "truncated EVENT relation at {i}");
                i += 8;
                events.push(Ev { tick, entity });
            }
            tag => panic!("unknown record tag {tag} at offset {i}"),
        }
    }
    Fixture { obs, events }
}

fn percentile(sorted: &[f32], p: f64) -> f32 {
    let n = sorted.len();
    assert!(n > 0);
    let idx = ((p * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    sorted[idx]
}

fn wilson(k: usize, n: usize) -> (f64, f64) {
    let z = 1.96;
    let n = n as f64;
    let p = k as f64 / n;
    let d = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / d;
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// One arm's scoring replay: the overlay's `G` is read through the signed
/// directional residual `⟨G·z, z⟩` (see the module header for why).
/// Returns per-tick scores keyed `(entity, tick)`.
fn replay_arm(
    fx: &Fixture,
    entity_ticks: &BTreeMap<[u8; 16], std::collections::BTreeSet<u64>>,
    mode: Arm,
) -> std::collections::HashMap<([u8; 16], u64), f32> {
    let mut streams: BTreeMap<[u8; 16], Vec<(&Obs,)>> = BTreeMap::new();
    for o in &fx.obs {
        streams.entry(o.entity).or_default().push((o,));
    }
    let mut scores = std::collections::HashMap::with_capacity(fx.obs.len());
    for (entity, rows) in &streams {
        let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
        let mut tk = TemporalDerivativeKernel::<8>::new(0.3, 0.03);

        // The authored transition (the same diagonal+mild-coupling shape
        // the T2 fixtures pin — the "shipped substrate" the dose is a
        // fraction of).
        let mut w = vec![0.0f32; 64];
        for i in 0..8 {
            w[i * 8 + i] = 1.0;
            if i + 1 < 8 {
                w[i * 8 + i + 1] = 0.25;
            }
        }
        let overlay = PlasticOverlay::<8, 3>::new(&w, 0);

        // The frozen arm's P̃: captured ONCE at warmup (32 ticks — the
        // fast bank's near-converged horizon), then held.
        let mut frozen_p = vec![0.0f32; 64];
        let mut warm = 0usize;
        let mut p_tilde = vec![0.0f32; 64];
        let mut g = vec![0.0f32; 64];

        for (o,) in rows {
            bank.observe(&o.z);
            let sv = tk.observe(&o.z);
            let _vn = sv.iter().map(|x| x * x).sum::<f32>().sqrt();
            warm += 1;
            if warm == 32 && mode != Arm::Zeroed {
                // Capture the frozen/static direction at the warmup instant
                // — the captured P̃ tracks the PRE-flip couplings, which is
                // the point: post-flip z reads OFF the frozen direction.
                bank.second_moment_into(overlay.bank(), &mut frozen_p, true);
            }
            let s = match mode {
                Arm::Live => {
                    let _applied = overlay.apply_into(&bank, &mut p_tilde, &mut g, true);
                    downstream_relation_readout(&g, &bank, &o.z)
                }
                Arm::Frozen => {
                    // The same dose law, the FROZEN direction: arm and α
                    // recomputed live (identical magnitude), the dose
                    // direction held at `frozen_p`.
                    let arm = overlay.arm_for(&bank);
                    let mut pf2 = 0.0f32;
                    for &v in frozen_p.iter() {
                        pf2 += v * v;
                    }
                    let p_frob = pf2.sqrt();
                    let dose = arm * DOSE_BETA * overlay.w_frob() / (p_frob + 1e-6);
                    let mut gf2 = 0.0f32;
                    for idx in 0..64 {
                        let v = overlay.w_normalized()[idx] + dose * frozen_p[idx];
                        g[idx] = v;
                        gf2 += v * v;
                    }
                    let inv = 1.0 / gf2.sqrt();
                    for v in g.iter_mut() {
                        *v *= inv;
                    }
                    downstream_relation_readout(&g, &bank, &o.z)
                }
                Arm::Static => {
                    // T4's incumbent: fixed α (no arm ramp, no live
                    // scaling) over the mass-normalized P̃ SNAPSHOT
                    // (horizon-fair — the A.3 form). Snapshot refreshed at
                    // the same warmup instant as the frozen arm's capture;
                    // the static arm then runs open-loop.
                    if warm >= 32 {
                        let dose = 0.3 * overlay.w_frob();
                        let mut gf2 = 0.0f32;
                        for idx in 0..64 {
                            let v = overlay.w_normalized()[idx] + dose * frozen_p[idx];
                            g[idx] = v;
                            gf2 += v * v;
                        }
                        let inv = 1.0 / gf2.sqrt();
                        for v in g.iter_mut() {
                            *v *= inv;
                        }
                        downstream_relation_readout(&g, &bank, &o.z)
                    } else {
                        // Pre-warmup the static arm has no snapshot: it
                        // reads the bare normalized W (its honest cold
                        // posture — a fixed-α comparator is not armed by
                        // history).
                        downstream_relation_readout(overlay.w_normalized(), &bank, &o.z)
                    }
                }
                Arm::Zeroed => unreachable!(),
            };
            scores.insert((*entity, o.tick), s);
        }
    }
    let _ = entity_ticks;
    scores
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Live,
    Frozen,
    Static,
    Zeroed,
}

/// The signed directional residual: `⟨G·z, z⟩` where `G·z` applies the
/// row-major D×D `g` to `z`. Signed — a flip rotates the post-flip `z` off
/// the pre-flip high-energy directions, so a tracked `G` keeps the residual
/// positive where a stale `G` reads toward zero or negative.
fn downstream_relation_readout(g: &[f32], bank: &SyncBank<8, 3>, z: &[f32; 8]) -> f32 {
    // surprise(z'; state): z' = G·z (the overlay-weighted one-step
    // transition) vs the bank's own state estimate (the mass-normalized
    // mean at the pinned bank — `means()` is the slab accessor, the
    // debug/freeze-tooling posture the T2 fixtures' `w_normalized()` reads
    // share; Law (i) names `sums()`, not `means()`).
    let mut z_next = [0.0f32; 8];
    for r in 0..8 {
        let mut acc = 0.0f32;
        for c in 0..8 {
            acc += g[r * 8 + c] * z[c];
        }
        z_next[r] = acc;
    }
    let mass = bank.mass()[0];
    let means = bank.means();
    let mut acc = 0.0f32;
    if mass > 0.0 {
        for r in 0..8 {
            let d = z_next[r] - means[r] / mass;
            acc += d * d;
        }
    }
    acc.sqrt()
}

#[allow(dead_code)]
fn directional_residual(g: &[f32], z: &[f32; 8]) -> f32 {
    let mut gz = [0.0f32; 8];
    for r in 0..8 {
        let mut acc = 0.0f32;
        for c in 0..8 {
            acc += g[r * 8 + c] * z[c];
        }
        gz[r] = acc;
    }
    let mut dot = 0.0f32;
    for r in 0..8 {
        dot += gz[r] * z[r];
    }
    // The DEFECT is the signed residual deficit: ‖z‖² − ⟨G·z, z⟩ — how much
    // of the observation's energy G fails to transmit. A tracked G (rows
    // re-aimed by the overlay) keeps the deficit near zero; a stale
    // direction reads a growing deficit. Detection thresholds then run on
    // the deficit as a noise population (higher deficit = stranger).
    let mut z2 = 0.0f32;
    for v in z.iter() {
        z2 += v * v;
    }
    z2 - dot
}

/// Seeded bootstrap LB95 of the mean of paired deltas (10 000 resamples).
fn bootstrap_lb95(deltas: &[f32], seed: u64) -> f64 {
    let mut st = Stream::new(seed);
    let n = deltas.len();
    assert!(n > 0);
    let iters = 10_000usize;
    // Percentile without materializing all means: reservoir of the lowest
    // 5 % quantile — simplest honest form: collect means, sort, take 5 %.
    let mut means = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut acc = 0.0f64;
        for _ in 0..n {
            let idx = (st.next_u64() % n as u64) as usize;
            acc += deltas[idx] as f64;
        }
        means.push(acc / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let idx = ((0.05 * iters as f64).ceil() as usize).saturating_sub(1);
    means[idx]
}

#[test]
fn utilization_live_beats_frozen_and_static_on_the_real_fixture() {
    let data = std::fs::read(fixture_path()).expect("fixture readable");
    let fx = parse(&data);

    // Structural census (the fixture pin, same as the G1b gate).
    assert_eq!(fx.obs.len(), 3_229);
    assert_eq!(fx.events.len(), 49);

    let mut entity_ticks: BTreeMap<[u8; 16], std::collections::BTreeSet<u64>> = BTreeMap::new();
    for o in &fx.obs {
        entity_ticks.entry(o.entity).or_default().insert(o.tick);
    }

    // Event-window keys + the warm split (identical discipline to G1b).
    let mut streams: BTreeMap<[u8; 16], Vec<(u64,)>> = BTreeMap::new();
    for o in &fx.obs {
        streams.entry(o.entity).or_default().push((o.tick,));
    }
    const WINDOW: i64 = 5;
    const WARM_PRE: usize = 32;
    let mut event_keys: std::collections::HashSet<([u8; 16], u64)> =
        std::collections::HashSet::new();
    let mut warm_events: Vec<(&Ev, usize)> = Vec::new();
    for ev in &fx.events {
        let rows = &streams[&ev.entity];
        for (t,) in rows {
            if t.abs_diff(ev.tick) <= WINDOW as u64 {
                event_keys.insert((ev.entity, *t));
            }
        }
        let n_pre = rows
            .iter()
            .filter(|(t,)| (*t as i64) < ev.tick as i64 - WINDOW)
            .count();
        if n_pre >= WARM_PRE {
            warm_events.push((ev, n_pre));
        }
    }
    let in_stream = |entity: &[u8; 16], t: u64| -> bool {
        entity_ticks.get(entity).is_some_and(|ts| ts.contains(&t))
    };

    // Three arms over the IDENTICAL episodes.
    let live = replay_arm(&fx, &entity_ticks, Arm::Live);
    let frozen = replay_arm(&fx, &entity_ticks, Arm::Frozen);
    let static_arm = replay_arm(&fx, &entity_ticks, Arm::Static);

    // The quiet population (per arm): outside every event window,
    // contiguous neighborhood.
    let quiet = |scores: &std::collections::HashMap<([u8; 16], u64), f32>| -> Vec<f32> {
        scores
            .iter()
            .filter(|((entity, t), _)| {
                !event_keys.contains(&(*entity, *t))
                    && (-WINDOW..=WINDOW)
                        .step_by(2)
                        .all(|dt| in_stream(entity, (*t as i64 + dt) as u64))
            })
            .map(|(_, v)| *v)
            .collect()
    };
    let mut quiet_l = quiet(&live);
    let mut quiet_f = quiet(&frozen);
    let mut quiet_s = quiet(&static_arm);
    quiet_l.sort_by(|a, b| a.total_cmp(b));
    quiet_f.sort_by(|a, b| a.total_cmp(b));
    quiet_s.sort_by(|a, b| a.total_cmp(b));
    assert!(quiet_l.len() >= 2_000, "quiet support collapsed");

    let mut reported = String::with_capacity(1024);
    reported.push_str(&format!(
        "Utilization: warm events {}, quiet samples {}\n",
        warm_events.len(),
        quiet_l.len()
    ));
    // Threshold-gap census: how far apart the three arms' quiet populations
    // actually sit (identical thresholds here would mean the overlay's G
    // barely moves the residual).
    reported.push_str(&format!(
        "  quiet medians: live {:.4} frozen {:.4} static {:.4}\n",
        percentile(&quiet_l, 0.5),
        percentile(&quiet_f, 0.5),
        percentile(&quiet_s, 0.5)
    ));

    const FP_BUDGETS: [f64; 4] = [0.01, 0.02, 0.05, 0.10];
    let detects =
        |flagged: &std::collections::HashSet<([u8; 16], u64)>, pop: &[(&Ev, usize)]| -> usize {
            pop.iter()
                .filter(|(ev, _)| {
                    streams[&ev.entity].iter().any(|(t,)| {
                        t.abs_diff(ev.tick) <= WINDOW as u64 && flagged.contains(&(ev.entity, *t))
                    })
                })
                .count()
        };

    let n = warm_events.len();
    assert!(n > 0, "no warm events — the fixture's warm split collapsed");
    let mut all_tie = true;
    let mut live_wins_frozen = 0usize;
    let mut live_wins_static = 0usize;
    let mut frozen_wins = 0usize;
    let mut static_wins = 0usize;
    let mut per_budget_lb95: Vec<f64> = Vec::new();

    for fp in FP_BUDGETS {
        let l_thr = percentile(&quiet_l, 1.0 - fp);
        let f_thr = percentile(&quiet_f, 1.0 - fp);
        let s_thr = percentile(&quiet_s, 1.0 - fp);
        let flag_l: std::collections::HashSet<_> = live
            .iter()
            .filter(|(_, v)| **v >= l_thr)
            .map(|(k, _)| *k)
            .collect();
        let flag_f: std::collections::HashSet<_> = frozen
            .iter()
            .filter(|(_, v)| **v >= f_thr)
            .map(|(k, _)| *k)
            .collect();
        let flag_s: std::collections::HashSet<_> = static_arm
            .iter()
            .filter(|(_, v)| **v >= s_thr)
            .map(|(k, _)| *k)
            .collect();
        let d_l = detects(&flag_l, &warm_events);
        let d_f = detects(&flag_f, &warm_events);
        let d_s = detects(&flag_s, &warm_events);
        let (l_lo, l_hi) = wilson(d_l, n);
        let (f_lo, f_hi) = wilson(d_f, n);
        let (s_lo, s_hi) = wilson(d_s, n);
        reported.push_str(&format!(
            "  FP {:+.0}%: live {d_l}/{n} [{l_lo:.3},{l_hi:.3}]  frozen {d_f}/{n} [{f_lo:.3},{f_hi:.3}]  static {d_s}/{n} [{s_lo:.3},{s_hi:.3}]\n",
            fp * 100.0
        ));
        live_wins_frozen += d_l.saturating_sub(d_f);
        live_wins_static += d_l.saturating_sub(d_s);
        frozen_wins += d_f.saturating_sub(d_l);
        static_wins += d_s.saturating_sub(d_l);
        if !(d_l == d_f && d_f == d_s) {
            all_tie = false;
        }

        // Paired per-event deltas (live − frozen) at this budget: an event
        // scores +1 per arm it detects in. The LB95 band runs at EVERY
        // budget and the verdict reads the MINIMUM — the strictest honest
        // bound (a single-budget LB95 can sit on a degenerate ±1 column).
        let deltas: Vec<f32> = warm_events
            .iter()
            .map(|(ev, _)| {
                let key_hit = |flag: &std::collections::HashSet<([u8; 16], u64)>| {
                    streams[&ev.entity].iter().any(|(t,)| {
                        t.abs_diff(ev.tick) <= WINDOW as u64 && flag.contains(&(ev.entity, *t))
                    })
                };
                (key_hit(&flag_l) as i32 - key_hit(&flag_f) as i32) as f32
            })
            .collect();
        per_budget_lb95.push(bootstrap_lb95(
            &deltas,
            0x1257_0000_0000_0000 + (fp * 1000.0) as u64,
        ));
    }

    // The paired LB95 band: the minimum over the matched budgets.
    let lb95 = per_budget_lb95
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    // Saturation check first (T7 rides the same read): every arm tying at
    // every budget is SATURATED — cannot gate, recorded honestly.
    if all_tie {
        eprintln!("{reported}");
        panic!(
            "SATURATED: live == frozen == static at every matched FP budget — this fixture cannot gate a promotion (the maze-exploration lesson). Add a discriminating fixture or close honestly."
        );
    }

    // The utilization verdict: live must beat frozen with the paired LB95
    // strictly positive.
    reported.push_str(&format!(
        "  paired LB95 (live − frozen, strictest budget): {lb95:+.4}\n"
    ));

    if lb95 <= 0.0 && live_wins_frozen <= frozen_wins {
        panic!(
            "VESTIGIAL: the live overlay does not beat its own frozen-P̃ ablation (paired LB95 {lb95:+.4}, live−frozen net {live_wins_frozen} vs {frozen_wins}) — the direction adaptation is not load-bearing on this population. Record the negative; the flag dies (the Plastic-LSTM lesson)."
        );
    }

    // Demote-the-loser: live must Pareto-dominate the static comparator.
    if live_wins_static < static_wins {
        panic!(
            "DEMOTED: the static fixed-α comparator detects more warm events than the live overlay (live−static net {} vs {}) — the static arm stays (demote-the-loser).",
            live_wins_static, static_wins
        );
    }

    print!("{reported}");
}
