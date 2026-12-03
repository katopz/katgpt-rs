//! Issue 1257 T6 (G4, early ride) — PlasticOverlay apply zero-allocation
//! gate.
//!
//! The apply path must not allocate after warmup: `P̃` and `G` are caller
//! buffers, all work is arithmetic over them plus the overlay's
//! construction-time `w`. The sanctioned readout
//! [`SyncBank::second_moment_into`] streams the packed slab with no scratch.
//!
//! Separate test binary (the `sync_bank_alloc_check` convention):
//! `#[global_allocator]` is crate-binary-unique.

use katgpt_types::plastic_overlay::PlasticOverlay;
use katgpt_types::sync_bank::{SYNC_BANK_LADDER, SyncBank};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// One test per alloc-check binary (the house convention — parallel threads
/// over one global counter would count each other's windows).
#[test]
fn plastic_overlay_apply_zero_alloc() {
    // ── D=8/K=3 production shape ──
    let mut w = vec![0.0f32; 64];
    for i in 0..8 {
        w[i * 8 + i] = 1.0;
        if i + 1 < 8 {
            w[i * 8 + i + 1] = 0.25;
        }
    }
    let ov = PlasticOverlay::<8, 3>::new(&w, 0);
    let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];
    let z = [0.5f32; 8];

    // Warmup: everything that allocates lands here.
    for _ in 0..16 {
        bank.observe(&z);
        ov.apply_into(&bank, &mut p, &mut g, true);
    }

    let alloc_before = ALLOC_COUNT.load(Ordering::Relaxed);
    let dealloc_before = DEALLOC_COUNT.load(Ordering::Relaxed);

    let mut sink = 0.0f32;
    for tick in 0..10_000u32 {
        let mut zz = [0.0f32; 8];
        for (i, v) in zz.iter_mut().enumerate() {
            *v = 0.5 + ((tick + i as u32) % 7) as f32 * 0.01;
        }
        bank.observe(&zz);
        let applied = ov.apply_into(&bank, &mut p, &mut g, true);
        sink += g[0] + applied.arm + applied.dose_norm;
    }
    std::hint::black_box(sink);

    let alloc_delta = ALLOC_COUNT.load(Ordering::Relaxed) - alloc_before;
    let dealloc_delta = DEALLOC_COUNT.load(Ordering::Relaxed) - dealloc_before;
    assert_eq!(
        alloc_delta, 0,
        "observe+apply allocated {alloc_delta} times in 10k iterations (expected 0)"
    );
    assert_eq!(
        dealloc_delta, 0,
        "observe+apply deallocated {dealloc_delta} times in 10k iterations (expected 0)"
    );

    // ── D=64/K=3: the large-belief shape stays allocation-free too ──
    let mut w64 = vec![0.0f32; 64 * 64];
    for i in 0..64 {
        w64[i * 64 + i] = 1.0;
        if i + 1 < 64 {
            w64[i * 64 + i + 1] = 0.25;
        }
    }
    let ov64 = PlasticOverlay::<64, 3>::new(&w64, 2);
    let mut big = SyncBank::<64, 3>::new(SYNC_BANK_LADDER);
    let mut p64 = vec![0.0f32; 64 * 64];
    let mut g64 = vec![0.0f32; 64 * 64];
    let zb = [0.5f32; 64];
    for _ in 0..16 {
        big.observe(&zb);
        ov64.apply_into(&big, &mut p64, &mut g64, true);
    }
    let alloc_before = ALLOC_COUNT.load(Ordering::Relaxed);
    let mut sink = 0.0f32;
    for tick in 0..1_000u32 {
        let mut zz = [0.0f32; 64];
        for (i, v) in zz.iter_mut().enumerate() {
            *v = 0.5 + ((tick + i as u32) % 11) as f32 * 0.005;
        }
        big.observe(&zz);
        let applied = ov64.apply_into(&big, &mut p64, &mut g64, true);
        sink += g64[0] + applied.arm;
    }
    std::hint::black_box(sink);
    let alloc_delta = ALLOC_COUNT.load(Ordering::Relaxed) - alloc_before;
    assert_eq!(
        alloc_delta, 0,
        "D=64 apply allocated {alloc_delta} times (expected 0)"
    );
}
