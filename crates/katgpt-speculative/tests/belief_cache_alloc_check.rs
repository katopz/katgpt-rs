//! One test per binary because the allocation counter is process-wide.
#[path = "common/allocated.rs"]
mod allocated;
use katgpt_speculative::belief_cache::LatentTransitionCache;
use std::hint::black_box;

#[test]
fn warm_key_lookups_do_not_allocate_across_the_cutoff() {
    let cache = LatentTransitionCache::new(8);
    let hidden = [1.0; 16];
    let embedding = [2.0; 17];
    cache.insert(&hidden, &embedding[..16], vec![7.0; 16]);
    let lookup = |n| cache.get(black_box(&hidden), black_box(&embedding[..n]));
    assert!(lookup(16).is_some());

    // A hit returns an owned copy. Verify that the counter sees exactly that copy.
    let before = allocated::bytes();
    let hit = black_box(lookup(16)).unwrap();
    assert_eq!(allocated::bytes() - before, 64);
    assert_eq!(hit, [7.0; 16]);

    let other = [3.0; 16];
    for n in [15, 16, 17] {
        let before = allocated::bytes();
        for _ in 0..1024 {
            assert!(
                cache
                    .get(black_box(&other), black_box(&embedding[..n]))
                    .is_none()
            );
        }
        assert_eq!(allocated::bytes(), before, "embedding length {n}");
    }
    assert_eq!(cache.misses(), 3072);
}
