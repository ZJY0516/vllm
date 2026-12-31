// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_kv_cache::{CacheKey, CachePolicy, KVCacheManager, Pattern, Step};

fn full() -> CachePolicy {
    CachePolicy {
        pattern: Pattern::Full,
        width: 4,
    }
}

fn step(end: usize, limit: usize) -> Step {
    Step {
        end,
        limit,
        checkpoints: vec![],
    }
}

fn key() -> CacheKey {
    CacheKey {
        group_id: 0,
        hash: vec![0, 1],
    }
}

#[test]
fn requests_share_group_widths_and_advance_independently() {
    let window = CachePolicy {
        pattern: Pattern::Sliding(8),
        width: 2,
    };
    let mut m = KVCacheManager::new(3, vec![full(), window]);
    let mut a = m.open(vec![0, 0]);
    let b = m.open(vec![2, 4]);
    assert_eq!(b.cursor(), &[8, 8]);
    let grant = m.prepare(&mut a, vec![step(4, 4), step(4, 4)]).unwrap();
    assert_eq!(grant.blocks.len(), 3);
    m.commit(&mut a);
    assert_eq!(a.cursor(), &[4, 4]);
    assert_eq!(b.cursor(), &[8, 8]);
    m.clear(&mut a);
}

#[test]
#[should_panic]
fn manager_rejects_an_invalid_group_before_open() {
    KVCacheManager::new(1, vec![CachePolicy { width: 0, ..full() }]);
}

#[test]
#[should_panic]
fn open_requires_one_prefix_per_group() {
    let m = KVCacheManager::new(1, vec![full(), full()]);
    let _ = m.open(vec![0]);
}

#[test]
fn prefix_restore_shares_but_lookup_and_rejected_prepare_do_not() {
    let mut m = KVCacheManager::new(2, vec![full()]);
    let mut a = m.open(vec![0]);
    let mut b = m.open(vec![1]);
    let first = m.prepare(&mut a, vec![step(4, 4)]).unwrap();
    let x = first.blocks[0];
    m.commit(&mut a);
    m.publish_prefix(&a, (0, 0), key());

    assert!(m.prepare(&mut b, vec![step(5, 5)]).is_none());
    assert_eq!(b.block((0, 0)), None);
    assert_eq!(m.lookup(&key()), Some(x));
    assert_eq!(m.block(x).unwrap().ref_cnt(), 1);
    m.reuse(&mut b, (0, 0), &key(), x);
    assert_eq!(m.block(x).unwrap().ref_cnt(), 2);

    let tail = m.prepare(&mut a, vec![step(5, 8)]).unwrap().blocks[0];
    assert!(m.prepare(&mut b, vec![step(5, 5)]).is_none());
    assert!(a.is_pending());
    assert!(!b.is_pending());
    assert_eq!(b.block((0, 0)), Some(x));
    assert_eq!(b.block((0, 1)), None);
    m.abort(&mut a);
    assert_eq!(a.cursor(), &[4]);
    assert_eq!(a.block((0, 1)), Some(tail));
    m.clear(&mut a);
    assert_eq!(a.cursor(), &[0]);
    assert_eq!(m.block(x).unwrap().ref_cnt(), 1);
    let retry = m.prepare(&mut b, vec![step(5, 5)]).unwrap();
    assert_eq!(retry.positions, [(0, 1)]);
    assert_eq!(retry.blocks, [tail]);
    m.commit(&mut b);
    m.clear(&mut b);
    assert_eq!((m.num_free(), m.num_evictable()), (1, 1));
}

#[test]
fn rejection_does_not_apply_tentative_releases_or_grow_another_group() {
    let chunk = CachePolicy {
        pattern: Pattern::Chunked(4),
        width: 4,
    };
    let mut m = KVCacheManager::new(2, vec![chunk, full()]);
    let mut q = m.open(vec![0, 0]);
    m.prepare(&mut q, vec![step(4, 4), step(4, 4)]).unwrap();
    m.commit(&mut q);
    let x = q.block((0, 0)).unwrap();
    m.publish_prefix(&q, (0, 0), key());
    assert!(m.prepare(&mut q, vec![step(5, 5), step(5, 5)]).is_none());
    assert_eq!(q.block((0, 0)), Some(x));
    assert_eq!(q.block((1, 1)), None);
    assert_eq!(m.block(x).unwrap().ref_cnt(), 1);
    assert_eq!(m.lookup(&key()), Some(x));
    assert_eq!(q.cursor(), &[4, 4]);

    let grant = m.prepare(&mut q, vec![step(5, 5), step(4, 4)]).unwrap();
    assert_eq!(grant.positions, [(0, 1)]);
    assert_eq!(grant.blocks, [x]);
    assert_eq!(q.block((0, 0)), None);
    m.commit(&mut q);
    assert!(m.lookup(&key()).is_none());
    m.clear(&mut q);
}

#[test]
fn external_task_prevents_recycling_until_last_release() {
    let window = CachePolicy {
        pattern: Pattern::Sliding(1),
        width: 2,
    };
    let mut m = KVCacheManager::new(1, vec![window]);
    let mut q = m.open(vec![0]);
    let x = m.prepare(&mut q, vec![step(2, 2)]).unwrap().blocks[0];
    m.commit(&mut q);
    m.touch(&[x, x]);
    m.free(&[x]);
    assert!(m.prepare(&mut q, vec![step(3, 3)]).is_none());
    assert_eq!(m.block(x).unwrap().ref_cnt(), 2);
    m.free(&[x]);
    let grant = m.prepare(&mut q, vec![step(3, 3)]).unwrap();
    assert_eq!(grant.blocks, [x]);
    m.commit(&mut q);
    m.clear(&mut q);
}

#[test]
fn abort_keeps_reservations_and_retry_requires_exclusive_access() {
    let mut m = KVCacheManager::new(2, vec![full()]);
    let mut q = m.open(vec![0]);
    let grant = m.prepare(&mut q, vec![step(3, 8)]).unwrap();
    assert_eq!(grant.positions, [(0, 0), (0, 1)]);
    m.abort(&mut q);
    assert_eq!(q.cursor(), &[0]);
    let x = grant.blocks[1];
    m.touch(&[x]);
    assert!(m.prepare(&mut q, vec![step(3, 8)]).is_none());
    m.free(&[x]);
    assert!(m.prepare(&mut q, vec![step(3, 8)]).unwrap().blocks.is_empty());
    m.commit(&mut q);
    assert!(m.prepare(&mut q, vec![step(4, 4)]).unwrap().blocks.is_empty());
    m.commit(&mut q);
    m.publish_prefix(&q, (0, 0), key());
    m.evict_prefix(&q, grant.blocks[0]);
    assert!(m.lookup(&key()).is_none());
    assert_eq!(q.block((0, 0)), Some(grant.blocks[0]));
    m.clear(&mut q);
}

#[test]
fn recurrent_keeps_only_checkpoints_final_state_and_lookahead() {
    let recurrent = CachePolicy {
        pattern: Pattern::Recurrent,
        width: 1,
    };
    let mut m = KVCacheManager::new(4, vec![recurrent]);
    let mut q = m.open(vec![0]);
    let mut work = step(8, 9);
    work.checkpoints = vec![4, 1, 4, 7];
    let grant = m.prepare(&mut q, vec![work]).unwrap();
    assert_eq!(grant.positions, [(0, 1), (0, 4), (0, 7), (0, 8)]);
    m.commit(&mut q);
    let next = m.prepare(&mut q, vec![step(9, 9)]).unwrap();
    assert!(next.blocks.is_empty());
    assert_eq!(q.block((0, 1)), None);
    assert_eq!(q.block((0, 4)), None);
    assert_eq!(q.block((0, 7)), Some(grant.blocks[2]));
    m.commit(&mut q);
    m.clear(&mut q);
    assert_eq!(m.num_available(), 4);
}

#[test]
fn lookup_falls_back_to_the_remaining_replica_without_acquiring_it() {
    let mut m = KVCacheManager::new(2, vec![full()]);
    let mut a = m.open(vec![0]);
    let mut b = m.open(vec![0]);
    let mut reader = m.open(vec![1]);
    let x = m.prepare(&mut a, vec![step(4, 4)]).unwrap().blocks[0];
    let y = m.prepare(&mut b, vec![step(4, 4)]).unwrap().blocks[0];
    for request in [&mut a, &mut b] {
        m.commit(request);
        m.publish_prefix(request, (0, 0), key());
        m.clear(request);
    }

    let first = m.lookup(&key()).unwrap();
    assert!([x, y].contains(&first));
    m.evict_prefix(&reader, first);
    let remaining = m.lookup(&key()).unwrap();
    assert_eq!(remaining, if first == x { y } else { x });
    assert_eq!(m.block(remaining).unwrap().ref_cnt(), 0);
    m.reuse(&mut reader, (0, 0), &key(), remaining);
    assert_eq!(m.block(remaining).unwrap().ref_cnt(), 1);
    m.evict_prefix(&reader, remaining);
    assert!(m.lookup(&key()).is_none());
    m.clear(&mut reader);
    assert_eq!(m.num_free(), 2);
}

#[test]
#[should_panic]
fn stale_hit_cannot_be_reused_after_eviction() {
    let mut m = KVCacheManager::new(1, vec![full()]);
    let mut a = m.open(vec![0]);
    let mut b = m.open(vec![1]);
    let x = m.prepare(&mut a, vec![step(4, 4)]).unwrap().blocks[0];
    m.commit(&mut a);
    m.publish_prefix(&a, (0, 0), key());
    let hit = m.lookup(&key()).unwrap();
    m.evict_prefix(&a, x);
    m.reuse(&mut b, (0, 0), &key(), hit);
}

#[test]
fn window_crosses_a_partial_block_and_an_empty_step_does_not_write() {
    let window = CachePolicy {
        pattern: Pattern::Sliding(3),
        width: 4,
    };
    let mut m = KVCacheManager::new(2, vec![window]);
    let mut q = m.open(vec![0]);
    let ids = m.prepare(&mut q, vec![step(5, 8)]).unwrap().blocks;
    m.commit(&mut q);
    assert!(m.prepare(&mut q, vec![step(5, 5)]).unwrap().blocks.is_empty());
    m.commit(&mut q);
    assert_eq!(q.block((0, 0)), Some(ids[0]));
    assert!(m.prepare(&mut q, vec![step(6, 6)]).unwrap().blocks.is_empty());
    m.commit(&mut q);
    let reuse = m.prepare(&mut q, vec![step(9, 9)]).unwrap();
    assert_eq!(reuse.positions, [(0, 2)]);
    assert_eq!(reuse.blocks, [ids[0]]);
    assert_eq!(q.block((0, 0)), None);
    m.commit(&mut q);
    m.clear(&mut q);
}

#[test]
#[should_panic]
fn a_partial_tail_is_not_publishable() {
    let mut m = KVCacheManager::new(1, vec![full()]);
    let mut q = m.open(vec![0]);
    m.prepare(&mut q, vec![step(3, 3)]).unwrap();
    m.commit(&mut q);
    m.publish_prefix(&q, (0, 0), key());
}
