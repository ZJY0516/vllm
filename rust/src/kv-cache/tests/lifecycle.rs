// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;

use vllm_kv_cache::{BlockId, BlockPool, CacheKey, KVCacheManager, OwnerId, PrefixCache};

fn request(id: usize) -> OwnerId {
    (0, id)
}

fn offload(id: usize) -> OwnerId {
    (1, id)
}

fn assert_allocates_only(pool: &mut BlockPool, expected: &[BlockId]) {
    let ids = pool.allocate(expected.len()).unwrap();
    assert_eq!(ids.len(), expected.len());
    assert_eq!(
        ids.into_iter().collect::<HashSet<_>>(),
        expected.iter().copied().collect()
    );
    assert_eq!(pool.num_free(), 0);
}

fn key(group_id: usize, digest: u8) -> CacheKey {
    CacheKey {
        group_id,
        hash: vec![digest; 32],
    }
}

#[test]
fn sliding_window_preserves_logical_positions() {
    let mut manager = KVCacheManager::new(3);
    let ids = manager.allocate(request(1), 2, 2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    assert_eq!(manager.remove(request(1), 2), Some(a));
    assert_eq!(manager.remove(request(1), 2), None);
    assert_eq!(manager.remove(request(1), 6), None);
    let c = manager.allocate(request(1), 4, 1).unwrap()[0];
    assert_eq!(
        manager.blocks(request(1)),
        [None, None, None, Some(b), Some(c)]
    );
    manager.free(request(1));
    manager.free(request(1));
    assert!(manager.blocks(request(1)).is_empty());
    assert_eq!(manager.num_free(), 3);
}

#[test]
#[should_panic]
fn removed_positions_cannot_be_rebound() {
    let mut manager = KVCacheManager::new(1);
    manager.allocate(request(1), 0, 1).unwrap();
    manager.remove(request(1), 0);
    manager.allocate(request(1), 0, 1).unwrap();
}

#[test]
fn empty_pool_and_empty_batches() {
    let mut pool = BlockPool::new(0);
    assert!(pool.block(BlockId(0)).is_none());
    assert!(!pool.is_free(BlockId(0)));
    pool.touch(&[]);
    pool.free(&[]);
    assert_eq!(pool.allocate(0), Some(vec![]));
    assert_eq!(pool.allocate(1), None);
    assert_eq!(pool.num_free(), 0);
}

#[test]
#[should_panic]
fn a_second_release_cannot_wrap_the_counter() {
    let mut pool = BlockPool::new(1);
    let ids = pool.allocate(1).unwrap();
    pool.free(&ids);
    pool.free(&ids);
}

#[test]
fn uncached_pool_only_shares_live_blocks() {
    let mut pool = BlockPool::new(3);
    let ids = pool.allocate(3).unwrap();
    let a = ids[0];
    pool.touch(&[a, a]);
    pool.free(&ids);
    assert_eq!(pool.block(a).unwrap().ref_cnt(), 2);
    assert!(pool.allocate(3).is_none());
    assert_allocates_only(&mut pool, &ids[1..]);
    pool.free(&[a, a]);
    assert_allocates_only(&mut pool, &[a]);
}

#[test]
#[should_panic(expected = "cannot touch an unallocated block")]
fn uncached_pool_rejects_free_ids() {
    let mut pool = BlockPool::new(1);
    let ids = pool.allocate(1).unwrap();
    pool.free(&ids);
    pool.touch(&ids);
}

#[test]
fn prefix_index_keeps_groups_replicas_and_aliases_distinct() {
    let mut cache = PrefixCache::new();
    let (a, b, c) = (BlockId(4), BlockId(13), BlockId(25));
    let (k, alias, other_group) = (key(0, 1), key(0, 2), key(1, 1));
    cache.publish(k.clone(), a);
    cache.publish(k.clone(), a);
    cache.publish(k.clone(), b);
    cache.publish(alias.clone(), a);
    cache.publish(other_group.clone(), c);
    assert_eq!(cache.lookup(&k).count(), 2);
    assert_eq!(
        cache.lookup(&k).collect::<HashSet<_>>(),
        HashSet::from([a, b])
    );
    cache.evict(a);
    cache.evict(a);
    assert_eq!(cache.lookup(&k).collect::<Vec<_>>(), [b]);
    assert!(cache.lookup(&alias).next().is_none());
    assert_eq!(cache.lookup(&other_group).collect::<Vec<_>>(), [c]);
}

#[test]
fn allocate_uses_free_blocks_before_evicting_exactly_the_shortfall() {
    let mut manager = KVCacheManager::new(4);
    let ids = manager.allocate(request(0), 0, 4).unwrap();
    let [a, b, c, d] = ids[..] else {
        unreachable!()
    };
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 2), b);
    manager.publish(key(0, 3), c);
    manager.free(request(0));
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 3));

    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [d]);
    assert_eq!(manager.lookup(&key(0, 1)).next(), Some(a));
    manager.free(request(1));
    let allocated = manager.allocate(request(1), 0, 3).unwrap();
    assert_eq!(
        allocated.into_iter().collect::<HashSet<_>>(),
        HashSet::from([a, b, d])
    );
    assert!(manager.lookup(&key(0, 1)).next().is_none());
    assert!(manager.lookup(&key(0, 2)).next().is_none());
    assert_eq!(manager.lookup(&key(0, 3)).next(), Some(c));
    assert_eq!((manager.num_free(), manager.num_evictable()), (0, 1));
}

#[test]
fn lookup_is_a_probe_but_a_new_last_release_refreshes_eviction_order() {
    let mut manager = KVCacheManager::new(2);
    let ids = manager.allocate(request(0), 0, 2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 2), b);
    manager.free(request(0));
    manager.touch(request(2), 0, &[a, a]);
    assert_eq!(manager.num_evictable(), 1);
    manager.remove(request(2), 0);
    assert_eq!(manager.num_evictable(), 1);
    manager.free(request(2));
    assert_eq!(manager.lookup(&key(0, 2)).next(), Some(b));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [b]);
    assert_eq!(manager.lookup(&key(0, 1)).next(), Some(a));
}

#[test]
fn failed_allocation_keeps_cached_replicas_and_their_order() {
    let mut manager = KVCacheManager::new(3);
    let ids = manager.allocate(request(0), 0, 3).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 1), b);
    manager.publish(key(0, 2), a);
    manager.remove(request(0), 0);
    manager.remove(request(0), 1);
    assert_eq!(manager.allocate(request(1), 0, 0), Some(vec![]));
    assert_eq!(manager.allocate(request(1), 0, 3), None);
    assert_eq!(manager.num_available(), 2);
    assert_eq!(manager.lookup(&key(0, 1)).count(), 2);
    assert_eq!(manager.lookup(&key(0, 2)).next(), Some(a));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [a]);
    assert!(manager.lookup(&key(0, 2)).next().is_none());
    assert_eq!(manager.lookup(&key(0, 1)).next(), Some(b));
}

#[test]
fn explicit_eviction_recycles_only_idle_blocks_once() {
    let mut manager = KVCacheManager::new(2);
    let ids = manager.allocate(request(0), 0, 2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(1, 1), b);
    manager.remove(request(0), 0);
    manager.evict(a);
    manager.evict(a);
    manager.evict(b);
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 0));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [a]);
    assert!(manager.allocate(request(1), 1, 1).is_none());
    manager.free(request(0));
    assert_eq!(manager.allocate(request(1), 1, 1).unwrap(), [b]);
}

#[test]
fn offload_protects_a_prefix_after_window_removal() {
    let mut manager = KVCacheManager::new(1);
    let id = manager.allocate(request(0), 0, 1).unwrap()[0];
    manager.publish(key(0, 1), id);
    manager.free(request(0));
    assert_eq!(manager.num_free(), 0);
    assert_eq!(manager.num_available(), 1);

    let hit = manager.lookup(&key(0, 1)).next().unwrap();
    manager.touch(request(2), 0, &[hit]);
    manager.touch(offload(7), 0, &[hit]);
    assert_eq!(manager.remove(request(2), 0), Some(hit));
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 1);
    assert_eq!(manager.allocate(request(1), 0, 1), None);
    manager.free(offload(7));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [id]);
    assert!(manager.lookup(&key(0, 1)).next().is_none());
}

#[test]
fn removing_and_releasing_middle_candidates_preserves_other_replicas() {
    let mut manager = KVCacheManager::new(4);
    let ids = manager.allocate(request(0), 0, 4).unwrap();
    let [a, b, c, d] = ids[..] else {
        unreachable!()
    };
    let k = key(0, 1);
    for &id in &ids {
        manager.publish(k.clone(), id);
    }
    manager.free(request(0));
    manager.touch(request(2), 0, &[b, b]);
    manager.evict(c);
    manager.free(request(2));
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 3));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [c]);
    for (index, id) in [a, d, b].into_iter().enumerate() {
        assert_eq!(manager.allocate(request(1), index + 1, 1).unwrap(), [id]);
        assert!(!manager.lookup(&k).any(|hit| hit == id));
        assert_eq!(manager.lookup(&k).count(), manager.num_available());
    }
    assert!(manager.allocate(request(3), 0, 1).is_none());
}

#[test]
fn counts_request_slots_and_task_occurrences_independently() {
    let mut manager = KVCacheManager::new(2);
    let ids = manager.allocate(request(1), 0, 2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.touch(request(2), 1, &[a, a]);
    manager.touch(offload(1), 0, &[a, b, a]);
    manager.touch(offload(2), 0, &[b]);
    assert_eq!(manager.blocks(offload(1)), [Some(a), Some(b), Some(a)]);
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 5);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 3);
    assert_eq!(manager.blocks(request(2)), [None, Some(a), Some(a)]);

    manager.free(request(1));
    manager.remove(request(2), 1);
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 3);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 2);
    assert_eq!(manager.allocate(request(2), 3, 1), None);
    assert_eq!(manager.blocks(request(2)), [None, None, Some(a)]);
    manager.free(request(2));
    assert_eq!(manager.num_available(), 0);
    manager.free(offload(1));
    assert!(manager.blocks(offload(1)).is_empty());
    manager.free(offload(1));
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 0);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 1);
    assert_eq!(manager.num_evictable(), 1);
    manager.free(offload(2));
    assert_eq!(manager.num_free(), 1);
    assert_eq!(manager.num_available(), 2);
}

#[test]
fn task_can_revive_an_idle_prefix_without_a_request() {
    let mut manager = KVCacheManager::new(1);
    let id = manager.allocate(request(1), 0, 1).unwrap()[0];
    manager.publish(key(0, 1), id);
    manager.free(request(1));
    manager.touch(offload(7), 0, &[id]);
    assert_eq!(manager.num_evictable(), 0);
    manager.evict(id);
    assert!(manager.allocate(request(1), 0, 1).is_none());
    manager.free(offload(7));
    assert_eq!(manager.allocate(request(1), 0, 1).unwrap(), [id]);
    manager.touch(offload(7), 0, &[id]);
    manager.free(offload(7));
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 1);
}
