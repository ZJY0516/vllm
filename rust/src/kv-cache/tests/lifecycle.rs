// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;

use vllm_kv_cache::{BlockId, BlockPool, CacheKey, KVCacheManager, PrefixCache};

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
    assert!([a, b].contains(&cache.lookup(&k).unwrap()));
    cache.evict(a);
    cache.evict(a);
    assert_eq!(cache.lookup(&k), Some(b));
    assert!(cache.lookup(&alias).is_none());
    assert_eq!(cache.lookup(&other_group), Some(c));
}

#[test]
fn allocate_uses_free_blocks_before_evicting_exactly_the_shortfall() {
    let mut manager = KVCacheManager::new(4, vec![]);
    let ids = manager.allocate(4).unwrap();
    let [a, b, c, d] = ids[..] else {
        unreachable!()
    };
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 2), b);
    manager.publish(key(0, 3), c);
    manager.free(&[d, a, b, c]);
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 3));

    assert_eq!(manager.allocate(1).unwrap(), [d]);
    assert_eq!(manager.lookup(&key(0, 1)), Some(a));
    manager.free(&[d]);
    let allocated = manager.allocate(3).unwrap();
    assert_eq!(
        allocated.into_iter().collect::<HashSet<_>>(),
        HashSet::from([a, b, d])
    );
    assert!(manager.lookup(&key(0, 1)).is_none());
    assert!(manager.lookup(&key(0, 2)).is_none());
    assert_eq!(manager.lookup(&key(0, 3)), Some(c));
    assert_eq!((manager.num_free(), manager.num_evictable()), (0, 1));
}

#[test]
fn lookup_is_a_probe_but_a_new_last_release_refreshes_eviction_order() {
    let mut manager = KVCacheManager::new(2, vec![]);
    let ids = manager.allocate(2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 2), b);
    manager.free(&ids);
    manager.touch(&[a, a]);
    assert_eq!(manager.num_evictable(), 1);
    manager.free(&[a]);
    assert_eq!(manager.num_evictable(), 1);
    manager.free(&[a]);
    assert_eq!(manager.lookup(&key(0, 2)), Some(b));
    assert_eq!(manager.allocate(1).unwrap(), [b]);
    assert_eq!(manager.lookup(&key(0, 1)), Some(a));
}

#[test]
fn failed_allocation_keeps_cached_replicas_and_their_order() {
    let mut manager = KVCacheManager::new(3, vec![]);
    let ids = manager.allocate(3).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(0, 1), b);
    manager.publish(key(0, 2), a);
    manager.free(&[a, b]);
    assert_eq!(manager.allocate(0), Some(vec![]));
    assert_eq!(manager.allocate(3), None);
    assert_eq!(manager.num_available(), 2);
    assert!([a, b].contains(&manager.lookup(&key(0, 1)).unwrap()));
    assert_eq!(manager.lookup(&key(0, 2)), Some(a));
    assert_eq!(manager.allocate(1).unwrap(), [a]);
    assert!(manager.lookup(&key(0, 2)).is_none());
    assert_eq!(manager.lookup(&key(0, 1)), Some(b));
}

#[test]
fn explicit_eviction_recycles_only_idle_blocks_once() {
    let mut manager = KVCacheManager::new(2, vec![]);
    let ids = manager.allocate(2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.publish(key(1, 1), b);
    manager.free(&[a]);
    manager.evict(a);
    manager.evict(a);
    manager.evict(b);
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 0));
    assert_eq!(manager.allocate(1).unwrap(), [a]);
    assert!(manager.allocate(1).is_none());
    manager.free(&[b]);
    assert_eq!(manager.allocate(1).unwrap(), [b]);
}

#[test]
fn in_flight_offload_protects_a_prefix_after_window_removal() {
    let mut manager = KVCacheManager::new(1, vec![]);
    let ids = manager.allocate(1).unwrap();
    let id = ids[0];
    manager.publish(key(0, 1), id);
    manager.free(&ids);
    assert_eq!(manager.num_free(), 0);
    assert_eq!(manager.num_available(), 1);

    let hit = manager.lookup(&key(0, 1)).unwrap();
    let request = [hit];
    let transfer = [hit];
    manager.touch(&request);
    manager.touch(&transfer);
    manager.free(&request);
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 1);
    assert_eq!(manager.allocate(1), None);
    manager.free(&transfer);
    assert_eq!(manager.allocate(1).unwrap(), [id]);
    assert!(manager.lookup(&key(0, 1)).is_none());
}

#[test]
fn removing_and_releasing_middle_candidates_preserves_other_replicas() {
    let mut manager = KVCacheManager::new(4, vec![]);
    let ids = manager.allocate(4).unwrap();
    let [a, b, c, d] = ids[..] else {
        unreachable!()
    };
    let k = key(0, 1);
    for &id in &ids {
        manager.publish(k.clone(), id);
    }
    manager.free(&ids);
    manager.touch(&[b, b]);
    manager.evict(c);
    manager.free(&[b, b]);
    assert_eq!((manager.num_free(), manager.num_evictable()), (1, 3));
    assert_eq!(manager.allocate(1).unwrap(), [c]);
    let order = [a, d, b];
    for (i, &id) in order.iter().enumerate() {
        assert_eq!(manager.allocate(1).unwrap(), [id]);
        let remaining = &order[i + 1..];
        let hit = manager.lookup(&k);
        assert_eq!(hit.is_none(), remaining.is_empty());
        if let Some(x) = hit {
            assert!(remaining.contains(&x));
        }
    }
    assert!(manager.allocate(1).is_none());
}

#[test]
fn empty_batches_leave_the_manager_unchanged() {
    let mut manager = KVCacheManager::new(0, vec![]);
    assert_eq!(manager.allocate(0), Some(vec![]));
    manager.touch(&[]);
    manager.free(&[]);
    assert_eq!(manager.num_available(), 0);
    assert!(manager.allocate(1).is_none());
}

#[test]
fn shared_batches_can_be_split_and_returned_in_any_order() {
    let mut manager = KVCacheManager::new(2, vec![]);
    let ids = manager.allocate(2).unwrap();
    let (a, b) = (ids[0], ids[1]);
    manager.publish(key(0, 1), a);
    manager.touch(&[a, a]);
    manager.touch(&[a, b, a]);
    manager.touch(&[b]);
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 5);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 3);

    manager.free(&[b, a, a]);
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 3);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 2);
    assert!(manager.allocate(1).is_none());
    manager.free(&[a, a, a, b]);
    assert_eq!(manager.block(a).unwrap().ref_cnt(), 0);
    assert_eq!(manager.block(b).unwrap().ref_cnt(), 1);
    assert_eq!(manager.num_evictable(), 1);
    manager.free(&[b]);
    assert_eq!(manager.num_free(), 1);
    assert_eq!(manager.num_available(), 2);
}

#[test]
fn offload_can_pin_an_idle_prefix_without_a_request() {
    let mut manager = KVCacheManager::new(1, vec![]);
    let ids = manager.allocate(1).unwrap();
    let id = ids[0];
    manager.publish(key(0, 1), id);
    manager.free(&ids);
    manager.touch(&ids);
    assert_eq!(manager.num_evictable(), 0);
    manager.evict(id);
    assert!(manager.allocate(1).is_none());
    manager.free(&ids);
    assert_eq!(manager.allocate(1).unwrap(), [id]);
}

#[test]
fn sliding_window_releases_only_the_expired_prefix() {
    let mut manager = KVCacheManager::new(3, vec![]);
    let ids = manager.allocate(3).unwrap();
    manager.free(&ids[..1]);
    assert_eq!(manager.allocate(1).unwrap(), ids[..1]);
    assert!(manager.allocate(1).is_none());
    manager.free(&ids[1..]);
    assert_eq!(manager.num_available(), 2);
}
