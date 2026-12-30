// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;

use vllm_kv_cache::{BlockId, BlockPool, BlockTable, CacheKey, PrefixCache, allocate_fresh};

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
    let mut table = BlockTable::new();
    assert!(table.is_empty());
    let (a, b, c) = (BlockId(73), BlockId(0), BlockId(10));
    table.append(2, &[a, b]);
    assert_eq!(table.remove(2), Some(a));
    assert_eq!(table.remove(2), None);
    assert_eq!(table.remove(6), None);
    table.append(4, &[c]);
    assert_eq!(table.slots(), &[None, None, None, Some(b), Some(c)]);
    assert_eq!(table.get(table.len()), None);
}

#[test]
#[should_panic]
fn removed_positions_cannot_be_rebound() {
    let mut table = BlockTable::new();
    table.append(0, &[BlockId(7)]);
    table.remove(0);
    table.append(0, &[BlockId(8)]);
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
fn touch_removes_arbitrary_free_blocks_and_counts_repeats() {
    let mut pool = BlockPool::new(5);
    let ids = pool.allocate(5).unwrap();
    let [a, b, c, d, e] = ids[..] else {
        unreachable!()
    };
    pool.free(&ids);
    pool.touch(&[c, a, e, c]);
    assert_eq!(pool.num_free(), 2);
    assert!(pool.allocate(3).is_none());
    assert_allocates_only(&mut pool, &[b, d]);
    pool.free(&[c]);
    assert_eq!(pool.block(c).unwrap().ref_cnt(), 1);
    assert_eq!(pool.allocate(1), None);
    pool.free(&[d, a, e, b, c]);
    assert_allocates_only(&mut pool, &ids);
}

// Compare the free set to independent reference counts for every sequence of four touches.
#[test]
fn free_set_matches_reference_counts() {
    for mut pattern in 0..4usize.pow(4) {
        let mut pool = BlockPool::new(4);
        let ids = pool.allocate(4).unwrap();
        pool.free(&ids);
        let mut counts = [0; 4];
        let mut released = Vec::new();
        for _ in 0..4 {
            let i = pattern % 4;
            pattern /= 4;
            pool.touch(&[ids[i]]);
            counts[i] += 1;
            released.push(ids[i]);
            assert_eq!(pool.num_free(), counts.iter().filter(|&&c| c == 0).count());
            for (&id, count) in ids.iter().zip(counts) {
                let block = pool.block(id).unwrap();
                assert_eq!(block.id(), id);
                assert_eq!(block.ref_cnt(), count);
                assert_eq!(pool.is_free(id), count == 0);
            }
        }
        let untouched: Vec<_> = ids
            .iter()
            .zip(counts)
            .filter_map(|(&id, count)| (count == 0).then_some(id))
            .collect();
        assert_allocates_only(&mut pool, &untouched);
        pool.free(&released);
        pool.free(&untouched);
        assert_allocates_only(&mut pool, &ids);
    }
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
fn cached_prefix_survives_release_until_overwritten() {
    let mut pool = BlockPool::new(2);
    let mut cache = PrefixCache::new();
    let k = key(0, 1);
    let first = allocate_fresh(&mut pool, &mut cache, 2).unwrap();
    cache.publish(k.clone(), first[0]);
    pool.free(&first);

    let hit = cache.lookup(&k).next().unwrap();
    assert_eq!(pool.num_free(), 2);
    pool.touch(&[hit]);
    assert!(allocate_fresh(&mut pool, &mut cache, 2).is_none());
    assert_eq!(cache.lookup(&k).next(), Some(hit));

    let fresh = allocate_fresh(&mut pool, &mut cache, 1).unwrap();
    let mut request = BlockTable::new();
    request.append(0, &[hit]);
    request.append(1, &fresh);
    assert_ne!(request.get(0), request.get(1));

    // The offload keeps the source alive after the sliding window advances.
    pool.touch(&[hit]);
    pool.free(&[request.remove(0).unwrap()]);
    assert!(pool.allocate(1).is_none());
    pool.free(&[hit]);
    assert_eq!(cache.lookup(&k).next(), Some(hit));
    assert_eq!(allocate_fresh(&mut pool, &mut cache, 1).unwrap(), [hit]);
    assert!(cache.lookup(&k).next().is_none());
}
