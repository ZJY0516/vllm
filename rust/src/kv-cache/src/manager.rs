// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

use crate::{Block, BlockId, BlockPool, CacheKey, PrefixCache};

verus! {

fn eviction_count(free: usize, evictable: usize, n: usize) -> (result: Option<usize>)
    ensures
        result.is_none() == (n > free + evictable),
        result.is_some() ==> result.unwrap() <= evictable,
        result.is_some() ==> result.unwrap() == if n > free { n - free } else { 0 },
{
    let needed = n.saturating_sub(free);
    if needed > evictable { None } else { Some(needed) }
}

} // verus!

/// Coordinates physical references and full-block prefix reuse in one pool.
pub struct KVCacheManager {
    pool: BlockPool,
    cache: PrefixCache,
}

impl KVCacheManager {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            pool: BlockPool::new(num_blocks),
            cache: PrefixCache::new(),
        }
    }

    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.pool.block(id)
    }

    /// Blocks immediately writable without eviction.
    pub fn num_free(&self) -> usize {
        self.pool.num_free()
    }

    /// Idle cached blocks that can be reclaimed under pressure.
    pub fn num_evictable(&self) -> usize {
        self.cache.num_evictable()
    }

    /// Total writable capacity including inactive prefixes.
    pub fn num_available(&self) -> usize {
        self.num_free() + self.num_evictable()
    }

    /// Reclaim only the shortfall. Failure leaves both the pool and the index intact.
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        let needed = eviction_count(self.num_free(), self.num_evictable(), n)?;
        for _ in 0..needed {
            self.pool.recycle(self.cache.evict_oldest());
        }
        self.pool.allocate(n)
    }

    /// Pin live blocks or current prefix hits before allocating writable blocks.
    pub fn touch(&mut self, ids: &[BlockId]) {
        for &id in ids {
            if self.pool.is_free(id) {
                assert!(self.cache.pin(id), "cannot touch an unallocated block");
            }
            self.pool.acquire(id);
        }
    }

    /// The last release makes a published block evictable and any other block free.
    pub fn free(&mut self, ids: &[BlockId]) {
        for &id in ids {
            if self.pool.release(id) && !self.cache.mark_evictable(id) {
                self.pool.recycle(id);
            }
        }
    }

    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_ {
        self.cache.lookup(key)
    }

    /// The caller holds a reference and has completed all writes to this block.
    pub fn publish(&mut self, key: CacheKey, id: BlockId) {
        assert!(self.block(id).is_some_and(|block| block.ref_cnt() > 0));
        self.cache.publish(key, id);
    }

    /// Invalidate this block's aliases without releasing any live references.
    pub fn evict(&mut self, id: BlockId) {
        if self.cache.invalidate(id) {
            self.pool.recycle(id);
        }
    }
}
