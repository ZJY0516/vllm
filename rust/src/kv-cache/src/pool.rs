// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

use crate::BlockId;

verus! {

/// Persistent metadata for one physical block, including when it is idle.
#[derive(Debug)]
pub struct Block {
    id: BlockId,
    ref_cnt: usize,
}

impl View for Block {
    type V = (BlockId, usize);

    closed spec fn view(&self) -> Self::V {
        (self.id, self.ref_cnt)
    }
}

impl Block {
    pub fn id(&self) -> (id: BlockId)
        ensures id == self@.0,
    {
        self.id
    }

    pub fn ref_cnt(&self) -> (count: usize)
        ensures count == self@.1,
    {
        self.ref_cnt
    }

    fn acquire(&mut self)
        requires old(self).ref_cnt < usize::MAX,
        ensures
            final(self).id == old(self).id,
            final(self).ref_cnt == old(self).ref_cnt + 1,
    {
        assert!(self.ref_cnt < usize::MAX);
        self.ref_cnt += 1;
    }

    fn release(&mut self) -> (last: bool)
        requires old(self).ref_cnt > 0,
        ensures
            final(self).id == old(self).id,
            final(self).ref_cnt + 1 == old(self).ref_cnt,
            last == (final(self).ref_cnt == 0),
    {
        assert!(self.ref_cnt > 0);
        self.ref_cnt -= 1;
        self.ref_cnt == 0
    }
}

fn take_free(free: &mut Vec<BlockId>, n: usize) -> (result: Option<Vec<BlockId>>)
    ensures
        result.is_none() == (n > old(free).len()),
        result.is_none() ==> final(free)@ == old(free)@,
        result.is_some() ==> result.unwrap().len() == n,
        result.is_some() ==> final(free)@ + result.unwrap()@ == old(free)@,
{
    if n > free.len() {
        return None;
    }
    let start = free.len() - n;
    let ids = free.split_off(start);
    assert(free@ + ids@ =~= old(free)@);
    Some(ids)
}

} // verus!

/// A fixed set of physical blocks. Each occurrence in a batch counts separately.
pub struct BlockPool {
    blocks: Vec<Block>,
    free: Vec<BlockId>,
}

impl BlockPool {
    /// Create an idle pool with a capacity representable by 32-bit block IDs.
    pub fn new(num_blocks: usize) -> Self {
        let count = u32::try_from(num_blocks).expect("too many KV blocks");
        let blocks = (0..count)
            .map(|i| Block {
                id: BlockId(i),
                ref_cnt: 0,
            })
            .collect();
        Self {
            blocks,
            free: (0..count).map(BlockId).collect(),
        }
    }

    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id.0 as usize)
    }

    pub fn num_free(&self) -> usize {
        self.free.len()
    }

    pub fn is_free(&self, id: BlockId) -> bool {
        self.block(id).is_some_and(|block| block.ref_cnt() == 0)
    }

    /// Acquire one reference per new block, or leave the pool unchanged on exhaustion.
    /// Use [`crate::KVCacheManager`] when a prefix index is enabled.
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        let ids = take_free(&mut self.free, n)?;
        for &id in &ids {
            self.acquire(id);
        }
        Some(ids)
    }

    /// Add references to live blocks. A standalone pool cannot revive a free ID.
    pub fn touch(&mut self, ids: &[BlockId]) {
        for &id in ids {
            assert!(!self.is_free(id), "cannot touch an unallocated block");
            self.acquire(id);
        }
    }

    /// Return one owned reference per ID to an uncached pool.
    pub fn free(&mut self, ids: &[BlockId]) {
        for &id in ids {
            if self.release(id) {
                self.recycle(id);
            }
        }
    }

    // The manager decides where the last reference goes.
    pub(crate) fn release(&mut self, id: BlockId) -> bool {
        self.blocks[id.0 as usize].release()
    }

    pub(crate) fn acquire(&mut self, id: BlockId) {
        self.blocks[id.0 as usize].acquire();
    }

    pub(crate) fn recycle(&mut self, id: BlockId) {
        debug_assert!(self.is_free(id));
        self.free.push(id);
    }
}
