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

    fn acquire(&mut self) -> (was_free: bool)
        requires old(self).ref_cnt < usize::MAX,
        ensures
            final(self).id == old(self).id,
            final(self).ref_cnt == old(self).ref_cnt + 1,
            was_free == (old(self).ref_cnt == 0),
    {
        assert!(self.ref_cnt < usize::MAX);
        self.ref_cnt += 1;
        self.ref_cnt == 1
    }

    fn release(&mut self) -> (is_free: bool)
        requires old(self).ref_cnt > 0,
        ensures
            final(self).id == old(self).id,
            final(self).ref_cnt + 1 == old(self).ref_cnt,
            is_free == (final(self).ref_cnt == 0),
    {
        assert!(self.ref_cnt > 0);
        self.ref_cnt -= 1;
        self.ref_cnt == 0
    }
}

spec fn indexed(free: Seq<BlockId>, position: Seq<u32>) -> bool {
    forall|j: int| 0 <= j < free.len() ==> {
        let i = #[trigger] free[j].0 as int;
        &&& i < position.len()
        &&& position[i] == j
    }
}

fn remove_free(free: &mut Vec<BlockId>, position: &mut Vec<u32>, id: BlockId)
    requires
        indexed(old(free)@, old(position)@),
        old(free)@.contains(id),
    ensures
        indexed(final(free)@, final(position)@),
        final(position).len() == old(position).len(),
        final(free).len() + 1 == old(free).len(),
        forall|b: BlockId| final(free)@.contains(b) == (old(free)@.contains(b) && b != id),
{
    proof { old(free)@.lemma_contains_to_index(id); }
    let pos = position[id.0 as usize];
    free.swap_remove(pos as usize);
    if (pos as usize) < free.len() {
        let moved = free[pos as usize];
        position.set(moved.0 as usize, pos);
    }
    assert forall|b: BlockId| free@.contains(b) == (old(free)@.contains(b) && b != id) by {
        if free@.contains(b) {
            let j = free@.lemma_contains_to_index(b);
            if j == pos {
                assert(old(free)@[free.len() as int] == b);
            } else {
                assert(old(free)@[j] == b);
            }
        }
        if old(free)@.contains(b) && b != id {
            let j = old(free)@.lemma_contains_to_index(b);
            if j == free.len() {
                assert(free@[pos as int] == b);
            } else {
                assert(free@[j] == b);
            }
        }
    }
}

} // verus!

/// A fixed set of physical blocks. Each occurrence in a batch counts separately.
pub struct BlockPool {
    blocks: Vec<Block>,
    free: Vec<BlockId>,
    // Only valid for idle blocks: free[position[id]] == id.
    position: Vec<u32>,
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
            position: (0..count).collect(),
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
    /// Use [`crate::allocate_fresh`] when a prefix index is enabled.
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        let start = self.free.len().checked_sub(n)?;
        let ids = self.free.split_off(start);
        for &id in &ids {
            self.blocks[id.0 as usize].acquire();
        }
        Some(ids)
    }

    /// Acquire existing contents. Callers must hold a reference or validate a current hit.
    pub fn touch(&mut self, ids: &[BlockId]) {
        for &id in ids {
            let i = id.0 as usize;
            if self.blocks[i].acquire() {
                remove_free(&mut self.free, &mut self.position, id);
            }
        }
    }

    /// Return one owned reference per ID. The last release makes a block reusable.
    pub fn free(&mut self, ids: &[BlockId]) {
        for &id in ids {
            let i = id.0 as usize;
            if self.blocks[i].release() {
                self.position[i] = self.free.len() as u32;
                self.free.push(id);
            }
        }
    }
}
