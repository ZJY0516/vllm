// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

use crate::BlockId;

verus! {

broadcast use vstd::seq_lib::lemma_seq_contains_after_push;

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

pub(crate) proof fn count_step<T>(ids: Seq<T>, i: int)
    requires 0 <= i < ids.len(),
    ensures
        ids.contains(ids[i]),
        ids.take(i).to_multiset().count(ids[i]) < ids.to_multiset().count(ids[i]),
        ids.take(i + 1).to_multiset() == ids.take(i).to_multiset().insert(ids[i]),
{
    ids.lemma_take_succ_push(i);
    vstd::seq_lib::to_multiset_build(ids.take(i), ids[i]);
    let prefix = ids.take(i + 1);
    let rest = ids.skip(i + 1);
    assert(prefix + rest == ids);
    vstd::seq_lib::lemma_multiset_commutative(prefix, rest);
}

fn take_free(free: &mut Vec<BlockId>, n: usize) -> (result: Option<Vec<BlockId>>)
    ensures
        result.is_none() == (n > old(free).len()),
        result.is_none() ==> *final(free) == *old(free),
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

/// A fixed set of physical blocks. Each occurrence in a batch counts separately.
pub struct BlockPool {
    blocks: Vec<Block>,
    free: Vec<BlockId>,
}

impl BlockPool {
    pub(crate) proof fn live_is_valid(&self, id: BlockId)
        requires self.refs(id) > 0,
        ensures self.valid(id),
    {}

    pub(crate) proof fn unique_stack(&self)
        requires self.well_formed(),
        ensures self.stack().no_duplicates(),
    {}

    pub closed spec fn size(&self) -> nat { self.blocks@.len() }

    pub closed spec fn stack(&self) -> Seq<BlockId> { self.free@ }

    pub open spec fn valid(&self, id: BlockId) -> bool { id.0 < self.size() }

    pub closed spec fn refs(&self, id: BlockId) -> nat {
        if self.valid(id) { self.blocks@[id.0 as int].ref_cnt as nat } else { 0 }
    }

    pub closed spec fn well_formed(&self) -> bool {
        &&& forall|i: int| #![auto] 0 <= i < self.size() ==> self.blocks@[i].id.0 == i
        &&& self.stack().no_duplicates()
        &&& forall|id: BlockId| #[trigger] self.stack().contains(id) ==>
            self.valid(id) && self.refs(id) == 0
    }

    /// Create an idle pool with a capacity representable by 32-bit block IDs.
    pub fn new(num_blocks: usize) -> (pool: Self)
        requires num_blocks <= u32::MAX,
        ensures
            pool.well_formed(),
            pool.uncached(),
            pool.stack().len() == num_blocks,
            pool.size() == num_blocks,
            forall|id: BlockId| pool.refs(id) == 0,
            forall|id: BlockId| #![auto] pool.stack().contains(id) == pool.valid(id),
    {
        assert!(num_blocks <= u32::MAX as usize);
        let mut blocks: Vec<Block> = Vec::with_capacity(num_blocks);
        let mut free: Vec<BlockId> = Vec::with_capacity(num_blocks);
        let mut i = 0;
        while i < num_blocks
            invariant
                i <= num_blocks <= u32::MAX,
                blocks.len() == i, free.len() == i,
                forall|j: int| #![auto] 0 <= j < i ==> (blocks@[j]).id.0 == j
                    && blocks@[j].ref_cnt == 0 && free@[j].0 == j,
            decreases num_blocks - i,
        {
            let id = BlockId(i as u32);
            blocks.push(Block { id, ref_cnt: 0 });
            free.push(id);
            i += 1;
        }
        assert forall|id: BlockId| #![auto] id.0 < num_blocks implies
            free@.contains(id) by {
            assert(free@[id.0 as int] == id);
        }
        Self { blocks, free }
    }

    pub fn block(&self, id: BlockId) -> (block: Option<&Block>)
        ensures
            block.is_some() == self.valid(id),
            block.is_some() ==> block.unwrap()@.1 == self.refs(id),
            self.well_formed() && block.is_some() ==> block.unwrap()@.0 == id,
    {
        self.blocks.get(id.0 as usize)
    }

    pub fn num_free(&self) -> (n: usize)
        ensures n == self.stack().len(),
    {
        self.free.len()
    }

    pub fn is_free(&self, id: BlockId) -> (zero: bool)
        ensures zero == (self.valid(id) && self.refs(id) == 0),
    {
        match self.block(id) {
            Some(block) => block.ref_cnt() == 0,
            None => false,
        }
    }

    /// Acquire one reference per new block, or leave the pool unchanged on exhaustion.
    /// Use [`crate::KVCacheManager`] when a prefix index is enabled.
    pub fn allocate(&mut self, n: usize) -> (result: Option<Vec<BlockId>>)
        requires old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).size() == old(self).size(),
            old(self).uncached() ==> final(self).uncached(),
            result.is_none() == (n > old(self).stack().len()),
            result.is_none() ==> *final(self) == *old(self),
            result.is_some() ==> {
                let ids = result.unwrap()@;
                &&& ids.len() == n
                &&& ids.no_duplicates()
                &&& final(self).stack() + ids == old(self).stack()
                &&& forall|id: BlockId| #![auto] ids.contains(id) ==>
                    old(self).stack().contains(id)
                &&& forall|id: BlockId| #[trigger] final(self).stack().contains(id) ==
                    (old(self).stack().contains(id) && !ids.contains(id))
                &&& forall|id: BlockId| #![auto] final(self).refs(id) ==
                    if ids.contains(id) { 1 } else { old(self).refs(id) }
            },
    {
        let ids = take_free(&mut self.free, n)?;
        proof { crate::split_unique(self.stack(), ids@); }
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), ids.len() == n,
                old(self).well_formed(), self.well_formed(),
                self.size() == old(self).size(),
                self.stack() + ids@ == old(self).stack(),
                forall|id: BlockId| #![auto] self.refs(id) ==
                    if ids@.take(i as int).contains(id) { 1 }
                    else { old(self).refs(id) },
            decreases ids.len() - i,
        {
            let id = ids[i];
            proof {
                crate::split_unique(self.stack(), ids@);
                assert(ids@.contains(id));
                assert(old(self).stack().contains(id));
                assert(!ids@.take(i as int).contains(id)) by {
                    if ids@.take(i as int).contains(id) {
                        let j = ids@.take(i as int).lemma_contains_to_index(id);
                        assert(ids@[j] == id);
                    }
                }
                ids@.lemma_take_succ_push(i as int);
            }
            self.acquire(id);
            i += 1;
        }
        proof { crate::split_unique(self.stack(), ids@); }
        assert(ids@.take(i as int) == ids@);
        Some(ids)
    }

    pub open spec fn uncached(&self) -> bool {
        &&& self.well_formed()
        &&& forall|id: BlockId| #[trigger] self.stack().contains(id)
            == (self.valid(id) && self.refs(id) == 0)
    }

    pub open spec fn can_touch(&self, ids: Seq<BlockId>) -> bool {
        forall|id: BlockId| #[trigger] ids.contains(id) ==> {
            &&& self.valid(id)
            &&& !self.stack().contains(id)
            &&& self.refs(id) + ids.to_multiset().count(id) <= usize::MAX
        }
    }

    pub open spec fn can_free(&self, ids: Seq<BlockId>) -> bool {
        forall|id: BlockId| #[trigger] ids.contains(id) ==>
            self.valid(id) && ids.to_multiset().count(id) <= self.refs(id)
    }

    pub open spec fn gained(&self, before: &Self, ids: Seq<BlockId>) -> bool {
        forall|id: BlockId| #[trigger] self.refs(id)
            == before.refs(id) + ids.to_multiset().count(id)
    }

    /// Add references to live blocks. A standalone pool cannot revive a free ID.
    #[verifier::loop_isolation(false)]
    pub fn touch(&mut self, ids: &[BlockId])
        requires
            old(self).uncached(),
            old(self).can_touch(ids@),
        ensures
            final(self).uncached(),
            final(self).size() == old(self).size(),
            final(self).gained(old(self), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.uncached(),
                self.size() == old(self).size(),
                self.gained(old(self), ids@.take(i as int)),
            decreases ids.len() - i,
        {
            let id = ids[i];
            proof { count_step(ids@, i as int); }
            assert!(!self.is_free(id), "cannot touch an unallocated block");
            self.acquire(id);
            i += 1;
        }
        assert(ids@.take(i as int) == ids@);
    }

    /// Return one owned reference per ID to an uncached pool.
    #[verifier::loop_isolation(false)]
    pub fn free(&mut self, ids: &[BlockId])
        requires
            old(self).uncached(),
            old(self).can_free(ids@),
        ensures
            final(self).uncached(),
            final(self).size() == old(self).size(),
            old(self).gained(final(self), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.uncached(),
                self.size() == old(self).size(),
                old(self).gained(self, ids@.take(i as int)),
            decreases ids.len() - i,
        {
            let id = ids[i];
            proof { count_step(ids@, i as int); }
            if self.release(id) {
                self.recycle(id);
            }
            i += 1;
        }
        assert(ids@.take(i as int) == ids@);
    }

    // The manager decides where the last reference goes.
    pub(crate) fn release(&mut self, id: BlockId) -> (last: bool)
        requires old(self).well_formed(), old(self).valid(id), old(self).refs(id) > 0,
        ensures
            final(self).well_formed(),
            final(self).size() == old(self).size(),
            final(self).stack() == old(self).stack(),
            final(self).refs(id) + 1 == old(self).refs(id),
            last == (final(self).refs(id) == 0),
            forall|b: BlockId| b != id ==> final(self).refs(b) == old(self).refs(b),
    {
        self.blocks[id.0 as usize].release()
    }

    pub(crate) fn acquire(&mut self, id: BlockId)
        requires
            old(self).well_formed(), old(self).valid(id),
            !old(self).stack().contains(id), old(self).refs(id) < usize::MAX,
        ensures
            final(self).well_formed(),
            final(self).size() == old(self).size(),
            final(self).stack() == old(self).stack(),
            final(self).refs(id) == old(self).refs(id) + 1,
            forall|b: BlockId| b != id ==> final(self).refs(b) == old(self).refs(b),
    {
        self.blocks[id.0 as usize].acquire();
    }

    pub(crate) fn recycle(&mut self, id: BlockId)
        requires
            old(self).well_formed(), old(self).valid(id),
            !old(self).stack().contains(id), old(self).refs(id) == 0,
        ensures
            final(self).well_formed(),
            final(self).size() == old(self).size(),
            final(self).stack() == old(self).stack().push(id),
            forall|b: BlockId| final(self).refs(b) == old(self).refs(b),
    {
        debug_assert!(self.is_free(id));
        self.free.push(id);
        assert(self.stack().no_duplicates());
        assert forall|b: BlockId| #![auto] self.stack().contains(b) implies
            self.valid(b) && self.refs(b) == 0 by {}
    }
}

} // verus!
