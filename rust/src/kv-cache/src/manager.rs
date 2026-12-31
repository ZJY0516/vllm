// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use vstd::prelude::*;

use crate::ownership::{append, take_slot};
use crate::{Block, BlockId, BlockPool, CacheKey, PrefixCache, RequestId, TaskId};

verus! {

#[cfg(verus_keep_ghost)]
use crate::ownership::{appended, occurrences, removed, row, split_row};
#[cfg(verus_keep_ghost)]
use vstd::std_specs::hash::hash_map_inv;

fn eviction_count(free: usize, evictable: usize, n: usize) -> (result: Option<usize>)
    ensures
        result.is_none() == (n > free + evictable),
        result.is_some() ==> result.unwrap() <= evictable,
        result.is_some() ==> result.unwrap() == if n > free { n - free } else { 0 },
{
    let needed = n.saturating_sub(free);
    if needed > evictable { None } else { Some(needed) }
}

/// Coordinates physical references and full-block prefix reuse in one pool.
pub struct KVCacheManager {
    pool: BlockPool,
    cache: PrefixCache,
    req_to_blocks: HashMap<RequestId, Vec<Option<BlockId>>>,
    in_flight: HashMap<TaskId, Vec<BlockId>>,
}

impl KVCacheManager {
    pub closed spec fn pool(&self) -> BlockPool { self.pool }

    pub closed spec fn cache(&self) -> PrefixCache { self.cache }

    pub open spec fn available(&self) -> nat {
        self.pool().stack().len() + self.cache().queue().len()
    }

    pub closed spec fn requests(&self) -> Map<RequestId, Vec<Option<BlockId>>> {
        self.req_to_blocks@
    }

    pub closed spec fn tasks(&self) -> Map<TaskId, Vec<BlockId>> {
        self.in_flight@
    }

    pub open spec fn slots(&self, req: RequestId) -> Seq<Option<BlockId>> {
        row(self.requests(), req)
    }

    pub open spec fn actual_refs(&self, id: BlockId) -> nat {
        occurrences(self.requests()).count(Some(id))
            + occurrences(self.tasks()).count(id)
    }

    pub open spec fn consistent(&self) -> bool {
        &&& self.storage_consistent()
        &&& forall|id: BlockId| #[trigger] self.pool().refs(id) == self.actual_refs(id)
    }

    pub closed spec fn maps_valid(&self) -> bool {
        hash_map_inv(&self.req_to_blocks) && hash_map_inv(&self.in_flight)
    }

    pub open spec fn storage_consistent(&self) -> bool {
        let pool = self.pool();
        let cache = self.cache();
        &&& self.maps_valid()
        &&& pool.well_formed()
        &&& cache.well_formed()
        &&& pool.size() <= usize::MAX
        &&& forall|id: BlockId| #[trigger] cache.links().contains_key(id) ==>
            pool.valid(id)
        &&& forall|id: BlockId| #[trigger] pool.stack().contains(id) ==
            (pool.valid(id) && pool.refs(id) == 0 && !cache.cached(id))
        &&& forall|id: BlockId| #[trigger] cache.queue().contains(id) ==
            (pool.refs(id) == 0 && cache.cached(id))
    }

    pub proof fn live_iff_owned(&self, id: BlockId)
        requires self.consistent(),
        ensures
            self.pool().refs(id) > 0 ==> self.pool().valid(id),
            (self.pool().refs(id) > 0) == (
                (exists|r: RequestId| self.requests().contains_key(r)
                    && #[trigger] self.requests()[r]@.contains(Some(id)))
                || (exists|t: TaskId| self.tasks().contains_key(t)
                    && #[trigger] self.tasks()[t]@.contains(id))
            ),
    {
        crate::ownership::has_owner(self.requests(), Some(id));
        crate::ownership::has_owner(self.tasks(), id);
        if self.pool.refs(id) > 0 { self.pool.live_is_valid(id); }
    }

    pub proof fn hit_is_reusable(&self, key: (usize, Seq<u8>), id: BlockId)
        requires self.consistent(), self.cache().hits(key).contains(id),
        ensures
            self.pool().valid(id),
            !self.pool().stack().contains(id),
            self.cache().queue().contains(id) == (self.pool().refs(id) == 0),
    {
        self.cache.hit_iff_linked(key, id);
    }

    pub fn new(num_blocks: usize) -> (m: Self)
        requires num_blocks <= u32::MAX, crate::key_model(),
        ensures
            m.consistent(), m.requests() == Map::empty(), m.tasks() == Map::empty(),
            m.pool().size() == num_blocks, m.available() == num_blocks,
    {
        Self {
            pool: BlockPool::new(num_blocks),
            cache: PrefixCache::new(),
            req_to_blocks: HashMap::new(),
            in_flight: HashMap::new(),
        }
    }

    pub fn block(&self, id: BlockId) -> (b: Option<&Block>)
        requires self.consistent(),
        ensures
            b.is_some() == self.pool().valid(id),
            b.is_some() ==> b.unwrap()@.1 == self.actual_refs(id),
            b.is_some() ==> b.unwrap()@.0 == id
                && b.unwrap()@.1 == self.pool().refs(id),
    {
        self.pool.block(id)
    }

    /// Read logical positions, including holes. An unknown request has no slots.
    pub fn blocks(&self, req: RequestId) -> (slots: &[Option<BlockId>])
        requires self.consistent(),
        ensures slots@ == self.slots(req),
    {
        match self.req_to_blocks.get(&req) {
            Some(slots) => slots.as_slice(),
            None => &[],
        }
    }

    /// Blocks immediately writable without eviction.
    pub fn num_free(&self) -> (n: usize)
        ensures n == self.pool().stack().len(),
    {
        self.pool.num_free()
    }

    /// Idle cached blocks that can be reclaimed under pressure.
    pub fn num_evictable(&self) -> (n: usize)
        ensures n == self.cache().queue().len(),
    {
        self.cache.num_evictable()
    }

    /// Total writable capacity including inactive prefixes.
    pub fn num_available(&self) -> (n: usize)
        requires self.consistent(),
        ensures
            n == self.available(), n <= self.pool().size(),
            n == (self.pool().stack() + self.cache().queue()).to_set().len(),
            forall|id: BlockId| #![auto]
                (self.pool().stack() + self.cache().queue()).contains(id)
                == (self.pool().valid(id) && self.pool().refs(id) == 0),
    {
        proof {
            broadcast use vstd::seq_lib::lemma_seq_concat_contains_all_elements;
            self.pool.unique_stack();
            self.cache.unique_queue();
            let ids = self.pool.stack() + self.cache.queue();
            let indices = ids.map_values(|id: BlockId| id.0 as int);
            let all = Set::<int>::range(0, self.pool.size() as int);
            assert forall|i: int| #![auto] 0 <= i < ids.len() implies
                self.pool.valid(ids[i]) by {
                if i < self.pool.stack().len() {
                    assert(self.pool.stack()[i] == ids[i]);
                    assert(self.pool.stack().contains(ids[i]));
                } else {
                    assert(self.cache.queue()[i - self.pool.stack().len()] == ids[i]);
                    assert(self.cache.queue().contains(ids[i]));
                }
            }
            let free = self.pool.stack();
            let idle = self.cache.queue();
            assert forall|i: int, j: int| 0 <= i < j < ids.len() implies
                ids[i] != ids[j] by {
                if j < free.len() {
                    assert(free[i] != free[j]);
                } else if i >= free.len() {
                    assert(idle[i - free.len()] != idle[j - free.len()]);
                } else {
                    assert(free.contains(ids[i]));
                    assert(idle.contains(ids[j]));
                }
            }
            assert(ids.no_duplicates());
            ids.unique_seq_to_set();
            ids.lemma_no_duplicates_injective(|id: BlockId| id.0 as int);
            indices.unique_seq_to_set();
            indices.to_set_ensures();
            vstd::set_lib::range_set_properties(0int, self.pool.size() as int);
            assert(indices.to_set().subset_of(all));
            vstd::set_lib::lemma_len_subset(indices.to_set(), all);
        }
        self.num_free() + self.num_evictable()
    }

    /// Allocate and bind n new blocks. Insufficient capacity leaves all state intact.
    pub fn allocate(
        &mut self, req: RequestId, index: usize, n: usize,
    ) -> (result: Option<Vec<BlockId>>)
        requires
            old(self).consistent(),
            old(self).slots(req).len() <= index, index + n <= usize::MAX,
        ensures
            final(self).consistent(),
            final(self).tasks() == old(self).tasks(),
            final(self).requests().remove(req) == old(self).requests().remove(req),
            final(self).pool().size() == old(self).pool().size(),
            result.is_none() == (n > old(self).available()),
            result.is_none() ==> *final(self) == *old(self),
            result.is_some() ==> {
                let ids = result.unwrap()@;
                let deficit = if n > old(self).pool().stack().len() {
                    n - old(self).pool().stack().len()
                } else { 0 };
                &&& appended(old(self).slots(req), final(self).slots(req), index, ids)
                &&& ids.len() == n
                &&& ids.no_duplicates()
                &&& final(self).available() + n == old(self).available()
                &&& final(self).cache().queue()
                    == old(self).cache().queue().skip(deficit)
                &&& forall|id: BlockId| #![auto] ids.contains(id) ==> {
                    &&& old(self).pool().valid(id)
                    &&& old(self).pool().refs(id) == 0
                    &&& final(self).pool().refs(id) == 1
                    &&& !final(self).cache().cached(id)
                }
                &&& forall|id: BlockId| #![auto] !ids.contains(id) ==> {
                    &&& final(self).pool().refs(id) == old(self).pool().refs(id)
                    &&& final(self).cache().cached(id) == old(self).cache().cached(id)
                    &&& old(self).cache().cached(id) ==>
                        final(self).cache().links()[id] == old(self).cache().links()[id]
                }
            },
    {
        assert!(index >= self.blocks(req).len() && n <= usize::MAX - index);
        let needed = eviction_count(self.num_free(), self.num_evictable(), n)?;
        let mut i = 0;
        while i < needed
            invariant
                i <= needed <= old(self).cache.queue().len(),
                self.consistent(),
                self.requests() == old(self).requests(),
                self.tasks() == old(self).tasks(),
                self.pool.size() == old(self).pool.size(),
                forall|id: BlockId| self.pool.refs(id) == old(self).pool.refs(id),
                self.pool.stack().len() == old(self).pool.stack().len() + i,
                self.cache.queue() == old(self).cache.queue().skip(i as int),
                i == 0 ==> self.cache.links() == old(self).cache.links(),
                forall|id: BlockId| !(#[trigger] self.pool.stack().contains(id)) ==> {
                    &&& self.cache.cached(id) == old(self).cache.cached(id)
                    &&& old(self).cache.cached(id) ==>
                        self.cache.links()[id] == old(self).cache.links()[id]
                },
            decreases needed - i,
        {
            broadcast use vstd::seq_lib::lemma_seq_contains_after_push;
            self.reclaim_one();
            assert(self.cache.queue() =~= old(self).cache.queue().skip(i + 1));
            i += 1;
        }
        let ghost stack = self.pool.stack();
        assert(stack.len() >= n);
        let blocks = self.pool.allocate(n).expect("capacity checked");
        let ghost ids = blocks@;
        assert forall|id: BlockId| #![auto] !ids.contains(id) implies
            self.cache.cached(id) == old(self).cache.cached(id) by {
            if stack.contains(id) {
                assert(self.pool.stack().len() > 0);
                assert(needed == 0);
            }
        }
        proof {
            ids.lemma_multiset_has_no_duplicates();
            broadcast use vstd::seq_lib::to_multiset_contains;
            assert(self.pool.gained(&old(self).pool, ids));
        }
        append(&mut self.req_to_blocks, req, index, blocks.as_slice());
        Some(blocks)
    }

    fn reclaim_one(&mut self)
        requires old(self).consistent(), old(self).cache.queue().len() > 0,
        ensures
            final(self).consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool.size() == old(self).pool.size(),
            forall|b: BlockId| final(self).pool.refs(b) == old(self).pool.refs(b),
            final(self).pool.stack()
                == old(self).pool.stack().push(old(self).cache.queue()[0]),
            final(self).cache.links()
                == old(self).cache.links().remove(old(self).cache.queue()[0]),
            final(self).cache.queue() == old(self).cache.queue().drop_first(),
    {
        let oldest = self.cache.oldest();
        proof {
            self.cache.unique_queue();
            crate::prefix::remove_candidate(self.cache.queue(), oldest);
            assert(self.cache.queue().contains(oldest));
        }
        self.evict(oldest);
    }

    fn touch_one(&mut self, id: BlockId)
        requires
            old(self).storage_consistent(), old(self).pool.valid(id),
            !old(self).pool.stack().contains(id), old(self).pool.refs(id) < usize::MAX,
        ensures
            final(self).storage_consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool.size() == old(self).pool.size(),
            final(self).cache.links() == old(self).cache.links(),
            final(self).cache.queue() == old(self).cache.queue().remove_value(id),
            final(self).pool.refs(id) == old(self).pool.refs(id) + 1,
            forall|b: BlockId| b != id ==>
                final(self).pool.refs(b) == old(self).pool.refs(b),
    {
        proof {
            self.cache.unique_queue();
            crate::prefix::remove_candidate(self.cache.queue(), id);
        }
        if self.pool.is_free(id) {
            assert!(self.cache.pin(id), "cannot touch an unallocated block");
        }
        self.pool.acquire(id);
    }

    fn free_one(&mut self, id: BlockId)
        requires
            old(self).storage_consistent(),
            old(self).pool.valid(id), old(self).pool.refs(id) > 0,
        ensures
            final(self).storage_consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool.size() == old(self).pool.size(),
            final(self).cache.links() == old(self).cache.links(),
            final(self).pool.refs(id) + 1 == old(self).pool.refs(id),
            final(self).cache.queue() == if old(self).pool.refs(id) == 1
                && old(self).cache.cached(id) {
                old(self).cache.queue().push(id)
            } else { old(self).cache.queue() },
            forall|b: BlockId| b != id ==>
                final(self).pool.refs(b) == old(self).pool.refs(b),
    {
        broadcast use vstd::seq_lib::lemma_seq_contains_after_push;
        if self.pool.release(id) && !self.cache.mark_evictable(id) {
            self.pool.recycle(id);
        }
    }

    /// Pin live blocks or current prefix hits before allocating writable blocks.
    #[verifier::loop_isolation(false)]
    fn acquire_refs(&mut self, ids: &[BlockId])
        requires
            old(self).storage_consistent(),
            old(self).pool().can_touch(ids@),
        ensures
            final(self).storage_consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            final(self).pool().gained(&old(self).pool(), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.storage_consistent(),
                self.requests() == old(self).requests(),
                self.tasks() == old(self).tasks(),
                self.pool().size() == old(self).pool().size(),
                self.cache().links() == old(self).cache().links(),
                self.pool().gained(&old(self).pool(), ids@.take(i as int)),
            decreases ids.len() - i,
        {
            let id = ids[i];
            proof { crate::pool::count_step(ids@, i as int); }
            self.touch_one(id);
            i += 1;
        }
        assert(ids@.take(i as int) == ids@);
    }

    /// The last release makes a published block evictable and any other block free.
    #[verifier::loop_isolation(false)]
    fn release_refs(&mut self, ids: &[BlockId])
        requires
            old(self).storage_consistent(),
            old(self).pool().can_free(ids@),
        ensures
            final(self).storage_consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            old(self).pool().gained(&final(self).pool(), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.storage_consistent(),
                self.requests() == old(self).requests(),
                self.tasks() == old(self).tasks(),
                self.pool().size() == old(self).pool().size(),
                self.cache().links() == old(self).cache().links(),
                old(self).pool().gained(&self.pool(), ids@.take(i as int)),
            decreases ids.len() - i,
        {
            let id = ids[i];
            proof { crate::pool::count_step(ids@, i as int); }
            self.free_one(id);
            i += 1;
        }
        assert(ids@.take(i as int) == ids@);
    }

    /// Attach live blocks or current prefix hits to a request.
    pub fn touch(&mut self, req: RequestId, index: usize, ids: &[BlockId])
        requires
            old(self).consistent(), old(self).pool().can_touch(ids@),
            old(self).slots(req).len() <= index, index + ids.len() <= usize::MAX,
        ensures
            final(self).consistent(),
            final(self).tasks() == old(self).tasks(),
            final(self).requests().remove(req) == old(self).requests().remove(req),
            appended(old(self).slots(req), final(self).slots(req), index, ids@),
            final(self).pool().gained(&old(self).pool(), ids@),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
    {
        assert!(index >= self.blocks(req).len() && ids.len() <= usize::MAX - index);
        self.acquire_refs(ids);
        append(&mut self.req_to_blocks, req, index, ids);
    }

    /// Release one slot in place. The returned ID carries no reference.
    pub fn remove(&mut self, req: RequestId, index: usize) -> (result: Option<BlockId>)
        requires old(self).consistent(),
        ensures
            final(self).consistent(),
            final(self).tasks() == old(self).tasks(),
            final(self).requests().remove(req) == old(self).requests().remove(req),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            removed(old(self).slots(req), final(self).slots(req), index, result),
    {
        let id = take_slot(&mut self.req_to_blocks, req, index);
        if let Some(b) = id {
            proof { self.pool.live_is_valid(b); }
            self.free_one(b);
        }
        id
    }

    /// Release all remaining references held by a request.
    #[verifier::loop_isolation(false)]
    pub fn free(&mut self, req: RequestId)
        requires old(self).consistent(),
        ensures
            final(self).consistent(),
            final(self).requests() == old(self).requests().remove(req),
            final(self).tasks() == old(self).tasks(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
    {
        let Some(slots) = self.req_to_blocks.remove(&req) else {
            return;
        };
        proof {
            split_row(old(self).requests(), req);
            assert(slots@ == old(self).slots(req));
            assert forall|b: BlockId| #[trigger] self.pool.refs(b) ==
                self.actual_refs(b) + slots@.to_multiset().count(Some(b)) by {}
        }
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < slots.len()
            invariant
                i <= slots.len(), self.storage_consistent(),
                self.requests() == old(self).requests().remove(req),
                self.tasks() == old(self).tasks(),
                self.pool.size() == old(self).pool.size(),
                self.cache.links() == old(self).cache.links(),
                forall|b: BlockId| #[trigger] self.pool.refs(b)
                    + slots@.take(i as int).to_multiset().count(Some(b))
                    == old(self).pool.refs(b),
            decreases slots.len() - i,
        {
            proof { crate::pool::count_step(slots@, i as int); }
            if let Some(id) = slots[i] {
                proof {
                    assert(old(self).pool.refs(id)
                        >= slots@.to_multiset().count(Some(id)));
                    self.pool.live_is_valid(id);
                }
                self.free_one(id);
            }
            i += 1;
        }
        assert(slots@.take(i as int) == slots@);
    }

    /// Pin a task's sources independently. An active task ID cannot be reused.
    pub fn start_task(&mut self, task: TaskId, ids: Vec<BlockId>) -> (started: bool)
        requires
            old(self).consistent(),
            !old(self).tasks().contains_key(task) ==> old(self).pool().can_touch(ids@),
        ensures
            final(self).consistent(),
            started == !old(self).tasks().contains_key(task),
            !started ==> *final(self) == *old(self),
            started ==> final(self).tasks() == old(self).tasks().insert(task, ids),
            final(self).requests() == old(self).requests(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
    {
        if self.in_flight.contains_key(&task) {
            return false;
        }
        self.acquire_refs(ids.as_slice());
        self.in_flight.insert(task, ids);
        proof {
            split_row(self.tasks(), task);
            assert(self.tasks().remove(task) =~= old(self).tasks());
        }
        true
    }

    /// Release the task's exact batch after its final device access.
    pub fn finish_task(&mut self, task: TaskId) -> (finished: bool)
        requires old(self).consistent(),
        ensures
            final(self).consistent(),
            finished == old(self).tasks().contains_key(task),
            final(self).tasks() == old(self).tasks().remove(task),
            final(self).requests() == old(self).requests(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
    {
        let Some(ids) = self.in_flight.remove(&task) else {
            return false;
        };
        proof {
            split_row(old(self).tasks(), task);
            assert forall|b: BlockId| #[trigger] ids@.contains(b) implies
                self.pool.valid(b)
                    && ids@.to_multiset().count(b) <= self.pool.refs(b) by {
                vstd::seq_lib::to_multiset_contains(ids@, b);
                self.pool.live_is_valid(b);
            }
        }
        self.release_refs(ids.as_slice());
        assert forall|b: BlockId| #[trigger] self.pool.refs(b)
            == self.actual_refs(b) by {
            assert(old(self).pool.refs(b)
                == self.pool.refs(b) + ids@.to_multiset().count(b));
        }
        true
    }

    /// The caller holds a reference and has completed all writes to this block.
    pub fn publish(&mut self, key: CacheKey, id: BlockId)
        requires
            old(self).consistent(),
            old(self).pool().valid(id), old(self).pool().refs(id) > 0,
        ensures
            final(self).consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool() == old(self).pool(),
            final(self).cache().queue() == old(self).cache().queue(),
            final(self).cache().hits(key.deep_view()).contains(id),
    {
        assert!(self.block(id).unwrap().ref_cnt() > 0);
        self.cache.publish(key, id);
        assert forall|b: BlockId| self.cache.cached(b) implies self.pool.valid(b) by {
            if b != id { assert(old(self).cache.cached(b)); }
        }
    }

    /// Invalidate this block's aliases without releasing any live references.
    pub fn evict(&mut self, id: BlockId)
        requires
            old(self).consistent(),
        ensures
            final(self).consistent(),
            final(self).requests() == old(self).requests(),
            final(self).tasks() == old(self).tasks(),
            final(self).pool().size() == old(self).pool().size(),
            forall|b: BlockId| final(self).pool().refs(b) == old(self).pool().refs(b),
            final(self).pool().stack() == if old(self).cache().queue().contains(id) {
                old(self).pool().stack().push(id)
            } else { old(self).pool().stack() },
            final(self).cache().links() == old(self).cache().links().remove(id),
            final(self).cache().queue() == old(self).cache().queue().remove_value(id),
    {
        broadcast use vstd::seq_lib::lemma_seq_contains_after_push;
        proof {
            self.cache.unique_queue();
            crate::prefix::remove_candidate(self.cache.queue(), id);
        }
        if self.cache.invalidate(id) {
            self.pool.recycle(id);
        }
    }
}

} // verus!

impl KVCacheManager {
    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_ {
        self.cache.lookup(key)
    }
}
