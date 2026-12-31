// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use vstd::tokens::{InstanceId, ValueToken};

#[cfg(verus_keep_ghost)]
use crate::permits::{Permits, references};
use crate::{Block, BlockId, BlockPool, CacheKey, CachePolicy, PrefixCache};

verus! {

pub open spec fn valid_policies(ps: Seq<crate::adt::policy::CachePolicy>) -> bool {
    forall|i: int| 0 <= i < ps.len() ==>
        #[trigger] ps[i].valid(crate::adt::lifetime::next(0))
}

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
    policies: Vec<CachePolicy>,
    pool: BlockPool,
    cache: PrefixCache,
    #[cfg(verus_keep_ghost)]
    instance: Tracked<references::Instance>,
    #[cfg(verus_keep_ghost)]
    outstanding: Tracked<references::outstanding>,
}

impl KVCacheManager {
    pub closed spec fn policy_view(&self) -> Seq<crate::adt::policy::CachePolicy> {
        self.policies@.map_values(|p: CachePolicy| p@)
    }

    pub(crate) fn policies(&self) -> (ps: &[CachePolicy])
        ensures ps@.map_values(|p: CachePolicy| p@) == self.policy_view(),
    {
        self.policies.as_slice()
    }

    pub open spec fn same_manager(&self, other: &Self) -> bool {
        &&& self.instance_id() == other.instance_id()
        &&& self.policy_view() == other.policy_view()
    }

    pub closed spec fn pool(&self) -> BlockPool { self.pool }

    pub closed spec fn cache(&self) -> PrefixCache { self.cache }

    pub open spec fn available(&self) -> nat {
        self.pool().stack().len() + self.cache().queue().len()
    }

    pub closed spec fn instance_id(&self) -> InstanceId {
        self.instance@.id()
    }

    pub closed spec fn outstanding(&self) -> Multiset<BlockId> {
        self.outstanding@.value()
    }

    pub open spec fn matches_batch(&self, permits: Permits, ids: Seq<BlockId>) -> bool {
        &&& permits.instance_id() == self.instance_id()
        &&& permits.multiset() == ids.to_multiset()
    }

    pub closed spec fn ledger_valid(&self) -> bool {
        self.outstanding@.instance_id() == self.instance_id()
    }

    pub open spec fn consistent(&self) -> bool {
        &&& self.storage_consistent()
        &&& valid_policies(self.policy_view())
        &&& forall|id: BlockId| #[trigger] self.pool().refs(id)
            == self.outstanding().count(id)
    }

    pub open spec fn storage_consistent(&self) -> bool {
        let pool = self.pool();
        let cache = self.cache();
        &&& self.ledger_valid()
        &&& pool.well_formed()
        &&& cache.well_formed()
        &&& pool.size() <= usize::MAX
        &&& pool.size() <= u32::MAX
        &&& forall|id: BlockId| #[trigger] cache.links().contains_key(id) ==>
            pool.valid(id)
        &&& forall|id: BlockId| #[trigger] pool.stack().contains(id) ==
            (pool.valid(id) && pool.refs(id) == 0 && !cache.cached(id))
        &&& forall|id: BlockId| #[trigger] cache.queue().contains(id) ==
            (pool.refs(id) == 0 && cache.cached(id))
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

    #[verifier::loop_isolation(false)]
    pub fn new(num_blocks: usize, policies: Vec<CachePolicy>) -> (m: Self)
        requires
            num_blocks <= u32::MAX, crate::key_model(),
            forall|i: int| 0 <= i < policies.len() ==>
                #[trigger] policies@[i]@.valid(crate::adt::lifetime::next(0)),
        ensures
            m.policy_view() == policies@.map_values(|p: CachePolicy| p@),
            m.consistent(), m.outstanding() == Multiset::empty(),
            m.pool().size() == num_blocks, m.available() == num_blocks,
            m.state().initial(num_blocks as nat), m.state().valid(),
    {
        for policy in &policies {
            assert(policy@.valid(crate::adt::lifetime::next(0)));
            assert!(policy.width > 0);
            match policy.pattern {
                crate::Pattern::Sliding(w) | crate::Pattern::Chunked(w) => {
                    assert!(w > 0);
                },
                crate::Pattern::Recurrent => assert!(policy.width == 1),
                crate::Pattern::Full => {},
            }
        }
        let tracked (Tracked(instance), Tracked(outstanding), _) =
            references::Instance::new();
        let m = Self {
            #[cfg(verus_keep_ghost)]
            instance: Tracked(instance),
            #[cfg(verus_keep_ghost)]
            outstanding: Tracked(outstanding),
            policies,
            pool: BlockPool::new(num_blocks),
            cache: PrefixCache::new(),
        };
        proof {
            m.facts();
            m.capacity();
            assert(m.state().cache =~= Set::empty());
            assert forall|b: nat| #[trigger] m.state().refs.count(b) == 0 by {
                if b < num_blocks {
                    assert(m.pool.refs(crate::refinement::id(b)) == 0);
                }
            }
            assert(m.state().refs =~= crate::adt::Batch::empty());
        }
        m
    }

    pub(crate) fn prefix(&self) -> (index: &PrefixCache)
        ensures *index == self.cache(),
    {
        &self.cache
    }

    pub fn block(&self, id: BlockId) -> (b: Option<&Block>)
        requires self.consistent(),
        ensures
            b.is_some() == self.pool().valid(id),
            b.is_some() ==> b.unwrap()@.1 == self.outstanding().count(id),
            b.is_some() ==> b.unwrap()@.0 == id
                && b.unwrap()@.1 == self.pool().refs(id),
    {
        self.pool.block(id)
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
            self.capacity();
            let xs = self.pool.stack() + self.cache.queue();
            xs.unique_seq_to_set();
            vstd::set_lib::lemma_len_subset(self.state().available(), self.state().blocks);
        }
        self.num_free() + self.num_evictable()
    }

    pub open spec fn allocation(
        &self, before: &Self, n: usize, result: Option<Vec<BlockId>>,
    ) -> bool {
        &&& result.is_none() == (n > before.available())
        &&& result.is_none() ==> *self == *before
        &&& result.is_some() ==> {
            let ids = result.unwrap()@;
            let deficit = if n > before.pool().stack().len() {
                n - before.pool().stack().len()
            } else { 0 };
            &&& ids.len() == n
            &&& ids.no_duplicates()
            &&& self.available() + n == before.available()
            &&& self.cache().queue()
                == before.cache().queue().skip(deficit)
            &&& forall|id: BlockId| #![auto] ids.contains(id) ==> {
                &&& before.pool().valid(id)
                &&& before.pool().refs(id) == 0
                &&& self.pool().refs(id) == 1
                &&& !self.cache().cached(id)
            }
            &&& forall|id: BlockId| #![auto] !ids.contains(id) ==> {
                &&& self.pool().refs(id) == before.pool().refs(id)
                &&& self.cache().cached(id) == before.cache().cached(id)
                &&& before.cache().cached(id) ==>
                    self.cache().links()[id] == before.cache().links()[id]
            }
        }
    }

    fn allocate_blocks(&mut self, n: usize) -> (result: Option<Vec<BlockId>>)
        requires old(self).consistent(),
        ensures
            final(self).storage_consistent(),
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).allocation(old(self), n, result),
            result.is_some() ==>
                final(self).pool().gained(&old(self).pool(), result.unwrap()@),
    {
        let needed = eviction_count(self.num_free(), self.num_evictable(), n)?;
        let mut i = 0;
        while i < needed
            invariant
                i <= needed <= old(self).cache.queue().len(),
                self.consistent(),
                self.same_manager(old(self)),
                self.outstanding() == old(self).outstanding(),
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
        let result = self.pool.allocate(n);
        assert(result.is_some());
        let ghost ids = result.unwrap()@;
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
        result
    }

    fn reclaim_one(&mut self)
        requires old(self).consistent(), old(self).cache.queue().len() > 0,
        ensures
            final(self).consistent(),
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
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
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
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
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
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
    fn pin_blocks(&mut self, ids: &[BlockId])
        requires
            old(self).storage_consistent(),
            old(self).pool().can_touch(ids@),
        ensures
            final(self).storage_consistent(),
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            final(self).pool().gained(&old(self).pool(), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.storage_consistent(),
                self.same_manager(old(self)),
                self.outstanding() == old(self).outstanding(),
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
    fn release_blocks(&mut self, ids: &[BlockId])
        requires
            old(self).storage_consistent(),
            old(self).pool().can_free(ids@),
        ensures
            final(self).storage_consistent(),
            final(self).same_manager(old(self)),
            final(self).outstanding() == old(self).outstanding(),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            old(self).pool().gained(&final(self).pool(), ids@),
    {
        broadcast use vstd::seq_lib::to_multiset_contains;
        let mut i = 0;
        while i < ids.len()
            invariant
                i <= ids.len(), self.storage_consistent(),
                self.same_manager(old(self)),
                self.outstanding() == old(self).outstanding(),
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

    /// Invalidate this block's aliases without releasing any live references.
    pub fn evict(&mut self, id: BlockId)
        requires
            old(self).consistent(),
        ensures
            final(self).consistent(),
            final(self).outstanding() == old(self).outstanding(),
            final(self).same_manager(old(self)),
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

#[verus_verify]
impl KVCacheManager {
    /// Allocate fresh blocks, reclaiming only the shortfall.
    #[verus_spec(result =>
        with -> permits: Tracked<Permits>
        requires old(self).consistent()
        ensures
            final(self).consistent(),
            final(self).same_manager(old(self)),
            final(self).pool().size() == old(self).pool().size(),
            final(self).allocation(old(self), n, result),
            permits@.instance_id() == final(self).instance_id(),
            permits@.multiset() == if result.is_some() {
                result.unwrap()@.to_multiset()
            } else { Multiset::empty() },
    )]
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        let result = self.allocate_blocks(n);
        proof_decl! {
            let tracked permits = if result.is_some() {
                self.instance.borrow().issue(
                    result.unwrap()@.to_multiset(), self.outstanding.borrow_mut(),
                )
            } else {
                Permits::empty(self.instance_id())
            };
        }
        proof_with!(|= Tracked(permits));
        result
    }

    /// Acquire one reference per occurrence, including idle prefix hits.
    #[verus_spec(
        with -> permits: Tracked<Permits>
        requires old(self).consistent(), old(self).pool().can_touch(ids@)
        ensures
            final(self).consistent(),
            final(self).same_manager(old(self)),
            final(self).matches_batch(permits@, ids@),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            final(self).pool().gained(&old(self).pool(), ids@),
    )]
    pub fn touch(&mut self, ids: &[BlockId]) {
        proof_decl! {
            let tracked permits = self.instance.borrow().issue(
                ids@.to_multiset(), self.outstanding.borrow_mut(),
            );
        }
        proof_with!(|= Tracked(permits));
        self.pin_blocks(ids)
    }

    /// Return exactly the references in this batch, in the supplied order.
    #[verus_spec(
        with Tracked(permits): Tracked<Permits>
        requires old(self).consistent(), old(self).matches_batch(permits, ids@)
        ensures
            final(self).consistent(),
            final(self).same_manager(old(self)),
            final(self).pool().size() == old(self).pool().size(),
            final(self).cache().links() == old(self).cache().links(),
            old(self).pool().gained(&final(self).pool(), ids@),
    )]
    pub fn free(&mut self, ids: &[BlockId]) {
        proof! {
            self.instance.borrow().redeem(
                ids@.to_multiset(), self.outstanding.borrow_mut(), permits,
            );
            assert forall|id: BlockId| #[trigger] ids@.contains(id) implies
                self.pool.valid(id)
                    && ids@.to_multiset().count(id) <= self.pool.refs(id) by {
                vstd::seq_lib::to_multiset_contains(ids@, id);
                self.pool.live_is_valid(id);
            }
        }
        self.release_blocks(ids);
        proof! {
            assert forall|b: BlockId| #[trigger] self.pool.refs(b)
                == self.outstanding().count(b) by {
                assert(old(self).pool.refs(b)
                    == self.pool.refs(b) + ids@.to_multiset().count(b));
            }
        }
    }

    /// The caller has completed all writes and still holds a reference.
    #[verus_spec(
        with Tracked(permits): Tracked<&Permits>
        requires
            old(self).consistent(), permits.instance_id() == old(self).instance_id(),
            permits.multiset().count(id) > 0,
        ensures
            final(self).consistent(),
            final(self).outstanding() == old(self).outstanding(),
            final(self).same_manager(old(self)),
            final(self).pool() == old(self).pool(),
            final(self).cache().queue() == old(self).cache().queue(),
            final(self).cache().hits(key.deep_view()).contains(id),
            forall|k: (usize, Seq<u8>)| #![auto] final(self).cache().hits(k) ==
                if k == key.deep_view() { old(self).cache().hits(k).insert(id) }
                else { old(self).cache().hits(k) },
    )]
    pub fn publish(&mut self, key: CacheKey, id: BlockId) {
        proof! {
            self.instance.borrow().covers(
                permits.multiset(), self.outstanding.borrow(), permits,
            );
            self.pool.live_is_valid(id);
        }
        assert!(self.block(id).unwrap().ref_cnt() > 0);
        self.cache.publish(key, id);
        proof! {
            assert forall|b: BlockId| self.cache.cached(b) implies
                self.pool.valid(b) by {
                if b != id { assert(old(self).cache.cached(b)); }
            }
        }
    }
}
