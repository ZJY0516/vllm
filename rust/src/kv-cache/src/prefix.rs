// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use vstd::prelude::*;

use crate::BlockId;
use crate::candidates::Candidates;

verus! {

broadcast use vstd::seq_lib::lemma_seq_contains_after_push;

#[cfg(verus_keep_ghost)]
use vstd::{
    laws_eq::{obeys_concrete_eq, obeys_deep_eq},
    std_specs::cmp::PartialEqSpec,
    std_specs::iter::IteratorSpec,
    std_specs::hash::{hash_map_inv, hash_set_inv},
};

#[cfg(verus_keep_ghost)]
impl vstd::std_specs::cmp::PartialEqSpecImpl for CacheKey {
    open spec fn obeys_eq_spec() -> bool { true }
    open spec fn eq_spec(&self, other: &Self) -> bool {
        self.group_id == other.group_id
            && PartialEqSpec::eq_spec(&self.hash, &other.hash)
    }
}

/// An opaque prefix digest scoped to a KV cache group.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CacheKey {
    pub group_id: usize,
    pub hash: Vec<u8>,
}

impl DeepView for CacheKey {
    type V = (usize, Seq<u8>);
    open spec fn deep_view(&self) -> Self::V { (self.group_id, self.hash@) }
}

proof fn key_equality()
    ensures
        obeys_concrete_eq::<BlockId>(),
        obeys_deep_eq::<BlockId>(),
        obeys_deep_eq::<CacheKey>(),
{
    assert forall|x: CacheKey, y: CacheKey| x.eq_spec(&y)
        <==> x.deep_view() == y.deep_view() by {
        if x.eq_spec(&y) { assert(x.hash@ =~= y.hash@); }
    }
    reveal(obeys_concrete_eq);
    reveal(obeys_deep_eq);
}

#[cfg(verus_keep_ghost)]
type Key = (usize, Seq<u8>);
type Replicas = HashMap<CacheKey, HashSet<BlockId>>;

spec fn index_ok(m: &Replicas) -> bool {
    &&& hash_map_inv(m)
    &&& forall|k: CacheKey| #[trigger] m@.contains_key(k) ==> hash_set_inv(&m@[k])
    &&& forall|k: Key| #[trigger] m.deep_view().contains_key(k) ==>
        !m.deep_view()[k].is_empty()
}

spec fn replicas(m: &Replicas, key: Key) -> Set<BlockId> {
    if m.deep_view().contains_key(key) { m.deep_view()[key] } else { Set::empty() }
}

fn add_replica(m: &mut Replicas, key: CacheKey, id: BlockId) -> (added: bool)
    requires
        crate::key_model(), index_ok(old(m)),
    ensures
        index_ok(final(m)),
        added == !replicas(old(m), key.deep_view()).contains(id),
        forall|k: Key| #![auto] replicas(final(m), k) == if k == key.deep_view() {
            replicas(old(m), k).insert(id)
        } else { replicas(old(m), k) },
{
    proof { key_equality(); }
    let entry = m.entry(key);
    let empty = HashSet::new();
    assert(empty.deep_view() =~= Set::empty());
    let bucket = entry.or_insert(empty);
    assert(bucket.deep_view() == replicas(old(m), key.deep_view()));
    let added = bucket.insert(id);
    assert(bucket.deep_view() == replicas(old(m), key.deep_view()).insert(id));
    added
}

fn remove_replica(m: &mut Replicas, key: CacheKey, id: BlockId)
    requires
        crate::key_model(), index_ok(old(m)),
        replicas(old(m), key.deep_view()).contains(id),
    ensures
        index_ok(final(m)),
        forall|k: Key| #![auto] replicas(final(m), k) == if k == key.deep_view() {
            replicas(old(m), k).remove(id)
        } else { replicas(old(m), k) },
{
    proof { key_equality(); }
    let Entry::Occupied(mut entry) = m.entry(key) else {
        unreachable!("missing prefix");
    };
    let bucket = entry.get_mut();
    assert(bucket.deep_view() == replicas(old(m), key.deep_view()));
    bucket.remove(&id);
    assert(bucket.deep_view() == replicas(old(m), key.deep_view()).remove(id));
    if bucket.is_empty() {
        entry.remove();
    }
}

spec fn aliases_ok(links: Map<BlockId, Vec<CacheKey>>) -> bool {
    forall|id: BlockId| links.contains_key(id) ==> {
        &&& (#[trigger] links[id]).len() > 0
        &&& links[id].deep_view().no_duplicates()
    }
}

/// A bidirectional index for one pool. Publishing an ID never pins the physical block.
pub struct PrefixCache {
    by_key: Replicas,
    by_block: HashMap<BlockId, Vec<CacheKey>>,
    evictable: Candidates,
}

impl PrefixCache {
    pub proof fn nonempty(&self, id: BlockId)
        requires self.well_formed(), self.cached(id),
        ensures self.links()[id].deep_view().len() > 0,
    {}

    pub(crate) proof fn unique_queue(&self)
        requires self.well_formed(),
        ensures self.queue().no_duplicates(),
    {}

    pub closed spec fn hits(&self, k: Key) -> Set<BlockId> { replicas(&self.by_key, k) }

    pub closed spec fn links(&self) -> Map<BlockId, Vec<CacheKey>> { self.by_block@ }

    pub closed spec fn queue(&self) -> Seq<BlockId> { self.evictable@ }

    pub open spec fn cached(&self, id: BlockId) -> bool {
        self.links().contains_key(id)
    }

    pub closed spec fn well_formed(&self) -> bool {
        &&& crate::key_model()
        &&& index_ok(&self.by_key)
        &&& hash_map_inv(&self.by_block)
        &&& aliases_ok(self.links())
        &&& forall|k: Key, id: BlockId|
            #[trigger] replicas(&self.by_key, k).contains(id)
            == (self.cached(id) && self.links()[id].deep_view().contains(k))
        &&& self.queue().no_duplicates()
        &&& forall|id: BlockId| #[trigger] self.queue().contains(id) ==> self.cached(id)
    }

    pub proof fn hit_iff_linked(&self, k: (usize, Seq<u8>), id: BlockId)
        requires self.well_formed(),
        ensures self.hits(k).contains(id) ==
            (self.cached(id) && self.links()[id].deep_view().contains(k)),
    {}

    pub fn new() -> (s: Self)
        requires crate::key_model(),
        ensures
            s.well_formed(), s.links() == Map::empty(),
            s.queue() == Seq::<BlockId>::empty(),
    {
        let by_key = HashMap::<CacheKey, HashSet<BlockId>>::new();
        proof { vstd::std_specs::hash::lemma_hashmap_deepview_dom(by_key); }
        assert(by_key.deep_view().dom() =~= Set::empty());
        Self {
            by_key,
            by_block: HashMap::new(),
            evictable: Candidates::new(),
        }
    }

    /// Publish a completed block. Repeating a (key, ID) pair has no effect.
    pub fn publish(&mut self, key: CacheKey, id: BlockId)
        requires old(self).well_formed(),
        ensures
            final(self).well_formed(), final(self).queue() == old(self).queue(),
            final(self).cached(id),
            final(self).links()[id].deep_view().contains(key.deep_view()),
            forall|b: BlockId| b != id ==> final(self).cached(b) == old(self).cached(b),
            forall|k: Key| #![auto] final(self).hits(k) == if k == key.deep_view() {
                old(self).hits(k).insert(id)
            } else { old(self).hits(k) },
    {
        proof { key_equality(); }
        let copy = key.clone();
        assert(copy.deep_view() == key.deep_view());
        proof { self.hit_iff_linked(key.deep_view(), id); }
        if add_replica(&mut self.by_key, copy, id) {
            let empty = Vec::new();
            let keys = self.by_block.entry(id).or_insert(empty);
            let ghost before = keys.deep_view();
            assert(before.len() == 0
                || (old(self).cached(id)
                    && before == old(self).links()[id].deep_view()));
            assert(before.no_duplicates());
            assert(!before.contains(key.deep_view()));
            keys.push(key);
            assert(keys.deep_view() =~= before.push(key.deep_view()));
            assert(keys.deep_view().no_duplicates());
            assert(keys.deep_view().contains(key.deep_view()));
        }
        assert forall|b: BlockId| #![auto] self.cached(b) implies
            self.links()[b].len() > 0
                && self.links()[b].deep_view().no_duplicates() by {
            if b != id { assert(old(self).cached(b)); }
        }
        assert forall|k: Key, b: BlockId| replicas(&self.by_key, k).contains(b)
            == (self.cached(b) && self.links()[b].deep_view().contains(k)) by {
            old(self).hit_iff_linked(k, b);
        }
    }

    pub(crate) fn num_evictable(&self) -> (n: usize)
        ensures n == self.queue().len(),
    {
        self.evictable.len()
    }

    pub(crate) fn mark_evictable(&mut self, id: BlockId) -> (marked: bool)
        requires old(self).well_formed(), !old(self).queue().contains(id),
        ensures
            final(self).well_formed(), final(self).links() == old(self).links(),
            marked == old(self).cached(id),
            final(self).queue() == if marked {
                old(self).queue().push(id)
            } else { old(self).queue() },
    {
        proof { key_equality(); }
        if !self.by_block.contains_key(&id) {
            return false;
        }
        self.evictable.insert(id);
        true
    }

    pub(crate) fn pin(&mut self, id: BlockId) -> (removed: bool)
        requires old(self).well_formed(),
        ensures
            final(self).well_formed(), final(self).links() == old(self).links(),
            removed == old(self).queue().contains(id),
            final(self).queue() == old(self).queue().remove_value(id),
    {
        proof { remove_candidate(self.queue(), id); }
        self.evictable.remove(id)
    }

    pub(crate) fn oldest(&self) -> (id: BlockId)
        requires self.queue().len() > 0,
        ensures id == self.queue()[0],
    {
        self.evictable.front()
    }

    /// Remove every key for this ID without disturbing replicas on other blocks.
    pub fn evict(&mut self, id: BlockId)
        requires old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).links() == old(self).links().remove(id),
            final(self).queue() == old(self).queue().remove_value(id),
    {
        self.invalidate(id);
    }

    /// Return whether the manager must put this ID back on the free stack.
    pub(crate) fn invalidate(&mut self, id: BlockId) -> (idle: bool)
        requires old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).links() == old(self).links().remove(id),
            final(self).queue() == old(self).queue().remove_value(id),
            idle == old(self).queue().contains(id),
    {
        proof {
            key_equality();
            remove_candidate(self.queue(), id);
        }
        let Some(mut keys) = self.by_block.remove(&id) else {
            return false;
        };
        assert(old(self).cached(id));
        let ghost mut before = keys.deep_view();
        while let Some(key) = keys.pop()
            invariant
                crate::key_model(), index_ok(&self.by_key),
                before == keys.deep_view(),
                before.len() == keys.len(),
                keys.deep_view().no_duplicates(),
                forall|k: Key| #[trigger] replicas(&self.by_key, k).contains(id) ==
                    keys.deep_view().contains(k),
                forall|k: Key, b: BlockId| b != id ==>
                    replicas(&self.by_key, k).contains(b)
                    == replicas(&old(self).by_key, k).contains(b),
            ensures forall|k: Key| #![auto] !replicas(&self.by_key, k).contains(id),
            decreases keys.len(),
        {
            proof {
                let last = seq![key.deep_view()];
                assert(before =~= keys.deep_view() + last);
                crate::split_unique(keys.deep_view(), last);
                assert(last.contains(key.deep_view()));
            }
            remove_replica(&mut self.by_key, key, id);
            proof { before = keys.deep_view(); }
        }
        assert forall|b: BlockId| #![auto] self.cached(b) implies
            self.links()[b].len() > 0
                && self.links()[b].deep_view().no_duplicates() by {
            assert(old(self).cached(b));
            assert(old(self).links()[b] == self.links()[b]);
        }
        assert forall|k: Key, b: BlockId| replicas(&self.by_key, k).contains(b)
            == (self.cached(b) && self.links()[b].deep_view().contains(k)) by {
            if b == id {
                assert(!replicas(&self.by_key, k).contains(id));
            } else {
                old(self).hit_iff_linked(k, b);
            }
        }
        self.evictable.remove(id)
    }

    pub(crate) fn contains(&self, k: &CacheKey, x: BlockId) -> (r: bool)
        requires self.well_formed(),
        ensures r == self.hits(k.deep_view()).contains(x),
    {
        proof { key_equality(); }
        match self.lookup_set(k) {
            Some(set) => set.contains(&x),
            None => false,
        }
    }

    pub(crate) fn is_cached(&self, id: BlockId) -> (b: bool)
        requires self.well_formed(),
        ensures b == self.cached(id),
    {
        proof { key_equality(); }
        self.by_block.contains_key(&id)
    }

    /// Pick one current replica. The choice is unspecified when several match.
    pub fn lookup(&self, key: &CacheKey) -> (hit: Option<BlockId>)
        requires self.well_formed(),
        ensures
            hit.is_none() == self.hits(key.deep_view()).is_empty(),
            hit.is_some() ==> self.hits(key.deep_view()).contains(hit.unwrap()),
    {
        let set = self.lookup_set(key)?;
        let mut iter = set.iter();
        proof {
            let ids = iter.remaining().unref();
            ids.to_set_ensures();
            assert(set.deep_view() =~= set@);
            if ids.len() > 0 {
                assert(ids.contains(ids[0]));
            } else {
                assert(ids.to_set() =~= Set::empty());
            }
        }
        Some(*iter.next()?)
    }

    fn lookup_set(&self, key: &CacheKey) -> (set: Option<&HashSet<BlockId>>)
        requires self.well_formed(),
        ensures
            set.is_some() ==> set.unwrap().deep_view() == self.hits(key.deep_view())
                && hash_set_inv(set.unwrap()),
            set.is_none() ==> self.hits(key.deep_view()).is_empty(),
    {
        proof { key_equality(); }
        self.by_key.get(key)
    }
}

pub(crate) proof fn remove_candidate(q: Seq<BlockId>, id: BlockId)
    requires q.no_duplicates(),
    ensures ({
        let rest = q.remove_value(id);
        &&& rest.no_duplicates()
        &&& forall|b: BlockId| rest.contains(b) == (q.contains(b) && b != id)
        &&& !q.contains(id) ==> rest == q
        &&& q.len() > 0 && q[0] == id ==> rest == q.drop_first()
    }),
{
    q.index_of_first_ensures(id);
    if let Some(i) = q.index_of_first(id) {
        q.remove_ensures(i);
        let rest = q.remove(i);
        assert forall|j: int| 0 <= j < rest.len() implies
            rest[j] == q[if j < i { j } else { j + 1 }] by {}
        assert forall|b: BlockId| rest.contains(b) == (q.contains(b) && b != id) by {
            if rest.contains(b) {
                let j = rest.lemma_contains_to_index(b);
                assert(q[if j < i { j } else { j + 1 }] == b);
            } else if q.contains(b) && b != id {
                let j = q.lemma_contains_to_index(b);
                assert(rest[if j < i { j } else { j - 1 }] == b);
            }
        }
        if i == 0 { assert(rest =~= q.drop_first()); }
    }
}

} // verus!

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new()
    }
}
