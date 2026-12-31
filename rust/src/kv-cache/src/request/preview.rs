// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Read-only simulation of the last-reference transitions before admission.

use std::collections::HashMap;

use super::*;
#[cfg(not(verus_keep_ghost))]
type State = ();
#[cfg(verus_keep_ghost)]
use crate::{
    adt::{Batch, State, provision::Backing},
    refinement::blocks,
    slots::positions,
};
#[cfg(verus_keep_ghost)]
use vstd::std_specs::hash::hash_map_inv;

verus! {

pub(super) struct Preview {
    pub(super) remaining: HashMap<u32, usize>,
    pub(super) available: usize,
    pub(super) returned: Vec<BlockId>,
}

impl Preview {
    pub(super) open spec fn models(&self, m: &KVCacheManager, s: State) -> bool {
        &&& hash_map_inv(&self.remaining)
        &&& s.valid()
        &&& s.blocks == m.state().blocks
        &&& s.cache == m.state().cache
        &&& self.available == s.available().len()
        &&& s.refs.add(blocks(self.returned@).to_multiset()) == m.state().refs
        &&& forall|x: BlockId| #[trigger] s.refs.count(x.0 as nat) ==
            if self.remaining@.contains_key(x.0) { self.remaining@[x.0] as nat }
            else { m.pool().refs(x) }
    }

    fn new(m: &KVCacheManager) -> (a: Self)
        requires m.consistent(),
        ensures a.models(m, m.state()), a.returned@.len() == 0,
    {
        let a = Preview {
            remaining: HashMap::new(),
            available: m.num_available(),
            returned: Vec::new(),
        };
        proof {
            m.capacity();
            m.facts();
            blocks(a.returned@).to_multiset_ensures();
            assert(m.state().refs.add(blocks(a.returned@).to_multiset())
                =~= m.state().refs);
        }
        a
    }

    fn count(&self, m: &KVCacheManager, x: BlockId) -> (n: usize)
        requires
            m.consistent(), hash_map_inv(&self.remaining), m.pool().valid(x),
        ensures n == if self.remaining@.contains_key(x.0) {
            self.remaining@[x.0] as nat
        } else { m.pool().refs(x) },
    {
        match self.remaining.get(&x.0) {
            Some(n) => *n,
            None => m.block(x).unwrap().ref_cnt(),
        }
    }

    fn release(&mut self, m: &KVCacheManager, x: BlockId, Ghost(s): Ghost<State>)
        requires
            m.consistent(), old(self).models(m, s), s.refs.count(x.0 as nat) > 0,
        ensures final(self).models(m, State {
            refs: s.refs.remove(x.0 as nat), ..s
        }),
    {
        let ghost b = x.0 as nat;
        let ghost t = State { refs: s.refs.remove(b), ..s };
        proof {
            m.facts();
            m.capacity();
            assert(s.blocks.contains(b));
            assert(t.valid());
            vstd::set_lib::lemma_len_subset(t.available(), t.blocks);
            if s.refs.count(b) == 1 {
                assert(!s.available().contains(b));
                assert(t.available() =~= s.available().insert(b));
            } else {
                assert(t.available() =~= s.available());
            }
        }
        let n = self.count(m, x);
        if n == 1 { self.available += 1; }
        self.remaining.insert(x.0, n - 1);
        self.returned.push(x);
        proof {
            let ids = blocks(old(self).returned@);
            assert(blocks(self.returned@) =~= ids.push(b));
            vstd::seq_lib::to_multiset_build(ids, b);
            assert(t.refs.add(blocks(self.returned@).to_multiset())
                =~= m.state().refs);
        }
    }

    pub(super) fn writable(
        &self, m: &KVCacheManager, x: BlockId, Ghost(s): Ghost<State>,
    ) -> (ok: bool)
        requires m.consistent(), self.models(m, s), s.refs.count(x.0 as nat) > 0,
        ensures ok == s.exclusive(x.0 as nat),
    {
        proof {
            m.facts();
            assert(s.blocks.contains(x.0 as nat));
            assert(s.cached(x.0 as nat) == m.state().cached(x.0 as nat));
            assert(m.cache().cached(x) == s.cached(x.0 as nat));
        }
        self.count(m, x) == 1 && !m.prefix().is_cached(x)
    }
}

impl RequestKVState {
    pub(super) open spec fn backing(&self, m: &KVCacheManager) -> Backing {
        self.session().backing(m.state())
    }

    pub(super) open spec fn other(&self, m: &KVCacheManager) -> Batch {
        m.state().refs.sub(self.session().req.held())
    }

    pub(super) proof fn local(&self, m: &KVCacheManager)
        requires self.valid(m),
        ensures self.backing(m).valid(self.other(m)),
    {
        m.facts();
        assert(m.state().refs =~= self.session().req.held().add(self.other(m)));
    }

    #[verifier::loop_isolation(false)]
    pub(super) fn preview(&self, m: &KVCacheManager, remove: &[Position])
        -> (a: Preview)
        requires
            self.valid(m), positions(remove@).no_duplicates(),
            positions(remove@).to_set().subset_of(self.session().req.slots.dom()),
        ensures ({
            let t = self.backing(m).released(positions(remove@).to_set());
            &&& a.models(m, t.pool)
            &&& self.session().req.held()
                == t.req.held().add(blocks(a.returned@).to_multiset())
        }),
    {
        let ghost ps = positions(remove@);
        let ghost s = self.backing(m);
        let ghost other = self.other(m);
        proof {
            self.local(m);
            s.take_all(other, self.config().keys, ps);
            assert(ps.take(0).to_set() =~= Set::empty());
        }
        let mut a = Preview::new(m);
        let mut i = 0;
        while i < remove.len()
            invariant
                i <= remove.len(),
                a.models(m, s.released(ps.take(i as int).to_set()).pool),
            decreases remove.len() - i,
        {
            let ghost before = s.released(ps.take(i as int).to_set());
            let ghost after = s.released(ps.take(i + 1).to_set());
            assert(before.takes(self.config().keys, ps[i as int], after));
            let x = self.slots.get(remove[i]).unwrap().0;
            assert(before.req.slots[ps[i as int]] == x.0);
            a.release(m, x, Ghost(before.pool));
            i += 1;
        }
        proof {
            assert(ps.take(i as int) == ps);
            let t = s.released(ps.to_set());
            s.effects(other, ps.to_set());
            assert(s.req.held()
                =~= t.req.held().add(blocks(a.returned@).to_multiset()));
        }
        a
    }
}

} // verus!
