// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use crate::CacheKey;
#[cfg(verus_keep_ghost)]
use crate::{
    adt::{Batch, Block, Call, composition::Op},
    refinement::{blocks, hit, key},
};

verus! {

impl RequestKVState {
    fn check_history(&self, p: Position)
        requires
            self.session().valid(self.config()), self.session().pending.is_none(),
            self.session().full(self.config(), pos(p)),
            self.session().req.inside(pos(p)),
    {
        assert!(!self.is_pending());
        let (g, i) = p;
        assert(self.config().policies[g as int].valid(crate::adt::lifetime::next(0)));
        assert!(i < self.lengths[g] && i < self.cursor[g] / self.policies[g].width);
    }

    pub open spec fn accepts(&self, m: &KVCacheManager, op: Op) -> bool {
        self.valid(m)
            && self.session().allowed(self.config(), m.state(), Command::Cache(op))
    }

    pub open spec fn effect(
        &self, m: &KVCacheManager, op: Op, reply: Reply,
        t: &KVCacheManager, u: &RequestKVState,
    ) -> bool {
        &&& u.config() == self.config()
        &&& t.instance_id() == m.instance_id()
        &&& u.valid(t)
        &&& self.session().step(self.config(), m.state(), Command::Cache(op),
            Outcome::Returned(reply), t.state(), u.session())
    }
}

impl KVCacheManager {
    /// Probe without acquiring a reference. Reuse rechecks the selected block.
    pub fn lookup(&self, k: &CacheKey) -> (r: Option<BlockId>)
        requires self.consistent(),
        ensures
            self.state().step(Batch::empty(), Call::Lookup(key(k.deep_view())),
                Reply::Lookup(hit(r)), self.state()),
            forall|q: RequestKVState|
                #[trigger] q.accepts(self, Op::Lookup(key(k.deep_view()))) ==>
                q.effect(self, Op::Lookup(key(k.deep_view())),
                    Reply::Lookup(hit(r)), self, &q),
    {
        let found = self.prefix().lookup(k);
        proof {
            self.facts();
            let d = k.deep_view();
            let s = self.state();
            if let Some(x) = found {
                self.replica(d, x.0 as nat);
            } else {
                assert forall|b: Block| !#[trigger] s.hits(key(d)).contains(b) by {
                    self.replica(d, b);
                }
                assert(s.hits(key(d)) =~= Set::empty());
            }
        }
        found
    }

    pub fn evict_prefix(&mut self, q: &RequestKVState, x: BlockId)
        requires q.accepts(old(self), Op::Evict(x.0 as nat)),
        ensures q.effect(old(self), Op::Evict(x.0 as nat), Reply::Done, final(self), q),
    {
        assert!(!q.is_pending());
        self.evict(x);
        proof {
            old(self).facts();
            assert(seq![x][0] == x);
            assert(seq![x].contains(x));
            old(self).invalidate(self, seq![x]);
            let s = old(self).state();
            assert(self.state().refs =~= s.refs);
            assert(self.state().cache =~= s.cache.filter(
                |p: (crate::adt::Key, Block)| p.1 != x.0));
        }
    }
}

} // verus!

#[verus_verify]
impl KVCacheManager {
    /// Only completed blocks can enter the prefix index.
    #[verus_spec(
        requires
            q.accepts(old(self), Op::Publish(pos(p))),
            key(k.deep_view()) == (q.config().keys)(pos(p)),
        ensures q.effect(old(self), Op::Publish(pos(p)), Reply::Done, final(self), q),
    )]
    pub fn publish_prefix(&mut self, q: &RequestKVState, p: Position, k: CacheKey) {
        q.check_history(p);
        let (x, initialized) = q.slots.get(p).unwrap();
        assert!(initialized);
        proof! {
            old(self).facts();
            q.session().req.multiplicity(x.0 as nat);
            assert(q.permits@.multiset().count(x) > 0);
        }
        proof_with!(Tracked(q.permits.borrow()));
        self.publish(k, x);
        proof! { old(self).published(self, k.deep_view(), x); }
    }

    /// Claim a current hit at a vacant, full historical position.
    #[verus_spec(
        requires
            old(q).accepts(old(self), Op::Reuse(pos(p), x.0 as nat)),
            old(self).pool().refs(x) < usize::MAX,
            key(k.deep_view()) == (old(q).config().keys)(pos(p)),
        ensures old(q).effect(old(self), Op::Reuse(pos(p), x.0 as nat),
            Reply::Done, final(self), final(q)),
    )]
    pub fn reuse(&mut self, q: &mut RequestKVState, p: Position, k: &CacheKey, x: BlockId) {
        q.check_history(p);
        assert!(q.block(p).is_none());
        proof! { self.replica(k.deep_view(), x.0 as nat); }
        assert!(self.prefix().contains(k, x));
        let ids = [x];
        proof_decl! { let tracked grant; }
        proof! {
            let b = x.0 as nat;
            old(self).facts();
            assert(old(self).state().cached(b));
            assert(old(self).cache().cached(x));
            assert(ids@ == seq![x]);
            ids@.lemma_multiset_has_no_duplicates();
            broadcast use vstd::seq_lib::to_multiset_contains;
            assert(old(self).pool().can_touch(ids@));
        }
        proof_with!(=> Tracked(grant));
        self.touch(&ids);
        q.slots.put(p, x, true);
        proof! {
            let b = x.0 as nat;
            old(self).delta(self, ids@);
            assert(blocks(ids@) =~= seq![b]);
            blocks(ids@).to_multiset_ensures();
            assert(blocks(ids@).to_multiset() =~= Batch::singleton(b));
            assert(self.state().cache == old(self).state().cache);
            let tracked mut one = grant;
            let tracked token = one.remove(x);
            q.permits.borrow_mut().insert(token);
            old(q).session().req.bind_one(pos(p), b);
            assert(q.session().req == old(q).session().req.bind(pos(p), b));
            assert(q.owns(self));
            assert(q.session().valid(q.config()));
            assert(q.session().req.held().subset_of(self.state().refs));
        }
    }
}
