// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
#[cfg(verus_keep_ghost)]
use crate::{
    adt::{composition::Op, request::Pos},
    refinement::blocks,
    slots::positions,
};

verus! {

impl KVCacheManager {
    /// Call only once the device has stopped writing and prior history is intact.
    pub fn abort(&self, q: &mut RequestCache)
        requires old(q).valid(self), old(q).session().pending.is_some(),
        ensures
            final(q).valid(self), final(q).config() == old(q).config(),
            old(q).session().step(old(q).config(), self.state(), Command::Abort,
                Outcome::Returned(Reply::Done), self.state(), final(q).session()),
    {
        assert!(q.is_pending());
        q.pending = None;
    }

    /// Confirm every write in the pending step, leaving reservations uninitialized.
    #[verifier::loop_isolation(false)]
    pub fn commit(&self, q: &mut RequestCache)
        requires old(q).valid(self), old(q).session().pending.is_some(),
        ensures
            final(q).valid(self), final(q).config() == old(q).config(),
            old(q).session().step(old(q).config(), self.state(), Command::Commit,
                Outcome::Returned(Reply::Done), self.state(), final(q).session()),
    {
        let ghost s = old(q).session();
        let ghost w = s.pending.unwrap();
        let steps = q.pending.take().unwrap();
        let ghost writes = s.req.slots.dom().filter(|p: Pos| p.0 < w.len()
            && w[p.0 as int].demand().writes.contains(p.1));
        let ghost done = |g: usize, i: usize| s.initialized.union(
            writes.filter(|p: Pos| super::plan::before(p, g, i)));
        let mut g = 0;
        assert(done(0, 0) =~= s.initialized);
        while g < steps.len()
            invariant
                g <= steps.len(), q.cursor.len() == steps.len(),
                q.slots.wf(), q.slots.bindings() == s.req.slots,
                q.slots.initialized() == done(g, 0),
                forall|k: int| 0 <= k < w.len() ==> #[trigger] q.cursor@[k] ==
                    if k < g { w[k].step.end } else { w[k].step.start },
            decreases steps.len() - g,
        {
            let ghost a = w[g as int];
            assert(a.valid());
            let policy = self.policies()[g];
            let start = q.cursor[g];
            let step = &steps[g];
            let mut i = start / policy.width;
            let end = crate::policy::extent(step.end, policy.width);
            proof {
                assert forall|p: Pos| #[trigger] writes.contains(p) && p.0 == g
                    implies i <= p.1 < end by {
                    let role = crate::adt::policy::Role::Write;
                    a.policy.exact(a.step, role, p.1);
                    let (r, x) = choose|r: nat, x: nat|
                        #[trigger] a.policy.access(a.step, role, r, x)
                            && x / a.policy.width == p.1;
                    let width = a.policy.width as int;
                    vstd::arithmetic::div_mod::lemma_div_is_ordered(
                        start as int, x as int, width);
                    vstd::arithmetic::div_mod::lemma_div_is_ordered(
                        x as int, step.end - 1, width);
                }
                assert(done(g, i) =~= done(g, 0));
            }
            while i < end
                invariant
                    q.slots.wf(), q.slots.bindings() == s.req.slots,
                    q.slots.initialized() == done(g, i),
                decreases end - i,
            {
                if policy.writes(start, step, i) {
                    assert(a.demand().mutable().contains(i as nat));
                    assert(s.req.slots.dom().contains(pos((g, i))));
                    let x = q.block((g, i)).unwrap();
                    q.slots.put((g, i), x, true);
                    assert(q.slots.bindings() =~= s.req.slots);
                }
                i += 1;
                assert(q.slots.initialized() =~= done(g, i));
            }
            q.cursor.set(g, step.end);
            g += 1;
            assert(q.slots.initialized() =~= done(g, 0));
        }
        assert(q.slots.initialized() =~= s.commit(w).initialized);
        assert(q.session().cursor =~= s.commit(w).cursor);
        proof { s.commit_iff(q.config(), w, q.session()); }
    }

    /// Return every binding, including reservations retained after abort.
    #[verifier::loop_isolation(false)]
    pub fn clear(&mut self, q: &mut RequestCache)
        requires old(q).accepts(old(self), Op::Clear),
        ensures
            final(q).valid(final(self)),
            old(q).effect(old(self), Op::Clear, Reply::Done, final(self), final(q)),
    {
        assert!(!q.is_pending());
        let ps = q.slots.keys();
        let a = q.preview(self, &ps);
        let ghost s = old(q).backing(old(self));
        let ghost t = s.released(positions(ps@).to_set());
        proof {
            assert(t.req.slots =~= Map::empty());
            t.req.empty_held();
            assert(t.initialized =~= Set::empty());
            assert(blocks(a.returned@).to_multiset() =~= s.req.held());
        }
        self.release(q, &ps, &a.returned);
        let mut g = 0;
        while g < q.lengths.len()
            invariant
                g <= q.lengths.len(), q.lengths.len() == s.req.lengths.len(),
                q.cursor.len() == q.lengths.len(),
                forall|k: int| 0 <= k < g ==>
                    #[trigger] q.lengths@[k] == 0,
                forall|k: int| 0 <= k < g ==> #[trigger] q.cursor@[k] == 0,
            decreases q.lengths.len() - g,
        {
            q.lengths.set(g, 0);
            q.cursor.set(g, 0);
            g += 1;
        }
        proof {
            assert(q.session().req.lengths =~= RequestLayout::empty(g as nat).lengths);
            assert(q.session().cursor =~= q.session().req.lengths);
            q.session().req.empty_held();
            assert(t.pool.refs =~= s.pool.refs.sub(s.req.held()));
            old(self).facts();
        }
    }
}

} // verus!
