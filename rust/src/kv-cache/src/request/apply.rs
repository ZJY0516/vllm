// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
#[cfg(verus_keep_ghost)]
use crate::{
    adt::admission,
    refinement::{blocks, counts},
    slots::positions,
};

verus! {

/// Pair the new logical positions with their physical blocks in allocation order.
#[derive(Debug)]
pub struct Grant {
    pub positions: Vec<Position>,
    pub blocks: Vec<BlockId>,
}

pub open spec fn grant(r: Option<Grant>) -> admission::Grant {
    match r {
        Some(g) => Some((positions(g.positions@), blocks(g.blocks@))),
        None => None,
    }
}

proof fn transfer(
    tracked src: &mut Permits, tracked dst: &mut Permits, ids: Seq<BlockId>,
)
    requires
        old(src).instance_id() == old(dst).instance_id(),
        ids.to_multiset().subset_of(old(src).multiset()),
    ensures
        final(src).instance_id() == old(src).instance_id(),
        final(dst).instance_id() == old(dst).instance_id(),
        final(src).multiset() == old(src).multiset().sub(ids.to_multiset()),
        final(dst).multiset() == old(dst).multiset().add(ids.to_multiset()),
    decreases ids.len(),
{
    if ids.len() > 0 {
        let a = ids.drop_last();
        let x = ids.last();
        assert(ids =~= a.push(x));
        vstd::seq_lib::to_multiset_build(a, x);
        transfer(src, dst, a);
        dst.insert(src.remove(x));
    } else {
        ids.to_multiset_ensures();
    }
    assert(src.multiset() =~= old(src).multiset().sub(ids.to_multiset()));
    assert(dst.multiset() =~= old(dst).multiset().add(ids.to_multiset()));
}

impl RequestKVState {
    #[verifier::loop_isolation(false)]
    fn detach(&mut self, ps: &[Position])
        requires old(self).slots.wf(),
        ensures
            final(self).slots.wf(),
            final(self).slots.bindings() ==
                old(self).slots.bindings().remove_keys(positions(ps@).to_set()),
            final(self).slots.initialized() ==
                old(self).slots.initialized().difference(positions(ps@).to_set()),
            final(self).cursor == old(self).cursor,
            final(self).lengths == old(self).lengths,
            final(self).config() == old(self).config(),
            final(self).pending == old(self).pending,
            final(self).permits == old(self).permits,
    {
        let ghost all = positions(ps@);
        let ghost s = old(self).slots;
        let mut i = 0;
        proof {
            assert(all.take(0).to_set() =~= Set::empty());
            assert(s.bindings().remove_keys(Set::empty()) =~= s.bindings());
            assert(s.initialized().difference(Set::empty()) =~= s.initialized());
        }
        while i < ps.len()
            invariant
                i <= ps.len(), self.slots.wf(),
                self.slots.bindings()
                    == s.bindings().remove_keys(all.take(i as int).to_set()),
                self.slots.initialized()
                    == s.initialized().difference(all.take(i as int).to_set()),
            decreases ps.len() - i,
        {
            self.slots.remove(ps[i]);
            proof {
                all.lemma_take_succ_push(i as int);
                all.take(i as int).lemma_push_to_set_commute(all[i as int]);
                let r = all.take(i + 1).to_set();
                assert(self.slots.bindings() =~= s.bindings().remove_keys(r));
                assert(self.slots.initialized() =~= s.initialized().difference(r));
            }
            i += 1;
        }
        assert(all.take(i as int) == all);
    }

    #[verifier::loop_isolation(false)]
    fn grow(&mut self, steps: &[Step])
        requires
            old(self).session().valid(old(self).config()),
            old(self).session().matches_work(
                old(self).config(), old(self).work(steps@)),
        ensures
            final(self).slots == old(self).slots,
            final(self).cursor == old(self).cursor,
            final(self).config() == old(self).config(),
            final(self).work(steps@) == old(self).work(steps@),
            final(self).pending == old(self).pending,
            final(self).permits == old(self).permits,
            forall|g: int| 0 <= g < steps.len() ==> {
                let n = old(self).work(steps@)[g].demand().length;
                let k = old(self).lengths@[g];
                #[trigger] final(self).lengths@[g] == if k < n { n } else { k as nat }
            },
            final(self).lengths.len() == steps.len(),
    {
        let ghost w = old(self).work(steps@);
        let mut i = 0;
        while i < steps.len()
            invariant
                i <= steps.len(), self.lengths.len() == steps.len(),
                forall|g: int| 0 <= g < steps.len() ==> {
                    let n = w[g].demand().length;
                    let k = old(self).lengths@[g];
                    #[trigger] self.lengths@[g]
                        == if g < i && k < n { n } else { k as nat }
                },
            decreases steps.len() - i,
        {
            assert(w[i as int].valid());
            let n = self.policies[i].length(&steps[i]);
            if self.lengths[i] < n { self.lengths.set(i, n); }
            i += 1;
        }
    }

    // Reverse iteration follows the recursive definition of bind_all.
    #[verifier::loop_isolation(false)]
    fn bind(&mut self, ps: &[Position], ids: &[BlockId])
        requires
            old(self).slots.wf(), old(self).session().req.ready(positions(ps@)),
            old(self).session().initialized.subset_of(
                old(self).session().req.slots.dom()),
            ps.len() == ids.len(),
        ensures
            final(self).slots.wf(),
            final(self).session().req ==
                old(self).session().req.bind_all(positions(ps@), blocks(ids@)),
            final(self).session().initialized == old(self).session().initialized,
            final(self).cursor == old(self).cursor,
            final(self).policies == old(self).policies,
            final(self).keys == old(self).keys,
            final(self).permits == old(self).permits,
    {
        let ghost q = old(self).session().req;
        let ghost a = positions(ps@);
        let ghost b = blocks(ids@);
        let mut i = ps.len();
        while i > 0
            invariant
                i <= ps.len(), self.slots.wf(),
                self.session().req == q.bind_all(a.skip(i as int), b.skip(i as int)),
                self.session().initialized == old(self).session().initialized,
            decreases i,
        {
            i -= 1;
            proof {
                assert(a.contains(a[i as int]));
                assert(q.vacant(a[i as int]));
                assert(a.skip(i as int).drop_first() =~= a.skip(i + 1));
                assert(b.skip(i as int).drop_first() =~= b.skip(i + 1));
            }
            self.slots.put(ps[i], ids[i], false);
            assert(self.slots.initialized() =~= old(self).session().initialized);
        }
        assert(a.skip(0) == a && b.skip(0) == b);
    }
}

} // verus!

#[verus_verify]
impl KVCacheManager {
    #[verus_spec(
        requires
            old(q).valid(old(self)), old(q).session().pending.is_none(),
            old(q).session().req.held() == old(q).backing(old(self))
                .released(positions(ps@).to_set()).req.held()
                .add(blocks(ids@).to_multiset()),
        ensures
            final(self).instance_id() == old(self).instance_id(),
            final(q).valid(final(self)), final(q).config() == old(q).config(),
            final(q).backing(final(self)) ==
                old(q).backing(old(self)).released(positions(ps@).to_set()),
            final(q).session().cursor == old(q).session().cursor,
            final(q).session().pending.is_none(),
    )]
    pub(super) fn release(&mut self, q: &mut RequestKVState, ps: &[Position], ids: &[BlockId]) {
        proof_decl! {
            let ghost s = old(q).backing(old(self));
            let ghost t = s.released(positions(ps@).to_set());
            let tracked mut batch = Permits::empty(old(self).instance_id());
        }
        proof! {
            old(q).local(old(self));
            s.effects(old(q).other(old(self)), positions(ps@).to_set());
            counts(ids@);
            assert(ids@.to_multiset().subset_of(q.permits@.multiset()));
            transfer(q.permits.borrow_mut(), &mut batch, ids@);
            assert(batch.multiset() =~= ids@.to_multiset());
        }
        proof_with!(Tracked(batch));
        self.free(ids);
        q.detach(ps);
        proof! {
            self.delta(old(self), ids@);
            assert(self.state().refs =~= t.pool.refs);
            assert(self.state() == t.pool);
            assert(q.session().req == t.req);
            assert(q.owns(self));
            assert(q.session().valid(q.config()));
            assert(q.session().req.held().subset_of(self.state().refs));
        }
    }

    /// All groups succeed together. Refusal leaves even the eviction order unchanged.
    #[verus_spec(r =>
        requires old(q).can_prepare(old(self), steps@),
        ensures
            final(q).valid(final(self)), final(q).config() == old(q).config(),
            final(self).instance_id() == old(self).instance_id(),
            r.is_none() ==> *final(self) == *old(self) && *final(q) == *old(q),
            old(q).session().step(old(q).config(), old(self).state(),
                Command::Prepare(old(q).work(steps@)), Outcome::Prepared(grant(r)),
                final(self).state(), final(q).session()),
    )]
    pub fn prepare(&mut self, q: &mut RequestKVState, steps: Vec<Step>) -> Option<Grant> {
        assert!(!q.is_pending());
        let remove = q.expired(&steps);
        let preview = q.preview(self, &remove);
        proof_decl! {
            let ghost s = old(q).backing(old(self));
            let ghost w = old(q).work(steps@);
            let ghost c = old(q).config();
            let ghost other = old(q).other(old(self));
            let ghost a = s.reclaimed(w);
        }
        proof! {
            old(q).local(old(self));
            s.fits_iff(w, c.keys, other);
            let r = s.released(positions(remove@).to_set());
            assert(a.req.slots == r.req.slots);
            assert forall|b: crate::adt::Block| #[trigger] a.req.held().count(b)
                == r.req.held().count(b) by {
                a.req.multiplicity(b);
                r.req.multiplicity(b);
                assert(a.req.positions(b) =~= r.req.positions(b));
            }
            assert(a.req.held() =~= r.req.held());
            assert(s.grown(w).req.held() == s.req.held());
            assert(a.pool == s.released(positions(remove@).to_set()).pool);
        }
        let positions = q.plan(self, &steps, &preview)?;
        proof_decl! { let ghost ps = crate::slots::positions(positions@); }
        self.release(q, &remove, &preview.returned);
        proof! {
            assert forall|g: int| 0 <= g < w.len() implies
                #[trigger] q.work(steps@)[g] == w[g] by {
                assert(q.config().policies[g] == c.policies[g]);
                assert(q.session().cursor[g] == old(q).session().cursor[g]);
            }
            assert(q.work(steps@) =~= w);
            assert(q.session().matches_work(c, w));
        }
        q.grow(&steps);
        proof_decl! {
            let ghost staged = *self;
            let tracked batch;
        }
        proof! {
            assert(q.session().req.lengths =~= a.req.lengths);
            assert(q.backing(self) == a);
            a.provision_missing(w, other, c.keys, ps);
            ps.unique_seq_to_set();
            self.capacity();
        }
        let result = {
            proof_with!(=> Tracked(batch));
            self.allocate(positions.len())
        };
        let ids = result.unwrap();
        proof! {
            staged.allocation_step(self, positions.len(), ids);
            counts(ids@);
            let tracked mut src = batch;
            transfer(&mut src, q.permits.borrow_mut(), ids@);
            a.req.batch(ps, blocks(ids@));
        }
        q.bind(&positions, &ids);
        q.pending = Some(steps);
        proof! {
            let t = q.backing(self);
            assert(q.owns(self));
            assert(q.work(steps@) =~= w);
            assert(a.req.held().subset_of(a.pool.refs));
            assert(a.allocates(c.keys, ps, blocks(ids@), t));
            let g = Some((ps, blocks(ids@)));
            assert(s.prepare(w, c.keys, g, t));
            old(q).session().step_iff(c, s.pool, other, Command::Prepare(w),
                Outcome::Prepared(g), self.state(), q.session());
            assert(q.session().valid(c));
            s.prepare_iff(w, c.keys, other, g, t);
            assert(t.req.held().subset_of(t.pool.refs));
        }
        Some(Grant {
            positions,
            blocks: ids,
        })
    }
}
