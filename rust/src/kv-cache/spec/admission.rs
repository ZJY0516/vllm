// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Atomic admission of all groups after prefix restoration.

use vstd::prelude::*;

use super::composition::{self, Keys, Op};
use super::planning::{self, Work};
use super::policy::{extent_iff, Role};
use super::provision::Backing;
use super::request::{Pos, RequestKVState};
use super::{Batch, Block, Reply};

verus! {

// None is refusal. An empty successful batch can still schedule work.
pub type Grant = Option<(Seq<Pos>, Seq<Block>)>;

pub open spec fn needs_write_access(w: Work, p: Pos) -> bool {
    &&& p.0 < w.len()
    &&& {
        let g = w[p.0 as int];
        g.policy.needed(g.step, Role::Write, p.1)
            || g.policy.needed(g.step, Role::Reserve, p.1)
    }
}

impl Backing {
    pub open spec fn grow_prefix(self, w: Work, count: nat) -> Self {
        let old = self.req.lengths;
        let lengths = Seq::new(old.len(), |g: int| {
            if g < count && g < w.len() && old[g] < w[g].demand().length {
                w[g].demand().length
            } else {
                old[g]
            }
        });
        Backing { req: RequestKVState { lengths, ..self.req }, ..self }
    }

    pub open spec fn grown(self, w: Work) -> Self {
        self.grow_prefix(w, w.len())
    }

    pub open spec fn reclaimed(self, w: Work) -> Self {
        self.grown(w).released(self.req.releasable(w))
    }

    proof fn growth(self, w: Work, other: Batch, count: nat)
        requires self.valid(other), w.len() == self.req.lengths.len(), count <= w.len(),
        ensures self.grow_prefix(w, count).valid(other),
    {
        let q = self.grow_prefix(w, count).req;
        assert forall|p: Pos| #[trigger] q.slots.dom().contains(p)
            implies q.inside(p) by {
            assert(self.req.inside(p));
        }
        assert(q.held() == self.req.held());
    }

    // Each prefix of the group expansion uses ordinary Grow operations.
    pub proof fn grow_one(self, w: Work, other: Batch, keys: Keys, g: nat)
        requires self.valid(other), w.len() == self.req.lengths.len(), g < w.len(),
        ensures ({
            let a = self.grow_prefix(w, g);
            let b = self.grow_prefix(w, g + 1);
            Op::Grow(g, b.req.lengths[g as int]).step(
                a.pool, a.req, keys, Reply::Done, b.pool, b.req,
            )
        }),
    {
        self.growth(w, other, g);
        let a = self.grow_prefix(w, g);
        let b = self.grow_prefix(w, g + 1);
        let n = b.req.lengths[g as int];
        assert(b.req.lengths =~= a.req.lengths.update(g as int, n));
        assert(a.req.held().subset_of(a.pool.refs));
    }

    // Quantify over all safe release sets, arbitrary batches and placements.
    pub open spec fn feasible(self, w: Work, keys: Keys) -> bool {
        let a = self.grown(w);
        exists|r: Set<Pos>| #[trigger] a.req.safe(w, r)
            && a.released(r).possible(w, keys)
    }

    pub open spec fn fits(self, w: Work) -> bool {
        let a = self.reclaimed(w);
        a.prerequisites(w) && a.missing(w).len() <= a.pool.available().len()
    }

    pub proof fn fits_iff(self, w: Work, keys: Keys, other: Batch)
        requires
            self.valid(other), planning::valid(w), w.len() == self.req.lengths.len(),
        ensures
            self.reclaimed(w).valid(other),
            self.reclaimed(w).pool.refs.subset_of(self.pool.refs),
            self.req.safe(w, self.req.releasable(w)),
            self.fits(w) == self.feasible(w, keys),
            self.reclaimed(w).missing(w) == self.missing(w),
    {
        self.growth(w, other, w.len());
        let a = self.grown(w);
        let r = self.req.releasable(w);
        assert(a.req.releasable(w) == r);
        self.req.safe_iff(w, r);
        a.effects(other, r);
        a.keeps_plan(other, w, r);
        a.optimal(other, w, keys);
        self.reclaimed(w).possible_iff(w, other, keys);
    }

    pub open spec fn prepare(self, w: Work, keys: Keys, grant: Grant, t: Self) -> bool {
        let a = self.reclaimed(w);
        match grant {
            None => !self.fits(w) && t == self,
            Some((ps, ids)) => {
                &&& self.fits(w)
                &&& ps.no_duplicates()
                &&& ps.to_set() == a.missing(w)
                &&& a.allocates(keys, ps, ids, t)
            },
        }
    }

    // Specify the intermediate state by observations, without executing Grow or Take.
    pub open spec fn staging(self, w: Work, other: Batch, a: Self) -> bool {
        &&& a.valid(other)
        &&& a.pool.blocks == self.pool.blocks
        &&& a.pool.cache == self.pool.cache
        &&& a.req.lengths.len() == w.len()
        &&& forall|g: int| 0 <= g < w.len() ==> {
            let n = #[trigger] a.req.lengths[g];
            let old = self.req.lengths[g];
            let width = w[g].policy.width;
            &&& old <= n
            &&& w[g].step.limit <= n * width
            &&& old < n ==> (n - 1) * width < w[g].step.limit
        }
        &&& forall|p: Pos| #[trigger] a.req.slots.dom().contains(p) ==
            (self.req.slots.dom().contains(p) && p.0 < w.len()
                && w[p.0 as int].policy.future_use(w[p.0 as int].step.start, p.1))
        &&& forall|p: Pos| #[trigger] a.req.slots.dom().contains(p) ==>
            a.req.slots[p] == self.req.slots[p]
        &&& a.initialized == self.initialized.intersect(a.req.slots.dom())
    }

    pub proof fn staging_iff(self, w: Work, other: Batch, a: Self)
        requires
            self.valid(other), planning::valid(w), w.len() == self.req.lengths.len(),
        ensures self.staging(w, other, a) == (a == self.reclaimed(w)),
    {
        let v = self.reclaimed(w);
        self.growth(w, other, w.len());
        self.grown(w).effects(other, self.req.releasable(w));
        if a == v || self.staging(w, other, a) {
            assert forall|g: int| 0 <= g < w.len() implies {
                let n = #[trigger] a.req.lengths[g];
                let old = self.req.lengths[g];
                let width = w[g].policy.width;
                &&& n == v.req.lengths[g]
                &&& old <= n
                &&& w[g].step.limit <= n * width
                &&& old < n ==> (n - 1) * width < w[g].step.limit
            } by {
                let n = a.req.lengths[g];
                assert(w[g].valid());
                extent_iff(w[g].step.limit, w[g].policy.width, n);
                if n > 0 {
                    extent_iff(w[g].step.limit, w[g].policy.width, (n - 1) as nat);
                }
            }
            assert forall|p: Pos| #[trigger] v.req.slots.dom().contains(p) ==
                (self.req.slots.dom().contains(p) && p.0 < w.len()
                    && w[p.0 as int].policy.future_use(w[p.0 as int].step.start, p.1))
            by {
                if self.req.slots.dom().contains(p) {
                    assert(self.req.inside(p));
                    let g = w[p.0 as int];
                    assert(g.valid());
                    g.policy.expired_iff(g.step.start, p.1);
                }
            }
            assert(a.req.lengths =~= v.req.lengths);
            assert(a.req.slots =~= v.req.slots);
            assert(v.initialized =~= self.initialized.intersect(v.req.slots.dom()));
        }
    }

    // Observe success through per-query access, layout, counts and index changes.
    pub open spec fn admission_contract(
        self, w: Work, keys: Keys, other: Batch, grant: Grant, t: Self,
    ) -> bool {
        match grant {
            None => !self.feasible(w, keys) && t == self,
            Some((ps, ids)) => exists|a: Backing| {
                &&& #[trigger] self.staging(w, other, a)
                &&& t.ready(w)
                &&& t.initialized == a.initialized
                &&& forall|p: Pos| #[trigger] ps.contains(p) ==>
                    needs_write_access(w, p)
                &&& Op::Allocate(ps).contract(a.pool, a.req, keys,
                    Reply::Allocation(Some(ids)), t.pool, t.req, other)
            },
        }
    }

    pub proof fn prepare_iff(
        self, w: Work, keys: Keys, other: Batch, grant: Grant, t: Self,
    )
        requires
            self.valid(other), planning::valid(w), w.len() == self.req.lengths.len(),
        ensures
            self.prepare(w, keys, grant, t) ==
                self.admission_contract(w, keys, other, grant, t),
            self.prepare(w, keys, grant, t) ==> {
                &&& t.valid(other)
                &&& t.pool.blocks == self.pool.blocks
                &&& grant.is_some() == self.feasible(w, keys)
                &&& grant.is_some() ==> t.ready(w)
                    && t.pool.available().len() + self.missing(w).len()
                        == self.reclaimed(w).pool.available().len()
            },
    {
        self.fits_iff(w, keys, other);
        let a = self.reclaimed(w);
        assert forall|v: Backing| #[trigger] self.staging(w, other, v) == (v == a) by {
            self.staging_iff(w, other, v);
        }
        assert(self.staging(w, other, a));
        if let Some((ps, ids)) = grant {
            composition::step_iff_contract(
                a.pool, a.req, keys, Op::Allocate(ps),
                Reply::Allocation(Some(ids)), t.pool, t.req, other,
            );
            if self.prepare(w, keys, grant, t)
                || self.admission_contract(w, keys, other, grant, t) {
                assert(a.allocates(keys, ps, ids, t));
                a.least(w, other, keys, ps, ids, t);
                composition::allocation(a.pool, a.req, keys, ps, Some(ids),
                    t.pool, t.req, other);
                ps.unique_seq_to_set();
                ps.to_set_ensures();
                assert forall|p: Pos| #[trigger] ps.contains(p) implies
                    needs_write_access(w, p) == a.missing(w).contains(p) by {
                    planning::target_iff(w, p);
                    assert(a.req.vacant(p));
                    if p.0 < w.len() {
                        let g = w[p.0 as int];
                        assert(g.valid());
                        g.policy.exact(g.step, Role::Write, p.1);
                        g.policy.exact(g.step, Role::Reserve, p.1);
                    }
                }
                if t.ready(w) && self.admission_contract(w, keys, other, grant, t) {
                    assert(ps.to_set() =~= a.missing(w));
                }
            }
        }
    }

    pub proof fn prepare_total(self, w: Work, keys: Keys, other: Batch)
        requires
            self.valid(other), planning::valid(w), w.len() == self.req.lengths.len(),
        ensures exists|grant: Grant, t: Backing|
            #[trigger] self.prepare(w, keys, grant, t),
    {
        if self.fits(w) {
            self.fits_iff(w, keys, other);
            let a = self.reclaimed(w);
            let m = a.missing(w);
            m.lemma_to_seq_to_set_id();
            m.lemma_to_seq_no_duplicates();
            let ps = m.to_seq();
            a.provision_missing(w, other, keys, ps);
            let (ids, t) = choose|ids: Seq<Block>, t: Backing|
                #[trigger] a.allocates(keys, ps, ids, t);
            assert(self.prepare(w, keys, Some((ps, ids)), t));
        } else {
            assert(self.prepare(w, keys, None, self));
        }
    }
}

} // verus!
