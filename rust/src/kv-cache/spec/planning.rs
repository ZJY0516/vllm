// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Least additional allocation after logical growth and input restoration.

use vstd::prelude::*;

use super::composition::{self, Keys, Op};
use super::policy::{CachePolicy, Requirements, Role, Step};
use super::provision::Backing;
use super::request::{Pos, RequestKVState};
use super::{Batch, Block, Reply, State};

verus! {

pub ghost struct Group {
    pub policy: CachePolicy,
    pub step: Step,
}

impl Group {
    pub open spec fn demand(self) -> Requirements {
        self.policy.requirements(self.step)
    }

    pub open spec fn valid(self) -> bool {
        self.policy.valid(self.step)
    }
}

pub type Work = Seq<Group>;

pub open spec fn valid(w: Work) -> bool {
    forall|g: nat| g < w.len() ==> #[trigger] w[g as int].valid()
}

// Groups can have different widths and sparse layouts. Group identity is
// part of the position, so only overlaps within the same group collapse.
pub open spec fn targets(w: Work) -> Set<Pos>
    decreases w.len(),
{
    if w.len() == 0 {
        Set::empty()
    } else {
        let g = (w.len() - 1) as nat;
        targets(w.drop_last()).union(w.last().demand().mutable().map(|i: nat| (g, i)))
    }
}

pub(super) proof fn target_iff(w: Work, p: Pos)
    ensures targets(w).contains(p) ==
        (p.0 < w.len() && w[p.0 as int].demand().mutable().contains(p.1)),
    decreases w.len(),
{
    if w.len() > 0 {
        target_iff(w.drop_last(), p);
        let g = (w.len() - 1) as nat;
        let ts = w.last().demand().mutable();
        if p.0 == g && ts.contains(p.1) {
            assert(ts.map(|i: nat| (g, i)).contains(p));
        }
    }
}

impl Backing {
    pub open spec fn missing(self, w: Work) -> Set<Pos> {
        targets(w).difference(self.req.slots.dom())
    }

    pub open spec fn compatible(self, g: nat, r: Requirements) -> bool {
        &&& g < self.req.lengths.len()
        &&& r.length <= self.req.lengths[g as int]
        &&& forall|i: nat| #[trigger] r.inputs.contains(i)
            ==> self.usable((g, i), Role::Input)
        &&& forall|i: nat| #[trigger] r.mutable().contains(i)
            && self.req.slots.dom().contains((g, i))
            ==> self.usable((g, i), Role::Write)
    }

    pub open spec fn prerequisites(self, w: Work) -> bool {
        &&& self.req.lengths.len() == w.len()
        &&& forall|g: nat| g < w.len() ==>
            #[trigger] self.compatible(g, w[g as int].demand())
    }

    pub open spec fn ready(self, w: Work) -> bool {
        &&& self.req.lengths.len() == w.len()
        &&& forall|g: nat| g < w.len() ==>
            #[trigger] self.executable(g, w[g as int].policy, w[g as int].step)
    }

    pub open spec fn allocates(
        self, keys: Keys, ps: Seq<Pos>, ids: Seq<Block>, after: Backing,
    ) -> bool {
        &&& after.initialized == self.initialized
        &&& Op::Allocate(ps).step(self.pool, self.req, keys,
            Reply::Allocation(Some(ids)), after.pool, after.req)
    }

    pub proof fn least(
        self, w: Work, other: Batch, keys: Keys, ps: Seq<Pos>,
        ids: Seq<Block>, t: Backing,
    )
        requires self.valid(other), valid(w), self.allocates(keys, ps, ids, t),
        ensures
            t.valid(other),
            ps.no_duplicates(), ps.len() <= self.pool.available().len(),
            t.ready(w) ==
                (self.prerequisites(w) && self.missing(w).subset_of(ps.to_set())),
    {
        ps.to_set_ensures();
        assert(self.req.ready(ps));
        composition::allocation(
            self.pool, self.req, keys, ps, Some(ids), t.pool, t.req, other,
        );
        composition::preserves(self.pool, self.req, keys, Op::Allocate(ps),
            Reply::Allocation(Some(ids)), t.pool, t.req, other);
        assert forall|p: Pos| #[trigger] self.initialized.contains(p) implies
            t.req.slots.dom().contains(p) by {
            assert(self.req.slots.dom().contains(p));
            assert(!ps.contains(p));
        }
        assert forall|g: nat| g < w.len() implies
            (#[trigger] t.executable(g, w[g as int].policy, w[g as int].step)
                == self.sufficient(g, w[g as int].demand(), ps)) by {
            let group = w[g as int];
            assert(group.valid());
            t.supports_iff(g, group.policy, group.step);
            self.allocation_iff(other, keys, ps, ids, t.pool, t.req, g, group.demand());
        }
        if t.ready(w) {
            assert forall|g: nat| g < w.len() implies
                #[trigger] self.sufficient(g, w[g as int].demand(), ps) by {
                assert(t.executable(g, w[g as int].policy, w[g as int].step));
            }
            assert forall|p: Pos| #[trigger] self.missing(w).contains(p)
                implies ps.to_set().contains(p) by {
                target_iff(w, p);
                assert(self.sufficient(p.0, w[p.0 as int].demand(), ps));
                assert(ps.contains(p));
            }
            assert forall|g: nat| g < w.len() implies
                #[trigger] self.compatible(g, w[g as int].demand()) by {
                let r = w[g as int].demand();
                assert(self.sufficient(g, r, ps));
                assert forall|i: nat| #[trigger] r.mutable().contains(i)
                    && self.req.slots.dom().contains((g, i)) implies
                    self.usable((g, i), Role::Write) by {
                    assert(!ps.contains((g, i)));
                }
            }
        } else if self.prerequisites(w) && self.missing(w).subset_of(ps.to_set()) {
            assert forall|g: nat| g < w.len() implies
                #[trigger] t.executable(g, w[g as int].policy, w[g as int].step) by {
                let r = w[g as int].demand();
                assert(self.compatible(g, r));
                assert forall|i: nat| #[trigger] r.mutable().contains(i) implies
                    self.usable((g, i), Role::Write) || ps.contains((g, i)) by {
                    target_iff(w, (g, i));
                    if !self.req.slots.dom().contains((g, i)) {
                        assert(self.missing(w).contains((g, i)));
                        assert(ps.to_set().contains((g, i)));
                    }
                }
                assert(self.sufficient(g, r, ps));
            }
        }
    }

    pub open spec fn possible(self, w: Work, keys: Keys) -> bool {
        exists|ps: Seq<Pos>, ids: Seq<Block>, t: Backing|
            #[trigger] self.allocates(keys, ps, ids, t) && t.ready(w)
    }

    // Exactly the still-unbound writable positions form a valid batch.
    proof fn batch(self, w: Work, ps: Seq<Pos>)
        requires
            valid(w), self.prerequisites(w),
            ps.no_duplicates(), ps.to_set() == self.missing(w),
        ensures self.req.ready(ps),
    {
        ps.to_set_ensures();
        assert forall|p: Pos| #[trigger] ps.contains(p) implies self.req.vacant(p) by {
            assert(self.missing(w).contains(p));
            target_iff(w, p);
            let group = w[p.0 as int];
            assert(group.valid());
            assert(self.compatible(p.0, group.demand()));
            group.policy.exact(group.step, Role::Write, p.1);
            group.policy.exact(group.step, Role::Reserve, p.1);
            assert(p.1 < group.demand().length);
        }
    }

    // Any ordering of the minimum set works, even if the set is empty.
    pub proof fn provision_missing(
        self, w: Work, other: Batch, keys: Keys, ps: Seq<Pos>,
    )
        requires
            self.valid(other), valid(w), self.prerequisites(w),
            ps.no_duplicates(), ps.to_set() == self.missing(w),
            self.missing(w).len() <= self.pool.available().len(),
        ensures
            self.req.ready(ps),
            exists|ids: Seq<Block>, t: Backing|
                #[trigger] self.allocates(keys, ps, ids, t) && t.ready(w)
                && t.valid(other)
                && t.pool.available().len() + self.missing(w).len()
                    == self.pool.available().len(),
    {
        ps.unique_seq_to_set();
        self.batch(w, ps);
        let op = Op::Allocate(ps);
        let s = self.pool;
        let q = self.req;
        composition::total(s, q, keys, op);
        let (r, pool, req) = choose|r: Reply, pool: State, req: RequestKVState|
            #[trigger] op.step(s, q, keys, r, pool, req);
        if let Reply::Allocation(result) = r {
            composition::allocation(s, q, keys, ps, result, pool, req, other);
            assert(result.is_some());
            let ids = result.unwrap();
            let t = Backing { pool, req, ..self };
            assert(self.allocates(keys, ps, ids, t));
            self.least(w, other, keys, ps, ids, t);
            assert(t.ready(w));
        }
    }

    pub proof fn possible_iff(self, w: Work, other: Batch, keys: Keys)
        requires self.valid(other), valid(w),
        ensures self.possible(w, keys) ==
            (self.prerequisites(w)
                && self.missing(w).len() <= self.pool.available().len()),
    {
        let missing = self.missing(w);
        if self.possible(w, keys) {
            let (ps, ids, t) = choose|ps: Seq<Pos>, ids: Seq<Block>, t: Backing|
                #[trigger] self.allocates(keys, ps, ids, t) && t.ready(w);
            self.least(w, other, keys, ps, ids, t);
            ps.unique_seq_to_set();
            vstd::set_lib::lemma_len_subset(missing, ps.to_set());
        } else if self.prerequisites(w)
            && missing.len() <= self.pool.available().len() {
            missing.lemma_to_seq_to_set_id();
            missing.lemma_to_seq_no_duplicates();
            self.provision_missing(w, other, keys, missing.to_seq());
        }
    }
}

} // verus!
