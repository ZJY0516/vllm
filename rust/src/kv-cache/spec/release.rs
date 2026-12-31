// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Release a set of bindings by ordinary Take operations, in any order.

use vstd::prelude::*;

use super::composition::{Keys, Op};
use super::planning::{self, Work};
use super::policy::{Role, Step};
use super::provision::Backing;
use super::request::{Pos, RequestKVState};
use super::{Batch, Block, Reply, State};

verus! {

impl Backing {
    pub open spec fn released(self, remove: Set<Pos>) -> Backing {
        let req = RequestKVState {
            slots: self.req.slots.remove_keys(remove),
            ..self.req
        };
        let refs = self.pool.refs.sub(self.req.held()).add(req.held());
        Backing {
            req,
            pool: State { refs, ..self.pool },
            initialized: self.initialized.difference(remove),
        }
    }

    pub proof fn effects(self, other: Batch, remove: Set<Pos>)
        requires self.valid(other),
        ensures
            self.released(remove).valid(other),
            self.released(remove).pool.refs.subset_of(self.pool.refs),
            forall|p: Pos, role: Role| !remove.contains(p) && self.usable(p, role)
                ==> #[trigger] self.released(remove).usable(p, role),
            forall|b: Block|
                #[trigger] self.released(remove).pool.available().contains(b)
                == (self.pool.blocks.contains(b) && other.count(b) == 0
                    && self.req.positions(b).subset_of(remove)),
    {
        let t = self.released(remove);
        assert(self.pool.refs.sub(self.req.held()) =~= other);
        assert(t.pool.refs =~= t.req.held().add(other));
        assert forall|b: Block|
            #[trigger] t.pool.refs.count(b) <= self.pool.refs.count(b)
            && ((t.pool.refs.count(b) == 0) ==
                (other.count(b) == 0 && self.req.positions(b).subset_of(remove))) by {
            self.req.multiplicity(b);
            t.req.multiplicity(b);
            assert(t.req.positions(b) =~= self.req.positions(b).difference(remove));
            vstd::set_lib::lemma_len_subset(t.req.positions(b), self.req.positions(b));
            assert(t.pool.refs.count(b) == t.req.positions(b).len() + other.count(b));
            assert(t.pool.refs.count(b) <= self.pool.refs.count(b));
            if t.req.positions(b).len() == 0 {
                assert(t.req.positions(b) =~= Set::empty());
                assert forall|p: Pos| #[trigger] self.req.positions(b).contains(p)
                    implies remove.contains(p) by {
                    assert(!t.req.positions(b).contains(p));
                }
            } else {
                let p = t.req.positions(b).choose();
                assert(t.req.positions(b).contains(p));
                assert(self.req.positions(b).contains(p));
            }
        }
        assert forall|p: Pos, role: Role| !remove.contains(p) && self.usable(p, role)
            implies #[trigger] t.usable(p, role) by {
            let b = self.req.slots[p];
            assert(t.req.slots.dom().contains(p));
            assert(t.req.slots[p] == b);
            t.req.multiplicity(b);
            assert(t.req.held().count(b) > 0);
            assert(0 < t.pool.refs.count(b) <= self.pool.refs.count(b));
        }
    }

    // Logical removal needs no knowledge of which tasks hold physical IDs.
    pub proof fn release_during_task(
        self, other: Batch, task: Batch, uses: Set<Block>, remove: Set<Pos>,
    )
        requires self.valid(other.add(task)), super::task::covers(task, uses),
        ensures
            self.released(remove).valid(other.add(task)),
            self.released(remove).pool.available().disjoint(uses),
    {
        self.effects(other.add(task), remove);
    }

    pub open spec fn takes(self, keys: Keys, p: Pos, t: Backing) -> bool {
        &&& Op::Take(p).step(self.pool, self.req, keys, Reply::Done, t.pool, t.req)
        &&& t.initialized == self.initialized.remove(p)
    }

    // Every extension of a partial release is exactly one existing ADT step.
    pub proof fn take_next(
        self, other: Batch, keys: Keys, removed: Set<Pos>, p: Pos,
    )
        requires
            self.valid(other), self.req.slots.dom().contains(p), !removed.contains(p),
        ensures
            self.released(removed).takes(keys, p, self.released(removed.insert(p))),
    {
        let a = self.released(removed);
        let b = self.released(removed.insert(p));
        self.effects(other, removed);
        self.effects(other, removed.insert(p));
        assert(b.initialized =~= a.initialized.remove(p));
        assert(b.req.slots =~= a.req.take(p).slots);
        a.req.take_one(p);
        let id = a.req.slots[p];
        assert(a.pool.refs.count(id) > 0);
        assert(b.pool.refs =~= a.pool.refs.sub(Batch::singleton(id)));
    }

    pub proof fn take_all(self, other: Batch, keys: Keys, ps: Seq<Pos>)
        requires
            self.valid(other), ps.no_duplicates(),
            ps.to_set().subset_of(self.req.slots.dom()),
        ensures
            self.released(Set::empty()) == self,
            forall|k: int| 0 <= k < ps.len() ==> self.released(ps.take(k).to_set())
                .takes(keys, #[trigger] ps[k], self.released(ps.take(k + 1).to_set())),
    {
        let empty = self.released(Set::empty());
        assert(empty.req.slots =~= self.req.slots);
        assert(empty.pool.refs =~= self.pool.refs);
        assert(empty.initialized =~= self.initialized);
        ps.to_set_ensures();
        assert forall|k: int| 0 <= k < ps.len() implies
            self.released(ps.take(k).to_set())
                .takes(keys, #[trigger] ps[k], self.released(ps.take(k + 1).to_set()))
        by {
            let prefix = ps.take(k);
            assert(ps.take(k + 1) =~= prefix.push(ps[k]));
            assert(ps.contains(ps[k]));
            if prefix.contains(ps[k]) {
                let j = prefix.lemma_contains_to_index(ps[k]);
                assert(ps[j] == ps[k]);
            }
            prefix.to_set_ensures();
            self.take_next(other, keys, prefix.to_set(), ps[k]);
            prefix.lemma_push_to_set_commute(ps[k]);
            assert(ps.take(k + 1).to_set() =~= prefix.to_set().insert(ps[k]));
        }
    }

    pub proof fn preserves_execution(
        self, other: Batch, w: Work, remove: Set<Pos>, g: nat, s: Step,
    )
        requires
            self.valid(other), self.req.safe(w, remove),
            g < w.len(), w[g as int].step.start <= s.start,
            w[g as int].policy.valid(s), self.executable(g, w[g as int].policy, s),
        ensures self.released(remove).executable(g, w[g as int].policy, s),
    {
        let a = w[g as int].policy;
        let t = self.released(remove);
        self.effects(other, remove);
        assert forall|role: Role, q: nat, x: nat| #[trigger] a.access(s, role, q, x)
            implies t.usable((g, x / a.width), role) by {
            let i = x / a.width;
            let p = (g, i);
            assert(a.needed(s, role, i));
            assert(a.future_use(w[g as int].step.start, i));
            assert(!remove.contains(p));
            assert(self.usable(p, role));
        }
    }

    pub proof fn maximum(self, other: Batch, w: Work, remove: Set<Pos>)
        requires self.valid(other), planning::valid(w), self.req.safe(w, remove),
        ensures
            self.req.safe(w, self.req.releasable(w)),
            self.released(remove).pool.available().subset_of(
                self.released(self.req.releasable(w)).pool.available(),
            ),
    {
        let all = self.req.releasable(w);
        self.req.safe_iff(w, all);
        self.req.safe_iff(w, remove);
        self.effects(other, remove);
        self.effects(other, all);
    }

    pub(super) proof fn keeps_plan(self, other: Batch, w: Work, remove: Set<Pos>)
        requires self.valid(other), planning::valid(w), self.req.safe(w, remove),
        ensures
            self.released(remove).missing(w) == self.missing(w),
            self.prerequisites(w) ==> self.released(remove).prerequisites(w),
    {
        let t = self.released(remove);
        self.effects(other, remove);
        self.req.safe_iff(w, remove);
        assert forall|p: Pos| #[trigger] remove.contains(p) implies
            !planning::targets(w).contains(p) by {
            let group = w[p.0 as int];
            assert(group.valid());
            group.policy.excludes(group.step.start, p.1, group.step, Role::Write);
            group.policy.excludes(group.step.start, p.1, group.step, Role::Reserve);
            planning::target_iff(w, p);
        }
        assert(t.missing(w) =~= self.missing(w));
        if self.prerequisites(w) {
            assert forall|g: nat| g < w.len() implies
                #[trigger] t.compatible(g, w[g as int].demand()) by {
                let group = w[g as int];
                let r = group.demand();
                assert(group.valid());
                assert(self.compatible(g, r));
                assert forall|i: nat| #[trigger] r.inputs.contains(i) implies
                    t.usable((g, i), Role::Input) by {
                    if remove.contains((g, i)) {
                        group.policy.excludes(
                            group.step.start, i, group.step, Role::Input,
                        );
                    }
                }
                assert forall|i: nat| #[trigger] r.mutable().contains(i)
                    && t.req.slots.dom().contains((g, i)) implies
                    t.usable((g, i), Role::Write) by {
                    assert(self.usable((g, i), Role::Write));
                }
            }
        }
    }

    // No search over safe subsets is necessary for one allocation.
    pub proof fn optimal(self, other: Batch, w: Work, keys: Keys)
        requires self.valid(other), planning::valid(w),
        ensures self.released(self.req.releasable(w)).possible(w, keys) ==
            (exists|r: Set<Pos>| #[trigger] self.req.safe(w, r)
                && self.released(r).possible(w, keys)),
    {
        let all = self.req.releasable(w);
        let t = self.released(all);
        self.req.safe_iff(w, all);
        if exists|r: Set<Pos>| #[trigger] self.req.safe(w, r)
            && self.released(r).possible(w, keys) {
            let r = choose|r: Set<Pos>| #[trigger] self.req.safe(w, r)
                && self.released(r).possible(w, keys);
            let a = self.released(r);
            self.maximum(other, w, r);
            self.effects(other, r);
            self.effects(other, all);
            self.req.safe_iff(w, r);
            let rest = all.difference(r);
            assert(a.req.releasable(w) =~= rest);
            a.req.safe_iff(w, rest);
            a.keeps_plan(other, w, rest);
            assert(a.released(rest).req.slots =~= t.req.slots);
            assert(a.released(rest).initialized =~= t.initialized);
            assert(a.released(rest).pool.refs =~= t.pool.refs);
            assert(a.released(rest) == t);
            a.possible_iff(w, other, keys);
            t.possible_iff(w, other, keys);
            vstd::set_lib::lemma_len_subset(a.pool.available(), t.pool.available());
        }
    }
}

} // verus!
