// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::preview::Preview;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::{
    adt::{planning, policy::Role, provision::Backing, request::Pos},
    slots::positions,
};

verus! {

spec fn checked(a: Backing, w: Work, p: Pos) -> bool {
    let d = w[p.0 as int].demand();
    &&& d.inputs.contains(p.1) ==> a.initialized.contains(p)
    &&& d.mutable().contains(p.1) && a.req.slots.dom().contains(p)
        ==> a.pool.exclusive(a.req.slots[p])
}

pub(super) open spec fn before(p: Pos, g: usize, i: usize) -> bool {
    p.0 < g || (p.0 == g && p.1 < i)
}

spec fn scanned(a: Backing, w: Work, ps: Seq<Pos>, g: usize, i: usize) -> bool {
    &&& ps.no_duplicates()
    &&& forall|p: Pos| #[trigger] ps.to_set().contains(p) ==
        (before(p, g, i) && a.missing(w).contains(p))
    &&& forall|p: Pos| before(p, g, i) ==> #[trigger] checked(a, w, p)
}

proof fn advance(a: Backing, w: Work, ps: Seq<Pos>, g: usize, i: usize)
    requires
        g < w.len(), i < usize::MAX, scanned(a, w, ps, g, i),
        checked(a, w, pos((g, i))),
    ensures scanned(a, w, if a.missing(w).contains(pos((g, i))) {
        ps.push(pos((g, i)))
    } else { ps }, g, (i + 1) as usize),
{
    let p = pos((g, i));
    ps.to_set_ensures();
    assert(!ps.to_set().contains(p));
    ps.lemma_push_to_set_commute(p);
    assert(ps.push(p).no_duplicates());
}

proof fn next_group(a: Backing, w: Work, ps: Seq<Pos>, g: usize, i: usize)
    requires
        g < w.len(), g < usize::MAX, planning::valid(w), scanned(a, w, ps, g, i),
        w[g as int].demand().length == i,
    ensures scanned(a, w, ps, (g + 1) as usize, 0),
{
    let group = w[g as int];
    assert(group.valid());
    assert forall|p: Pos| #![trigger checked(a, w, p)]
        #![trigger a.missing(w).contains(p)]
        p.0 == g && p.1 >= i implies
        checked(a, w, p) && !a.missing(w).contains(p) by {
        planning::target_iff(w, p);
        group.policy.exact(group.step, Role::Input, p.1);
        group.policy.exact(group.step, Role::Write, p.1);
        group.policy.exact(group.step, Role::Reserve, p.1);
    }
    assert forall|p: Pos| #[trigger] ps.to_set().contains(p)
        == (before(p, (g + 1) as usize, 0) && a.missing(w).contains(p)) by {
        if p.0 == g && p.1 >= i { assert(!a.missing(w).contains(p)); }
    }
}

impl RequestCache {
    pub open spec fn can_prepare(&self, m: &KVCacheManager, steps: Seq<Step>) -> bool {
        self.valid(m) && self.session().allowed(self.config(), m.state(),
            Command::Prepare(self.work(steps)))
    }

    #[verifier::loop_isolation(false)]
    pub(super) fn expired(&self, m: &KVCacheManager, steps: &[Step])
        -> (out: Vec<Position>)
        requires self.valid(m),
            self.session().matches_work(self.config(), self.work(steps@)),
        ensures
            positions(out@).no_duplicates(),
            positions(out@).to_set()
                == self.session().req.releasable(self.work(steps@)),
    {
        let policies = m.policies();
        assert!(steps.len() == policies.len());
        let ghost w = self.work(steps@);
        let mut g = 0;
        let mut reclaim = false;
        while g < steps.len()
            invariant
                g <= steps.len(),
                !reclaim ==> forall|p: Pos| p.0 < g ==>
                    !#[trigger] self.session().req.releasable(w).contains(p),
            decreases steps.len() - g,
        {
            assert(w[g as int].valid());
            policies[g].check_step(self.cursor[g], &steps[g]);
            if policies[g].first_block(self.cursor[g]) > 0 { reclaim = true; }
            g += 1;
        }
        if !reclaim {
            assert(self.session().req.releasable(w) =~= Set::empty());
            let empty = Vec::new();
            assert(positions(empty@).to_set() =~= Set::empty());
            return empty;
        }
        let keys = self.slots.keys();
        let ghost all = positions(keys@);
        let ghost release = self.session().req.releasable(w);
        let mut out = Vec::new();
        let mut j = 0;
        while j < keys.len()
            invariant
                j <= keys.len(), positions(out@).no_duplicates(),
                positions(out@).to_set()
                    == all.take(j as int).to_set().intersect(release),
            decreases keys.len() - j,
        {
            let (g, i) = keys[j];
            let ghost p = all[j as int];
            let ghost prefix = all.take(j as int);
            let ghost selected = positions(out@);
            proof {
                all.to_set_ensures();
                assert(all.contains(p));
                assert(all.to_set().contains(p));
                assert(self.session().req.slots.dom().contains(p));
                assert(self.session().req.inside(p));
                assert(w[g as int].valid());
                assert(!prefix.contains(p)) by {
                    if prefix.contains(p) {
                        let k = prefix.lemma_contains_to_index(p);
                        assert(all[k] == p);
                    }
                }
                prefix.to_set_ensures();
                selected.to_set_ensures();
                assert(!prefix.to_set().contains(p));
                assert(!selected.to_set().contains(p));
                assert(!selected.contains(p));
                all.lemma_take_succ_push(j as int);
                prefix.lemma_push_to_set_commute(p);
            }
            if i < policies[g].first_block(self.cursor[g]) {
                assert(release.contains(p));
                out.push((g, i));
                assert(positions(out@) =~= selected.push(p));
                assert(selected.push(p).no_duplicates());
                proof { selected.lemma_push_to_set_commute(p); }
            } else {
                assert(!release.contains(p));
            }
            j += 1;
            assert(positions(out@).to_set()
                =~= all.take(j as int).to_set().intersect(release));
        }
        assert(all.take(j as int) == all);
        assert(positions(out@).to_set() =~= release);
        out
    }

    #[verifier::loop_isolation(false)]
    pub(super) fn plan(&self, m: &KVCacheManager, steps: &[Step], a: &Preview)
        -> (result: Option<Vec<Position>>)
        requires
            self.can_prepare(m, steps@),
            a.models(m, self.backing(m).reclaimed(self.work(steps@)).pool),
        ensures ({
            let w = self.work(steps@);
            let s = self.backing(m);
            &&& result.is_some() == s.fits(w)
            &&& result.is_some() ==> {
                let ps = positions(result.unwrap()@);
                &&& ps.no_duplicates()
                &&& ps.to_set() == s.reclaimed(w).missing(w)
            }
        }),
    {
        let ghost w = self.work(steps@);
        let ghost s = self.backing(m);
        let ghost t = s.reclaimed(w);
        proof {
            self.local(m);
            s.fits_iff(w, self.config().keys, self.other(m));
        }
        let mut out = Vec::new();
        let mut g = 0;
        assert(positions(out@).to_set() =~= Set::empty());
        while g < steps.len()
            invariant
                g <= steps.len(), scanned(t, w, positions(out@), g, 0),
                out.len() <= a.available,
            decreases steps.len() - g,
        {
            let policy = m.policies()[g];
            let start = self.cursor[g];
            let step = &steps[g];
            let ghost group = w[g as int];
            assert(group.valid());
            let length = policy.length(step);
            let mut i = policy.first_block(start).min(length);
            proof {
                assert forall|p: Pos| #![trigger checked(t, w, p)]
                    #![trigger t.missing(w).contains(p)]
                    p.0 == g && p.1 < i implies
                    checked(t, w, p) && !t.missing(w).contains(p) by {
                    planning::target_iff(w, p);
                    let step = group.step;
                    group.policy.excludes(step.start, p.1, step, Role::Input);
                    group.policy.excludes(step.start, p.1, step, Role::Write);
                    group.policy.excludes(step.start, p.1, step, Role::Reserve);
                }
                assert(scanned(t, w, positions(out@), g, i));
            }
            while i < length
                invariant
                    i == length || !group.policy.expired(group.step.start, i as nat),
                    i <= length, scanned(t, w, positions(out@), g, i),
                    out.len() <= a.available,
                decreases length - i,
            {
                let ghost ps = positions(out@);
                let ghost p = pos((g, i));
                let (input, mutable) = policy.access(start, step, i);
                proof {
                    planning::target_iff(w, p);
                    if input || mutable {
                        assert(!s.req.releasable(w).contains(p));
                        assert(t.req.slots.dom().contains(p)
                            == s.req.slots.dom().contains(p));
                    }
                    if t.prerequisites(w) {
                        assert(t.compatible(g as nat, group.demand()));
                        assert(checked(t, w, p));
                    }
                }
                if input || mutable {
                    match self.slots.get((g, i)) {
                        Some((x, initialized)) => {
                            assert(t.req.slots[p] == x.0);
                            proof {
                                t.req.multiplicity(x.0 as nat);
                                assert(t.req.held().count(x.0 as nat) > 0);
                            }
                            if input && !initialized { return None; }
                            if mutable && !a.writable(m, x, Ghost(t.pool)) {
                                return None;
                            }
                        },
                        None => {
                            if input { return None; }
                            out.push((g, i));
                            assert(positions(out@) =~= ps.push(p));
                        },
                    }
                }
                proof { advance(t, w, ps, g, i); }
                i += 1;
                assert(scanned(t, w, positions(out@), g, i));
                if out.len() > a.available {
                    proof {
                        positions(out@).unique_seq_to_set();
                        vstd::set_lib::lemma_len_subset(
                            positions(out@).to_set(), t.missing(w));
                    }
                    return None;
                }
            }
            proof { next_group(t, w, positions(out@), g, i); }
            g += 1;
        }
        proof {
            assert forall|p: Pos| #[trigger] t.missing(w).contains(p)
                implies p.0 < g by {
                planning::target_iff(w, p);
            }
            assert(positions(out@).to_set() =~= t.missing(w));
            positions(out@).unique_seq_to_set();
            assert forall|j: nat| j < w.len() implies
                #[trigger] t.compatible(j, w[j as int].demand()) by {
                let d = w[j as int].demand();
                assert forall|i: nat| #[trigger] d.inputs.contains(i) implies
                    t.usable((j, i), Role::Input) by { assert(checked(t, w, (j, i))); }
                assert forall|i: nat| #[trigger] d.mutable().contains(i)
                    && t.req.slots.dom().contains((j, i)) implies
                    t.usable((j, i), Role::Write) by { assert(checked(t, w, (j, i))); }
            }
        }
        Some(out)
    }
}

} // verus!
