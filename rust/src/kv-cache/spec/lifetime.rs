// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Lifetime of a binding under all forward continuations of a fixed policy.

use vstd::arithmetic::div_mod::lemma_div_is_ordered;
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::prelude::*;

use super::planning::{self, Work};
use super::policy::{CachePolicy, Pattern, Role, Step, boundary};
use super::request::{Pos, RequestKVState};

verus! {

pub open spec fn next(n: nat) -> Step {
    Step { start: n, end: n + 1, limit: n + 1, checkpoints: Set::empty() }
}

impl CachePolicy {
    pub open spec fn future_use(self, n: nat, i: nat) -> bool {
        exists|s: Step, role: Role| self.valid(s) && n <= s.start
            && #[trigger] self.needed(s, role, i)
    }

    // n is the earliest possible resume point, including any rollback.
    pub open spec fn expired(self, n: nat, i: nat) -> bool {
        i < self.first(next(n)) / self.width
    }

    proof fn ordered(self, n: nat, s: Step)
        requires self.valid(s), n <= s.start,
        ensures self.first(next(n)) <= self.first(s) <= s.start,
    {
        if let Pattern::Chunked(c) = self.pattern {
            lemma_div_is_ordered(n as int, s.start as int, c as int);
            lemma_mul_inequality((n / c) as int, (s.start / c) as int, c as int);
            boundary(s.start / c, s.start, c);
        }
    }

    pub proof fn excludes(self, n: nat, i: nat, s: Step, role: Role)
        requires self.valid(s), n <= s.start, self.expired(n, i),
        ensures
            !self.needed(s, role, i),
            !self.requirements(s).positions(role).contains(i),
    {
        self.exact(s, role, i);
        if self.needed(s, role, i) {
            let (q, x) = choose|q: nat, x: nat|
                #[trigger] self.access(s, role, q, x) && x / self.width == i;
            self.ordered(n, s);
            self.input_range(s, q, x);
            assert(self.first(next(n)) <= x);
            let f = self.first(next(n));
            lemma_div_is_ordered(f as int, x as int, self.width as int);
        }
    }

    // State i represents the checkpoint immediately before resuming at i + 1.
    pub proof fn checkpoint_iff(self, n: nat, i: nat)
        requires self.valid(next(n)), self.pattern == Pattern::Recurrent,
        ensures self.expired(n, i) == (i + 1 < n),
    {
        assert(self.width == 1);
        vstd::arithmetic::div_mod::lemma_div_by_multiple(
            self.first(next(n)) as int, 1,
        );
    }

    // Every retained historical block has a witness in the very next query.
    // A block at or beyond the write cursor has a possible future write.
    pub proof fn live_witness(self, n: nat, i: nat)
        requires self.valid(next(n)), !self.expired(n, i),
        ensures
            self.future_use(n, i),
            i < n / self.width ==> self.needed(next(n), Role::Input, i),
    {
        let w = self.width;
        let f = self.first(next(n));
        boundary(i, f, w);
        boundary(i, n, w);
        if i < n / w {
            if n <= i * w {
                lemma_div_is_ordered(n as int, (i * w) as int, w as int);
            }
            if n <= f {
                lemma_div_is_ordered(n as int, f as int, w as int);
            }
            let x = if i * w <= f { f } else { i * w };
            assert(f <= x < n && x / w == i);
            self.input_range(next(n), n, x);
            assert(self.access(next(n), Role::Input, n, x));
            assert(self.needed(next(n), Role::Input, i));
        } else {
            let x = if i == n / w { n } else { i * w };
            assert(n <= x && x / w == i);
            let s = Step { start: n, ..next(x) };
            assert(self.valid(s));
            assert(self.access(s, Role::Write, x, x));
            assert(self.needed(s, Role::Write, i));
        }
    }

    pub proof fn expired_iff(self, n: nat, i: nat)
        requires self.valid(next(n)),
        ensures self.expired(n, i) == !self.future_use(n, i),
    {
        if !self.expired(n, i) {
            self.live_witness(n, i);
        } else if self.future_use(n, i) {
            let (s, role) = choose|s: Step, role: Role| self.valid(s) && n <= s.start
                && #[trigger] self.needed(s, role, i);
            self.excludes(n, i, s, role);
        }
    }

    pub proof fn history_iff(self, n: nat, i: nat)
        requires self.valid(next(n)), i < n / self.width,
        ensures self.expired(n, i) == !self.requirements(next(n)).inputs.contains(i),
    {
        self.exact(next(n), Role::Input, i);
        if self.expired(n, i) {
            self.excludes(n, i, next(n), Role::Input);
        } else {
            self.live_witness(n, i);
        }
    }

    pub proof fn stays_expired(self, n: nat, m: nat, i: nat)
        requires self.valid(next(m)), n <= m, self.expired(n, i),
        ensures self.expired(m, i),
    {
        self.ordered(n, next(m));
        lemma_div_is_ordered(
            self.first(next(n)) as int, self.first(next(m)) as int, self.width as int,
        );
    }

    // On commit, the next step reads only previous inputs or new writes.
    pub proof fn handoff(self, s: Step, t: Step, i: nat)
        requires
            self.valid(s), self.valid(t), s.start < s.end, s.end == t.start,
            self.requirements(t).inputs.contains(i),
        ensures
            self.requirements(s).inputs.contains(i)
                || self.requirements(s).writes.contains(i),
    {
        self.exact(t, Role::Input, i);
        let (q, x) = choose|q: nat, x: nat|
            #[trigger] self.access(t, Role::Input, q, x) && x / self.width == i;
        self.input_range(t, q, x);
        if x < s.start {
            self.ordered(s.start, t);
            self.input_range(s, s.start, x);
            assert(self.access(s, Role::Input, s.start, x));
            self.exact(s, Role::Input, i);
        } else {
            assert(self.access(s, Role::Write, x, x));
            self.exact(s, Role::Write, i);
        }
    }
}

// Use each group's earliest possible start, not its scheduled end or limit.
impl RequestKVState {
    pub open spec fn releasable(self, w: Work) -> Set<Pos> {
        self.slots.dom().filter(|p: Pos| {
            &&& p.0 < w.len()
            &&& w[p.0 as int].policy.expired(w[p.0 as int].step.start, p.1)
        })
    }

    pub open spec fn safe(self, w: Work, remove: Set<Pos>) -> bool {
        &&& remove.subset_of(self.slots.dom())
        &&& forall|p: Pos| #[trigger] remove.contains(p) ==> {
            &&& p.0 < w.len()
            &&& !w[p.0 as int].policy.future_use(w[p.0 as int].step.start, p.1)
        }
    }

    pub proof fn safe_iff(self, w: Work, remove: Set<Pos>)
        requires planning::valid(w),
        ensures self.safe(w, remove) == remove.subset_of(self.releasable(w)),
    {
        assert forall|p: Pos| #[trigger] remove.contains(p) && p.0 < w.len()
            implies w[p.0 as int].policy.expired(w[p.0 as int].step.start, p.1)
                == !w[p.0 as int].policy.future_use(w[p.0 as int].step.start, p.1)
        by {
            let group = w[p.0 as int];
            assert(group.valid());
            group.policy.expired_iff(group.step.start, p.1);
        }
    }
}

} // verus!
