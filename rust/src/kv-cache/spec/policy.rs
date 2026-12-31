// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Logical requirements for a scheduled range, independent of physical placement.

use vstd::arithmetic::div_mod::{
    lemma_div_by_multiple, lemma_div_by_multiple_is_strongly_ordered,
    lemma_div_is_ordered,
};
use vstd::prelude::*;

verus! {

pub ghost struct Step {
    pub start: nat,
    pub end: nat,
    pub limit: nat,
    // For recurrent groups, materialize the state after each listed token.
    pub checkpoints: Set<nat>,
}

pub ghost enum Pattern {
    Full,
    Sliding(nat),
    Chunked(nat),
    Recurrent,
}

pub ghost struct CachePolicy {
    pub pattern: Pattern,
    pub width: nat,
}

pub ghost enum Role {
    Input,
    Write,
    Reserve,
}

pub ghost struct Requirements {
    pub length: nat,
    pub inputs: Set<nat>,
    pub writes: Set<nat>,
    pub reserves: Set<nat>,
}

impl Requirements {
    pub open spec fn positions(self, role: Role) -> Set<nat> {
        match role {
            Role::Input => self.inputs,
            Role::Write => self.writes,
            Role::Reserve => self.reserves,
        }
    }

    pub open spec fn mutable(self) -> Set<nat> {
        self.writes.union(self.reserves)
    }

    pub open spec fn required(self) -> Set<nat> {
        self.inputs.union(self.mutable())
    }
}

impl CachePolicy {
    pub open spec fn valid(self, s: Step) -> bool {
        &&& s.start <= s.end <= s.limit
        &&& self.width > 0
        &&& match self.pattern {
            Pattern::Full => true,
            Pattern::Sliding(w) | Pattern::Chunked(w) => w > 0,
            Pattern::Recurrent => {
                &&& self.width == 1
                &&& forall|x: nat| #[trigger] s.checkpoints.contains(x)
                    ==> s.start <= x < s.end
            },
        }
    }

    // Reference semantics. Inputs produced inside this step need no prior binding.
    pub open spec fn access(self, s: Step, role: Role, query: nat, x: nat) -> bool {
        match role {
            Role::Input => {
                &&& s.start <= query < s.end
                &&& x < s.start
                &&& match self.pattern {
                    Pattern::Full => true,
                    Pattern::Sliding(w) => query < x + w,
                    Pattern::Chunked(w) => x / w == query / w,
                    Pattern::Recurrent => x + 1 == query,
                }
            },
            Role::Write => {
                &&& s.start <= query < s.end
                &&& query == x
                &&& match self.pattern {
                    Pattern::Recurrent => s.checkpoints.contains(x) || x + 1 == s.end,
                    _ => true,
                }
            },
            Role::Reserve => s.end <= query < s.limit && query == x,
        }
    }

    pub open spec fn needed(self, s: Step, role: Role, i: nat) -> bool {
        exists|q: nat, x: nat| #[trigger] self.access(s, role, q, x)
            && x / self.width == i
    }

    // Earliest prior token needed by the first query.
    pub open spec fn first(self, s: Step) -> nat {
        if s.start == s.end {
            s.start
        } else {
            match self.pattern {
                Pattern::Full => 0,
                Pattern::Sliding(w) => if s.start < w {
                    0
                } else {
                    (s.start + 1 - w) as nat
                },
                Pattern::Chunked(w) => (s.start / w) * w,
                Pattern::Recurrent => if s.start == 0 {
                    0
                } else {
                    (s.start - 1) as nat
                },
            }
        }
    }

    pub open spec fn requirements(self, s: Step) -> Requirements {
        Requirements {
            length: extent(s.limit, self.width),
            inputs: span(self.first(s), s.start, self.width),
            writes: match self.pattern {
                Pattern::Recurrent if s.start < s.end =>
                    s.checkpoints.insert((s.end - 1) as nat),
                _ => span(s.start, s.end, self.width),
            },
            reserves: span(s.end, s.limit, self.width),
        }
    }
}

pub open spec fn extent(end: nat, width: nat) -> nat {
    if end == 0 { 0 } else { (end - 1) as nat / width + 1 }
}

// Half-open intervals. Rounding an empty, unaligned range must give no blocks.
pub open spec fn span(lo: nat, hi: nat, width: nat) -> Set<nat> {
    if lo < hi { Set::range(lo / width, extent(hi, width)) } else { Set::empty() }
}

pub(super) proof fn boundary(i: nat, x: nat, w: nat)
    requires w > 0,
    ensures (i * w <= x) == (i <= x / w), i * w / w == i,
{
    lemma_div_by_multiple(i as int, w as int);
    if x < i * w {
        lemma_div_by_multiple_is_strongly_ordered(
            x as int, (i * w) as int, i as int, w as int,
        );
    } else {
        lemma_div_is_ordered((i * w) as int, x as int, w as int);
    }
}

proof fn span_iff(lo: nat, hi: nat, w: nat, i: nat)
    requires w > 0,
    ensures span(lo, hi, w).contains(i) ==
        (exists|x: nat| lo <= x < hi && #[trigger] (x / w) == i),
{
    if lo < hi {
        lemma_div_is_ordered(lo as int, hi - 1, w as int);
        vstd::set_lib::range_set_properties(lo / w, extent(hi, w));
        if span(lo, hi, w).contains(i) {
            boundary(i, (hi - 1) as nat, w);
            boundary(i, lo, w);
            let x = if i * w <= lo { lo } else { i * w };
            assert(lo <= x < hi && x / w == i);
        } else if exists|x: nat| lo <= x < hi && #[trigger] (x / w) == i {
            let x = choose|x: nat| lo <= x < hi && #[trigger] (x / w) == i;
            lemma_div_is_ordered(lo as int, x as int, w as int);
            lemma_div_is_ordered(x as int, hi - 1, w as int);
        }
    }
}

proof fn in_span(lo: nat, hi: nat, w: nat, x: nat)
    requires w > 0, lo <= x < hi,
    ensures span(lo, hi, w).contains(x / w),
{
    span_iff(lo, hi, w, x / w);
    assert(exists|a: nat| lo <= a < hi && #[trigger] (a / w) == x / w);
}

impl CachePolicy {
    // If any query needs a prior token, the first query already needs it.
    pub(super) proof fn input_range(self, s: Step, q: nat, x: nat)
        requires self.valid(s),
        ensures
            self.access(s, Role::Input, q, x) ==> self.first(s) <= x < s.start,
            self.first(s) <= x < s.start ==> self.access(s, Role::Input, s.start, x),
    {
        if let Pattern::Chunked(w) = self.pattern {
            boundary(s.start / w, x, w);
            if x < s.start {
                lemma_div_is_ordered(x as int, s.start as int, w as int);
            }
            if s.start <= q {
                lemma_div_is_ordered(s.start as int, q as int, w as int);
            }
        }
    }

    proof fn covers_access(self, s: Step, role: Role, q: nat, x: nat)
        requires self.valid(s), self.access(s, role, q, x),
        ensures
            self.requirements(s).positions(role).contains(x / self.width),
            x / self.width < self.requirements(s).length,
    {
        let w = self.width;
        lemma_div_is_ordered(x as int, s.limit - 1, w as int);
        match role {
            Role::Input => {
                self.input_range(s, q, x);
                in_span(self.first(s), s.start, w, x);
            },
            Role::Write => {
                if let Pattern::Recurrent = self.pattern {
                    assert(w == 1);
                    lemma_div_by_multiple(x as int, 1);
                    assert(s.checkpoints.contains(x) || x == s.end - 1);
                    assert(self.requirements(s).writes.contains(x / w));
                } else {
                    in_span(s.start, s.end, w, x);
                }
            },
            Role::Reserve => in_span(s.end, s.limit, w, x),
        }
    }

    proof fn witness(self, s: Step, role: Role, i: nat)
        requires self.valid(s), self.requirements(s).positions(role).contains(i),
        ensures self.needed(s, role, i),
    {
        let w = self.width;
        match role {
            Role::Input => {
                span_iff(self.first(s), s.start, w, i);
                let x = choose|x: nat| self.first(s) <= x < s.start
                    && #[trigger] (x / w) == i;
                self.input_range(s, s.start, x);
                assert(self.access(s, role, s.start, x));
            },
            Role::Write => {
                if let Pattern::Recurrent = self.pattern {
                    if s.start == s.end {
                        assert(span(s.start, s.end, w).is_empty());
                    }
                    lemma_div_by_multiple(i as int, 1);
                    assert(self.access(s, role, i, i));
                } else {
                    span_iff(s.start, s.end, w, i);
                    let x = choose|x: nat| s.start <= x < s.end
                        && #[trigger] (x / w) == i;
                    assert(self.access(s, role, x, x));
                }
            },
            Role::Reserve => {
                span_iff(s.end, s.limit, w, i);
                let x = choose|x: nat| s.end <= x < s.limit && #[trigger] (x / w) == i;
                assert(self.access(s, role, x, x));
            },
        }
    }

    pub proof fn exact(self, s: Step, role: Role, i: nat)
        requires self.valid(s),
        ensures
            self.requirements(s).positions(role).contains(i) == self.needed(s, role, i),
            self.needed(s, role, i) ==> i < self.requirements(s).length,
    {
        if self.requirements(s).positions(role).contains(i) {
            self.witness(s, role, i);
        }
        if self.needed(s, role, i) {
            let (q, x) = choose|q: nat, x: nat| #[trigger] self.access(s, role, q, x)
                && x / self.width == i;
            self.covers_access(s, role, q, x);
        }
    }
}

// The address extent is the smallest length representing [0, limit).
pub proof fn extent_iff(limit: nat, w: nat, n: nat)
    requires w > 0,
    ensures (extent(limit, w) <= n) == (limit <= n * w),
{
    if limit > 0 {
        boundary(n, (limit - 1) as nat, w);
    }
}

impl CachePolicy {
    pub open spec fn covers(self, s: Step, role: Role, slots: Set<nat>) -> bool {
        forall|q: nat, x: nat| #[trigger] self.access(s, role, q, x)
            ==> slots.contains(x / self.width)
    }

    // Universal property of the least sufficient set, for arbitrary candidates.
    pub proof fn covers_iff(self, s: Step, role: Role, slots: Set<nat>)
        requires self.valid(s),
        ensures self.covers(s, role, slots)
            == self.requirements(s).positions(role).subset_of(slots),
    {
        let required = self.requirements(s).positions(role);
        if self.covers(s, role, slots) {
            assert forall|i: nat| #[trigger] required.contains(i) implies
                slots.contains(i) by {
                self.exact(s, role, i);
                let (q, x) = choose|q: nat, x: nat|
                    #[trigger] self.access(s, role, q, x) && x / self.width == i;
            }
        } else if required.subset_of(slots) {
            assert forall|q: nat, x: nat| #[trigger] self.access(s, role, q, x)
                implies slots.contains(x / self.width) by {
                self.covers_access(s, role, q, x);
            }
        }
    }

    pub proof fn footprint_iff(self, s: Step, i: nat)
        requires self.valid(s),
        ensures self.requirements(s).required().contains(i) ==
            (exists|role: Role| self.needed(s, role, i)),
    {
        self.exact(s, Role::Input, i);
        self.exact(s, Role::Write, i);
        self.exact(s, Role::Reserve, i);
        if exists|role: Role| self.needed(s, role, i) {
            let role = choose|role: Role| self.needed(s, role, i);
            self.exact(s, role, i);
        }
    }
}

} // verus!
