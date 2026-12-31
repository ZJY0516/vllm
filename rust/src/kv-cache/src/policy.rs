// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::adt::{lifetime::next, planning::Group, policy as spec};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_nonincreasing, lemma_fundamental_div_mod};

verus! {

#[derive(Clone, Copy, Debug)]
pub enum Pattern {
    Full,
    Sliding(usize),
    Chunked(usize),
    Recurrent,
}

#[derive(Clone, Copy, Debug)]
pub struct CachePolicy {
    pub pattern: Pattern,
    pub width: usize,
}

/// Absolute token offsets. Checkpoints name tokens after which to keep state.
#[derive(Debug)]
pub struct Step {
    pub end: usize,
    pub limit: usize,
    pub checkpoints: Vec<usize>,
}

#[cfg(verus_keep_ghost)]
impl View for CachePolicy {
    type V = spec::CachePolicy;

    open spec fn view(&self) -> Self::V {
        spec::CachePolicy {
            width: self.width as nat,
            pattern: match self.pattern {
                Pattern::Full => spec::Pattern::Full,
                Pattern::Sliding(n) => spec::Pattern::Sliding(n as nat),
                Pattern::Chunked(n) => spec::Pattern::Chunked(n as nat),
                Pattern::Recurrent => spec::Pattern::Recurrent,
            },
        }
    }
}

impl Step {
    pub open spec fn at(&self, start: usize) -> spec::Step {
        spec::Step {
            start: start as nat,
            end: self.end as nat,
            limit: self.limit as nat,
            checkpoints: self.checkpoints@.to_set().map_by(
                |x: usize| x as nat, |x: nat| x as usize),
        }
    }

    fn checkpoint(&self, i: usize) -> (found: bool)
        ensures found == self.at(0).checkpoints.contains(i as nat),
    {
        broadcast use Set::lemma_map_by_contains;
        proof { self.checkpoints@.to_set_ensures(); }
        let mut j = 0;
        while j < self.checkpoints.len()
            invariant
                j <= self.checkpoints.len(),
                forall|k: int| 0 <= k < j ==> self.checkpoints@[k] != i,
                self.at(0).checkpoints.contains(i as nat)
                    == self.checkpoints@.contains(i),
            decreases self.checkpoints.len() - j,
        {
            if self.checkpoints[j] == i { return true; }
            j += 1;
        }
        false
    }
}

pub(crate) fn extent(end: usize, width: usize) -> (n: usize)
    requires width > 0,
    ensures n == spec::extent(end as nat, width as nat),
{
    if end == 0 { return 0; }
    proof { lemma_div_nonincreasing(end - 1, width as int); }
    (end - 1) / width + 1
}

fn overlaps(lo: usize, hi: usize, width: usize, i: usize) -> (b: bool)
    requires width > 0,
    ensures b == spec::span(lo as nat, hi as nat, width as nat).contains(i as nat),
{
    proof {
        vstd::set_lib::range_set_properties(
            lo as nat / width as nat, spec::extent(hi as nat, width as nat));
    }
    lo < hi && lo / width <= i && i < extent(hi, width)
}

impl CachePolicy {
    pub open spec fn group(&self, start: usize, step: &Step) -> Group {
        Group { policy: self@, step: step.at(start) }
    }

    fn first(&self, start: usize) -> (n: usize)
        requires self@.valid(next(start as nat)),
        ensures n == self@.first(next(start as nat)),
    {
        match self.pattern {
            Pattern::Full => 0,
            Pattern::Sliding(w) => start.saturating_sub(w - 1),
            Pattern::Chunked(w) => {
                proof {
                    lemma_fundamental_div_mod(start as int, w as int);
                    vstd::arithmetic::mul::lemma_mul_is_commutative(
                        w as int, (start / w) as int);
                }
                (start / w) * w
            },
            Pattern::Recurrent => start.saturating_sub(1),
        }
    }

    pub(crate) fn first_block(&self, start: usize) -> (n: usize)
        requires self@.valid(next(start as nat)),
        ensures n == self@.first(next(start as nat)) / self@.width,
    {
        self.first(start) / self.width
    }

    #[verifier::loop_isolation(false)]
    pub(crate) fn check_step(&self, start: usize, step: &Step)
        requires self.group(start, step).valid(),
    {
        assert!(start <= step.end && step.end <= step.limit);
        if let Pattern::Recurrent = self.pattern {
            let mut j = 0;
            while j < step.checkpoints.len()
                invariant j <= step.checkpoints.len(),
                decreases step.checkpoints.len() - j,
            {
                let i = step.checkpoints[j];
                proof {
                    step.checkpoints@.to_set_ensures();
                    assert(step.checkpoints@.contains(i));
                    assert(step.checkpoints@.to_set().contains(i));
                    assert(step.at(start).checkpoints.contains(i as nat));
                }
                assert!(start <= i && i < step.end);
                j += 1;
            }
        }
    }

    pub(crate) fn length(&self, step: &Step) -> (n: usize)
        requires self.width > 0,
        ensures n == spec::extent(step.limit as nat, self@.width),
    {
        extent(step.limit, self.width)
    }

    pub(crate) fn writes(&self, start: usize, step: &Step, i: usize) -> (b: bool)
        requires self.group(start, step).valid(),
        ensures b == self.group(start, step).demand().writes.contains(i as nat),
    {
        match self.pattern {
            Pattern::Recurrent if start < step.end =>
                i == step.end - 1 || step.checkpoint(i),
            _ => overlaps(start, step.end, self.width, i),
        }
    }

    pub(crate) fn access(
        &self, start: usize, step: &Step, i: usize,
    ) -> (r: (bool, bool))
        requires self.group(start, step).valid(),
        ensures
            r.0 == self.group(start, step).demand().inputs.contains(i as nat),
            r.1 == self.group(start, step).demand().mutable().contains(i as nat),
    {
        let lo = if start == step.end { start } else { self.first(start) };
        let input = overlaps(lo, start, self.width, i);
        let write = self.writes(start, step, i);
        (input, write || overlaps(step.end, step.limit, self.width, i))
    }
}

} // verus!
