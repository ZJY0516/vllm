// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Composition of one logical address space with a shared physical pool.

use vstd::prelude::*;

use super::request::{Pos, RequestKVState};
use super::{Batch, Block, Call, Key, Reply, State, properties};

verus! {

// The caller supplies full-prefix keys, including the group identity.
pub type Keys = spec_fn(Pos) -> Key;

pub ghost enum Op {
    Grow(nat, nat),
    Allocate(Seq<Pos>),
    Reuse(Pos, Block),
    Take(Pos),
    Clear,
    Publish(Pos),
    Lookup(Key),
    Evict(Block),
}

pub open spec fn consistent(s: State, q: RequestKVState, others: Batch) -> bool {
    &&& s.valid()
    &&& q.valid()
    &&& s.refs == q.held().add(others)
}

impl Op {
    pub open spec fn allowed(self, s: State, q: RequestKVState, keys: Keys) -> bool {
        match self {
            Op::Grow(g, n) => g < q.lengths.len() && q.lengths[g as int] <= n,
            Op::Allocate(ps) => q.ready(ps),
            Op::Reuse(p, b) => q.vacant(p) && s.cache.contains((keys(p), b)),
            Op::Take(p) | Op::Publish(p) => q.slots.dom().contains(p),
            Op::Evict(b) => s.blocks.contains(b),
            Op::Clear | Op::Lookup(_) => true,
        }
    }

    pub open spec fn resource(self, q: RequestKVState, keys: Keys) -> Option<Call> {
        match self {
            Op::Grow(_, _) => None,
            Op::Allocate(ps) => Some(Call::Allocate(ps.len())),
            Op::Reuse(_, b) => Some(Call::Touch(Batch::singleton(b))),
            Op::Take(p) => Some(Call::Free(Batch::singleton(q.slots[p]))),
            Op::Clear => Some(Call::Free(q.held())),
            Op::Publish(p) => Some(Call::Publish(keys(p), q.slots[p])),
            Op::Lookup(k) => Some(Call::Lookup(k)),
            Op::Evict(b) => Some(Call::Evict(b)),
        }
    }

    pub open spec fn update(self, q: RequestKVState, r: Reply) -> RequestKVState {
        match (self, r) {
            (Op::Grow(g, n), _) => q.grow(g, n),
            (Op::Allocate(ps), Reply::Allocation(Some(ids))) => q.bind_all(ps, ids),
            (Op::Reuse(p, b), _) => q.bind(p, b),
            (Op::Take(p), _) => q.take(p),
            (Op::Clear, _) => RequestKVState::empty(q.lengths.len()),
            _ => q,
        }
    }

    // All changes, including the whole allocation batch, take place in one step.
    pub open spec fn step(
        self, s: State, q: RequestKVState, keys: Keys, r: Reply,
        t: State, u: RequestKVState,
    ) -> bool {
        &&& q.valid()
        &&& self.allowed(s, q, keys)
        &&& match self.resource(q, keys) {
            Some(c) => s.step(q.held(), c, r, t),
            None =>
                s.valid() && q.held().subset_of(s.refs) && r == Reply::Done && t == s,
        }
        &&& u == self.update(q, r)
    }
}

proof fn enabled(s: State, q: RequestKVState, keys: Keys, op: Op, c: Call)
    requires
        s.valid(), q.valid(), q.held().subset_of(s.refs),
        op.allowed(s, q, keys), op.resource(q, keys) == Some(c),
    ensures s.enabled(q.held(), c),
{
    match op {
        Op::Publish(p) | Op::Take(p) => {
            q.multiplicity(q.slots[p]);
            assert(q.held().count(q.slots[p]) > 0);
        },
        Op::Reuse(p, b) => assert(s.cached(b)),
        _ => {},
    }
}

pub proof fn total(s: State, q: RequestKVState, keys: Keys, op: Op)
    ensures (s.valid() && q.valid() && q.held().subset_of(s.refs)
        && op.allowed(s, q, keys)) == (exists|r: Reply, t: State, u: RequestKVState|
            op.step(s, q, keys, r, t, u)),
{
    if s.valid() && q.valid() && q.held().subset_of(s.refs) && op.allowed(s, q, keys) {
        if let Some(c) = op.resource(q, keys) {
            enabled(s, q, keys, op, c);
            properties::total(s, q.held(), c);
            let (r, t) = choose|r: Reply, t: State| s.step(q.held(), c, r, t);
            assert(op.step(s, q, keys, r, t, op.update(q, r)));
        } else {
            assert(op.step(s, q, keys, Reply::Done, s, op.update(q, Reply::Done)));
        }
    }
}

proof fn delta(s: State, q: RequestKVState, keys: Keys, op: Op, c: Call, r: Reply)
    requires
        q.valid(), op.allowed(s, q, keys), op.resource(q, keys) == Some(c),
        properties::reply_law(s, c, r),
    ensures
        op.update(q, r).valid(),
        op.update(q, r).lengths.len() == q.lengths.len(),
        op.update(q, r).held() == q.held().sub(properties::spent(c)).add(
            properties::granted(c, r),
        ),
{
    let u = op.update(q, r);
    match (op, r) {
        (Op::Allocate(ps), Reply::Allocation(Some(ids))) => q.batch(ps, ids),
        (Op::Reuse(p, b), _) => q.bind_one(p, b),
        (Op::Take(p), _) => q.take_one(p),
        (Op::Clear, _) => u.empty_held(),
        _ => {},
    }
    assert(u.held() =~= q.held().sub(properties::spent(c)).add(
        properties::granted(c, r),
    ));
}

pub proof fn preserves(
    s: State, q: RequestKVState, keys: Keys, op: Op, r: Reply,
    t: State, u: RequestKVState, others: Batch,
)
    requires consistent(s, q, others), op.step(s, q, keys, r, t, u),
    ensures
        consistent(t, u, others),
        u.lengths.len() == q.lengths.len(),
        t.blocks == s.blocks,
        others.subset_of(t.refs),
{
    if let Some(c) = op.resource(q, keys) {
        properties::preserves_validity(s, q.held(), c, r, t);
        properties::frame(s, q.held(), others, c, r, t);
        properties::step_iff_laws(s, q.held(), c, r, t);
        delta(s, q, keys, op, c, r);
    } else {
        if let Op::Grow(g, n) = op {
            assert forall|p: Pos| #[trigger] u.slots.dom().contains(p)
                implies u.inside(p) by {
                assert(q.inside(p));
            }
            assert(q.held() == u.held());
        }
    }
}

impl Op {
    // Characterize the logical result by its observations at every position.
    pub open spec fn layout(
        self, q: RequestKVState, r: Reply, u: RequestKVState,
    ) -> bool {
        match (self, r) {
            (Op::Grow(g, n), _) => {
                &&& u.slots == q.slots
                &&& u.lengths.len() == q.lengths.len()
                &&& forall|i: int| 0 <= i < u.lengths.len() ==> #[trigger] u.lengths[i]
                    == (if i == g { n } else { q.lengths[i] })
            },
            (Op::Allocate(ps), Reply::Allocation(Some(ids))) => q.placed(ps, ids, u),
            (Op::Reuse(p, b), _) => q.placed(seq![p], seq![b], u),
            (Op::Take(p), _) => u.vacant(p) && u.placed(seq![p], seq![q.slots[p]], q),
            (Op::Clear, _) => {
                &&& u.slots.dom().len() == 0
                &&& u.lengths.len() == q.lengths.len()
                &&& forall|i: int| 0 <= i < u.lengths.len() ==>
                    #[trigger] u.lengths[i] == 0
            },
            _ => u == q,
        }
    }

    // No reference delta is specified here. Every post-count comes from actual
    // occupied positions and the unchanged contributions of other holders.
    pub open spec fn contract(
        self, s: State, q: RequestKVState, keys: Keys, r: Reply,
        t: State, u: RequestKVState, others: Batch,
    ) -> bool {
        &&& self.allowed(s, q, keys)
        &&& self.layout(q, r, u)
        &&& consistent(t, u, others)
        &&& t.blocks == s.blocks
        &&& match self.resource(q, keys) {
            Some(c) => {
                &&& properties::reply_law(s, c, r)
                &&& forall|p: (Key, Block)| #[trigger] t.cache.contains(p)
                    == properties::link_law(s, c, r, p)
            },
            None => r == Reply::Done && t.cache == s.cache,
        }
    }
}

proof fn singleton(q: RequestKVState, p: Pos, b: Block, u: RequestKVState)
    requires q.valid(), q.vacant(p),
    ensures q.placed(seq![p], seq![b], u) == (u == q.bind(p, b)),
{
    let ps = seq![p];
    let ids = seq![b];
    assert forall|a: Pos| #[trigger] ps.contains(a) implies q.vacant(a) by {
        let i = ps.lemma_contains_to_index(a);
        assert(i == 0);
    }
    q.placement_iff(ps, ids, u);
    reveal_with_fuel(RequestKVState::bind_all, 2);
}

pub proof fn step_iff_contract(
    s: State, q: RequestKVState, keys: Keys, op: Op, r: Reply,
    t: State, u: RequestKVState, others: Batch,
)
    requires consistent(s, q, others),
    ensures op.step(s, q, keys, r, t, u) == op.contract(s, q, keys, r, t, u, others),
{
    let forward = op.step(s, q, keys, r, t, u);
    if forward {
        preserves(s, q, keys, op, r, t, u, others);
    }
    if forward || op.contract(s, q, keys, r, t, u, others) {
        if let Some(c) = op.resource(q, keys) {
            enabled(s, q, keys, op, c);
            properties::step_iff_laws(s, q.held(), c, r, t);
            delta(s, q, keys, op, c, r);
        }
        match (op, r) {
            (Op::Allocate(ps), Reply::Allocation(Some(ids))) =>
                q.placement_iff(ps, ids, u),
            (Op::Reuse(p, b), _) => singleton(q, p, b, u),
            (Op::Take(p), _) => {
                q.take_one(p);
                singleton(u, p, q.slots[p], q);
                u.bind_one(p, q.slots[p]);
            },
            (Op::Grow(g, n), _) => {
                assert(u.lengths =~= q.lengths.update(g as int, n));
            },
            (Op::Clear, _) => {
                assert(u.slots.dom() =~= Set::empty());
                assert(u.slots =~= Map::empty());
                assert(u.lengths =~= RequestKVState::empty(q.lengths.len()).lengths);
            },
            _ => {},
        }
        assert(u == op.update(q, r));
        if !forward {
            if let Some(c) = op.resource(q, keys) {
                assert forall|b: Block| #[trigger] t.refs.count(b)
                    + properties::spent(c).count(b)
                    == s.refs.count(b) + properties::granted(c, r).count(b) by {
                    assert(properties::spent(c).count(b) <= q.held().count(b));
                }
            } else {
                assert(q.held() == u.held());
            }
        }
    }
}

pub proof fn allocation(
    s: State, q: RequestKVState, keys: Keys, ps: Seq<Pos>,
    result: Option<Seq<Block>>, t: State, u: RequestKVState, others: Batch,
)
    requires
        consistent(s, q, others),
        Op::Allocate(ps).step(s, q, keys, Reply::Allocation(result), t, u),
    ensures
        result.is_some() == (ps.len() <= s.available().len()),
        result.is_none() ==> (t == s && u == q),
        match result {
            Some(ids) => {
                &&& q.placed(ps, ids, u)
                &&& ids.no_duplicates()
                &&& t.available().len() + ps.len() == s.available().len()
                &&& forall|i: int| 0 <= i < ps.len() ==>
                    #[trigger] t.refs.count(ids[i]) == 1 && !t.cached(ids[i])
            },
            None => true,
        },
{
    step_iff_contract(
        s, q, keys, Op::Allocate(ps), Reply::Allocation(result), t, u, others,
    );
    properties::allocation(s, q.held(), ps.len(), result, t);
    if let Some(ids) = result {
        assert forall|i: int| 0 <= i < ps.len() implies
            #[trigger] t.refs.count(ids[i]) == 1 && !t.cached(ids[i]) by {
            assert(ids.contains(ids[i]));
        }
    }
}

} // verus!
