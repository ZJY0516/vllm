// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reachability projected onto all request layouts. The final cache is existential.

use vstd::prelude::*;

use super::composition::Op;
use super::request::{Pos, RequestKVState};
use super::sharing::{self, Context, Event, Requests, World};
use super::{Batch, Block, Call, Key, Reply, State};

verus! {

pub type Labels = spec_fn(Block) -> Key;

pub open spec fn fits(
    qs: Requests, blocks: Set<Block>, groups: nat, ctx: Context, label: Labels,
) -> bool {
    forall|i: int| #![trigger qs[i]] 0 <= i < qs.len() ==> {
        &&& qs[i].valid()
        &&& qs[i].lengths.len() == groups
        &&& forall|p: Pos| #[trigger] qs[i].slots.dom().contains(p) ==>
            blocks.contains(qs[i].slots[p]) && ctx(i)(p) == label(qs[i].slots[p])
    }
}

pub open spec fn reached(start: World, ctx: Context, t: World) -> bool {
    exists|es: Seq<Event>| sharing::run(start, ctx, es, t)
}

proof fn append(w: World, ctx: Context, es: Seq<Event>, s: World, e: Event)
    requires sharing::run(w, ctx, es, s), s.step(ctx, e),
    ensures sharing::run(w, ctx, es.push(e), e.after),
    decreases es.len(),
{
    if es.len() == 0 {
        assert(es.push(e).drop_first() =~= Seq::empty());
        assert(sharing::run(e.after, ctx, Seq::empty(), e.after));
    } else {
        append(es[0].after, ctx, es.drop_first(), s, e);
        assert(es.push(e).drop_first() =~= es.drop_first().push(e));
    }
}

proof fn advance(
    w: World, ctx: Context, s: World, i: int, op: Op, r: Reply, pool: State,
) -> (t: World)
    requires
        reached(w, ctx, s), s.valid(Batch::empty()), 0 <= i < s.requests.len(),
        op.step(s.pool, s.requests[i], ctx(i), r, pool, op.update(s.requests[i], r)),
    ensures
        reached(w, ctx, t), t.valid(Batch::empty()), t.pool == pool,
        t.requests == s.requests.update(i, op.update(s.requests[i], r)),
{
    let t = World {
        pool,
        requests: s.requests.update(i, op.update(s.requests[i], r)),
    };
    let e = Event { index: i, op, reply: r, after: t };
    let es = choose|es: Seq<Event>| sharing::run(w, ctx, es, s);
    append(w, ctx, es, s, e);
    s.step_iff(ctx, e, Batch::empty());
    t
}

// Keep the first binding published so every later occurrence can reuse it.
spec fn indexed(s: State, label: Labels) -> bool {
    forall|b: Block| #[trigger] s.refs.count(b) > 0 ==>
        s.cache.contains((label(b), b))
}

proof fn install(
    w: World, ctx: Context, s: World, label: Labels, i: int, p: Pos, b: Block,
) -> (t: World)
    requires
        reached(w, ctx, s), s.valid(Batch::empty()), indexed(s.pool, label),
        0 <= i < s.requests.len(), s.requests[i].vacant(p),
        s.pool.blocks.contains(b), ctx(i)(p) == label(b),
    ensures
        reached(w, ctx, t), t.valid(Batch::empty()), indexed(t.pool, label),
        t.requests == s.requests.update(i, s.requests[i].bind(p, b)),
        t.pool.blocks == s.pool.blocks,
{
    let q = s.requests[i];
    let pool = s.pool;
    sharing::replace(s.requests, i, q);
    assert(q.held().subset_of(pool.refs));
    if pool.refs.count(b) > 0 {
        let t = State { refs: pool.refs.insert(b), ..pool };
        assert(pool.cached(b));
        let op = Op::Reuse(p, b);
        assert(pool.step(q.held(), Call::Touch(Batch::singleton(b)), Reply::Done, t));
        advance(w, ctx, s, i, op, Reply::Done, t)
    } else {
        let ps = seq![p];
        let ids = seq![b];
        assert forall|a: Pos| #[trigger] ps.contains(a) implies q.vacant(a) by {
            let j = ps.lemma_contains_to_index(a);
            assert(j == 0);
        }
        ids.to_set_ensures();
        assert forall|v: Block| #[trigger] ids.to_set().contains(v) implies
            pool.available().contains(v) by {
            let j = ids.lemma_contains_to_index(v);
            assert(j == 0);
        }
        assert(pool.choice(1, ids));
        let fresh = State {
            refs: pool.refs.add(ids.to_multiset()),
            cache: pool.cache.filter(|x: (Key, Block)| !ids.contains(x.1)),
            ..pool
        };
        let r = Reply::Allocation(Some(ids));
        assert(pool.step(q.held(), Call::Allocate(1), r, fresh));
        let mid = advance(w, ctx, s, i, Op::Allocate(ps), r, fresh);
        reveal_with_fuel(RequestKVState::bind_all, 2);
        assert(mid.requests[i] == q.bind(p, b));
        let t = State { cache: fresh.cache.insert((label(b), b)), ..fresh };
        assert forall|v: Block| #[trigger] t.refs.count(v) > 0 implies
            t.cache.contains((label(v), v)) by {
            ids.to_multiset_ensures();
            if ids.contains(v) {
                let j = ids.lemma_contains_to_index(v);
                assert(j == 0);
            }
        }
        q.bind_one(p, b);
        let u = mid.requests[i];
        sharing::replace(mid.requests, i, u);
        assert(u.held().subset_of(fresh.refs));
        assert(mid.requests.update(i, u) =~= mid.requests);
        advance(w, ctx, mid, i, Op::Publish(p), Reply::Done, t)
    }
}

pub open spec fn initial(w: World, n: nat, groups: nat) -> bool {
    &&& w.pool.initial(n)
    &&& w.valid(Batch::empty())
    &&& forall|i: int| 0 <= i < w.requests.len() ==>
        #[trigger] w.requests[i] == RequestKVState::empty(groups)
}

// Restore rows in order. Within one row grow its groups before installing
// any bindings. The same construction handles zero-width groups and holes.
proof fn build(
    w: World, ctx: Context, n: nat, groups: nat, label: Labels,
    qs: Requests, i: int, g: nat,
) -> (t: World)
    requires
        initial(w, n, groups), qs.len() == w.requests.len(),
        fits(qs, w.pool.blocks, groups, ctx, label),
        0 <= i < qs.len(), g <= groups,
        forall|j: int| i < j < qs.len() ==>
            #[trigger] qs[j] == RequestKVState::empty(groups),
        forall|j: int| g <= j < qs[i].lengths.len() ==>
            #[trigger] qs[i].lengths[j] == 0,
    ensures
        reached(w, ctx, t), t.valid(Batch::empty()), t.requests == qs,
        indexed(t.pool, label), t.pool.blocks == w.pool.blocks,
    decreases i, qs[i].slots.dom().len(), g,
{
    let q = qs[i];
    assert(q.valid());
    if q.slots.dom().len() > 0 {
        let p = q.slots.dom().choose();
        assert(q.slots.dom().contains(p));
        let b = q.slots[p];
        q.take_one(p);
        let prev = qs.update(i, q.take(p));
        assert forall|a: Pos| #[trigger] prev[i].slots.dom().contains(a) implies
            w.pool.blocks.contains(prev[i].slots[a])
                && ctx(i)(a) == label(prev[i].slots[a]) by {
            assert(q.slots.dom().contains(a));
        }
        assert(fits(prev, w.pool.blocks, groups, ctx, label));
        let s = build(w, ctx, n, groups, label, prev, i, g);
        assert(prev.update(i, q) =~= qs);
        install(w, ctx, s, label, i, p, b)
    } else {
        assert(q.slots.dom() =~= Set::empty());
        assert(q.slots =~= Map::empty());
        if g > 0 {
            let j = (g - 1) as nat;
            let prev = qs.update(i, q.grow(j, 0));
            assert(prev[i].valid());
            assert(fits(prev, w.pool.blocks, groups, ctx, label));
            let s = build(w, ctx, n, groups, label, prev, i, j);
            let op = Op::Grow(j, q.lengths[j as int]);
            let u = op.update(prev[i], Reply::Done);
            assert(u.lengths =~= q.lengths);
            assert(prev.update(i, u) =~= qs);
            prev[i].empty_held();
            advance(w, ctx, s, i, op, Reply::Done, s.pool)
        } else {
            assert(q.lengths =~= RequestKVState::empty(groups).lengths);
            if i > 0 {
                build(w, ctx, n, groups, label, qs, i - 1, groups)
            } else {
                assert(qs =~= w.requests);
                assert(sharing::run(w, ctx, Seq::empty(), w));
                w
            }
        }
    }
}

spec fn labelled(t: World, ctx: Context, b: Block) -> bool {
    exists|k: Key| t.agrees(ctx, b, k)
}

pub proof fn layouts_iff(w: World, ctx: Context, n: nat, groups: nat, qs: Requests)
    requires initial(w, n, groups),
    ensures
        (exists|t: World| #[trigger] reached(w, ctx, t) && t.requests == qs)
            == (qs.len() == w.requests.len()
                && exists|label: Labels| fits(qs, w.pool.blocks, groups, ctx, label)),
{
    if exists|t: World| #[trigger] reached(w, ctx, t) && t.requests == qs {
        let t = choose|t: World| #[trigger] reached(w, ctx, t) && t.requests == qs;
        let es = choose|es: Seq<Event>| sharing::run(w, ctx, es, t);
        sharing::history_iff(w, ctx, es, t, Batch::empty());
        assert forall|b: Block| labelled(t, ctx, b) by {
            sharing::from_empty(w, ctx, es, t, n, b);
        }
        let label = |b: Block| choose|k: Key| t.agrees(ctx, b, k);
        assert forall|i: int, p: Pos| 0 <= i < qs.len()
            && #[trigger] qs[i].slots.dom().contains(p) implies
            w.pool.blocks.contains(qs[i].slots[p])
                && ctx(i)(p) == label(qs[i].slots[p]) by {
            let b = qs[i].slots[p];
            assert(labelled(t, ctx, b));
            assert(t.agrees(ctx, b, label(b)));
            t.occupied(Batch::empty(), i, p);
        }
        assert(fits(qs, w.pool.blocks, groups, ctx, label));
    } else if qs.len() == w.requests.len()
        && exists|label: Labels| fits(qs, w.pool.blocks, groups, ctx, label) {
        let label = choose|label: Labels| fits(qs, w.pool.blocks, groups, ctx, label);
        if qs.len() == 0 {
            assert(qs =~= w.requests);
            assert(sharing::run(w, ctx, Seq::empty(), w));
            assert(reached(w, ctx, w));
        } else {
            let t = build(w, ctx, n, groups, label, qs, qs.len() - 1, groups);
            assert(reached(w, ctx, t) && t.requests == qs);
        }
    }
}

} // verus!
