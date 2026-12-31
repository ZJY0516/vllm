// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! A ghost collection of independent requests sharing a pool. Sequence indices
//! select the caller in a proof and impose no runtime registry.

use vstd::prelude::*;

use super::composition::{self, Keys, Op};
use super::request::{Pos, RequestKVState};
use super::{properties, Batch, Block, Key, Reply, State};

verus! {

pub type Requests = Seq<RequestKVState>;

pub open spec fn sum(qs: Requests) -> Batch
    decreases qs.len(),
{
    if qs.len() == 0 {
        Batch::empty()
    } else {
        qs[0].held().add(sum(qs.drop_first()))
    }
}

pub(super) proof fn replace(qs: Requests, i: int, u: RequestKVState)
    requires 0 <= i < qs.len(),
    ensures
        qs[i].held().subset_of(sum(qs)),
        sum(qs.update(i, u)) == sum(qs).sub(qs[i].held()).add(u.held()),
    decreases qs.len(),
{
    let next = qs.update(i, u);
    if i == 0 {
        assert(next.drop_first() =~= qs.drop_first());
    } else {
        replace(qs.drop_first(), i - 1, u);
        assert(qs.drop_first()[i - 1] == qs[i]);
        assert(next.drop_first() =~= qs.drop_first().update(i - 1, u));
    }
    assert(qs[i].held().subset_of(sum(qs)));
    assert(sum(next) =~= sum(qs).sub(qs[i].held()).add(u.held()));
}

pub ghost struct World {
    pub pool: State,
    pub requests: Requests,
}

pub ghost struct Event {
    pub index: int,
    pub op: Op,
    pub reply: Reply,
    pub after: World,
}

pub type Context = spec_fn(int) -> Keys;

impl World {
    // Physical references owned independently of all request bindings.
    pub open spec fn valid(self, outside: Batch) -> bool {
        &&& self.pool.valid()
        &&& forall|i: int| 0 <= i < self.requests.len() ==>
            #[trigger] self.requests[i].valid()
        &&& self.pool.refs == sum(self.requests).add(outside)
    }

    pub open spec fn step(self, ctx: Context, e: Event) -> bool {
        let i = e.index;
        let next = e.after.requests;
        &&& 0 <= i < self.requests.len()
        &&& next.len() == self.requests.len()
        &&& next == self.requests.update(i, next[i])
        &&& e.op.step(
            self.pool, self.requests[i], ctx(i), e.reply, e.after.pool, next[i],
        )
    }

    pub open spec fn contract(self, ctx: Context, e: Event, outside: Batch) -> bool {
        let i = e.index;
        let next = e.after.requests;
        &&& 0 <= i < self.requests.len()
        &&& next.len() == self.requests.len()
        &&& forall|j: int| 0 <= j < next.len() && j != i ==>
            #[trigger] next[j] == self.requests[j]
        &&& e.op.contract(
            self.pool, self.requests[i], ctx(i), e.reply, e.after.pool, next[i],
            sum(self.requests).sub(self.requests[i].held()).add(outside),
        )
    }

    pub proof fn step_iff(self, ctx: Context, e: Event, outside: Batch)
        requires self.valid(outside),
        ensures
            self.step(ctx, e) == self.contract(ctx, e, outside),
            self.step(ctx, e) ==> e.after.valid(outside),
            self.step(ctx, e) ==> e.after.pool.blocks == self.pool.blocks,
            self.step(ctx, e) ==> forall|j: int| 0 <= j < self.requests.len() ==>
                #[trigger] e.after.requests[j].lengths.len()
                    == self.requests[j].lengths.len(),
    {
        if self.step(ctx, e) || self.contract(ctx, e, outside) {
            let i = e.index;
            let qs = self.requests;
            let q = qs[i];
            let next = e.after.requests;
            let u = next[i];
            let others = sum(qs).sub(q.held()).add(outside);
            assert(next =~= qs.update(i, u));
            replace(qs, i, u);
            assert(self.pool.refs =~= q.held().add(others));
            composition::step_iff_contract(
                self.pool, q, ctx(i), e.op, e.reply, e.after.pool, u, others,
            );
            composition::preserves(
                self.pool, q, ctx(i), e.op, e.reply, e.after.pool, u, others,
            );
            assert(e.after.pool.refs =~= sum(next).add(outside));
            assert forall|j: int| 0 <= j < next.len() implies
                #[trigger] next[j].valid() by {
                if i != j {
                    assert(qs[j].valid());
                }
            }
        }
    }
}

proof fn empty_sum(qs: Requests, groups: nat)
    requires forall|i: int| 0 <= i < qs.len() ==>
        #[trigger] qs[i] == RequestKVState::empty(groups),
    ensures sum(qs) == Batch::empty(),
    decreases qs.len(),
{
    if qs.len() > 0 {
        qs[0].empty_held();
        assert forall|i: int| 0 <= i < qs.drop_first().len() implies
            #[trigger] qs.drop_first()[i] == RequestKVState::empty(groups) by {
            assert(qs[i + 1] == RequestKVState::empty(groups));
        }
        empty_sum(qs.drop_first(), groups);
        assert(sum(qs) =~= Batch::empty());
    }
}

pub proof fn start(pool: State, n: nat, count: nat, groups: nat) -> (w: World)
    requires pool.initial(n),
    ensures
        w.valid(Batch::empty()), w.pool == pool, w.requests.len() == count,
        forall|i: int| 0 <= i < count ==>
            #[trigger] w.requests[i] == RequestKVState::empty(groups),
{
    properties::initial_valid(pool, n);
    let qs = Seq::new(count, |_: int| RequestKVState::empty(groups));
    RequestKVState::empty(groups).empty_held();
    empty_sum(qs, groups);
    assert(pool.refs =~= sum(qs).add(Batch::empty()));
    World { pool, requests: qs }
}

pub proof fn total(w: World, ctx: Context, i: int, op: Op, outside: Batch)
    requires w.valid(outside), 0 <= i < w.requests.len(),
    ensures op.allowed(w.pool, w.requests[i], ctx(i)) ==
        (exists|r: Reply, t: World|
            #[trigger] w.step(ctx, Event { index: i, op, reply: r, after: t })),
{
    let qs = w.requests;
    let q = qs[i];
    replace(qs, i, q);
    composition::total(w.pool, q, ctx(i), op);
    if op.allowed(w.pool, q, ctx(i)) {
        let (r, pool, u) = choose|r: Reply, pool: State, u: RequestKVState|
            #[trigger] op.step(w.pool, q, ctx(i), r, pool, u);
        let t = World { pool, requests: qs.update(i, u) };
        assert(w.step(ctx, Event { index: i, op, reply: r, after: t }));
    }
}

pub open spec fn run(w: World, ctx: Context, es: Seq<Event>, end: World) -> bool
    decreases es.len(),
{
    if es.len() == 0 {
        w == end
    } else {
        w.step(ctx, es[0]) && run(es[0].after, ctx, es.drop_first(), end)
    }
}

pub open spec fn conforms(
    w: World, ctx: Context, es: Seq<Event>, end: World, outside: Batch,
) -> bool
    decreases es.len(),
{
    if es.len() == 0 {
        w == end
    } else {
        w.contract(ctx, es[0], outside)
            && conforms(es[0].after, ctx, es.drop_first(), end, outside)
    }
}

pub proof fn history_iff(
    w: World, ctx: Context, es: Seq<Event>, end: World, outside: Batch,
)
    requires w.valid(outside),
    ensures
        run(w, ctx, es, end) == conforms(w, ctx, es, end, outside),
        run(w, ctx, es, end) ==> end.valid(outside),
        run(w, ctx, es, end) ==> end.pool.blocks == w.pool.blocks,
        run(w, ctx, es, end) ==> end.requests.len() == w.requests.len(),
        run(w, ctx, es, end) ==> forall|j: int| 0 <= j < w.requests.len() ==>
            #[trigger] end.requests[j].lengths.len() == w.requests[j].lengths.len(),
    decreases es.len(),
{
    if es.len() > 0 {
        w.step_iff(ctx, es[0], outside);
        if w.step(ctx, es[0]) {
            history_iff(es[0].after, ctx, es.drop_first(), end, outside);
        }
    }
}

// One block may have many physical references. Its logical prefix must agree
// across all bound positions and every still-visible cache entry.
impl World {
    pub open spec fn agrees(self, ctx: Context, b: Block, k: Key) -> bool {
        &&& forall|a: Key| #[trigger] self.pool.cache.contains((a, b)) ==> a == k
        &&& forall|i: int, p: Pos| 0 <= i < self.requests.len()
            && #[trigger] self.requests[i].slots.dom().contains(p)
            && self.requests[i].slots[p] == b ==> ctx(i)(p) == k
    }

    pub proof fn occupied(self, outside: Batch, i: int, p: Pos)
        requires
            self.valid(outside), 0 <= i < self.requests.len(),
            self.requests[i].slots.dom().contains(p),
        ensures
            self.pool.refs.count(self.requests[i].slots[p]) > 0,
            self.pool.blocks.contains(self.requests[i].slots[p]),
    {
        let q = self.requests[i];
        replace(self.requests, i, q);
        q.multiplicity(q.slots[p]);
        assert(q.held().count(q.slots[p]) > 0);
    }

    proof fn fresh_key(
        self, outside: Batch, ctx: Context, e: Event, b: Block,
        ps: Seq<Pos>, ids: Seq<Block>,
    )
        requires
            self.valid(outside), self.step(ctx, e), self.contract(ctx, e, outside),
            e.op == Op::Allocate(ps), e.reply == Reply::Allocation(Some(ids)),
            ids.contains(b),
        ensures exists|k: Key| e.after.agrees(ctx, b, k),
    {
        let i = e.index;
        let t = e.after;
        let q = self.requests[i];
        let u = t.requests[i];
        properties::allocation(self.pool, q.held(), ps.len(), Some(ids), t.pool);
        assert(self.pool.refs.count(b) == 0);
        assert(!t.pool.cached(b));
        let j = ids.lemma_contains_to_index(b);
        let k = ctx(i)(ps[j]);
        assert forall|a: int, p: Pos| 0 <= a < t.requests.len()
            && #[trigger] t.requests[a].slots.dom().contains(p)
            && t.requests[a].slots[p] == b implies ctx(a)(p) == k by {
            if a == i && ps.contains(p) {
                let l = ps.lemma_contains_to_index(p);
                assert(q.placed(ps, ids, u));
                assert(u.slots.dom().contains(ps[l]));
                assert(ids[l] == b);
                assert(l == j);
            } else {
                assert(self.requests[a].slots.dom().contains(p));
                self.occupied(outside, a, p);
            }
        }
        assert(t.agrees(ctx, b, k));
    }

    pub proof fn key_step(
        self, outside: Batch, ctx: Context, e: Event, b: Block, k: Key,
    )
        requires self.valid(outside), self.step(ctx, e), self.agrees(ctx, b, k),
        ensures exists|key: Key| e.after.agrees(ctx, b, key),
    {
        self.step_iff(ctx, e, outside);
        let i = e.index;
        let q = self.requests[i];
        let t = e.after;
        let u = t.requests[i];
        if let (Op::Allocate(ps), Reply::Allocation(Some(ids))) = (e.op, e.reply) {
            if ids.contains(b) {
                self.fresh_key(outside, ctx, e, b, ps, ids);
                return;
            }
        }
        assert forall|a: Key| #[trigger] t.pool.cache.contains((a, b))
            implies a == k by {
            if let Op::Publish(p) = e.op {
                assert(q.slots.dom().contains(p));
                if q.slots[p] == b {
                    assert(ctx(i)(p) == k);
                }
            }
        }
        assert forall|a: int, p: Pos| 0 <= a < t.requests.len()
            && #[trigger] t.requests[a].slots.dom().contains(p)
            && t.requests[a].slots[p] == b implies ctx(a)(p) == k by {
            if a == i {
                match (e.op, e.reply) {
                    (Op::Reuse(pos, id), _) if pos == p => {
                        assert(id == b);
                        assert(self.pool.cache.contains((ctx(i)(pos), b)));
                    },
                    (Op::Allocate(ps), Reply::Allocation(Some(ids))) => {
                        assert(q.placed(ps, ids, u));
                        if ps.contains(p) {
                            let j = ps.lemma_contains_to_index(p);
                            assert(u.slots.dom().contains(ps[j]));
                            assert(ids[j] == b);
                            assert(ids.contains(b));
                        }
                    },
                    _ => {},
                }
            }
            if self.requests[a].slots.dom().contains(p)
                && self.requests[a].slots[p] == b {
                assert(ctx(a)(p) == k);
            }
        }
        assert(t.agrees(ctx, b, k));
    }
}

proof fn key_history(
    w: World, ctx: Context, es: Seq<Event>, end: World, outside: Batch, b: Block,
)
    requires
        w.valid(outside), run(w, ctx, es, end),
        exists|k: Key| w.agrees(ctx, b, k),
    ensures exists|k: Key| end.agrees(ctx, b, k),
    decreases es.len(),
{
    if es.len() > 0 {
        let k = choose|k: Key| w.agrees(ctx, b, k);
        w.step_iff(ctx, es[0], outside);
        w.key_step(outside, ctx, es[0], b, k);
        key_history(es[0].after, ctx, es.drop_first(), end, outside, b);
    }
}

pub(super) proof fn from_empty(
    w: World, ctx: Context, es: Seq<Event>, end: World, n: nat, b: Block,
)
    requires w.pool.initial(n), w.valid(Batch::empty()), run(w, ctx, es, end),
    ensures exists|k: Key| end.agrees(ctx, b, k),
{
    assert forall|a: int, pos: Pos| 0 <= a < w.requests.len()
        && #[trigger] w.requests[a].slots.dom().contains(pos)
        implies w.requests[a].slots[pos] != b by {
        w.occupied(Batch::empty(), a, pos);
    }
    assert(w.agrees(ctx, b, Key(0)));
    key_history(w, ctx, es, end, Batch::empty(), b);
}

// Evicting a cache entry does not relax the agreement between live requests.
pub proof fn shared_prefix(
    w: World, ctx: Context, es: Seq<Event>, end: World, n: nat,
    i: int, p: Pos, j: int, q: Pos,
)
    requires
        w.pool.initial(n), w.valid(Batch::empty()), run(w, ctx, es, end),
        0 <= i < end.requests.len(), 0 <= j < end.requests.len(),
        end.requests[i].slots.dom().contains(p),
        end.requests[j].slots.dom().contains(q),
        end.requests[i].slots[p] == end.requests[j].slots[q],
    ensures
        ctx(i)(p) == ctx(j)(q),
        forall|a: Key| #[trigger] end.pool.cache.contains((a, end.requests[i].slots[p]))
            ==> a == ctx(i)(p),
{
    let b = end.requests[i].slots[p];
    from_empty(w, ctx, es, end, n, b);
    let k = choose|k: Key| end.agrees(ctx, b, k);
    assert(ctx(i)(p) == k);
    assert(ctx(j)(q) == k);
}

} // verus!
