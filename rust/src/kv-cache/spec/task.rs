// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! A task owns physical references from submission through its last access.
//! Its batch is a caller resource, independent of request bindings.

use vstd::prelude::*;

use super::properties::{self, Event};
use super::request::Pos;
use super::sharing::{self, World, sum};
use super::{Batch, Block, Call, Reply, State};

verus! {

pub open spec fn covers(task: Batch, uses: Set<Block>) -> bool {
    forall|b: Block| #[trigger] uses.contains(b) ==> task.count(b) > 0
}

pub open spec fn allocated(e: Event, b: Block) -> bool {
    match (e.op, e.reply) {
        (Call::Allocate(_), Reply::Allocation(Some(ids))) => ids.contains(b),
        _ => false,
    }
}

impl State {
    pub open spec fn may_submit(
        self, other: Batch, task: Batch, uses: Set<Block>,
    ) -> bool {
        &&& self.valid()
        &&& self.refs == other.add(task)
        &&& covers(task, uses)
    }

    // Intervening callers may use their own shares of the same blocks.
    pub open spec fn during(self, task: Batch, es: Seq<Event>, end: State) -> bool
        decreases es.len(),
    {
        if es.len() == 0 {
            self == end
        } else {
            let e = es[0];
            &&& e.held.add(task).subset_of(self.refs)
            &&& self.step(e.held, e.op, e.reply, e.post)
            &&& e.post.during(task, es.drop_first(), end)
        }
    }

    pub proof fn held_throughout(self, task: Batch, es: Seq<Event>, end: State)
        requires self.valid(), task.subset_of(self.refs), self.during(task, es, end),
        ensures
            properties::run(self, es, end),
            end.valid(), task.subset_of(end.refs),
            forall|i: int, b: Block| 0 <= i < es.len() && task.count(b) > 0
                ==> #[trigger] es[i].post.refs.count(b) >= task.count(b)
                    && !allocated(es[i], b),
        decreases es.len(),
    {
        if es.len() > 0 {
            let e = es[0];
            let rest = self.refs.sub(e.held);
            assert(self.refs =~= e.held.add(rest));
            assert(task.subset_of(rest));
            properties::frame(self, e.held, rest, e.op, e.reply, e.post);
            properties::preserves_validity(self, e.held, e.op, e.reply, e.post);
            assert(task.subset_of(e.post.refs));
            e.post.held_throughout(task, es.drop_first(), end);
            assert forall|i: int, b: Block| 0 <= i < es.len() && task.count(b) > 0
                implies #[trigger] es[i].post.refs.count(b) >= task.count(b)
                    && !allocated(es[i], b) by {
                if i > 0 {
                    assert(es.drop_first()[i - 1] == es[i]);
                } else {
                    properties::step_iff_laws(self, e.held, e.op, e.reply, e.post);
                    assert(self.refs.count(b) > 0);
                }
            }
        }
    }

    pub open spec fn protected(self, task: Batch, uses: Set<Block>) -> bool {
        forall|es: Seq<Event>, end: State| #[trigger] self.during(task, es, end)
            ==> end.available().disjoint(uses)
    }

    pub proof fn submit_iff(self, other: Batch, task: Batch, uses: Set<Block>)
        requires
            self.valid(), self.refs == other.add(task), uses.subset_of(self.blocks),
        ensures self.may_submit(other, task, uses) == self.protected(task, uses),
    {
        if self.may_submit(other, task, uses) {
            assert forall|es: Seq<Event>, end: State|
                #[trigger] self.during(task, es, end) implies
                end.available().disjoint(uses) by {
                self.held_throughout(task, es, end);
            }
        } else {
            // All other holders can return their shares, even for cached blocks.
            let end = State { refs: task, ..self };
            let e = Event {
                held: other, op: Call::Free(other), reply: Reply::Done, post: end,
            };
            assert(self.refs.sub(other) =~= task);
            assert(self.step(e.held, e.op, e.reply, end));
            reveal_with_fuel(State::during, 2);
            assert(self.during(task, seq![e], end));
            assert(!end.available().disjoint(uses));
        }
    }
}

impl World {
    // Snapshot the IDs while the source request still holds them.
    pub proof fn acquire(
        self, i: int, outside: Batch, task: Batch, uses: Set<Block>,
    ) -> (t: World)
        requires
            self.valid(outside), 0 <= i < self.requests.len(), covers(task, uses),
            forall|b: Block| #[trigger] task.count(b) > 0
                ==> self.requests[i].held().count(b) > 0,
        ensures
            self.pool.step(self.requests[i].held(), Call::Touch(task),
                Reply::Done, t.pool),
            t.requests == self.requests,
            t.valid(outside.add(task)),
            t.pool.may_submit(self.pool.refs, task, uses),
    {
        let h = self.requests[i].held();
        sharing::replace(self.requests, i, self.requests[i]);
        let pool = State { refs: self.pool.refs.add(task), ..self.pool };
        assert(h.subset_of(self.pool.refs));
        assert(self.pool.step(h, Call::Touch(task), Reply::Done, pool));
        properties::preserves_validity(
            self.pool, h, Call::Touch(task), Reply::Done, pool,
        );
        assert(pool.refs =~= sum(self.requests).add(outside.add(task)));
        World { pool, ..self }
    }

    // Move an existing share without returning it to the pool.
    pub proof fn transfer_one(self, i: int, p: Pos, outside: Batch) -> (t: World)
        requires
            self.valid(outside), 0 <= i < self.requests.len(),
            self.requests[i].slots.dom().contains(p),
        ensures
            t.pool == self.pool,
            t.requests == self.requests.update(i, self.requests[i].take(p)),
            t.valid(outside.insert(self.requests[i].slots[p])),
            t.pool.may_submit(sum(t.requests).add(outside),
                Batch::singleton(self.requests[i].slots[p]),
                set![self.requests[i].slots[p]]),
    {
        let q = self.requests[i];
        let b = q.slots[p];
        let qs = self.requests.update(i, q.take(p));
        q.take_one(p);
        sharing::replace(self.requests, i, q.take(p));
        assert(sum(qs).insert(b) =~= sum(self.requests));
        assert(self.pool.refs =~= sum(qs).add(outside.insert(b)));
        assert(self.pool.refs =~= sum(qs).add(outside).add(Batch::singleton(b)));
        World { requests: qs, ..self }
    }

    pub proof fn request_history(
        self, ctx: sharing::Context, es: Seq<sharing::Event>, end: World,
        outside: Batch, task: Batch, uses: Set<Block>,
    )
        requires
            self.valid(outside.add(task)), covers(task, uses),
            sharing::run(self, ctx, es, end),
        ensures
            end.valid(outside.add(task)),
            end.pool.available().disjoint(uses),
            end.pool.may_submit(sum(end.requests).add(outside), task, uses),
    {
        sharing::history_iff(self, ctx, es, end, outside.add(task));
        assert(end.pool.refs =~= sum(end.requests).add(outside).add(task));
    }

    // The caller invokes this only after the device's last access.
    pub proof fn complete(self, outside: Batch, task: Batch) -> (t: World)
        requires self.valid(outside.add(task)),
        ensures
            self.pool.step(task, Call::Free(task), Reply::Done, t.pool),
            t.requests == self.requests,
            t.valid(outside),
            t.pool.cache == self.pool.cache,
            forall|b: Block| #[trigger] t.pool.available().contains(b)
                == (self.pool.blocks.contains(b) && self.pool.refs.count(b)
                    == task.count(b)),
    {
        let pool = State { refs: self.pool.refs.sub(task), ..self.pool };
        assert(task.subset_of(self.pool.refs));
        assert(self.pool.step(task, Call::Free(task), Reply::Done, pool));
        properties::preserves_validity(
            self.pool, task, Call::Free(task), Reply::Done, pool,
        );
        assert(pool.refs =~= sum(self.requests).add(outside));
        World { pool, ..self }
    }
}

} // verus!
