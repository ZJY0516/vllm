// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Ghost product of the physical manager and its callers. An index selects
//! the caller of an event and does not require a runtime request registry.

use vstd::prelude::*;

use super::composition::Op;
use super::planning::{self, Work};
use super::policy::Role;
use super::request::{Pos, RequestKVState};
use super::session::{Command, Config, Outcome, Session};
use super::sharing::{self, World, sum};
use super::{Batch, Block, Call, Key, Reply, State, properties};

verus! {

pub type Context = Seq<Config>;

pub ghost struct KVCacheManager {
    pub pool: State,
    pub sessions: Seq<Session>,
}

pub ghost struct Event {
    pub index: int,
    pub cmd: Command,
    pub result: Outcome,
    pub after: KVCacheManager,
}

impl KVCacheManager {
    pub open spec fn world(self) -> World {
        World {
            pool: self.pool,
            requests: Seq::new(self.sessions.len(), |i: int| self.sessions[i].req),
        }
    }

    pub open spec fn valid(self, ctx: Context, outside: Batch) -> bool {
        &&& self.sessions.len() == ctx.len()
        &&& self.world().valid(outside)
        &&& forall|i: int| 0 <= i < ctx.len() ==> {
            let a = #[trigger] self.sessions[i];
            &&& a.valid(ctx[i])
            &&& match a.pending {
                Some(w) => a.backing(self.pool).ready(w),
                None => true,
            }
        }
    }

    pub open spec fn others(self, i: int, outside: Batch) -> Batch {
        sum(self.world().requests).sub(self.sessions[i].req.held()).add(outside)
    }

    pub open spec fn enabled(self, ctx: Context, i: int, cmd: Command) -> bool {
        0 <= i < ctx.len() && self.sessions[i].allowed(ctx[i], self.pool, cmd)
    }

    pub open spec fn step(self, ctx: Context, e: Event) -> bool {
        let i = e.index;
        let t = e.after;
        &&& 0 <= i < ctx.len()
        &&& t.sessions.len() == ctx.len()
        &&& t.sessions == self.sessions.update(i, t.sessions[i])
        &&& self.sessions[i].step(ctx[i], self.pool, e.cmd, e.result,
            t.pool, t.sessions[i])
    }

    pub open spec fn contract(self, ctx: Context, outside: Batch, e: Event) -> bool {
        let i = e.index;
        let t = e.after;
        &&& 0 <= i < ctx.len()
        &&& t.valid(ctx, outside)
        &&& forall|j: int| 0 <= j < ctx.len() && j != i ==>
            #[trigger] t.sessions[j] == self.sessions[j]
        &&& self.sessions[i].contract(ctx[i], self.pool, self.others(i, outside),
            e.cmd, e.result, t.pool, t.sessions[i])
    }

    pub proof fn local(self, ctx: Context, outside: Batch, i: int)
        requires self.valid(ctx, outside), 0 <= i < ctx.len(),
        ensures self.sessions[i].backing(self.pool).valid(self.others(i, outside)),
    {
        let q = self.sessions[i].req;
        sharing::replace(self.world().requests, i, q);
        assert(self.pool.refs =~= q.held().add(self.others(i, outside)));
    }

    proof fn other_request(self, ctx: Context, outside: Batch, i: int, j: int)
        requires
            self.valid(ctx, outside), 0 <= i < ctx.len(), 0 <= j < ctx.len(), j != i,
        ensures self.sessions[j].req.held().subset_of(self.others(i, outside)),
    {
        let qs = self.world().requests;
        let empty = RequestKVState::empty(0);
        empty.empty_held();
        sharing::replace(qs, i, empty);
        sharing::replace(qs.update(i, empty), j, self.sessions[j].req);
    }

    proof fn pending_frame(self, ctx: Context, outside: Batch, e: Event, j: int)
        requires
            self.valid(ctx, outside), self.step(ctx, e),
            0 <= j < ctx.len(), j != e.index,
        ensures match self.sessions[j].pending {
            Some(w) => self.sessions[j].backing(e.after.pool).ready(w),
            None => true,
        },
    {
        let i = e.index;
        let a = self.sessions[i];
        let other = self.others(i, outside);
        self.local(ctx, outside, i);
        self.other_request(ctx, outside, i, j);
        let v = self.sessions[j];
        assert forall|b: Block| v.req.held().count(b) > 0 && self.pool.exclusive(b)
            implies #[trigger] e.after.pool.exclusive(b) by {
            a.preserves_exclusive(ctx[i], self.pool, other, e.cmd, e.result,
                e.after.pool, e.after.sessions[i], b);
        }
        self.still_ready(ctx, outside, j, e.after.pool);
    }

    proof fn still_ready(self, ctx: Context, outside: Batch, j: int, pool: State)
        requires
            self.valid(ctx, outside), 0 <= j < ctx.len(),
            forall|b: Block| self.sessions[j].req.held().count(b) > 0
                && self.pool.exclusive(b) ==> #[trigger] pool.exclusive(b),
        ensures match self.sessions[j].pending {
            Some(w) => self.sessions[j].backing(pool).ready(w),
            None => true,
        },
    {
        let v = self.sessions[j];
        assert forall|pos: Pos, role: Role|
            #[trigger] v.backing(self.pool).usable(pos, role) implies
            #[trigger] v.backing(pool).usable(pos, role) by {
            if role != Role::Input {
                let b = v.req.slots[pos];
                v.req.multiplicity(b);
                assert(pool.exclusive(b));
            }
        }
        if let Some(w) = v.pending {
            let before = v.backing(self.pool);
            let after = v.backing(pool);
            assert(before.ready(w));
            assert forall|g: nat| g < w.len() implies
                #[trigger] after.executable(g, w[g as int].policy, w[g as int].step)
            by {
                let group = w[g as int];
                assert(group.valid());
                before.supports_iff(g, group.policy, group.step);
                after.supports_iff(g, group.policy, group.step);
                assert(before.supports(g, group.demand()));
                assert forall|role: Role, index: nat|
                    #[trigger] group.demand().positions(role).contains(index)
                    implies after.usable((g, index), role) by {
                    assert(before.usable((g, index), role));
                }
                assert(after.supports(g, group.demand()));
            }
        }
    }

    pub proof fn step_iff(self, ctx: Context, outside: Batch, e: Event)
        requires self.valid(ctx, outside),
        ensures
            self.step(ctx, e) == self.contract(ctx, outside, e),
            self.step(ctx, e) ==> e.after.valid(ctx, outside),
            self.step(ctx, e) ==> e.after.pool.blocks == self.pool.blocks,
    {
        if self.step(ctx, e) || self.contract(ctx, outside, e) {
            let i = e.index;
            let t = e.after;
            let a = self.sessions[i];
            let u = t.sessions[i];
            let other = self.others(i, outside);
            self.local(ctx, outside, i);
            a.step_iff(ctx[i], self.pool, other, e.cmd, e.result, t.pool, u);
            assert(t.sessions =~= self.sessions.update(i, u));
            assert(self.step(ctx, e));
            let qs = self.world().requests;
            sharing::replace(qs, i, u.req);
            assert(t.world().requests =~= qs.update(i, u.req));
            assert(t.pool.refs =~= sum(t.world().requests).add(outside));
            assert forall|j: int| 0 <= j < ctx.len() implies {
                let v = #[trigger] t.sessions[j];
                &&& v.valid(ctx[j])
                &&& match v.pending {
                    Some(w) => v.backing(t.pool).ready(w),
                    None => true,
                }
            } by {
                if j != i {
                    self.pending_frame(ctx, outside, e, j);
                } else if let Some(w) = u.pending {
                    assert(e.cmd == Command::Prepare(w));
                }
            }
            assert(t.world().valid(outside));
        }
    }
}

impl KVCacheManager {
    pub proof fn total(self, ctx: Context, outside: Batch, i: int, cmd: Command)
        requires self.valid(ctx, outside),
        ensures self.enabled(ctx, i, cmd) == (exists|r: Outcome, t: KVCacheManager|
            #[trigger] self.step(ctx, Event { index: i, cmd, result: r, after: t })),
    {
        if self.enabled(ctx, i, cmd) {
            self.local(ctx, outside, i);
            let a = self.sessions[i];
            a.total(ctx[i], self.pool, self.others(i, outside), cmd);
            let (r, pool, u) = choose|r: Outcome, pool: State, u: Session|
                #[trigger] a.step(ctx[i], self.pool, cmd, r, pool, u);
            let t = KVCacheManager { pool, sessions: self.sessions.update(i, u) };
            assert(self.step(ctx, Event { index: i, cmd, result: r, after: t }));
        }
    }

    // The reply records the placement choice, so replay needs no allocation policy.
    pub proof fn unique_post(self, ctx: Context, e: Event, t: Self)
        requires self.step(ctx, e), self.step(ctx, Event { after: t, ..e }),
        ensures e.after == t,
    {
        let i = e.index;
        let a = self.sessions[i];
        match (e.cmd, e.result) {
            (Command::Prepare(w), Outcome::Prepared(Some((ps, ids)))) => {
                let base = a.backing(self.pool).reclaimed(w);
                properties::unique_post(base.pool, base.req.held(),
                    Call::Allocate(ps.len()), Reply::Allocation(Some(ids)),
                    e.after.pool, t.pool);
            },
            (Command::Cache(op), Outcome::Returned(r)) => {
                if let Some(call) = op.resource(a.req, ctx[i].keys) {
                    properties::unique_post(self.pool, a.req.held(), call, r,
                        e.after.pool, t.pool);
                }
            },
            _ => {},
        }
        assert(e.after.sessions[i] == t.sessions[i]);
    }

    pub proof fn admission_iff(self, ctx: Context, outside: Batch, i: int, w: Work)
        requires self.valid(ctx, outside), self.enabled(ctx, i, Command::Prepare(w)),
        ensures
            self.sessions[i].backing(self.pool).feasible(w, ctx[i].keys)
                == (exists|e: Event| #[trigger] self.step(ctx, e) && e.index == i
                    && e.cmd == Command::Prepare(w)
                    && e.after.sessions[i].pending == Some(w)),
            forall|e: Event| #[trigger] self.step(ctx, e) && e.index == i
                && e.cmd == Command::Prepare(w) ==> {
                &&& e.after.sessions[i].pending.is_some()
                    == self.sessions[i].backing(self.pool).feasible(w, ctx[i].keys)
                &&& e.after.sessions[i].pending.is_none() ==> e.after == self
            },
    {
        let a = self.sessions[i];
        let cmd = Command::Prepare(w);
        self.local(ctx, outside, i);
        assert forall|e: Event| #[trigger] self.step(ctx, e) && e.index == i
            && e.cmd == cmd implies {
                &&& e.after.sessions[i].pending.is_some()
                    == a.backing(self.pool).feasible(w, ctx[i].keys)
                &&& e.after.sessions[i].pending.is_none() ==> e.after == self
            } by {
            let t = e.after;
            if let Outcome::Prepared(grant) = e.result {
                a.backing(self.pool).prepare_iff(
                    w, ctx[i].keys, self.others(i, outside),
                    grant, t.sessions[i].backing(t.pool));
                if grant.is_none() {
                    assert(t.sessions[i] == a);
                    assert(t.sessions =~= self.sessions);
                }
            }
        }
        self.total(ctx, outside, i, cmd);
        let (r, t) = choose|r: Outcome, t: KVCacheManager|
            #[trigger] self.step(ctx, Event { index: i, cmd, result: r, after: t });
        let e = Event { index: i, cmd, result: r, after: t };
        assert(self.step(ctx, e));
        if a.backing(self.pool).feasible(w, ctx[i].keys) {
            assert(t.sessions[i].pending == Some(w));
        }
    }

    pub open spec fn run(self, ctx: Context, es: Seq<Event>, end: Self) -> bool
        decreases es.len(),
    {
        if es.len() == 0 {
            self == end
        } else {
            self.step(ctx, es[0]) && es[0].after.run(ctx, es.drop_first(), end)
        }
    }

    pub open spec fn conforms(
        self, ctx: Context, outside: Batch, es: Seq<Event>, end: Self,
    ) -> bool
        decreases es.len(),
    {
        if es.len() == 0 {
            self == end
        } else {
            self.contract(ctx, outside, es[0])
                && es[0].after.conforms(ctx, outside, es.drop_first(), end)
        }
    }

    pub proof fn history_iff(
        self, ctx: Context, outside: Batch, es: Seq<Event>, end: Self,
    )
        requires self.valid(ctx, outside),
        ensures
            self.run(ctx, es, end) == self.conforms(ctx, outside, es, end),
            self.run(ctx, es, end) ==> end.valid(ctx, outside),
            self.run(ctx, es, end) ==> end.pool.blocks == self.pool.blocks,
        decreases es.len(),
    {
        if es.len() > 0 {
            self.step_iff(ctx, outside, es[0]);
            if self.step(ctx, es[0]) {
                es[0].after.history_iff(ctx, outside, es.drop_first(), end);
            }
        }
    }

    pub open spec fn open(pool: State, ctx: Context, prefixes: Seq<Seq<nat>>) -> Self {
        KVCacheManager {
            pool,
            sessions: Seq::new(ctx.len(), |i: int| {
                Session::open_at(ctx[i], prefixes[i])
            }),
        }
    }

    pub proof fn start(pool: State, ctx: Context, prefixes: Seq<Seq<nat>>)
        requires
            pool.valid(), prefixes.len() == ctx.len(),
            forall|i: int| 0 <= i < ctx.len() ==> #[trigger] ctx[i].valid()
                && prefixes[i].len() == ctx[i].policies.len(),
        ensures
            Self::open(pool, ctx, prefixes).valid(ctx, pool.refs),
            pool.cache.is_empty() ==> Self::open(pool, ctx, prefixes).coherent(ctx),
    {
        let s = Self::open(pool, ctx, prefixes);
        assert forall|i: int| 0 <= i < ctx.len() implies
            #[trigger] s.sessions[i].valid(ctx[i]) by {
            assert(ctx[i].valid());
        }
        sharing::empty_sum(s.world().requests);
        if pool.cache.is_empty() {
            assert forall|b: Block| pool.blocks.contains(b) implies
                exists|k: Key| #[trigger] s.world().agrees(key_map(ctx), b, k) by {
                assert(s.world().agrees(key_map(ctx), b, Key(0)));
            }
        }
        assert(pool.refs =~= sum(s.world().requests).add(pool.refs));
    }
}

pub open spec fn key_map(ctx: Context) -> sharing::Context {
    |i: int| ctx[i].keys
}

// An allocation can recycle a block just dropped by this same admission.
// Apply the shared-key theorem to the state after release, before allocation.
impl KVCacheManager {
    pub open spec fn coherent(self, ctx: Context) -> bool {
        let keys = key_map(ctx);
        forall|b: Block| self.pool.blocks.contains(b) ==>
            exists|k: Key| #[trigger] self.world().agrees(keys, b, k)
    }

    pub proof fn key_step(
        self, ctx: Context, outside: Batch, e: Event, b: Block, k: Key,
    )
        requires
            self.valid(ctx, outside), self.step(ctx, e),
            self.world().agrees(key_map(ctx), b, k),
        ensures exists|key: Key|
            #[trigger] e.after.world().agrees(key_map(ctx), b, key),
    {
        let i = e.index;
        let keys = key_map(ctx);
        let before = self.world();
        let after = e.after.world();
        assert(after.requests =~= before.requests.update(i, after.requests[i]));
        match (e.cmd, e.result) {
            (Command::Cache(op), Outcome::Returned(reply)) => {
                let action = sharing::Event { index: i, op, reply, after };
                assert(before.step(keys, action));
                before.key_step(outside, keys, action, b, k);
            },
            (Command::Prepare(w), Outcome::Prepared(Some((ps, ids)))) => {
                self.local(ctx, outside, i);
                let a = self.sessions[i].backing(self.pool);
                a.fits_iff(w, ctx[i].keys, self.others(i, outside));
                let v = a.reclaimed(w);
                let qs = before.requests.update(i, v.req);
                let mid = World { pool: v.pool, requests: qs };
                sharing::replace(before.requests, i, v.req);
                assert(mid.pool.refs =~= sum(qs).add(outside));
                assert forall|j: int| 0 <= j < qs.len() implies
                    #[trigger] qs[j].valid() by {
                    if j != i {
                        assert(before.requests[j].valid());
                    }
                }
                assert forall|j: int, p: Pos| 0 <= j < qs.len()
                    && #[trigger] qs[j].slots.dom().contains(p)
                    && qs[j].slots[p] == b implies keys(j)(p) == k by {
                    assert(before.requests[j].slots.dom().contains(p));
                    assert(before.requests[j].slots[p] == b);
                }
                assert(mid.agrees(keys, b, k));
                let action = sharing::Event {
                    index: i, op: Op::Allocate(ps),
                    reply: Reply::Allocation(Some(ids)), after,
                };
                assert(after.requests =~= qs.update(i, after.requests[i]));
                assert(mid.step(keys, action));
                mid.key_step(outside, keys, action, b, k);
            },
            _ => {
                assert(after.requests =~= before.requests);
                assert(after.agrees(keys, b, k));
            },
        }
    }

    pub proof fn key_history(
        self, ctx: Context, outside: Batch, es: Seq<Event>, end: Self,
    )
        requires self.valid(ctx, outside), self.coherent(ctx), self.run(ctx, es, end),
        ensures end.coherent(ctx),
        decreases es.len(),
    {
        if es.len() > 0 {
            let e = es[0];
            let keys = key_map(ctx);
            self.step_iff(ctx, outside, e);
            assert forall|b: Block| e.after.pool.blocks.contains(b) implies
                exists|k: Key| #[trigger] e.after.world().agrees(keys, b, k) by {
                let k = choose|k: Key| #[trigger] self.world().agrees(keys, b, k);
                self.key_step(ctx, outside, e, b, k);
            }
            es[0].after.key_history(ctx, outside, es.drop_first(), end);
        }
    }
}

impl KVCacheManager {
    // A fresh request has no input dependencies. The test applies with
    // arbitrary other requests, cached blocks and external references.
    pub proof fn cold_start(self, ctx: Context, outside: Batch, i: int, w: Work)
        requires
            self.valid(ctx, outside), self.enabled(ctx, i, Command::Prepare(w)),
            self.sessions[i].req.slots == Map::empty(),
            forall|g: int| 0 <= g < w.len() ==> #[trigger] w[g].step.start == 0,
        ensures (planning::targets(w).len() <= self.pool.available().len()) ==
            (exists|e: Event| #[trigger] self.step(ctx, e) && e.index == i
                && e.cmd == Command::Prepare(w)
                && e.after.sessions[i].pending == Some(w)),
    {
        self.local(ctx, outside, i);
        self.admission_iff(ctx, outside, i, w);
        let a = self.sessions[i].backing(self.pool);
        a.fits_iff(w, ctx[i].keys, self.others(i, outside));
        let v = a.reclaimed(w);
        assert(a.missing(w) =~= planning::targets(w));
        assert(v.req.slots =~= Map::empty());
        a.req.empty_held();
        v.req.empty_held();
        assert(v.pool.refs =~= self.pool.refs);
        assert forall|g: nat| g < w.len() implies
            #[trigger] v.compatible(g, w[g as int].demand()) by {
            assert(w[g as int].step.start == 0);
            assert(w[g as int].demand().inputs == Set::<nat>::empty());
        }
        assert(v.prerequisites(w));
    }
}

impl KVCacheManager {
    proof fn unchanged_keys(self, ctx: Context, t: Self)
        requires
            self.coherent(ctx), self.sessions == t.sessions,
            t.pool.cache == self.pool.cache, t.pool.blocks == self.pool.blocks,
        ensures t.coherent(ctx),
    {
        let keys = key_map(ctx);
        assert(t.world().requests =~= self.world().requests);
        assert forall|b: Block| t.pool.blocks.contains(b) implies
            exists|k: Key| #[trigger] t.world().agrees(keys, b, k) by {
            let k = choose|k: Key| #[trigger] self.world().agrees(keys, b, k);
            assert(t.world().pool.cache == self.world().pool.cache);
            assert(t.world().agrees(keys, b, k));
        }
    }

    // Split a request history at each change in independent task ownership.
    pub proof fn acquire(
        self, ctx: Context, i: int, outside: Batch, task: Batch, uses: Set<Block>,
    ) -> (t: Self)
        requires
            self.valid(ctx, outside), 0 <= i < ctx.len(),
            self.sessions[i].pending.is_none(), super::task::covers(task, uses),
            forall|b: Block| #[trigger] task.count(b) > 0
                ==> self.sessions[i].req.held().count(b) > 0,
        ensures
            t.sessions == self.sessions, t.valid(ctx, outside.add(task)),
            t.pool.may_submit(self.pool.refs, task, uses),
            self.pool.step(self.sessions[i].req.held(), Call::Touch(task),
                Reply::Done, t.pool),
            self.coherent(ctx) ==> t.coherent(ctx),
    {
        let u = self.world().acquire(i, outside, task, uses);
        let t = KVCacheManager { pool: u.pool, ..self };
        assert(t.world() == u);
        if self.coherent(ctx) {
            self.unchanged_keys(ctx, t);
        }
        self.local(ctx, outside, i);
        assert forall|j: int| 0 <= j < ctx.len() implies
            match #[trigger] self.sessions[j].pending {
                Some(w) => self.sessions[j].backing(u.pool).ready(w),
                None => true,
            } by {
            if j != i {
                self.other_request(ctx, outside, i, j);
                assert forall|b: Block| self.sessions[j].req.held().count(b) > 0
                    && self.pool.exclusive(b) implies
                    #[trigger] u.pool.exclusive(b) by {
                    assert(self.others(i, outside).count(b) > 0);
                    assert(task.count(b) == 0);
                }
                self.still_ready(ctx, outside, j, u.pool);
            }
        }
        t
    }

    pub proof fn complete(self, ctx: Context, outside: Batch, task: Batch) -> (t: Self)
        requires self.valid(ctx, outside.add(task)),
        ensures
            t.sessions == self.sessions, t.valid(ctx, outside),
            self.pool.step(task, Call::Free(task), Reply::Done, t.pool),
            self.coherent(ctx) ==> t.coherent(ctx),
    {
        let u = self.world().complete(outside, task);
        let t = KVCacheManager { pool: u.pool, ..self };
        assert(t.world() == u);
        if self.coherent(ctx) {
            self.unchanged_keys(ctx, t);
        }
        assert forall|j: int| 0 <= j < ctx.len() implies
            match #[trigger] self.sessions[j].pending {
                Some(w) => self.sessions[j].backing(u.pool).ready(w),
                None => true,
            } by {
            self.local(ctx, outside.add(task), j);
            assert forall|b: Block| self.sessions[j].req.held().count(b) > 0
                && self.pool.exclusive(b) implies #[trigger] u.pool.exclusive(b) by {
                assert(task.count(b) == 0);
            }
            self.still_ready(ctx, outside.add(task), j, u.pool);
        }
        t
    }
}

} // verus!
