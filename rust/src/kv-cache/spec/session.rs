// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-local protocol. Progress and pending work belong to the caller.

use vstd::prelude::*;

use super::admission::Grant;
use super::composition::{self, Keys, Op};
use super::lifetime::next;
use super::planning::{self, Work};
use super::policy::{CachePolicy, Role};
use super::provision::Backing;
use super::request::{Pos, RequestKVState};
use super::{properties, Batch, Block, Key, Reply, State};

verus! {

pub ghost struct Config {
    pub policies: Seq<CachePolicy>,
    pub keys: Keys,
}

pub ghost struct Session {
    pub req: RequestKVState,
    pub initialized: Set<Pos>,
    pub cursor: Seq<nat>,
    pub pending: Option<Work>,
}

pub ghost enum Command {
    Prepare(Work),
    Commit,
    Abort,
    Cache(Op),
}

pub ghost enum Outcome {
    Prepared(Grant),
    Returned(Reply),
}

impl Config {
    pub open spec fn valid(self) -> bool {
        forall|g: int| 0 <= g < self.policies.len() ==>
            #[trigger] self.policies[g].valid(next(0))
    }
}

impl Session {
    // A prefix gives the desired restart point in whole blocks, not data.
    pub open spec fn open_at(c: Config, prefix: Seq<nat>) -> Self {
        Session {
            req: RequestKVState { lengths: prefix, slots: Map::empty() },
            initialized: Set::empty(),
            cursor: Seq::new(prefix.len(), |g: int| prefix[g] * c.policies[g].width),
            pending: None,
        }
    }

    pub open spec fn backing(self, pool: State) -> Backing {
        Backing { pool, req: self.req, initialized: self.initialized }
    }

    pub open spec fn matches_work(self, c: Config, w: Work) -> bool {
        &&& w.len() == self.cursor.len()
        &&& planning::valid(w)
        &&& forall|g: int| 0 <= g < w.len() ==> {
            &&& #[trigger] w[g].policy == c.policies[g]
            &&& w[g].step.start == self.cursor[g]
        }
    }

    pub open spec fn valid(self, c: Config) -> bool {
        &&& c.valid()
        &&& self.req.valid()
        &&& self.cursor.len() == c.policies.len()
        &&& self.req.lengths.len() == self.cursor.len()
        &&& self.initialized.subset_of(self.req.slots.dom())
        &&& match self.pending {
            None => true,
            Some(w) => {
                &&& self.matches_work(c, w)
                &&& forall|g: nat, i: nat| g < w.len() ==>
                    (#[trigger] w[g as int].demand().inputs.contains(i)
                        ==> self.initialized.contains((g, i)))
                &&& forall|g: nat, i: nat| g < w.len() ==>
                    (#[trigger] w[g as int].demand().mutable().contains(i)
                        ==> self.req.slots.dom().contains((g, i)))
            },
        }
    }

    pub open spec fn full(self, c: Config, p: Pos) -> bool {
        p.0 < self.cursor.len()
            && p.1 < self.cursor[p.0 as int] / c.policies[p.0 as int].width
    }

    pub open spec fn allowed(self, c: Config, s: State, cmd: Command) -> bool {
        match cmd {
            Command::Prepare(w) => self.pending.is_none() && self.matches_work(c, w),
            Command::Commit | Command::Abort => self.pending.is_some(),
            Command::Cache(op) => {
                &&& self.pending.is_none()
                &&& op.allowed(s, self.req, c.keys)
                &&& match op {
                    Op::Reuse(p, _) => self.full(c, p),
                    Op::Publish(p) => self.full(c, p) && self.initialized.contains(p),
                    Op::Lookup(_) | Op::Evict(_) | Op::Clear => true,
                    _ => false,
                }
            },
        }
    }

    pub proof fn prefix_iff(self, c: Config, s: State, p: Pos, b: Block)
        requires self.valid(c), p.0 < self.cursor.len(),
        ensures
            self.allowed(c, s, Command::Cache(Op::Publish(p))) ==
                (self.pending.is_none() && self.initialized.contains(p)
                    && (p.1 + 1) * c.policies[p.0 as int].width
                        <= self.cursor[p.0 as int]),
            self.allowed(c, s, Command::Cache(Op::Reuse(p, b))) ==
                (self.pending.is_none() && self.req.vacant(p)
                    && s.cache.contains(((c.keys)(p), b))
                    && (p.1 + 1) * c.policies[p.0 as int].width
                        <= self.cursor[p.0 as int]),
    {
        let g = p.0 as int;
        assert(c.policies[g].valid(next(0)));
        super::policy::boundary(p.1 + 1, self.cursor[g], c.policies[g].width);
    }

    pub open spec fn commit(self, w: Work) -> Self {
        let writes = self.req.slots.dom().filter(|p: Pos| p.0 < w.len()
            && w[p.0 as int].demand().writes.contains(p.1));
        Session {
            initialized: self.initialized.union(writes),
            cursor: Seq::new(w.len(), |g: int| w[g].step.end),
            pending: None,
            ..self
        }
    }

    pub open spec fn cache_update(self, op: Op, req: RequestKVState) -> Self {
        match op {
            Op::Clear => Session {
                req, initialized: Set::empty(), pending: None,
                cursor: Seq::new(self.cursor.len(), |_: int| 0nat),
            },
            Op::Reuse(p, _) => Session {
                req, initialized: self.initialized.insert(p), ..self
            },
            _ => Session { req, ..self },
        }
    }

    pub open spec fn step(
        self, c: Config, s: State, cmd: Command, r: Outcome, t: State, u: Self,
    ) -> bool {
        &&& self.allowed(c, s, cmd)
        &&& match (cmd, r) {
            (Command::Prepare(w), Outcome::Prepared(grant)) => {
                &&& self.backing(s).prepare(w, c.keys, grant, u.backing(t))
                &&& u.cursor == self.cursor
                &&& u.pending == if grant.is_some() { Some(w) } else { None }
            },
            (Command::Commit, Outcome::Returned(Reply::Done)) =>
                t == s && u == self.commit(self.pending.unwrap()),
            (Command::Abort, Outcome::Returned(Reply::Done)) =>
                t == s && u == Session { pending: None, ..self },
            (Command::Cache(op), Outcome::Returned(reply)) =>
                op.step(s, self.req, c.keys, reply, t, u.req)
                    && u == self.cache_update(op, u.req),
            _ => false,
        }
    }
}

impl Session {
    // A completed write makes data available. Reservation alone never does.
    pub open spec fn completed(self, w: Work, u: Self) -> bool {
        &&& u.req == self.req
        &&& u.pending.is_none()
        &&& u.cursor.len() == w.len()
        &&& forall|g: int| 0 <= g < w.len() ==>
            #[trigger] u.cursor[g] == w[g].step.end
        &&& forall|p: Pos| #[trigger] u.initialized.contains(p) ==
            (self.initialized.contains(p) || (p.0 < w.len()
                && w[p.0 as int].policy.needed(w[p.0 as int].step, Role::Write, p.1)))
    }

    pub open spec fn contract(
        self, c: Config, s: State, other: Batch, cmd: Command, r: Outcome,
        t: State, u: Self,
    ) -> bool {
        &&& self.allowed(c, s, cmd)
        &&& u.valid(c)
        &&& u.backing(t).valid(other)
        &&& t.blocks == s.blocks
        &&& match (cmd, r) {
            (Command::Prepare(w), Outcome::Prepared(grant)) => {
                &&& self.backing(s).admission_contract(
                    w, c.keys, other, grant, u.backing(t),
                )
                &&& match grant {
                    None => t == s && u == self,
                    Some(_) => u.cursor == self.cursor && u.pending == Some(w),
                }
            },
            (Command::Commit, Outcome::Returned(Reply::Done)) =>
                t == s && self.completed(self.pending.unwrap(), u),
            (Command::Abort, Outcome::Returned(Reply::Done)) => {
                &&& t == s
                &&& u.pending.is_none()
                &&& u.req == self.req
                &&& u.cursor == self.cursor
                &&& u.initialized == self.initialized
            },
            (Command::Cache(op), Outcome::Returned(reply)) => {
                &&& op.contract(s, self.req, c.keys, reply, t, u.req, other)
                &&& u.pending.is_none()
                &&& match op {
                    Op::Clear => u.initialized.is_empty() &&
                        forall|g: int| 0 <= g < u.cursor.len() ==>
                            #[trigger] u.cursor[g] == 0,
                    Op::Reuse(p, _) => u.cursor == self.cursor &&
                        u.initialized == self.initialized.insert(p),
                    _ => u.cursor == self.cursor && u.initialized == self.initialized,
                }
            },
            _ => false,
        }
    }

    proof fn prepared(self, c: Config, s: State, w: Work)
        requires
            self.pending == Some(w), self.matches_work(c, w),
            self.backing(s).ready(w),
            c.valid(), self.cursor.len() == c.policies.len(),
            self.req.valid(), self.initialized.subset_of(self.req.slots.dom()),
        ensures self.valid(c),
    {
        assert forall|g: nat| g < w.len() implies
            #[trigger] self.backing(s).supports(g, w[g as int].demand()) by {
            let group = w[g as int];
            assert(group.valid());
            self.backing(s).supports_iff(g, group.policy, group.step);
        }
        assert forall|g: nat, i: nat| g < w.len() &&
            #[trigger] w[g as int].demand().inputs.contains(i) implies
            self.initialized.contains((g, i)) by {
            let r = w[g as int].demand();
            assert(self.backing(s).supports(g, r));
            assert(r.positions(Role::Input).contains(i));
        }
        assert forall|g: nat, i: nat| g < w.len() &&
            #[trigger] w[g as int].demand().mutable().contains(i) implies
            self.req.slots.dom().contains((g, i)) by {
            let r = w[g as int].demand();
            assert(self.backing(s).supports(g, r));
            let role = if r.writes.contains(i) { Role::Write } else { Role::Reserve };
            assert(r.positions(role).contains(i));
        }
    }

    pub proof fn commit_iff(self, c: Config, w: Work, u: Self)
        requires self.valid(c), self.pending == Some(w),
        ensures
            self.completed(w, u) == (u == self.commit(w)),
            self.commit(w).valid(c),
    {
        let v = self.commit(w);
        assert forall|p: Pos| #[trigger] v.initialized.contains(p) ==
            (self.initialized.contains(p) || (p.0 < w.len()
                && w[p.0 as int].policy.needed(w[p.0 as int].step, Role::Write, p.1)))
        by {
            if p.0 < w.len() {
                let g = w[p.0 as int];
                assert(g.valid());
                g.policy.exact(g.step, Role::Write, p.1);
                if g.demand().writes.contains(p.1) {
                    assert(g.demand().mutable().contains(p.1));
                    assert(self.req.slots.dom().contains(p));
                }
            }
        }
        if self.completed(w, u) {
            assert(u.initialized =~= v.initialized);
            assert(u.cursor =~= v.cursor);
        }
    }

    pub proof fn step_iff(
        self, c: Config, s: State, other: Batch, cmd: Command, r: Outcome,
        t: State, u: Self,
    )
        requires self.valid(c), self.backing(s).valid(other),
        ensures self.step(c, s, cmd, r, t, u) ==
            self.contract(c, s, other, cmd, r, t, u),
    {
        if self.step(c, s, cmd, r, t, u) || self.contract(c, s, other, cmd, r, t, u) {
            match (cmd, r) {
                (Command::Prepare(w), Outcome::Prepared(grant)) => {
                    self.backing(s).prepare_iff(w, c.keys, other, grant, u.backing(t));
                    if grant.is_some() {
                        u.prepared(c, t, w);
                    }
                },
                (Command::Commit, _) => self.commit_iff(c, self.pending.unwrap(), u),
                (Command::Cache(op), Outcome::Returned(reply)) => {
                    composition::step_iff_contract(
                        s, self.req, c.keys, op, reply, t, u.req, other,
                    );
                    match op {
                        Op::Clear => {
                            assert(u.initialized =~= Set::empty());
                            assert(u.cursor =~= self.cache_update(op, u.req).cursor);
                        },
                        Op::Reuse(p, _) => {
                            assert(u.req.slots.dom().contains(p));
                            assert forall|a: Pos|
                                #[trigger] self.initialized.contains(a)
                                implies u.req.slots.dom().contains(a) by {
                                assert(self.req.slots.dom().contains(a));
                            }
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
        }
    }
}

impl Session {
    pub proof fn total(self, c: Config, s: State, other: Batch, cmd: Command)
        requires self.valid(c), self.backing(s).valid(other),
        ensures self.allowed(c, s, cmd) == (exists|r: Outcome, t: State, u: Session|
            #[trigger] self.step(c, s, cmd, r, t, u)),
    {
        if self.allowed(c, s, cmd) {
            match cmd {
                Command::Prepare(w) => {
                    let a = self.backing(s);
                    a.prepare_total(w, c.keys, other);
                    let (grant, b) = choose|grant: Grant, b: Backing|
                        #[trigger] a.prepare(w, c.keys, grant, b);
                    let u = Session {
                        req: b.req, initialized: b.initialized,
                        pending: if grant.is_some() { Some(w) } else { None },
                        ..self
                    };
                    assert(self.step(c, s, cmd, Outcome::Prepared(grant), b.pool, u));
                },
                Command::Commit | Command::Abort => {
                    let u = if cmd == Command::Commit {
                        self.commit(self.pending.unwrap())
                    } else {
                        Session { pending: None, ..self }
                    };
                    assert(self.step(c, s, cmd, Outcome::Returned(Reply::Done), s, u));
                },
                Command::Cache(op) => {
                    assert(self.req.held().subset_of(s.refs));
                    composition::total(s, self.req, c.keys, op);
                    let (r, t, q) = choose|r: Reply, t: State, q: RequestKVState|
                        #[trigger] op.step(s, self.req, c.keys, r, t, q);
                    let u = self.cache_update(op, q);
                    assert(self.step(c, s, cmd, Outcome::Returned(r), t, u));
                },
            }
        }
    }

    // A nonempty committed step supplies the historical inputs for the next step.
    pub proof fn next_inputs(self, c: Config, w: Work, later: Work, g: nat, i: nat)
        requires
            self.valid(c), self.pending == Some(w),
            self.commit(w).matches_work(c, later),
            g < w.len(), w[g as int].step.start < w[g as int].step.end,
            later[g as int].demand().inputs.contains(i),
        ensures self.commit(w).initialized.contains((g, i)),
    {
        let a = w[g as int];
        let b = later[g as int];
        assert(a.valid() && b.valid());
        assert(a.policy == b.policy);
        a.policy.handoff(a.step, b.step, i);
        if a.demand().writes.contains(i) {
            assert(a.demand().mutable().contains(i));
            assert(self.req.slots.dom().contains((g, i)));
        }
    }
}

impl Session {
    // The sole reference belongs to a different request. The block cannot
    // be reused from the index, published by this caller or freshly allocated.
    pub proof fn preserves_exclusive(
        self, c: Config, s: State, other: Batch, cmd: Command, r: Outcome,
        t: State, u: Self, b: Block,
    )
        requires
            self.valid(c), self.backing(s).valid(other),
            self.step(c, s, cmd, r, t, u),
            other.count(b) > 0, s.exclusive(b),
        ensures t.exclusive(b),
    {
        assert(self.req.held().count(b) == 0);
        match (cmd, r) {
            (Command::Prepare(w), Outcome::Prepared(Some((ps, ids)))) => {
                let a = self.backing(s);
                a.fits_iff(w, c.keys, other);
                let v = a.reclaimed(w);
                assert(v.pool.refs.count(b) == 1);
                properties::allocation(v.pool, v.req.held(), ps.len(), Some(ids), t);
                assert(!ids.contains(b));
                ids.to_multiset_ensures();
                assert forall|k: Key| !#[trigger] t.cache.contains((k, b)) by {
                    assert(!s.cache.contains((k, b)));
                }
            },
            (Command::Cache(op), Outcome::Returned(reply)) => {
                if let Some(call) = op.resource(self.req, c.keys) {
                    properties::step_iff_laws(s, self.req.held(), call, reply, t);
                    match op {
                        Op::Reuse(_, id) => assert(id != b),
                        Op::Publish(p) => {
                            self.req.multiplicity(b);
                            assert(self.req.slots[p] != b);
                        },
                        _ => {},
                    }
                    assert forall|k: Key| !#[trigger] t.cache.contains((k, b)) by {
                        assert(!s.cache.contains((k, b)));
                    }
                }
            },
            _ => {},
        }
    }
}

} // verus!
