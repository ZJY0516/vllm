// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Check a policy against request bindings. A fresh block provides storage,
//! never historical data. Already initialized positions are a caller contract.

use vstd::prelude::*;

use super::composition::{self, Keys, Op};
use super::policy::{CachePolicy, Requirements, Role, Step};
use super::request::{Pos, RequestKVState};
use super::{Batch, Block, Key, Reply, State};

verus! {

pub ghost struct Backing {
    pub pool: State,
    pub req: RequestKVState,
    pub initialized: Set<Pos>,
}

impl State {
    pub open spec fn exclusive(self, b: Block) -> bool {
        self.refs.count(b) == 1 && !self.cached(b)
    }
}

impl Backing {
    pub open spec fn valid(self, others: Batch) -> bool {
        &&& composition::consistent(self.pool, self.req, others)
        &&& self.initialized.subset_of(self.req.slots.dom())
    }

    pub open spec fn usable(self, p: Pos, role: Role) -> bool {
        &&& self.req.slots.dom().contains(p)
        &&& match role {
            Role::Input => self.initialized.contains(p),
            Role::Write | Role::Reserve => self.pool.exclusive(self.req.slots[p]),
        }
    }

    pub open spec fn supports(self, g: nat, r: Requirements) -> bool {
        &&& g < self.req.lengths.len()
        &&& r.length <= self.req.lengths[g as int]
        &&& forall|role: Role, i: nat| #[trigger] r.positions(role).contains(i)
            ==> self.usable((g, i), role)
    }

    pub open spec fn executable(self, g: nat, a: CachePolicy, s: Step) -> bool {
        &&& g < self.req.lengths.len()
        &&& s.limit <= self.req.lengths[g as int] * a.width
        &&& forall|role: Role, q: nat, x: nat| #[trigger] a.access(s, role, q, x)
            ==> self.usable((g, x / a.width), role)
    }

    pub proof fn supports_iff(self, g: nat, a: CachePolicy, s: Step)
        requires a.valid(s),
        ensures self.supports(g, a.requirements(s)) == self.executable(g, a, s),
    {
        if g < self.req.lengths.len() {
            super::policy::extent_iff(s.limit, a.width, self.req.lengths[g as int]);
            let r = a.requirements(s);
            if self.supports(g, r) {
                assert forall|role: Role, q: nat, x: nat|
                    #[trigger] a.access(s, role, q, x)
                    implies self.usable((g, x / a.width), role) by {
                    a.exact(s, role, x / a.width);
                    assert(a.needed(s, role, x / a.width));
                    assert(r.positions(role).contains(x / a.width));
                }
            } else if self.executable(g, a, s) {
                assert forall|role: Role, i: nat|
                    #[trigger] r.positions(role).contains(i)
                    implies self.usable((g, i), role) by {
                    a.exact(s, role, i);
                    let (q, x) = choose|q: nat, x: nat|
                        #[trigger] a.access(s, role, q, x) && x / a.width == i;
                }
            }
        }
    }

    // An arbitrary successful allocation may include other groups or extra slots.
    // Inputs must already be available. Every missing writable position needs
    // a fresh binding, and occupied positions cannot be replaced by Allocate.
    pub open spec fn sufficient(self, g: nat, r: Requirements, ps: Seq<Pos>) -> bool {
        &&& g < self.req.lengths.len()
        &&& r.length <= self.req.lengths[g as int]
        &&& forall|i: nat| #[trigger] r.inputs.contains(i)
            ==> self.usable((g, i), Role::Input)
        &&& forall|i: nat| #[trigger] r.mutable().contains(i)
            ==> self.usable((g, i), Role::Write) || ps.contains((g, i))
    }

    pub proof fn allocation_iff(
        self, other: Batch, keys: Keys, ps: Seq<Pos>, ids: Seq<Block>,
        t: State, u: RequestKVState, g: nat, r: Requirements,
    )
        requires
            self.valid(other),
            Op::Allocate(ps).step(self.pool, self.req, keys,
                Reply::Allocation(Some(ids)), t, u),
        ensures
            (Backing { pool: t, req: u, ..self }).supports(g, r)
                == self.sufficient(g, r, ps),
    {
        let after = Backing { pool: t, req: u, ..self };
        let q = self.req;
        let s = self.pool;
        composition::allocation(s, q, keys, ps, Some(ids), t, u, other);
        super::properties::allocation(s, q.held(), ps.len(), Some(ids), t);
        assert forall|p: Pos, role: Role| #[trigger] after.usable(p, role) ==
            (self.usable(p, role) || (role != Role::Input && ps.contains(p))) by {
            if ps.contains(p) {
                let i = ps.lemma_contains_to_index(p);
                assert(u.slots.dom().contains(ps[i]));
                assert(u.slots[p] == ids[i]);
                assert(t.refs.count(ids[i]) == 1);
            } else if q.slots.dom().contains(p) {
                assert(u.slots.dom().contains(p));
                let b = q.slots[p];
                q.multiplicity(b);
                assert(q.held().count(b) > 0);
                assert(s.refs.count(b) > 0);
                assert(!ids.contains(b));
                ids.to_multiset_ensures();
                assert(t.refs.count(b) == s.refs.count(b));
                assert forall|k: Key| #[trigger] s.cache.contains((k, b))
                    == t.cache.contains((k, b)) by {}
                assert(t.cached(b) == s.cached(b));
            }
        }
        if self.sufficient(g, r, ps) {
            assert forall|role: Role, i: nat|
                    #[trigger] r.positions(role).contains(i)
                implies after.usable((g, i), role) by {
                if role != Role::Input {
                    assert(r.mutable().contains(i));
                }
            }
        } else if after.supports(g, r) {
            assert forall|i: nat| #[trigger] r.inputs.contains(i)
                implies self.usable((g, i), Role::Input) by {
                assert(r.positions(Role::Input).contains(i));
                assert(after.usable((g, i), Role::Input));
            }
            assert forall|i: nat| #[trigger] r.mutable().contains(i)
                implies self.usable((g, i), Role::Write) || ps.contains((g, i)) by {
                let role = if r.writes.contains(i) {
                    Role::Write
                } else {
                    Role::Reserve
                };
                assert(r.positions(role).contains(i));
                assert(after.usable((g, i), role));
            }
        }
    }
}

} // verus!
