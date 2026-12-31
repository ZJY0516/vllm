// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Resource principles and the interface that interprets calls as resource requests.

use vstd::prelude::*;

use super::properties::{self, Event};
use super::{Batch, Block, Call, Key, Reply, State};

verus! {

pub ghost struct Request {
    pub demand: nat,
    pub refused: bool,
    pub fresh: Batch,
    pub shared: Batch,
    pub returned: Batch,
    pub publish: Set<(Key, Block)>,
    pub retire: Set<Block>,
    pub read: Option<(Key, Set<Block>)>,
}

// The interface sees neither the pool nor the successor state.
pub open spec fn decode(op: Call, r: Reply) -> Option<Request> {
    let empty = Request {
        demand: 0,
        refused: false,
        fresh: Batch::empty(),
        shared: Batch::empty(),
        returned: Batch::empty(),
        publish: Set::empty(),
        retire: Set::empty(),
        read: None,
    };
    match (op, r) {
        (Call::Allocate(n), Reply::Allocation(Some(ids))) =>
            Some(Request { demand: n, fresh: ids.to_multiset(), ..empty }),
        (Call::Allocate(n), Reply::Allocation(None)) =>
            Some(Request { demand: n, refused: true, ..empty }),
        (Call::Touch(d), Reply::Done) => Some(Request { shared: d, ..empty }),
        (Call::Free(d), Reply::Done) => Some(Request { returned: d, ..empty }),
        (Call::Publish(k, b), Reply::Done) =>
            Some(Request { publish: set![(k, b)], ..empty }),
        (Call::Evict(b), Reply::Done) => Some(Request { retire: set![b], ..empty }),
        (Call::Lookup(k), Reply::Hits(bs)) =>
            Some(Request { read: Some((k, bs)), ..empty }),
        _ => None,
    }
}

pub ghost enum Principle {
    Authority,
    Pool,
    Accounting,
    Exclusivity,
    Service,
    Visibility,
    Inertia,
    Snapshot,
}

pub open spec fn sound(s: State, k: Key, bs: Set<Block>) -> bool {
    forall|b: Block| #[trigger] bs.contains(b) ==> s.cache.contains((k, b))
}

// A complete observation is the greatest sound answer under inclusion.
pub open spec fn snapshot(s: State, k: Key, bs: Set<Block>) -> bool {
    &&& sound(s, k, bs)
    &&& forall|other: Set<Block>| #[trigger] sound(s, k, other) ==> other.subset_of(bs)
}

pub open spec fn exclusive(s: State, d: Batch) -> bool {
    forall|b: Block| #[trigger] d.count(b) > 0
        ==> s.blocks.contains(b) && s.refs.count(b) + d.count(b) == 1
}

pub open spec fn feasible(s: State, n: nat) -> bool {
    exists|d: Batch| #[trigger] d.len() == n && exclusive(s, d)
}

impl Request {
    pub open spec fn resets(self, b: Block) -> bool {
        self.retire.contains(b) || self.fresh.count(b) > 0
    }

    pub open spec fn holds(self, a: Principle, s: State, h: Batch, t: State) -> bool {
        match a {
            Principle::Authority => {
                &&& s.valid()
                &&& h.subset_of(s.refs)
                &&& self.returned.subset_of(h)
                &&& self.retire.subset_of(s.blocks)
                &&& forall|p: (Key, Block)| #[trigger] self.publish.contains(p)
                    ==> h.count(p.1) > 0
                &&& forall|b: Block| #[trigger] self.shared.count(b) > 0
                    ==> s.refs.count(b) > 0 || s.cached(b)
            },
            Principle::Pool => t.blocks == s.blocks,
            Principle::Accounting => forall|b: Block|
                #[trigger] t.refs.count(b) + self.returned.count(b)
                    == s.refs.count(b) + self.shared.count(b) + self.fresh.count(b),
            Principle::Exclusivity => exclusive(s, self.fresh),
            Principle::Service => if self.refused {
                !feasible(s, self.demand)
            } else {
                self.fresh.len() == self.demand
            },
            Principle::Visibility => {
                &&& self.publish.subset_of(t.cache)
                &&& forall|p: (Key, Block)| #[trigger] t.cache.contains(p)
                    ==> !self.resets(p.1)
            },
            Principle::Inertia => forall|p: (Key, Block)|
                #[trigger] t.cache.contains(p) != s.cache.contains(p)
                    ==> self.resets(p.1) || self.publish.contains(p),
            Principle::Snapshot => match self.read {
                Some((k, bs)) => snapshot(s, k, bs),
                None => true,
            },
        }
    }

    pub open spec fn conforms(self, s: State, h: Batch, t: State) -> bool {
        forall|a: Principle| self.holds(a, s, h, t)
    }
}

pub open spec fn accepts(s: State, h: Batch, op: Call, r: Reply, t: State) -> bool {
    match decode(op, r) {
        Some(x) => x.conforms(s, h, t),
        None => false,
    }
}

pub proof fn snapshot_iff(s: State, k: Key, bs: Set<Block>)
    ensures snapshot(s, k, bs) == (forall|b: Block| #[trigger] bs.contains(b)
        == s.cache.contains((k, b))),
{
    if snapshot(s, k, bs) {
        assert forall|b: Block| #[trigger] bs.contains(b)
            == s.cache.contains((k, b)) by {
            if s.cache.contains((k, b)) {
                assert(sound(s, k, set![b]));
                assert(set![b].subset_of(bs));
            }
        }
    }
}

pub proof fn feasible_iff_capacity(s: State, n: nat)
    ensures feasible(s, n) == (n <= s.available().len()),
{
    broadcast use vstd::seq_lib::to_multiset_contains;
    broadcast use vstd::seq_lib::to_multiset_len;
    if feasible(s, n) {
        let d = choose|d: Batch| #[trigger] d.len() == n && exclusive(s, d);
        let blocks = d.dom();
        d.dom_ensures();
        let ids = blocks.to_seq();
        blocks.lemma_to_seq_len();
        blocks.lemma_to_seq_to_set_id();
        blocks.lemma_to_seq_no_duplicates();
        ids.to_set_ensures();
        ids.lemma_multiset_has_no_duplicates();
        assert forall|b: Block| #[trigger] ids.to_multiset().count(b)
            == d.count(b) by {
            assert(ids.contains(b) == blocks.contains(b));
        }
        assert(ids.to_multiset() =~= d);
        assert(blocks.subset_of(s.available()));
        vstd::set_lib::lemma_len_subset(blocks, s.available());
    } else if n <= s.available().len() {
        properties::allocation_possible(s, n);
        let ids = choose|ids: Seq<Block>| s.choice(n, ids);
        ids.lemma_multiset_has_no_duplicates();
        ids.to_set_ensures();
        assert forall|b: Block| #[trigger] ids.to_multiset().count(b) > 0 implies
            s.blocks.contains(b)
                && s.refs.count(b) + ids.to_multiset().count(b) == 1 by {
            assert(ids.to_set().contains(b));
            assert(s.available().contains(b));
        }
        assert(exclusive(s, ids.to_multiset()));
        assert(ids.to_multiset().len() == n);
    }
}

proof fn fresh_iff(s: State, n: nat, ids: Seq<Block>, h: Batch, t: State, x: Request)
    requires decode(Call::Allocate(n), Reply::Allocation(Some(ids))) == Some(x),
    ensures
        (x.holds(Principle::Exclusivity, s, h, t)
            && x.holds(Principle::Service, s, h, t))
            == properties::reply_law(
                s, Call::Allocate(n), Reply::Allocation(Some(ids)),
            ),
{
    broadcast use vstd::seq_lib::to_multiset_contains;
    broadcast use vstd::seq_lib::to_multiset_len;
    if ids.no_duplicates() {
        ids.lemma_multiset_has_no_duplicates();
    }
    if x.holds(Principle::Exclusivity, s, h, t) {
        assert forall|b: Block| #[trigger] ids.to_multiset().contains(b) implies
            ids.to_multiset().count(b) == 1 by {
            assert(x.fresh.count(b) > 0);
        }
        ids.lemma_multiset_has_no_duplicates_conv();
        assert forall|b: Block| #[trigger] ids.contains(b) implies
            s.blocks.contains(b) && s.refs.count(b) == 0 by {
            assert(x.fresh.count(b) > 0);
        }
    }
}

proof fn interface_iff(s: State, h: Batch, op: Call, r: Reply, t: State, x: Request)
    requires decode(op, r) == Some(x),
    ensures
        x.holds(Principle::Authority, s, h, t) == s.enabled(h, op),
        (x.holds(Principle::Exclusivity, s, h, t)
            && x.holds(Principle::Service, s, h, t)
            && x.holds(Principle::Snapshot, s, h, t))
            == properties::reply_law(s, op, r),
        x.holds(Principle::Accounting, s, h, t) == (forall|b: Block|
            #[trigger] t.refs.count(b) + properties::spent(op).count(b)
                == s.refs.count(b) + properties::granted(op, r).count(b)),
{
    match (op, r) {
        (Call::Allocate(n), Reply::Allocation(Some(ids))) =>
            fresh_iff(s, n, ids, h, t, x),
        (Call::Allocate(n), Reply::Allocation(None)) => feasible_iff_capacity(s, n),
        (Call::Lookup(k), Reply::Hits(bs)) => snapshot_iff(s, k, bs),
        (Call::Publish(k, b), _) => assert(x.publish.contains((k, b))),
        (Call::Evict(b), _) => assert(x.retire.contains(b)),
        _ => {},
    }
    if s.enabled(h, op) {
        assert forall|b: Block| #[trigger] x.shared.count(b) > 0 implies
            s.refs.count(b) > 0 || s.cached(b) by {}
    }
}

proof fn index_iff(s: State, h: Batch, op: Call, r: Reply, t: State, x: Request)
    requires decode(op, r) == Some(x),
    ensures
        (x.holds(Principle::Visibility, s, h, t)
            && x.holds(Principle::Inertia, s, h, t))
            == (forall|p: (Key, Block)| #[trigger] t.cache.contains(p)
                == properties::link_law(s, op, r, p)),
{
    broadcast use vstd::seq_lib::to_multiset_contains;
    assert forall|p: (Key, Block)| #[trigger] properties::link_law(s, op, r, p)
        == (x.publish.contains(p) || (s.cache.contains(p) && !x.resets(p.1))) by {
        if let Reply::Allocation(Some(ids)) = r {
            assert(ids.contains(p.1) == (ids.to_multiset().count(p.1) > 0));
        }
    }
    assert forall|p: (Key, Block)| #[trigger] x.publish.contains(p) implies
        !x.resets(p.1) by {}
}

pub proof fn step_iff_axioms(s: State, h: Batch, op: Call, r: Reply, t: State)
    ensures s.step(h, op, r, t) == accepts(s, h, op, r, t),
{
    properties::step_iff_laws(s, h, op, r, t);
    if let Some(x) = decode(op, r) {
        interface_iff(s, h, op, r, t, x);
        index_iff(s, h, op, r, t, x);
        if s.step(h, op, r, t) {
            assert forall|a: Principle| x.holds(a, s, h, t) by {}
        }
        if x.conforms(s, h, t) {
            assert(x.holds(Principle::Pool, s, h, t));
        }
    } else {
        assert(!properties::reply_law(s, op, r));
    }
}

pub open spec fn empty_pool(s: State, n: nat) -> bool {
    &&& s.blocks.len() == n
    &&& s.refs.len() == 0
    &&& forall|k: Key| snapshot(s, k, Set::empty())
}

pub proof fn initial_iff(s: State, n: nat)
    ensures empty_pool(s, n) == s.initial(n),
{
    if empty_pool(s, n) {
        assert(s.refs =~= Batch::empty());
        assert forall|p: (Key, Block)| !#[trigger] s.cache.contains(p) by {
            snapshot_iff(s, p.0, Set::empty());
            assert(snapshot(s, p.0, Set::empty()));
            assert(!Set::<Block>::empty().contains(p.1));
        }
        assert(s.cache =~= Set::empty());
    }
}

pub open spec fn accepts_history(s: State, events: Seq<Event>, end: State) -> bool
    decreases events.len(),
{
    if events.len() == 0 {
        s == end
    } else {
        let e = events[0];
        accepts(s, e.held, e.op, e.reply, e.post)
            && accepts_history(e.post, events.drop_first(), end)
    }
}

pub proof fn history_iff(s: State, n: nat, events: Seq<Event>, end: State)
    ensures
        accepts_history(s, events, end) == properties::run(s, events, end),
        (empty_pool(s, n) && accepts_history(s, events, end))
            == (s.initial(n) && properties::run(s, events, end)),
    decreases events.len(),
{
    initial_iff(s, n);
    if events.len() > 0 {
        let e = events[0];
        step_iff_axioms(s, e.held, e.op, e.reply, e.post);
        history_iff(e.post, n, events.drop_first(), end);
    }
}

// Each witness violates just the selected principle at a reachable state.
pub proof fn independent(omitted: Principle)
    ensures exists|s: State, h: Batch, op: Call, r: Reply, t: State, x: Request|
        {
            &&& properties::reachable(s, 1)
            &&& t.valid()
            &&& decode(op, r) == Some(x)
            &&& forall|a: Principle| x.holds(a, s, h, t) == (a != omitted)
            &&& !s.step(h, op, r, t)
        },
{
    let b = 0nat;
    let k = Key(0);
    let none = Batch::empty();
    let one = Batch::singleton(b);
    let idle = State { blocks: set![b], refs: none, cache: Set::empty() };
    let live = State { refs: one, ..idle };
    let cached = State { cache: set![(k, b)], ..live };
    let ids = Seq::empty().push(b);
    Seq::<Block>::empty().to_multiset_ensures();
    assert(Seq::<Block>::empty().to_multiset() =~= none);
    assert(ids.to_multiset() =~= one);
    let (s, h, op, r, t) = match omitted {
        Principle::Authority => (live, none, Call::Free(one), Reply::Done, idle),
        Principle::Pool => (idle, none, Call::Evict(b), Reply::Done,
            State { blocks: set![b, 1nat], ..idle }),
        Principle::Accounting => (live, one, Call::Free(one), Reply::Done, live),
        Principle::Exclusivity => (live, one, Call::Allocate(1),
            Reply::Allocation(Some(ids)), State { refs: one.add(one), ..live }),
        Principle::Service =>
            (idle, none, Call::Allocate(1), Reply::Allocation(None), idle),
        Principle::Visibility => (live, one, Call::Publish(k, b), Reply::Done, live),
        Principle::Inertia => (cached, one, Call::Free(one), Reply::Done, idle),
        Principle::Snapshot => (cached, one, Call::Lookup(k),
            Reply::Hits(Set::empty()), cached),
    };
    assert(s.valid() && t.valid());
    assert(s.blocks.len() == 1);
    properties::reachable_iff_valid(s, 1);
    assert(decode(op, r).is_some());
    let x = decode(op, r).unwrap();
    assert(idle.available() =~= idle.blocks);
    feasible_iff_capacity(idle, 1);
    snapshot_iff(cached, k, Set::empty());
    assert(x.publish.contains((k, b)) == (omitted == Principle::Visibility));
    assert(!x.resets(b) ==
        (omitted != Principle::Pool && omitted != Principle::Exclusivity));
    assert(t.cache.contains((k, b)) == (omitted == Principle::Snapshot));
    assert(s.cache.contains((k, b)) ==
        (omitted == Principle::Snapshot || omitted == Principle::Inertia));
    assert forall|a: Principle| x.holds(a, s, h, t) == (a != omitted) by {}
    step_iff_axioms(s, h, op, r, t);
    assert(!x.holds(omitted, s, h, t));
    assert(!s.step(h, op, r, t));
}

} // verus!
