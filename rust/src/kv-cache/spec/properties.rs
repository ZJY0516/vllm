// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Characterization and consequences of the ADT, independent of any allocator.

use vstd::prelude::*;

use super::*;

verus! {

pub proof fn initial_exists(n: nat)
    ensures exists|s: State| s.initial(n),
{
    vstd::set_lib::range_set_properties(0nat, n);
    let s = State {
        blocks: Set::range(0nat, n),
        refs: Batch::empty(),
        cache: Set::empty(),
    };
    assert(s.initial(n));
}

pub proof fn initial_valid(s: State, n: nat)
    requires s.initial(n),
    ensures s.valid(), s.available() == s.blocks, s.available().len() == n,
{
    assert(s.available() =~= s.blocks);
}

// Enumerate the available set to construct a witness for each feasible size.
pub proof fn allocation_possible(s: State, n: nat)
    ensures (exists|ids: Seq<Block>| s.choice(n, ids)) == (n <= s.available().len()),
{
    let a = s.available();
    if n <= a.len() {
        a.lemma_to_seq_len();
        a.lemma_to_seq_to_set_id();
        a.lemma_to_seq_no_duplicates();
        let ids = a.to_seq().take(n as int);
        ids.to_set_ensures();
        a.to_seq().to_set_ensures();
        assert(ids.no_duplicates());
        assert forall|b: Block| #[trigger] ids.to_set().contains(b) implies
            a.contains(b) by {
            let i = ids.lemma_contains_to_index(b);
            assert(ids[i] == a.to_seq()[i]);
        }
        assert(s.choice(n, ids));
    } else if exists|ids: Seq<Block>| s.choice(n, ids) {
        let ids = choose|ids: Seq<Block>| s.choice(n, ids);
        ids.unique_seq_to_set();
        vstd::set_lib::lemma_len_subset(ids.to_set(), a);
    }
}

pub open spec fn granted(op: Call, reply: Reply) -> Batch {
    match (op, reply) {
        (Call::Allocate(_), Reply::Allocation(Some(ids))) => ids.to_multiset(),
        (Call::Touch(ids), Reply::Done) => ids,
        _ => Batch::empty(),
    }
}

pub open spec fn spent(op: Call) -> Batch {
    match op {
        Call::Free(ids) => ids,
        _ => Batch::empty(),
    }
}

pub open spec fn reply_law(s: State, op: Call, reply: Reply) -> bool {
    match (op, reply) {
        (Call::Allocate(n), Reply::Allocation(Some(ids))) => {
            &&& ids.len() == n
            &&& ids.no_duplicates()
            &&& forall|b: Block| #[trigger] ids.contains(b) ==>
                s.blocks.contains(b) && s.refs.count(b) == 0
        },
        (Call::Allocate(n), Reply::Allocation(None)) => n > s.available().len(),
        (Call::Lookup(k), Reply::Lookup(found)) => {
            &&& found.is_some() ==> s.cache.contains((k, found.unwrap()))
            &&& forall|b: Block| #[trigger] s.cache.contains((k, b)) ==> found.is_some()
        },
        (Call::Touch(_), Reply::Done) | (Call::Free(_), Reply::Done)
        | (Call::Publish(_, _), Reply::Done) | (Call::Evict(_), Reply::Done) => true,
        _ => false,
    }
}

pub open spec fn link_law(s: State, op: Call, reply: Reply, p: (Key, Block)) -> bool {
    match (op, reply) {
        (Call::Allocate(_), Reply::Allocation(Some(ids))) =>
            s.cache.contains(p) && !ids.contains(p.1),
        (Call::Publish(k, b), _) => s.cache.contains(p) || p == (k, b),
        (Call::Evict(b), _) => s.cache.contains(p) && p.1 != b,
        _ => s.cache.contains(p),
    }
}

pub open spec fn laws(s: State, op: Call, reply: Reply, t: State) -> bool {
    &&& reply_law(s, op, reply)
    &&& t.blocks == s.blocks
    &&& forall|b: Block| #[trigger] t.refs.count(b) + spent(op).count(b)
        == s.refs.count(b) + granted(op, reply).count(b)
    &&& forall|p: (Key, Block)| #[trigger] t.cache.contains(p)
        == link_law(s, op, reply, p)
}

// Necessity and sufficiency, including the frame for every unrelated block and key.
pub proof fn step_iff_laws(s: State, h: Batch, op: Call, r: Reply, t: State)
    ensures s.step(h, op, r, t) == (s.enabled(h, op) && laws(s, op, r, t)),
{
    if s.enabled(h, op) {
        let converse = laws(s, op, r, t);
        match (op, r) {
            (Call::Allocate(n), Reply::Allocation(Some(ids))) => {
                ids.to_set_ensures();
                if s.choice(n, ids) {
                    assert forall|b: Block| #[trigger] ids.contains(b) implies
                        s.blocks.contains(b) && s.refs.count(b) == 0 by {
                        assert(ids.to_set().contains(b));
                        assert(s.available().contains(b));
                    }
                }
                assert(s.choice(n, ids) == reply_law(s, op, r));
                if converse {
                    assert(t.refs =~= s.refs.add(ids.to_multiset()));
                    assert(t.cache =~= s.cache.filter(
                        |p: (Key, Block)| !ids.contains(p.1),
                    ));
                }
            },
            (Call::Allocate(n), Reply::Allocation(None)) => {
                allocation_possible(s, n);
                if converse {
                    assert(t.refs =~= s.refs);
                    assert(t.cache =~= s.cache);
                }
            },
            (Call::Touch(ids), Reply::Done) => {
                if converse {
                    assert(t.refs =~= s.refs.add(ids));
                    assert(t.cache =~= s.cache);
                }
            },
            (Call::Free(ids), Reply::Done) => {
                if converse {
                    assert(t.refs =~= s.refs.sub(ids));
                    assert(t.cache =~= s.cache);
                }
            },
            (Call::Publish(k, b), Reply::Done) => {
                if converse {
                    assert(t.refs =~= s.refs);
                    assert(t.cache =~= s.cache.insert((k, b)));
                }
            },
            (Call::Lookup(k), Reply::Lookup(found)) => {
                if found.is_none() && converse {
                    assert(s.hits(k) =~= Set::empty());
                }
                if s.hits(k).is_empty() {
                    assert forall|b: Block| !#[trigger] s.cache.contains((k, b)) by {
                        assert(!s.hits(k).contains(b));
                    }
                }
                if converse {
                    assert(t.refs =~= s.refs);
                    assert(t.cache =~= s.cache);
                }
            },
            (Call::Evict(b), Reply::Done) => {
                if converse {
                    assert(t.refs =~= s.refs);
                    assert(t.cache =~= s.cache.filter(|p: (Key, Block)| p.1 != b));
                }
            },
            _ => {},
        }
    }
}

pub proof fn total(s: State, h: Batch, op: Call)
    ensures s.enabled(h, op) == (exists|r: Reply, t: State| s.step(h, op, r, t)),
{
    if s.enabled(h, op) {
        let (r, t) = match op {
            Call::Allocate(n) => {
                if exists|ids: Seq<Block>| s.choice(n, ids) {
                    let a = choose|ids: Seq<Block>| s.choice(n, ids);
                    (Reply::Allocation(Some(a)), State {
                        refs: s.refs.add(a.to_multiset()),
                        cache: s.cache.filter(|p: (Key, Block)| !a.contains(p.1)),
                        ..s
                    })
                } else {
                    (Reply::Allocation(None), s)
                }
            },
            Call::Touch(a) => (Reply::Done, State { refs: s.refs.add(a), ..s }),
            Call::Free(a) => (Reply::Done, State { refs: s.refs.sub(a), ..s }),
            Call::Publish(k, b) =>
                (Reply::Done, State { cache: s.cache.insert((k, b)), ..s }),
            Call::Lookup(k) => {
                let hits = s.hits(k);
                let hit = if hits.is_empty() { None } else { Some(hits.choose()) };
                (Reply::Lookup(hit), s)
            },
            Call::Evict(b) => (Reply::Done, State {
                cache: s.cache.filter(|p: (Key, Block)| p.1 != b),
                ..s
            }),
        };
        assert(s.step(h, op, r, t));
    }
}

pub proof fn unique_post(s: State, h: Batch, op: Call, r: Reply, t: State, u: State)
    requires s.step(h, op, r, t), s.step(h, op, r, u),
    ensures t == u,
{
}

pub proof fn preserves_validity(s: State, h: Batch, op: Call, r: Reply, t: State)
    requires s.step(h, op, r, t),
    ensures t.valid(), t.blocks == s.blocks,
{
    step_iff_laws(s, h, op, r, t);
    assert forall|b: Block| #[trigger] t.refs.count(b) > 0 implies
        t.blocks.contains(b) by {
        match (op, r) {
            (Call::Allocate(_), Reply::Allocation(Some(ids))) => {
                broadcast use vstd::seq_lib::to_multiset_contains;
                assert(ids.contains(b) || s.refs.count(b) > 0);
            },
            (Call::Touch(a), _) => {
                if s.refs.count(b) == 0 {
                    assert(a.count(b) > 0);
                    let k = choose|k: Key| s.cache.contains((k, b));
                    assert(s.cache.contains((k, b)));
                }
            },
            _ => {},
        }
    }
    assert forall|p: (Key, Block)| #[trigger] t.cache.contains(p) implies
        t.blocks.contains(p.1) by {
        if let Call::Publish(_, b) = op {
            assert(s.refs.count(b) > 0);
        }
    }
}

// The caller can account for the whole change, leaving any other holders intact.
pub proof fn frame(s: State, h: Batch, others: Batch, op: Call, r: Reply, t: State)
    requires s.step(h, op, r, t), s.refs == h.add(others),
    ensures
        spent(op).subset_of(h),
        t.refs == h.sub(spent(op)).add(granted(op, r)).add(others),
        others.subset_of(t.refs),
{
    step_iff_laws(s, h, op, r, t);
    assert(spent(op).subset_of(h));
    assert(t.refs =~= h.sub(spent(op)).add(granted(op, r)).add(others));
}

pub proof fn allocation(
    s: State, h: Batch, n: nat, result: Option<Seq<Block>>, t: State,
)
    requires s.step(h, Call::Allocate(n), Reply::Allocation(result), t),
    ensures
        result.is_some() == (n <= s.available().len()),
        result.is_none() ==> t == s,
        match result {
            Some(ids) => {
                &&& ids.len() == n
                &&& ids.no_duplicates()
                &&& t.available().len() + n == s.available().len()
                &&& forall|b: Block| #[trigger] ids.contains(b) ==>
                    s.available().contains(b) && t.refs.count(b) == 1 && !t.cached(b)
            },
            None => true,
        },
{
    allocation_possible(s, n);
    if let Some(ids) = result {
        broadcast use vstd::seq_lib::to_multiset_contains;
        assert(s.choice(n, ids));
        assert(exists|a: Seq<Block>| s.choice(n, a));
        ids.to_set_ensures();
        ids.unique_seq_to_set();
        ids.lemma_multiset_has_no_duplicates();
        let used = ids.to_set();
        assert forall|b: Block| #[trigger] ids.contains(b) implies
            s.available().contains(b) && t.refs.count(b) == 1 && !t.cached(b) by {
            assert(used.contains(b));
            assert(s.available().contains(b));
            assert(ids.to_multiset().count(b) == 1);
        }
        assert(t.available().union(used) =~= s.available());
        assert(t.available().disjoint(used));
        vstd::set_lib::lemma_set_disjoint_lens(t.available(), used);
    } else {
        assert(result == None);
        step_iff_laws(s, h, Call::Allocate(n), Reply::Allocation(None), t);
    }
}

pub proof fn publish_visible(
    s: State, h: Batch, k: Key, b: Block, t: State,
    reader: Batch, found: Option<Block>, u: State,
)
    requires
        s.step(h, Call::Publish(k, b), Reply::Done, t),
        t.step(reader, Call::Lookup(k), Reply::Lookup(found), u),
    ensures
        t.hits(k) == s.hits(k).insert(b), u == t,
        found.is_some(), found == Some(b) || s.hits(k).contains(found.unwrap()),
{
    step_iff_laws(t, reader, Call::Lookup(k), Reply::Lookup(found), u);
    assert(t.hits(k) =~= s.hits(k).insert(b));
}

pub ghost struct Event {
    pub held: Batch,
    pub op: Call,
    pub reply: Reply,
    pub post: State,
}

pub open spec fn run(s: State, events: Seq<Event>, end: State) -> bool
    decreases events.len(),
{
    if events.len() == 0 {
        end == s
    } else {
        let e = events[0];
        s.step(e.held, e.op, e.reply, e.post) && run(e.post, events.drop_first(), end)
    }
}

pub open spec fn flow(events: Seq<Event>, b: Block) -> int
    decreases events.len(),
{
    if events.len() == 0 {
        0
    } else {
        let e = events[0];
        granted(e.op, e.reply).count(b) - spent(e.op).count(b)
            + flow(events.drop_first(), b)
    }
}

pub proof fn history(s: State, events: Seq<Event>, end: State)
    requires s.valid(), run(s, events, end),
    ensures
        end.valid(),
        end.blocks == s.blocks,
        forall|b: Block| #[trigger] end.refs.count(b)
            == s.refs.count(b) + flow(events, b),
    decreases events.len(),
{
    if events.len() > 0 {
        let e = events[0];
        preserves_validity(s, e.held, e.op, e.reply, e.post);
        step_iff_laws(s, e.held, e.op, e.reply, e.post);
        history(e.post, events.drop_first(), end);
        assert forall|b: Block| #[trigger] end.refs.count(b)
            == s.refs.count(b) + flow(events, b) by {
            assert(e.post.refs.count(b) + spent(e.op).count(b)
                == s.refs.count(b) + granted(e.op, e.reply).count(b));
        }
    }
}

// The last relevant operation determines a link, independently of intermediate states.
pub open spec fn last_change(events: Seq<Event>, k: Key, b: Block) -> Option<bool>
    decreases events.len(),
{
    if events.len() == 0 {
        None
    } else {
        let later = last_change(events.drop_first(), k, b);
        if later.is_some() {
            later
        } else {
            match (events[0].op, events[0].reply) {
                (Call::Publish(key, id), _) if key == k && id == b => Some(true),
                (Call::Evict(id), _) if id == b => Some(false),
                (Call::Allocate(_), Reply::Allocation(Some(ids))) if ids.contains(b) =>
                    Some(false),
                _ => None,
            }
        }
    }
}

pub proof fn cache_history(s: State, events: Seq<Event>, end: State, k: Key, b: Block)
    requires run(s, events, end),
    ensures end.cache.contains((k, b)) == match last_change(events, k, b) {
        Some(present) => present,
        None => s.cache.contains((k, b)),
    },
    decreases events.len(),
{
    if events.len() > 0 {
        let e = events[0];
        step_iff_laws(s, e.held, e.op, e.reply, e.post);
        cache_history(e.post, events.drop_first(), end, k, b);
        assert(e.post.cache.contains((k, b)) == link_law(s, e.op, e.reply, (k, b)));
    }
}

pub proof fn lookup_after_history(
    s: State, n: nat, events: Seq<Event>, t: State, h: Batch, k: Key,
    found: Option<Block>, u: State,
)
    requires
        s.initial(n),
        run(s, events, t),
        t.step(h, Call::Lookup(k), Reply::Lookup(found), u),
    ensures
        u == t,
        found.is_some() ==> last_change(events, k, found.unwrap()) == Some(true),
        found.is_some() == (exists|b: Block| last_change(events, k, b) == Some(true)),
{
    step_iff_laws(t, h, Call::Lookup(k), Reply::Lookup(found), u);
    if let Some(b) = found {
        cache_history(s, events, t, k, b);
    } else {
        assert forall|b: Block| last_change(events, k, b) != Some(true) by {
            cache_history(s, events, t, k, b);
        }
    }
}

pub proof fn capacity_partition(s: State)
    ensures
        s.free_blocks().disjoint(s.evictable()),
        s.available() == s.free_blocks().union(s.evictable()),
        s.available().len() == s.free_blocks().len() + s.evictable().len(),
{
    assert(s.free_blocks().disjoint(s.evictable()));
    assert(s.available() =~= s.free_blocks().union(s.evictable()));
    vstd::set_lib::lemma_set_disjoint_lens(s.free_blocks(), s.evictable());
}

pub open spec fn reachable(s: State, n: nat) -> bool {
    exists|start: State, events: Seq<Event>| start.initial(n) && run(start, events, s)
}

proof fn prepend(
    s: State, op: Call, r: Reply, t: State, rest: Seq<Event>, end: State,
) -> (events: Seq<Event>)
    requires s.step(s.refs, op, r, t), run(t, rest, end),
    ensures run(s, events, end),
{
    let e = Event { held: s.refs, op, reply: r, post: t };
    let events = seq![e] + rest;
    assert(events.drop_first() =~= rest);
    assert(run(s, events, end));
    events
}

proof fn publish_all(
    s: State, target: State, tail: Seq<Event>, end: State,
) -> (events: Seq<Event>)
    requires
        s.valid(),
        target.valid(),
        run(target, tail, end),
        s.blocks == target.blocks,
        s.refs == target.refs,
        s.cache.subset_of(target.cache),
        forall|b: Block| #[trigger] s.blocks.contains(b) ==> s.refs.count(b) > 0,
    ensures run(s, events, end),
    decreases target.cache.difference(s.cache).len(),
{
    let missing = target.cache.difference(s.cache);
    if missing.len() == 0 {
        assert(missing =~= Set::empty());
        assert forall|p: (Key, Block)| #[trigger] target.cache.contains(p) implies
            s.cache.contains(p) by {
            assert(!missing.contains(p));
        }
        assert(s.cache =~= target.cache);
        tail
    } else {
        let p = missing.choose();
        assert(missing.contains(p));
        assert(target.cache.contains(p));
        let t = State { cache: s.cache.insert(p), ..s };
        let op = Call::Publish(p.0, p.1);
        assert(s.step(s.refs, op, Reply::Done, t));
        preserves_validity(s, s.refs, op, Reply::Done, t);
        assert(target.cache.difference(t.cache) =~= missing.remove(p));
        let rest = publish_all(t, target, tail, end);
        prepend(s, op, Reply::Done, t, rest, end)
    }
}

// One caller can build any valid state using only the ADT operations.
pub proof fn reachable_iff_valid(end: State, n: nat)
    ensures reachable(end, n) == (end.valid() && end.blocks.len() == n),
{
    if reachable(end, n) {
        let (s, events) = choose|s: State, events: Seq<Event>|
            s.initial(n) && run(s, events, end);
        initial_valid(s, n);
        history(s, events, end);
    } else if end.valid() && end.blocks.len() == n {
        let s = State { blocks: end.blocks, refs: Batch::empty(), cache: Set::empty() };
        initial_valid(s, n);
        let ids = s.blocks.to_seq();
        s.blocks.lemma_to_seq_len();
        s.blocks.lemma_to_seq_no_duplicates();
        s.blocks.lemma_to_seq_to_set_id();
        ids.to_set_ensures();
        broadcast use vstd::seq_lib::to_multiset_contains;
        let all = ids.to_multiset();
        let a = State { refs: all, ..s };
        assert(s.refs.add(all) =~= all);
        assert(s.cache.filter(|p: (Key, Block)| !ids.contains(p.1)) =~= s.cache);
        let r = Reply::Allocation(Some(ids));
        assert(s.step(s.refs, Call::Allocate(n), r, a));
        preserves_validity(s, s.refs, Call::Allocate(n), r, a);
        assert forall|b: Block| #[trigger] a.blocks.contains(b) implies
            a.refs.count(b) > 0 by {
            assert(ids.to_set().contains(b));
            assert(ids.contains(b));
        }
        let t = State { refs: all.add(end.refs), ..a };
        assert(a.step(all, Call::Touch(end.refs), Reply::Done, t));
        preserves_validity(a, all, Call::Touch(end.refs), Reply::Done, t);
        let u = State { cache: end.cache, ..t };
        assert(u.valid());
        assert(u.refs.sub(all) =~= end.refs);
        assert(u.step(u.refs, Call::Free(all), Reply::Done, end));
        let tail = prepend(u, Call::Free(all), Reply::Done, end, Seq::empty(), end);
        let pubs = publish_all(t, u, tail, end);
        let after = prepend(a, Call::Touch(end.refs), Reply::Done, t, pubs, end);
        let events = prepend(s, Call::Allocate(n), r, a, after, end);
        assert(s.initial(n) && run(s, events, end));
    }
}

} // verus!
