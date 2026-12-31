// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Abstraction of the pool, including all aliases and reference multiplicities.

use vstd::prelude::*;

use crate::adt::manager::{Context, Event, KVCacheManager as Model};
use crate::adt::session::{Command, Outcome};
use crate::adt::{Batch, Block, Key, State};
use crate::{BlockId, KVCacheManager, RequestKVState};

verus! {

pub type Digest = (usize, Seq<u8>);

pub closed spec fn encode(bytes: Seq<u8>) -> nat
    decreases bytes.len(),
{
    if bytes.len() == 0 { 0 } else {
        257 * encode(bytes.drop_last()) + bytes.last() as nat + 1
    }
}

// Injective even for unequal lengths, leading zero bytes and distinct groups.
pub open spec fn key(k: Digest) -> Key {
    Key(0x10000000000000000nat * encode(k.1) + k.0 as nat)
}

proof fn injective(a: Seq<u8>, b: Seq<u8>)
    requires encode(a) == encode(b),
    ensures a == b,
    decreases a.len(),
{
    if a.len() > 0 && b.len() > 0 {
        injective(a.drop_last(), b.drop_last());
        assert(a =~= a.drop_last().push(a.last()));
        assert(b =~= b.drop_last().push(b.last()));
    }
}

pub proof fn distinct(a: Digest, b: Digest)
    requires key(a) == key(b),
    ensures a == b,
{
    injective(a.1, b.1);
}

pub open spec fn id(b: Block) -> BlockId { BlockId(b as u32) }

pub open spec fn hit(r: Option<BlockId>) -> Option<Block> {
    match r { Some(x) => Some(x.0 as nat), None => None }
}

pub open spec fn blocks(ids: Seq<BlockId>) -> Seq<Block> {
    ids.map_values(|x: BlockId| x.0 as nat)
}

pub proof fn counts(ids: Seq<BlockId>)
    ensures
        forall|x: BlockId| #[trigger] ids.to_multiset().count(x)
            == blocks(ids).to_multiset().count(x.0 as nat),
        forall|b: Block| #[trigger] blocks(ids).to_multiset().count(b) > 0
            ==> b <= u32::MAX,
    decreases ids.len(),
{
    if ids.len() == 0 {
        assert(blocks(ids) =~= Seq::empty());
        ids.to_multiset_ensures();
        blocks(ids).to_multiset_ensures();
    } else {
        let a = ids.drop_last();
        counts(a);
        assert(ids =~= a.push(ids.last()));
        assert(blocks(ids) =~= blocks(a).push(ids.last().0 as nat));
        broadcast use vstd::seq_lib::to_multiset_build;
    }
}

impl KVCacheManager {
    pub open spec fn state(&self) -> State {
        let bs = Set::range(0nat, self.pool().size());
        let links = self.cache().links();
        State {
            blocks: bs,
            refs: Batch::from_map(Map::new(bs, |b: Block| self.pool().refs(id(b)))),
            cache: links.dom().map_flatten_by(
                |x: BlockId| links[x].deep_view().to_set().map(
                    |k: Digest| (key(k), x.0 as nat)),
                |p: (Key, Block)| id(p.1),
            ),
        }
    }

    pub proof fn index(&self, k: Key, b: Block)
        requires self.consistent(),
        ensures self.state().cache.contains((k, b)) ==
            (b <= u32::MAX && exists|d: Digest| key(d) == k
                && #[trigger] self.cache().hits(d).contains(id(b))),
    {
        broadcast use Set::lemma_map_flatten_by_contains;
        let x = id(b);
        let keys = self.cache().links()[x].deep_view();
        keys.to_set_ensures();
        if self.state().cache.contains((k, b)) {
            let d = choose|d: Digest| keys.to_set().contains(d)
                && (key(d), x.0 as nat) == (k, b);
            self.cache().hit_iff_linked(d, x);
        } else if b <= u32::MAX && (exists|d: Digest| key(d) == k
            && #[trigger] self.cache().hits(d).contains(x)) {
            let d = choose|d: Digest| key(d) == k
                    && self.cache().hits(d).contains(x);
            self.cache().hit_iff_linked(d, x);
            assert(keys.to_set().contains(d));
            assert(keys.to_set().map(|v: Digest| (key(v), x.0 as nat)).contains((k,b)));
        }
    }

    pub proof fn replica(&self, d: Digest, b: Block)
        requires self.consistent(),
        ensures self.state().cache.contains((key(d), b)) ==
            (b <= u32::MAX && self.cache().hits(d).contains(id(b))),
    {
        self.index(key(d), b);
        if self.state().cache.contains((key(d), b)) {
            let a = choose|a: Digest| key(a) == key(d)
                && self.cache().hits(a).contains(id(b));
            distinct(a, d);
        }
    }

    pub proof fn facts(&self)
        requires self.consistent(),
        ensures
            self.state().valid(),
            forall|b: Block| #[trigger] self.state().blocks.contains(b)
                == (b < self.pool().size()),
            forall|x: BlockId| self.state().refs.count(x.0 as nat)
                == #[trigger] self.pool().refs(x),
            forall|x: BlockId| self.state().cached(x.0 as nat)
                == #[trigger] self.cache().cached(x),
    {
        let s = self.state();
        vstd::set_lib::range_set_properties(0nat, self.pool().size());
        assert forall|p: (Key, Block)| #[trigger] s.cache.contains(p)
            implies s.blocks.contains(p.1) by {
            self.index(p.0, p.1);
            let d = choose|d: Digest| key(d) == p.0
                && self.cache().hits(d).contains(id(p.1));
            self.hit_is_reusable(d, id(p.1));
        }
        assert forall|x: BlockId| #[trigger] self.pool().refs(x)
            == s.refs.count(x.0 as nat) by {
            if self.pool().refs(x) > 0 { self.pool().live_is_valid(x); }
            assert(s.blocks.contains(x.0 as nat) == self.pool().valid(x));
        }
        assert forall|x: BlockId| #[trigger] self.cache().cached(x)
            == s.cached(x.0 as nat) by {
            let b = x.0 as nat;
            if self.cache().cached(x) {
                self.cache().nonempty(x);
                let ks = self.cache().links()[x].deep_view();
                assert(ks.contains(ks[0]));
                self.cache().hit_iff_linked(ks[0], x);
                self.index(key(ks[0]), b);
                assert(s.cache.contains((key(ks[0]), b)));
            } else if s.cached(b) {
                let k = choose|k: Key| s.cache.contains((k, b));
                self.index(k, b);
                let d = choose|d: Digest| key(d) == k
                    && self.cache().hits(d).contains(x);
                self.cache().hit_iff_linked(d, x);
            }
        }
    }
}

// This sequence is a proof context. Rust borrows only the selected request.
pub type Requests = Seq<RequestKVState>;

impl KVCacheManager {
    pub open spec fn model(&self, qs: Requests) -> Model {
        Model {
            pool: self.state(),
            sessions: qs.map_values(|q: RequestKVState| q.session()),
        }
    }

    pub open spec fn represents(
        &self, qs: Requests, ctx: Context, outside: Batch,
    ) -> bool {
        &&& self.consistent()
        &&& self.model(qs).valid(ctx, outside)
        &&& forall|i: int| 0 <= i < qs.len() ==>
            (#[trigger] qs[i]).valid(self) && qs[i].config() == ctx[i]
    }

    pub proof fn start(&self, qs: Requests, ctx: Context, prefixes: Seq<Seq<nat>>)
        requires
            self.consistent(), qs.len() == ctx.len() == prefixes.len(),
            forall|i: int| 0 <= i < qs.len() ==> {
                &&& (#[trigger] qs[i]).valid(self)
                &&& qs[i].config() == ctx[i]
                &&& qs[i].session()
                    == crate::adt::session::Session::open_at(ctx[i], prefixes[i])
            },
        ensures
            self.model(qs) == Model::open(self.state(), ctx, prefixes),
            self.represents(qs, ctx, self.state().refs),
            self.state().cache.is_empty() ==> self.model(qs).coherent(ctx),
    {
        self.facts();
        assert forall|i: int| 0 <= i < ctx.len() implies
            #[trigger] ctx[i].valid() && prefixes[i].len() == ctx[i].policies.len() by {
            assert(qs[i].valid(self));
        }
        Model::start(self.state(), ctx, prefixes);
        assert(self.model(qs).sessions
            =~= Model::open(self.state(), ctx, prefixes).sessions);
    }

    // Apply the local postcondition proved by each executable method.
    pub proof fn lift(
        &self, qs: Requests, ctx: Context, outside: Batch, i: int,
        cmd: Command, result: Outcome, after: &Self, u: &RequestKVState,
    ) -> (e: Event)
        requires
            self.represents(qs, ctx, outside), 0 <= i < qs.len(),
            after.instance_id() == self.instance_id(),
            u.config() == qs[i].config(), u.valid(after),
            qs[i].session().step(qs[i].config(), self.state(), cmd, result,
                after.state(), u.session()),
        ensures
            e.index == i, e.cmd == cmd, e.result == result,
            e.after == after.model(qs.update(i, *u)),
            self.model(qs).step(ctx, e), self.model(qs).contract(ctx, outside, e),
            after.represents(qs.update(i, *u), ctx, outside),
            self.model(qs).coherent(ctx) ==> e.after.coherent(ctx),
    {
        let m = self.model(qs);
        let next = qs.update(i, *u);
        let post = after.model(next);
        let e = Event { index: i, cmd, result, after: post };
        assert(qs[i].valid(self));
        assert(post.sessions =~= m.sessions.update(i, u.session()));
        m.step_iff(ctx, outside, e);
        assert forall|j: int| 0 <= j < qs.len() implies
            (#[trigger] next[j]).valid(after) && next[j].config() == ctx[j] by {
            if j != i { qs[j].same_pool(self, after); }
            post.local(ctx, outside, j);
            assert(next[j].session().req.held().subset_of(after.state().refs));
        }
        if m.coherent(ctx) {
            let keys = crate::adt::manager::key_map(ctx);
            assert forall|b: Block| post.pool.blocks.contains(b) implies
                exists|k: Key| #[trigger] post.world().agrees(keys, b, k) by {
                let k = choose|k: Key| m.world().agrees(keys, b, k);
                m.key_step(ctx, outside, e, b, k);
            }
        }
        e
    }
}

impl KVCacheManager {
    pub proof fn capacity(&self)
        requires self.consistent(),
        ensures self.available() == self.state().available().len(),
            self.state().blocks.len() == self.pool().size(),
            (self.pool().stack() + self.cache().queue()).no_duplicates(),
            forall|x: BlockId| #![auto]
                (self.pool().stack() + self.cache().queue()).contains(x)
                == (self.pool().valid(x) && self.pool().refs(x) == 0),
    {
        self.facts();
        vstd::set_lib::range_set_properties(0nat, self.pool().size());
        let ids = self.pool().stack() + self.cache().queue();
        broadcast use vstd::seq_lib::lemma_seq_concat_contains_all_elements;
        self.pool().unique_stack();
        self.cache().unique_queue();
        assert forall|i: int, j: int| 0 <= i < j < ids.len() implies
            ids[i] != ids[j] by {
            let n = self.pool().stack().len();
            if j < n {
                assert(self.pool().stack()[i] != self.pool().stack()[j]);
            } else if i >= n {
                assert(self.cache().queue()[i-n] != self.cache().queue()[j-n]);
            } else {
                assert(self.pool().stack().contains(ids[i]));
                assert(self.cache().queue().contains(ids[j]));
            }
        }
        assert(ids.no_duplicates());
        ids.lemma_no_duplicates_injective(|x: BlockId| x.0 as nat);
        blocks(ids).unique_seq_to_set();
        blocks(ids).to_set_ensures();
        assert forall|b: Block| blocks(ids).to_set().contains(b) ==
            #[trigger] self.state().available().contains(b) by {
            if blocks(ids).contains(b) {
                let i = blocks(ids).lemma_contains_to_index(b);
                assert(ids.contains(ids[i]));
                assert(self.pool().refs(ids[i]) == 0);
            } else if self.state().available().contains(b) {
                assert(self.pool().refs(id(b)) == 0);
                assert(ids.contains(id(b)));
                let i = ids.lemma_contains_to_index(id(b));
                assert(blocks(ids)[i] == b);
            }
        }
        assert(blocks(ids).to_set() =~= self.state().available());
    }

    pub proof fn delta(&self, t: &Self, xs: Seq<BlockId>)
        requires
            self.consistent(), t.consistent(), self.pool().size() == t.pool().size(),
            t.pool().gained(&self.pool(), xs),
        ensures
            t.state().refs == self.state().refs.add(blocks(xs).to_multiset()),
            self.state().refs == t.state().refs.sub(blocks(xs).to_multiset()),
    {
        self.facts();
        t.facts();
        counts(xs);
        let r = blocks(xs).to_multiset();
        assert forall|b: Block| #[trigger] t.state().refs.count(b)
            == self.state().refs.count(b) + r.count(b) by {
            if b <= u32::MAX {
                assert(t.pool().refs(id(b)) ==
                    self.pool().refs(id(b)) + xs.to_multiset().count(id(b)));
            }
        }
        assert(t.state().refs =~= self.state().refs.add(r));
        assert(self.state().refs =~= t.state().refs.sub(r));
    }

    pub proof fn invalidate(&self, t: &Self, xs: Seq<BlockId>)
        requires
            self.consistent(), t.consistent(),
            forall|x: BlockId| xs.contains(x) ==> !t.cache().cached(x),
            forall|x: BlockId| !xs.contains(x) ==> {
                &&& self.cache().cached(x) == t.cache().cached(x)
                &&& self.cache().cached(x) ==>
                    self.cache().links()[x] == t.cache().links()[x]
            },
        ensures t.state().cache ==
            self.state().cache.filter(|p: (Key, Block)| !blocks(xs).contains(p.1)),
    {
        assert forall|p: (Key, Block)| #[trigger] t.state().cache.contains(p) ==
            (self.state().cache.contains(p) && !blocks(xs).contains(p.1)) by {
            let x = id(p.1);
            t.index(p.0, p.1);
            self.index(p.0, p.1);
            if p.1 <= u32::MAX {
                if xs.contains(x) {
                    let i = xs.lemma_contains_to_index(x);
                    assert(blocks(xs)[i] == p.1);
                    assert(blocks(xs).contains(p.1));
                }
                if blocks(xs).contains(p.1) {
                    let i = blocks(xs).lemma_contains_to_index(p.1);
                    assert(xs[i] == x);
                    assert(xs.contains(x));
                }
                assert forall|d: Digest| #[trigger] t.cache().hits(d).contains(x)
                    == (self.cache().hits(d).contains(x) && !xs.contains(x)) by {
                    t.cache().hit_iff_linked(d, x);
                    self.cache().hit_iff_linked(d, x);
                }
            }
        }
        assert(t.state().cache =~=
            self.state().cache.filter(|p: (Key, Block)| !blocks(xs).contains(p.1)));
    }

    pub proof fn allocation_step(&self, t: &Self, n: usize, ids: Vec<BlockId>)
        requires
            self.consistent(), t.consistent(), self.pool().size() == t.pool().size(),
            t.allocation(self, n, Some(ids)),
        ensures
            self.state().choice(n as nat, blocks(ids@)),
            t.state() == (State {
                refs: self.state().refs.add(blocks(ids@).to_multiset()),
                cache: self.state().cache.filter(
                    |p: (Key, Block)| !blocks(ids@).contains(p.1)),
                ..self.state()
            }),
    {
        ids@.lemma_no_duplicates_injective(|x: BlockId| x.0 as nat);
        ids@.lemma_multiset_has_no_duplicates();
        broadcast use vstd::seq_lib::to_multiset_contains;
        assert(t.pool().gained(&self.pool(), ids@));
        self.delta(t, ids@);
        self.invalidate(t, ids@);
        self.facts();
        blocks(ids@).to_set_ensures();
        assert forall|b: Block| blocks(ids@).to_set().contains(b)
            implies self.state().available().contains(b) by {
            let i = blocks(ids@).lemma_contains_to_index(b);
            assert(ids@.contains(ids@[i]));
            assert(self.pool().refs(ids@[i]) == 0);
        }
    }

    pub proof fn published(&self, t: &Self, d: Digest, x: BlockId)
        requires
            self.consistent(), t.consistent(), self.pool() == t.pool(),
            forall|k: Digest| #[trigger] t.cache().hits(k) == if k == d {
                self.cache().hits(k).insert(x)
            } else { self.cache().hits(k) },
        ensures t.state() == (State {
            cache: self.state().cache.insert((key(d), x.0 as nat)), ..self.state()
        }),
    {
        assert forall|p: (Key, Block)| #[trigger] t.state().cache.contains(p) ==
            (self.state().cache.contains(p) || p == (key(d), x.0 as nat)) by {
            self.index(p.0, p.1);
            t.index(p.0, p.1);
            assert(t.cache().hits(d).contains(x));
            if t.state().cache.contains(p) {
                let k = choose|k: Digest| key(k) == p.0
                    && t.cache().hits(k).contains(id(p.1));
                if k != d { assert(self.cache().hits(k).contains(id(p.1))); }
            }
            if self.state().cache.contains(p) {
                let k = choose|k: Digest| key(k) == p.0
                    && self.cache().hits(k).contains(id(p.1));
                assert(t.cache().hits(k).contains(id(p.1)));
            }
        }
        assert(t.state().cache =~= self.state().cache.insert((key(d), x.0 as nat)));
    }
}

impl KVCacheManager {
    // Connect the existing touch/free batch contracts to the two task boundaries.
    pub proof fn task_acquired(
        &self, after: &Self, ids: Seq<BlockId>, m: Model, ctx: Context,
        i: int, outside: Batch, uses: Set<Block>,
    )
        requires
            self.consistent(), after.consistent(),
            self.pool().size() == after.pool().size(),
            after.cache().links() == self.cache().links(),
            after.pool().gained(&self.pool(), ids),
            m.pool == self.state(), m.valid(ctx, outside), 0 <= i < ctx.len(),
            m.sessions[i].pending.is_none(),
            crate::adt::task::covers(blocks(ids).to_multiset(), uses),
            forall|b: Block| #[trigger] blocks(ids).to_multiset().count(b) > 0
                ==> m.sessions[i].req.held().count(b) > 0,
        ensures ({
            let task = blocks(ids).to_multiset();
            let t = Model { pool: after.state(), ..m };
            &&& t.valid(ctx, outside.add(task))
            &&& after.state().may_submit(self.state().refs, task, uses)
            &&& m.coherent(ctx) ==> t.coherent(ctx)
        }),
    {
        self.delta(after, ids);
        let t = m.acquire(ctx, i, outside, blocks(ids).to_multiset(), uses);
        assert(t.pool == after.state());
    }

    pub proof fn task_completed(
        &self, after: &Self, ids: Seq<BlockId>, m: Model, ctx: Context, outside: Batch,
    )
        requires
            self.consistent(), after.consistent(),
            self.pool().size() == after.pool().size(),
            after.cache().links() == self.cache().links(),
            self.pool().gained(&after.pool(), ids),
            m.pool == self.state(),
            m.valid(ctx, outside.add(blocks(ids).to_multiset())),
        ensures ({
            let t = Model { pool: after.state(), ..m };
            &&& t.valid(ctx, outside)
            &&& m.coherent(ctx) ==> t.coherent(ctx)
        }),
    {
        after.delta(self, ids);
        let t = m.complete(ctx, outside, blocks(ids).to_multiset());
        assert(t.pool == after.state());
    }
}

} // verus!
