// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! One request's logical address space, independent of physical allocation.

use vstd::prelude::*;

use super::{Batch, Block};

verus! {

pub type Pos = (nat, nat);

pub ghost struct RequestKVState {
    pub lengths: Seq<nat>,
    pub slots: Map<Pos, Block>,
}

impl RequestKVState {
    pub open spec fn empty(groups: nat) -> Self {
        Self { lengths: Seq::new(groups, |_: int| 0nat), slots: Map::empty() }
    }

    pub open spec fn inside(self, p: Pos) -> bool {
        p.0 < self.lengths.len() && p.1 < self.lengths[p.0 as int]
    }

    pub open spec fn valid(self) -> bool {
        forall|p: Pos| #[trigger] self.slots.dom().contains(p) ==> self.inside(p)
    }

    pub open spec fn vacant(self, p: Pos) -> bool {
        self.inside(p) && !self.slots.dom().contains(p)
    }

    pub open spec fn positions(self, b: Block) -> Set<Pos> {
        self.slots.dom().filter(|p: Pos| self.slots[p] == b)
    }

    pub open spec fn held(self) -> Batch {
        let blocks = self.slots.dom().map(|p: Pos| self.slots[p]);
        Batch::from_map(Map::new(blocks, |b: Block| self.positions(b).len()))
    }

    pub open spec fn grow(self, g: nat, n: nat) -> Self
        recommends g < self.lengths.len(),
    {
        Self { lengths: self.lengths.update(g as int, n), ..self }
    }

    pub open spec fn bind(self, p: Pos, b: Block) -> Self {
        Self { slots: self.slots.insert(p, b), ..self }
    }

    pub open spec fn take(self, p: Pos) -> Self {
        Self { slots: self.slots.remove(p), ..self }
    }

    pub proof fn multiplicity(self, b: Block)
        ensures
            self.held().count(b) == self.positions(b).len(),
            self.held().count(b) > 0 <==> exists|p: Pos|
                #[trigger] self.slots.dom().contains(p) && self.slots[p] == b,
    {
        let blocks = self.slots.dom().map(|p: Pos| self.slots[p]);
        if self.positions(b).len() > 0 {
            let p = self.positions(b).choose();
            assert(self.positions(b).contains(p));
            assert(blocks.contains(b));
        } else {
            assert(self.positions(b) =~= Set::empty());
            assert forall|p: Pos| #[trigger] self.slots.dom().contains(p)
                implies self.slots[p] != b by {
                assert(!self.positions(b).contains(p));
            }
        }
    }

    pub proof fn empty_held(self)
        requires self.slots == Map::empty(),
        ensures self.held() == Batch::empty(), self.valid(),
    {
        assert forall|b: Block| #[trigger] self.held().count(b) == 0 by {
            self.multiplicity(b);
        }
        assert(self.held() =~= Batch::empty());
    }

    pub proof fn bind_one(self, p: Pos, b: Block)
        requires self.valid(), self.vacant(p),
        ensures
            self.bind(p, b).valid(),
            self.bind(p, b).held() == self.held().insert(b),
            self.bind(p, b).take(p) == self,
    {
        let t = self.bind(p, b);
        assert(t.take(p).slots =~= self.slots);
        assert forall|v: Block| #[trigger] t.held().count(v)
            == self.held().insert(b).count(v) by {
            self.multiplicity(v);
            t.multiplicity(v);
            if v == b {
                assert(!self.positions(v).contains(p));
                assert(t.positions(v) =~= self.positions(v).insert(p));
            } else {
                assert(t.positions(v) =~= self.positions(v));
            }
        }
        assert(t.held() =~= self.held().insert(b));
    }

    pub proof fn take_one(self, p: Pos)
        requires self.valid(), self.slots.dom().contains(p),
        ensures
            self.take(p).valid(),
            self.take(p).vacant(p),
            self.take(p).held().insert(self.slots[p]) == self.held(),
            self.take(p).bind(p, self.slots[p]) == self,
    {
        let t = self.take(p);
        assert(t.bind(p, self.slots[p]).slots =~= self.slots);
        t.bind_one(p, self.slots[p]);
    }
}

impl RequestKVState {
    pub open spec fn ready(self, ps: Seq<Pos>) -> bool {
        &&& ps.no_duplicates()
        &&& forall|p: Pos| #[trigger] ps.contains(p) ==> self.vacant(p)
    }

    pub open spec fn bind_all(self, ps: Seq<Pos>, ids: Seq<Block>) -> Self
        recommends ps.len() == ids.len(),
        decreases ps.len(),
    {
        if ps.len() == 0 {
            self
        } else {
            self.bind_all(ps.drop_first(), ids.drop_first()).bind(ps[0], ids[0])
        }
    }

    pub open spec fn placed(self, ps: Seq<Pos>, ids: Seq<Block>, t: Self) -> bool {
        &&& ps.len() == ids.len()
        &&& t.lengths == self.lengths
        &&& forall|i: int| 0 <= i < ps.len() ==>
            #[trigger] t.slots.dom().contains(ps[i]) && t.slots[ps[i]] == ids[i]
        &&& forall|p: Pos| !ps.contains(p) ==>
            (#[trigger] t.slots.dom().contains(p) == self.slots.dom().contains(p)
                && (self.slots.dom().contains(p) ==> t.slots[p] == self.slots[p]))
    }

    pub proof fn batch(self, ps: Seq<Pos>, ids: Seq<Block>)
        requires self.valid(), self.ready(ps), ps.len() == ids.len(),
        ensures
            self.bind_all(ps, ids).valid(),
            self.bind_all(ps, ids).held() == self.held().add(ids.to_multiset()),
            self.placed(ps, ids, self.bind_all(ps, ids)),
        decreases ps.len(),
    {
        let t = self.bind_all(ps, ids);
        if ps.len() == 0 {
            ids.to_multiset_ensures();
            assert(ids.to_multiset() =~= Batch::empty());
        } else {
            let rest = ps.drop_first();
            let bs = ids.drop_first();
            let mid = self.bind_all(rest, bs);
            assert forall|p: Pos| #[trigger] rest.contains(p) implies
                self.vacant(p) by {
                let i = rest.lemma_contains_to_index(p);
                assert(ps[i + 1] == p);
                assert(ps.contains(p));
            }
            assert(rest.no_duplicates());
            self.batch(rest, bs);
            if rest.contains(ps[0]) {
                let i = rest.lemma_contains_to_index(ps[0]);
                assert(ps[i + 1] == ps[0]);
            }
            assert(!rest.contains(ps[0]));
            assert(ps.contains(ps[0]));
            mid.bind_one(ps[0], ids[0]);
            ids.to_multiset_ensures();
            assert(ids.remove(0) =~= bs);
            assert(ids.to_multiset().count(ids[0]) > 0);
            assert(bs.to_multiset() == ids.to_multiset().remove(ids[0]));
            assert forall|i: int| 0 <= i < ps.len() implies
                #[trigger] t.slots.dom().contains(ps[i])
                    && t.slots[ps[i]] == ids[i] by {
                if i > 0 {
                    assert(rest[i - 1] == ps[i]);
                    assert(mid.slots.dom().contains(rest[i - 1]));
                    assert(bs[i - 1] == ids[i]);
                }
            }
            assert forall|p: Pos| !ps.contains(p) implies
                (#[trigger] t.slots.dom().contains(p) == self.slots.dom().contains(p)
                    && (self.slots.dom().contains(p)
                        ==> t.slots[p] == self.slots[p])) by {
                if rest.contains(p) {
                    let i = rest.lemma_contains_to_index(p);
                    assert(ps[i + 1] == p);
                }
                assert(!rest.contains(p));
            }
        }
        assert(t.held() =~= self.held().add(ids.to_multiset()));
    }

    pub proof fn placement_iff(self, ps: Seq<Pos>, ids: Seq<Block>, t: Self)
        requires self.valid(), self.ready(ps), ps.len() == ids.len(),
        ensures self.placed(ps, ids, t) == (t == self.bind_all(ps, ids)),
    {
        self.batch(ps, ids);
        let u = self.bind_all(ps, ids);
        if self.placed(ps, ids, t) {
            assert forall|p: Pos| #[trigger] t.slots.dom().contains(p)
                == u.slots.dom().contains(p) && (u.slots.dom().contains(p)
                ==> t.slots[p] == u.slots[p]) by {
                if ps.contains(p) {
                    let i = ps.lemma_contains_to_index(p);
                    assert(t.slots.dom().contains(ps[i]));
                    assert(u.slots.dom().contains(ps[i]));
                    assert(t.slots[ps[i]] == ids[i]);
                    assert(u.slots[ps[i]] == ids[i]);
                } else {
                    assert(t.slots.dom().contains(p) == self.slots.dom().contains(p));
                    assert(u.slots.dom().contains(p) == self.slots.dom().contains(p));
                }
            }
            assert(t.slots =~= u.slots);
        }
    }
}

} // verus!
