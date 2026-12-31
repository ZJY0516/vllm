// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use vstd::prelude::*;

use crate::BlockId;
#[cfg(verus_keep_ghost)]
use crate::adt::{Block, request::Pos};
#[cfg(verus_keep_ghost)]
use vstd::std_specs::{hash::hash_map_inv, iter::IteratorSpec};

verus! {

/// Group and logical block index.
pub type Position = (usize, usize);

pub open spec fn pos(p: Position) -> Pos { (p.0 as nat, p.1 as nat) }

pub open spec fn positions(ps: Seq<Position>) -> Seq<Pos> {
    ps.map_values(|p: Position| pos(p))
}

spec fn raw(p: Pos) -> Position { (p.0 as usize, p.1 as usize) }

pub(crate) struct Slots(HashMap<Position, (BlockId, bool)>);

impl Slots {
    pub closed spec fn wf(&self) -> bool { hash_map_inv(&self.0) }

    pub closed spec fn bindings(&self) -> Map<Pos, Block> {
        Map::new(self.0@.dom().map_by(|p: Position| pos(p), |p: Pos| raw(p)),
            |p: Pos| self.0@[raw(p)].0.0 as nat)
    }

    pub closed spec fn initialized(&self) -> Set<Pos> {
        self.bindings().dom().filter(|p: Pos| self.0@[raw(p)].1)
    }

    pub fn new() -> (s: Self)
        ensures s.wf(), s.bindings() == Map::empty(), s.initialized() == Set::empty(),
    {
        let s = Slots(HashMap::new());
        assert(s.bindings() =~= Map::empty());
        assert(s.initialized() =~= Set::empty());
        s
    }

    pub fn get(&self, p: Position) -> (r: Option<(BlockId, bool)>)
        requires self.wf(),
        ensures
            r.is_some() == self.bindings().dom().contains(pos(p)),
            r.is_some() ==> r.unwrap().0.0 == self.bindings()[pos(p)],
            (r.is_some() && r.unwrap().1) ==
                self.initialized().contains(pos(p)),
    {
        Some(*self.0.get(&p)?)
    }

    pub fn put(&mut self, p: Position, id: BlockId, initialized: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            final(self).bindings() == old(self).bindings().insert(pos(p), id.0 as nat),
            final(self).initialized() == if initialized {
                old(self).initialized().insert(pos(p))
            } else { old(self).initialized().remove(pos(p)) },
    {
        self.0.insert(p, (id, initialized));
        assert(self.bindings() =~= old(self).bindings().insert(pos(p), id.0 as nat));
        proof {
            if initialized {
                assert(self.initialized() =~= old(self).initialized().insert(pos(p)));
            } else {
                assert(self.initialized() =~= old(self).initialized().remove(pos(p)));
            }
        }
    }

    pub fn remove(&mut self, p: Position)
        requires old(self).wf(),
        ensures
            final(self).wf(),
            final(self).bindings() == old(self).bindings().remove(pos(p)),
            final(self).initialized() == old(self).initialized().remove(pos(p)),
    {
        self.0.remove(&p);
        assert(self.bindings() =~= old(self).bindings().remove(pos(p)));
        assert(self.initialized() =~= old(self).initialized().remove(pos(p)));
    }

    pub fn keys(&self) -> (ps: Vec<Position>)
        requires self.wf(),
        ensures
            positions(ps@).no_duplicates(),
            positions(ps@).to_set() == self.bindings().dom(),
    {
        let mut ps = Vec::new();
        let mut it = self.0.keys();
        let ghost all = it.remaining();
        loop
            invariant
                all.unref().to_set() == self.0@.dom(),
                all.no_duplicates(),
                it.decrease().is_some(),
                all == all.take(ps.len() as int) + it.remaining(),
                ps@ == all.take(ps.len() as int).unref(),
            ensures ps@.to_set() == self.0@.dom(), ps@.no_duplicates(),
            decreases it.decrease().unwrap(),
        {
            match it.next() {
                Some(p) => {
                    ps.push(*p);
                    assert(ps@ =~= all.take(ps.len() as int).unref());
                },
                None => {
                    assert(all.take(ps.len() as int) =~= all);
                    break;
                },
            }
        }
        proof {
            assert(ps@.no_duplicates());
            ps@.lemma_no_duplicates_injective(|p: Position| pos(p));
            positions(ps@).to_set_ensures();
            ps@.to_set_ensures();
            assert forall|p: Pos| #[trigger] positions(ps@).to_set().contains(p)
                == self.bindings().dom().contains(p) by {
                if positions(ps@).contains(p) {
                    let i = positions(ps@).lemma_contains_to_index(p);
                    assert(ps@.contains(ps@[i]));
                } else if self.bindings().dom().contains(p) {
                    let i = ps@.lemma_contains_to_index(raw(p));
                    assert(positions(ps@)[i] == p);
                }
            }
            assert(positions(ps@).to_set() =~= self.bindings().dom());
        }
        ps
    }
}

} // verus!
