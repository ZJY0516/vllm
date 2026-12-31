// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Standalone specification. Verify with verus --crate-type lib --edition=2024 adt.rs.

use vstd::multiset::Multiset;
use vstd::prelude::*;

pub mod admission;
pub mod axioms;
pub mod composition;
pub mod lifetime;
pub mod manager;
pub mod planning;
pub mod policy;
pub mod properties;
pub mod provision;
pub mod reachability;
pub mod release;
pub mod request;
pub mod session;
pub mod sharing;
pub mod task;

verus! {

pub type Block = nat;
pub ghost struct Key(pub nat);
pub type Batch = Multiset<Block>;

pub ghost struct State {
    pub blocks: Set<Block>,
    pub refs: Batch,
    pub cache: Set<(Key, Block)>,
}

pub ghost enum Call {
    Allocate(nat),
    Touch(Batch),
    Free(Batch),
    Publish(Key, Block),
    Lookup(Key),
    Evict(Block),
}

pub ghost enum Reply {
    Allocation(Option<Seq<Block>>),
    Lookup(Option<Block>),
    Done,
}

impl State {
    pub open spec fn initial(self, capacity: nat) -> bool {
        &&& self.blocks.len() == capacity
        &&& self.refs == Batch::empty()
        &&& self.cache == Set::empty()
    }

    pub open spec fn valid(self) -> bool {
        &&& forall|b: Block| #[trigger] self.refs.count(b) > 0
            ==> self.blocks.contains(b)
        &&& forall|p: (Key, Block)| #[trigger] self.cache.contains(p)
            ==> self.blocks.contains(p.1)
    }

    pub open spec fn cached(self, b: Block) -> bool {
        exists|k: Key| self.cache.contains((k, b))
    }

    pub open spec fn available(self) -> Set<Block> {
        self.blocks.filter(|b: Block| self.refs.count(b) == 0)
    }

    pub open spec fn free_blocks(self) -> Set<Block> {
        self.available().filter(|b: Block| !self.cached(b))
    }

    pub open spec fn evictable(self) -> Set<Block> {
        self.available().filter(|b: Block| self.cached(b))
    }

    pub open spec fn hits(self, k: Key) -> Set<Block> {
        self.blocks.filter(|b: Block| self.cache.contains((k, b)))
    }

    // held is the caller's share of this pool's references at the call boundary.
    pub open spec fn enabled(self, held: Batch, op: Call) -> bool {
        &&& self.valid()
        &&& held.subset_of(self.refs)
        &&& match op {
            Call::Touch(ids) => forall|b: Block| #[trigger] ids.count(b) > 0 ==>
                self.refs.count(b) > 0 || self.cached(b),
            Call::Free(ids) => ids.subset_of(held),
            Call::Publish(_, b) => held.count(b) > 0,
            Call::Evict(b) => self.blocks.contains(b),
            Call::Allocate(_) | Call::Lookup(_) => true,
        }
    }

    pub open spec fn choice(self, n: nat, ids: Seq<Block>) -> bool {
        &&& ids.len() == n
        &&& ids.no_duplicates()
        &&& ids.to_set().subset_of(self.available())
    }

    // Failure means there is no legal choice. The capacity test follows as a theorem.
    pub open spec fn step(
        self, held: Batch, op: Call, reply: Reply, post: State,
    ) -> bool {
        &&& self.enabled(held, op)
        &&& match (op, reply) {
            (Call::Allocate(n), Reply::Allocation(Some(ids))) => {
                &&& self.choice(n, ids)
                &&& post == State {
                    refs: self.refs.add(ids.to_multiset()),
                    cache: self.cache.filter(|p: (Key, Block)| !ids.contains(p.1)),
                    ..self
                }
            },
            (Call::Allocate(n), Reply::Allocation(None)) => {
                &&& !(exists|ids: Seq<Block>| self.choice(n, ids))
                &&& post == self
            },
            (Call::Touch(ids), Reply::Done) =>
                post == State { refs: self.refs.add(ids), ..self },
            (Call::Free(ids), Reply::Done) =>
                post == State { refs: self.refs.sub(ids), ..self },
            (Call::Publish(k, b), Reply::Done) =>
                post == State { cache: self.cache.insert((k, b)), ..self },
            (Call::Lookup(k), Reply::Lookup(found)) => {
                &&& post == self
                &&& match found {
                    Some(b) => self.hits(k).contains(b),
                    None => self.hits(k).is_empty(),
                }
            },
            (Call::Evict(b), Reply::Done) => post == State {
                cache: self.cache.filter(|p: (Key, Block)| p.1 != b),
                ..self
            },
            _ => false,
        }
    }
}

} // verus!
