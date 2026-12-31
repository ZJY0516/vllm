// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Single-threaded metadata for full-block KV caching.
#![forbid(unsafe_code)]

use vstd::prelude::*;

verus! {

#[cfg(verus_keep_ghost)]
impl vstd::std_specs::cmp::PartialEqSpecImpl for BlockId {
    open spec fn obeys_eq_spec() -> bool { true }
    open spec fn eq_spec(&self, other: &Self) -> bool { self.0 == other.0 }
}

/// Physical identifier local to one pool. Its numeric value has no ordering semantics.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BlockId(pub u32);

impl DeepView for BlockId {
    type V = BlockId;
    open spec fn deep_view(&self) -> BlockId { *self }
}

/// vstd requires hash and equality laws for user-defined map keys.
pub open spec fn key_model() -> bool {
    &&& vstd::std_specs::hash::obeys_key_model::<BlockId>()
    &&& vstd::std_specs::hash::obeys_key_model::<CacheKey>()
}

proof fn split_unique<T>(a: Seq<T>, b: Seq<T>)
    requires (a + b).no_duplicates(),
    ensures
        a.no_duplicates(), b.no_duplicates(),
        forall|id: T| #![auto] (a + b).contains(id)
            == (a.contains(id) || b.contains(id)),
        forall|id: T| b.contains(id) ==> !a.contains(id),
{
    broadcast use vstd::seq_lib::lemma_seq_concat_contains_all_elements;
    assert forall|i: int| #![auto] 0 <= i < a.len() implies a[i] == (a + b)[i] by {}
    assert forall|i: int| 0 <= i < b.len() implies b[i] == (a + b)[a.len() + i] by {}
    assert forall|id: T| b.contains(id) implies !a.contains(id) by {
        let i = b.lemma_contains_to_index(id);
        if a.contains(id) {
            let j = a.lemma_contains_to_index(id);
            assert((a + b)[j] == (a + b)[a.len() + i]);
        }
    }
}

} // verus!

#[cfg(verus_keep_ghost)]
#[path = "../spec/adt.rs"]
pub mod adt;
mod candidates;
mod manager;
#[cfg(verus_keep_ghost)]
mod permits;
mod policy;
mod pool;
mod prefix;
#[cfg(verus_keep_ghost)]
pub mod refinement;
mod request;
mod slots;

pub use manager::KVCacheManager;
#[cfg(verus_keep_ghost)]
pub use permits::Permits;
pub use policy::{CachePolicy, Pattern, Step};
pub use pool::{Block, BlockPool};
pub use prefix::{CacheKey, PrefixCache};
pub use request::{Grant, RequestKVState};
#[cfg(verus_keep_ghost)]
pub use request::{grant, hits, offsets};
pub use slots::Position;
#[cfg(verus_keep_ghost)]
pub use slots::{pos, positions};
