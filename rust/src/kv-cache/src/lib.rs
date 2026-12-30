// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Single-threaded metadata for full-block KV caching.
#![forbid(unsafe_code)]

use vstd::prelude::*;

verus! {

/// Physical identifier local to one pool. Its numeric value has no ordering semantics.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BlockId(pub u32);

} // verus!

mod pool;
mod prefix;
mod table;

pub use pool::{Block, BlockPool};
pub use prefix::{CacheKey, PrefixCache};
pub use table::BlockTable;

/// Allocate writable blocks, invalidating all old prefixes before exposing their IDs.
/// The pool and index must belong to the same physical cache.
pub fn allocate_fresh(
    pool: &mut BlockPool,
    cache: &mut PrefixCache,
    n: usize,
) -> Option<Vec<BlockId>> {
    let ids = pool.allocate(n)?;
    for &id in &ids {
        cache.evict(id);
    }
    Some(ids)
}
