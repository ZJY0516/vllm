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

mod manager;
mod pool;
mod prefix;
mod table;

pub use manager::KVCacheManager;
pub use pool::{Block, BlockPool};
pub use prefix::{CacheKey, PrefixCache};
pub use table::BlockTable;
