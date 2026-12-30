// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{HashMap, HashSet};

use crate::BlockId;

/// An opaque prefix digest scoped to a KV cache group.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CacheKey {
    pub group_id: usize,
    pub hash: Vec<u8>,
}

/// A bidirectional index for one pool. Publishing an ID never pins the physical block.
#[derive(Default)]
pub struct PrefixCache {
    by_key: HashMap<CacheKey, HashSet<BlockId>>,
    by_block: HashMap<BlockId, HashSet<CacheKey>>,
}

impl PrefixCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enumerate distinct replicas in unspecified order.
    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_ {
        self.by_key.get(key).into_iter().flatten().copied()
    }

    /// Publish a completed block. Repeating a (key, ID) pair has no effect.
    pub fn publish(&mut self, key: CacheKey, id: BlockId) {
        if self.by_key.entry(key.clone()).or_default().insert(id) {
            self.by_block.entry(id).or_default().insert(key);
        }
    }

    /// Remove every key for this ID without disturbing replicas on other blocks.
    pub fn evict(&mut self, id: BlockId) {
        let Some(keys) = self.by_block.remove(&id) else {
            return;
        };
        for key in keys {
            let replicas = self.by_key.get_mut(&key).expect("missing prefix");
            replicas.remove(&id);
            if replicas.is_empty() {
                self.by_key.remove(&key);
            }
        }
    }
}
