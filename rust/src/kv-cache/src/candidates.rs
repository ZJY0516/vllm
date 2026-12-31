// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use hashlink::LinkedHashSet;
use vstd::prelude::*;

use crate::BlockId;

verus! {

// hashlink has no vstd specifications. Only these collection primitives are trusted.
#[verifier::external_body]
pub(crate) struct Candidates(LinkedHashSet<BlockId>);

impl View for Candidates {
    type V = Seq<BlockId>;
    uninterp spec fn view(&self) -> Seq<BlockId>;
}

impl Candidates {
    #[verifier::external_body]
    pub(crate) fn new() -> (s: Self)
        ensures s@ == Seq::<BlockId>::empty(),
    {
        Self(LinkedHashSet::new())
    }

    #[verifier::external_body]
    pub(crate) fn len(&self) -> (n: usize)
        ensures n == self@.len(),
    {
        self.0.len()
    }

    #[verifier::external_body]
    pub(crate) fn front(&self) -> (id: BlockId)
        requires self@.len() > 0,
        ensures id == self@[0],
    {
        *self.0.front().expect("no evictable block")
    }

    #[verifier::external_body]
    pub(crate) fn insert(&mut self, id: BlockId)
        requires !old(self)@.contains(id),
        ensures final(self)@ == old(self)@.push(id),
    {
        self.0.insert(id);
    }

    #[verifier::external_body]
    pub(crate) fn remove(&mut self, id: BlockId) -> (removed: bool)
        requires old(self)@.no_duplicates(),
        ensures
            removed == old(self)@.contains(id),
            final(self)@ == old(self)@.remove_value(id),
    {
        self.0.remove(&id)
    }
}

} // verus!
