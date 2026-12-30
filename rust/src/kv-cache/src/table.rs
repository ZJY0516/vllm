// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vstd::prelude::*;

use crate::BlockId;

verus! {

/// A request's logical block positions for one cache group.
#[derive(Debug, Default)]
pub struct BlockTable {
    slots: Vec<Option<BlockId>>,
}

impl View for BlockTable {
    type V = Seq<Option<BlockId>>;

    closed spec fn view(&self) -> Self::V {
        self.slots@
    }
}

impl BlockTable {
    pub fn new() -> (table: Self)
        ensures table@.len() == 0,
    {
        Self { slots: Vec::new() }
    }

    pub fn len(&self) -> (len: usize)
        ensures len == self@.len(),
    {
        self.slots.len()
    }

    pub fn is_empty(&self) -> (empty: bool)
        ensures empty == (self@.len() == 0),
    {
        self.slots.len() == 0
    }

    pub fn get(&self, index: usize) -> (id: Option<BlockId>)
        ensures id == if index < self@.len() { self@[index as int] } else { None },
    {
        if index < self.slots.len() { self.slots[index] } else { None }
    }

    pub fn slots(&self) -> (slots: &[Option<BlockId>])
        ensures slots@ == self@,
    {
        self.slots.as_slice()
    }

    /// Append at or past the end. Skipped logical positions become permanent holes.
    pub fn append(&mut self, index: usize, ids: &[BlockId])
        requires
            old(self)@.len() <= index,
            index + ids.len() <= usize::MAX,
        ensures
            final(self)@.len() == index + ids.len(),
            forall|i: int| 0 <= i < old(self)@.len() ==> final(self)@[i] == old(self)@[i],
            forall|i: int| old(self)@.len() <= i < index ==> final(self)@[i] == None,
            forall|i: int| 0 <= i < ids.len() ==> final(self)@[index + i] == Some(#[trigger] ids@[i]),
    {
        assert!(index >= self.slots.len());
        assert!(ids.len() <= usize::MAX - index);
        self.slots.reserve(index - self.slots.len() + ids.len());
        self.slots.resize(index, None);
        let mut i = 0;
        while i < ids.len()
            invariant
                old(self)@.len() <= index,
                i <= ids.len(),
                self.slots.len() == index + i,
                forall|j: int| 0 <= j < old(self)@.len() ==> #[trigger] self.slots@[j] == old(self)@[j],
                forall|j: int| old(self)@.len() <= j < index ==> self.slots@[j] == None,
                forall|j: int| 0 <= j < i ==> self.slots@[index + j] == Some(#[trigger] ids@[j]),
            decreases ids.len() - i,
        {
            self.slots.push(Some(ids[i]));
            i += 1;
        }
    }

    /// Leave a hole without renumbering later positions.
    pub fn remove(&mut self, index: usize) -> (id: Option<BlockId>)
        ensures
            id == if index < old(self)@.len() { old(self)@[index as int] } else { None },
            final(self)@ == if index < old(self)@.len() {
                old(self)@.update(index as int, None)
            } else {
                old(self)@
            },
    {
        if index >= self.slots.len() {
            return None;
        }
        let id = self.slots[index];
        self.slots.set(index, None);
        id
    }
}

} // verus!
