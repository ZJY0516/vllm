// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use vstd::prelude::*;

use crate::BlockId;

verus! {

#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::hash::hash_map_inv;

/// A caller-defined (namespace, local ID) pair, unique among live owners.
pub type OwnerId = (usize, usize);

pub open spec fn row<T>(rows: Map<OwnerId, Vec<T>>, key: OwnerId) -> Seq<T> {
    if rows.contains_key(key) { rows[key]@ } else { Seq::empty() }
}

// Count occurrences in the actual rows, including repeated IDs within one row.
pub open spec fn occurrences<T>(rows: Map<OwnerId, Vec<T>>) -> Multiset<T>
    decreases rows.len(),
{
    if rows.len() == 0 {
        Multiset::empty()
    } else {
        let key = rows.dom().choose();
        rows[key]@.to_multiset().add(occurrences(rows.remove(key)))
    }
}

// Any row can be separated out, independently of the order chosen above.
pub(crate) proof fn split_row<T>(rows: Map<OwnerId, Vec<T>>, key: OwnerId)
    ensures
        occurrences(rows) ==
            row(rows, key).to_multiset().add(occurrences(rows.remove(key))),
    decreases rows.len(),
{
    if !rows.contains_key(key) {
        assert(rows.remove(key) =~= rows);
        assert(row(rows, key).to_multiset() =~= Multiset::empty()) by {
            broadcast use vstd::seq_lib::to_multiset_contains;
        }
    } else {
        let other = rows.dom().choose();
        if other != key {
            split_row(rows.remove(other), key);
            split_row(rows.remove(key), other);
            assert(rows.remove(key).remove(other) =~= rows.remove(other).remove(key));
        }
    }
    assert(occurrences(rows) =~=
        row(rows, key).to_multiset().add(occurrences(rows.remove(key))));
}

pub(crate) proof fn has_owner<T>(rows: Map<OwnerId, Vec<T>>, value: T)
    ensures (occurrences(rows).count(value) > 0) == (exists|k: OwnerId|
        rows.contains_key(k) && #[trigger] rows[k]@.contains(value)),
    decreases rows.len(),
{
    broadcast use vstd::seq_lib::to_multiset_contains;
    if occurrences(rows).count(value) > 0 {
        let k = rows.dom().choose();
        if !rows[k]@.contains(value) {
            let rest = rows.remove(k);
            has_owner(rest, value);
            let other = choose|j: OwnerId| rest.contains_key(j)
                && #[trigger] rest[j]@.contains(value);
            assert(rows[other] == rest[other]);
        }
    } else {
        assert forall|k: OwnerId| #[trigger] rows.contains_key(k) implies
            !rows[k]@.contains(value) by {
            split_row(rows, k);
            assert(row(rows, k).to_multiset().count(value) == 0);
        }
    }
}

pub open spec fn appended(
    before: Seq<Option<BlockId>>, after: Seq<Option<BlockId>>,
    index: usize, ids: Seq<BlockId>,
) -> bool {
    &&& after.len() == index + ids.len()
    &&& forall|i: int| 0 <= i < before.len() ==> after[i] == before[i]
    &&& forall|i: int| before.len() <= i < index ==> after[i] == None
    &&& forall|i: int| 0 <= i < ids.len() ==>
        after[index + i] == Some(#[trigger] ids[i])
}

fn append_slots(slots: &mut Vec<Option<BlockId>>, index: usize, ids: &[BlockId])
    requires old(slots).len() <= index, index + ids.len() <= usize::MAX,
    ensures
        appended(old(slots)@, final(slots)@, index, ids@),
        forall|b: BlockId| #![auto] final(slots)@.to_multiset().count(Some(b))
            == old(slots)@.to_multiset().count(Some(b)) + ids@.to_multiset().count(b),
{
    slots.reserve(index - slots.len() + ids.len());
    slots.resize(index, None);
    proof {
        let padding = slots@.skip(old(slots).len() as int);
        assert(old(slots)@ + padding =~= slots@);
        vstd::seq_lib::lemma_multiset_commutative(old(slots)@, padding);
        assert forall|b: BlockId| #![auto]
            padding.to_multiset().count(Some(b)) == 0 by {
            vstd::seq_lib::to_multiset_contains(padding, Some(b));
            if padding.contains(Some(b)) {
                let j = padding.lemma_contains_to_index(Some(b));
                assert(slots@[old(slots).len() + j] == None);
            }
        }
    }
    broadcast use vstd::seq_lib::to_multiset_contains;
    let mut i = 0;
    while i < ids.len()
        invariant
            old(slots).len() <= index, i <= ids.len(),
            slots.len() == index + i,
            appended(old(slots)@, slots@, index, ids@.take(i as int)),
            forall|b: BlockId| #![auto] slots@.to_multiset().count(Some(b)) ==
                old(slots)@.to_multiset().count(Some(b))
                + ids@.take(i as int).to_multiset().count(b),
        decreases ids.len() - i,
    {
        proof {
            crate::pool::count_step(ids@, i as int);
            vstd::seq_lib::to_multiset_build(slots@, Some(ids@[i as int]));
        }
        slots.push(Some(ids[i]));
        i += 1;
    }
    assert(ids@.take(i as int) == ids@);
}

pub(crate) fn append(
    owners: &mut HashMap<OwnerId, Vec<Option<BlockId>>>,
    owner: OwnerId, index: usize, ids: &[BlockId],
)
    requires
        hash_map_inv(old(owners)),
        row(old(owners)@, owner).len() <= index,
        index + ids.len() <= usize::MAX,
    ensures
        hash_map_inv(final(owners)),
        final(owners)@.remove(owner) == old(owners)@.remove(owner),
        appended(row(old(owners)@, owner), row(final(owners)@, owner), index, ids@),
        forall|b: BlockId| #![auto] occurrences(final(owners)@).count(Some(b))
            == occurrences(old(owners)@).count(Some(b)) + ids@.to_multiset().count(b),
{
    let empty = Vec::new();
    let slots = owners.entry(owner).or_insert(empty);
    assert(slots@ == row(old(owners)@, owner));
    append_slots(slots, index, ids);
    proof {
        assert(owners@.remove(owner) =~= old(owners)@.remove(owner));
        split_row(old(owners)@, owner);
        split_row(owners@, owner);
    }
}

pub open spec fn removed(
    before: Seq<Option<BlockId>>, after: Seq<Option<BlockId>>,
    index: usize, result: Option<BlockId>,
) -> bool {
    if index < before.len() {
        result == before[index as int] && after == before.update(index as int, None)
    } else {
        result == None && after == before
    }
}

pub(crate) fn take_slot(
    owners: &mut HashMap<OwnerId, Vec<Option<BlockId>>>,
    owner: OwnerId, index: usize,
) -> (result: Option<BlockId>)
    requires hash_map_inv(old(owners)),
    ensures
        hash_map_inv(final(owners)),
        final(owners)@.remove(owner) == old(owners)@.remove(owner),
        removed(row(old(owners)@, owner), row(final(owners)@, owner), index, result),
        forall|b: BlockId| #![auto] occurrences(old(owners)@).count(Some(b)) ==
            occurrences(final(owners)@).count(Some(b))
            + if result == Some(b) { 1nat } else { 0nat },
{
    let Entry::Occupied(entry) = owners.entry(owner) else {
        assert(owners@ =~= old(owners)@);
        return None;
    };
    let slots = entry.into_mut();
    if index >= slots.len() {
        assert(owners@ =~= old(owners)@);
        return None;
    }
    let id = slots[index];
    proof {
        vstd::seq_lib::to_multiset_update(slots@, index as int, None);
        vstd::seq_lib::to_multiset_contains(slots@, id);
        assert(slots@.contains(id));
    }
    slots.set(index, None);
    proof {
        assert(owners@.remove(owner) =~= old(owners)@.remove(owner));
        split_row(old(owners)@, owner);
        split_row(owners@, owner);
    }
    id
}

} // verus!
