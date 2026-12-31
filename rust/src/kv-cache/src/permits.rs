// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use verus_state_machines_macros::tokenized_state_machine;
use vstd::multiset::Multiset;
use vstd::prelude::*;

use crate::BlockId;

// One multiset element per reference. Only the manager owns the variable token.
tokenized_state_machine! {
    references {
        fields {
            #[sharding(variable)]
            pub outstanding: Multiset<BlockId>,
            #[sharding(multiset)]
            pub permits: Multiset<BlockId>,
        }

        init! {
            new() {
                init outstanding = Multiset::empty();
                init permits = Multiset::empty();
            }
        }

        transition! {
            issue(batch: Multiset<BlockId>) {
                update outstanding = pre.outstanding.add(batch);
                add permits += (batch);
            }
        }

        transition! {
            redeem(batch: Multiset<BlockId>) {
                remove permits -= (batch);
                assert(batch.subset_of(pre.outstanding));
                update outstanding = pre.outstanding.sub(batch);
            }
        }

        property! {
            covers(batch: Multiset<BlockId>) {
                have permits >= (batch);
                assert(batch.subset_of(pre.outstanding));
            }
        }

        #[invariant]
        pub fn exact(&self) -> bool {
            self.outstanding == self.permits
        }

        #[inductive(new)]
        fn new_inductive(post: Self) {}

        #[inductive(issue)]
        fn issue_inductive(pre: Self, post: Self, batch: Multiset<BlockId>) {}

        #[inductive(redeem)]
        fn redeem_inductive(pre: Self, post: Self, batch: Multiset<BlockId>) {}
    }
}

/// Proof-only, non-copyable batch of references to blocks from a single pool.
pub type Permits = references::permits_multiset;

// Verify the public contracts together, including an offload outliving its request.
#[verus_spec(requires crate::key_model())]
fn offload_round_trip(key: crate::CacheKey) {
    let mut manager = crate::KVCacheManager::new(1, vec![]);
    proof_decl! {
        let tracked request;
        let tracked transfer;
    }
    let allocated = {
        proof_with!(=> Tracked(request));
        manager.allocate(1)
    };
    let ids = allocated.unwrap();
    let id = ids[0];
    proof! {
        ids@.lemma_multiset_has_no_duplicates();
        broadcast use vstd::seq_lib::to_multiset_contains;
        assert(ids@.contains(id));
        assert(manager.pool().refs(id) == 1);
        assert(manager.pool().can_touch(ids@));
    }
    proof_with!(Tracked(&request));
    manager.publish(key, id);
    proof_with!(=> Tracked(transfer));
    manager.touch(ids.as_slice());
    proof! { assert(manager.pool().refs(id) == 2); }
    proof_with!(Tracked(request));
    manager.free(ids.as_slice());
    proof! { assert(manager.pool().refs(id) == 1); }
    proof_with!(Tracked(transfer));
    manager.free(ids.as_slice());
    proof! { assert(manager.pool().refs(id) == 0); }
}
