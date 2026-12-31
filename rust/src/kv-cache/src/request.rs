// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The caller owns one request, including its pending step and erased permits.

mod apply;
mod cache;
mod finish;
mod plan;
mod preview;

pub use apply::Grant;
#[cfg(verus_keep_ghost)]
pub use apply::grant;
#[cfg(verus_keep_ghost)]
pub use cache::hits;
use vstd::prelude::*;

use crate::slots::Slots;
use crate::{BlockId, CachePolicy, KVCacheManager, Position, Step};
#[cfg(verus_keep_ghost)]
use crate::{
    Permits,
    adt::{
        Reply,
        composition::Keys,
        planning::Work,
        request::RequestKVState as Layout,
        session::{Command, Config, Outcome, Session},
    },
    slots::pos,
};

verus! {

/// Call clear before dropping a request with live bindings.
#[must_use]
pub struct RequestKVState {
    policies: Vec<CachePolicy>,
    lengths: Vec<usize>,
    cursor: Vec<usize>,
    slots: Slots,
    pending: Option<Vec<Step>>,
    #[cfg(verus_keep_ghost)]
    keys: Ghost<Keys>,
    #[cfg(verus_keep_ghost)]
    permits: Tracked<Permits>,
}

pub open spec fn offsets(v: Seq<usize>) -> Seq<nat> {
    v.map_values(|n: usize| n as nat)
}

impl RequestKVState {
    pub closed spec fn config(&self) -> Config {
        Config {
            policies: self.policies@.map_values(|a: CachePolicy| a@),
            keys: self.keys@,
        }
    }

    pub closed spec fn work(&self, steps: Seq<Step>) -> Work {
        Seq::new(steps.len(), |g: int|
            self.policies@[g].group(self.cursor@[g], &steps[g]))
    }

    pub closed spec fn session(&self) -> Session {
        Session {
            req: Layout {
                lengths: offsets(self.lengths@), slots: self.slots.bindings(),
            },
            initialized: self.slots.initialized(),
            cursor: offsets(self.cursor@),
            pending: match self.pending {
                Some(steps) => Some(self.work(steps@)),
                None => None,
            },
        }
    }

    pub proof fn same_pool(&self, m: &KVCacheManager, t: &KVCacheManager)
        requires self.owns(m), m.instance_id() == t.instance_id(),
        ensures self.owns(t),
    {}

    pub proof fn storage(&self, m: &KVCacheManager)
        requires self.owns(m),
        ensures self.storage_ok(),
    {}

    pub closed spec fn owns(&self, m: &KVCacheManager) -> bool {
        &&& self.storage_ok()
        &&& self.permits@.instance_id() == m.instance_id()
        &&& forall|x: BlockId| #[trigger] self.permits@.multiset().count(x)
            == self.session().req.held().count(x.0 as nat)
    }

    pub open spec fn valid(&self, m: &KVCacheManager) -> bool {
        &&& m.consistent()
        &&& self.owns(m)
        &&& self.session().valid(self.config())
        &&& self.session().req.held().subset_of(m.state().refs)
    }

    pub closed spec fn storage_ok(&self) -> bool { self.slots.wf() }

    pub fn block(&self, p: Position) -> (id: Option<BlockId>)
        requires self.storage_ok(),
        ensures
            id.is_some() == self.session().req.slots.dom().contains(pos(p)),
            id.is_some() ==> id.unwrap().0 == self.session().req.slots[pos(p)],
    {
        Some(self.slots.get(p)?.0)
    }

    pub fn cursor(&self) -> (c: &[usize])
        ensures offsets(c@) == self.session().cursor,
    {
        self.cursor.as_slice()
    }

    pub fn is_pending(&self) -> (b: bool)
        ensures b == self.session().pending.is_some(),
    {
        self.pending.is_some()
    }

    pub proof fn work_at(&self, steps: Seq<Step>, g: int)
        requires
            self.session().valid(self.config()),
            0 <= g < steps.len() == self.session().cursor.len(),
        ensures
            self.work(steps).len() == steps.len(),
            self.work(steps)[g].policy == self.config().policies[g],
            self.work(steps)[g].step == steps[g].at(self.session().cursor[g] as usize),
    {}

    #[verifier::loop_isolation(false)]
    fn starts(policies: &[CachePolicy], prefix: &[usize]) -> (v: Vec<usize>)
        requires
            policies.len() == prefix.len(),
            forall|i: int| 0 <= i < policies.len() ==>
                prefix@[i] * policies@[i].width <= usize::MAX,
            forall|i: int| 0 <= i < policies.len() ==>
                #[trigger] policies@[i]@.valid(crate::adt::lifetime::next(0)),
        ensures
            v.len() == prefix.len(),
            forall|i: int| 0 <= i < v.len() ==>
                #[trigger] v@[i] == prefix@[i] * policies@[i].width,
    {
        assert!(policies.len() == prefix.len());
        let mut v = Vec::new();
        while v.len() < prefix.len()
            invariant
                v.len() <= prefix.len() == policies.len(),
                forall|i: int| 0 <= i < v.len() ==>
                    #[trigger] v@[i] == prefix@[i] * policies@[i].width,
            decreases prefix.len() - v.len(),
        {
            let g = v.len();
            let a = policies[g];
            assert(a@.valid(crate::adt::lifetime::next(0)));
            assert!(a.width > 0);
            match a.pattern {
                crate::Pattern::Sliding(w) | crate::Pattern::Chunked(w) => {
                    assert!(w > 0);
                },
                crate::Pattern::Recurrent => assert!(a.width == 1),
                crate::Pattern::Full => {},
            }
            v.push(prefix[g].checked_mul(a.width).unwrap());
        }
        v
    }
}

} // verus!

#[verus_verify]
impl KVCacheManager {
    /// Start with empty slots. A restart prefix counts whole blocks per group.
    #[verus_spec(q =>
        with Ghost(keys): Ghost<Keys>
        requires
            self.consistent(), policies.len() == prefix.len(),
            forall|i: int| 0 <= i < policies.len() ==>
                #[trigger] policies@[i]@.valid(crate::adt::lifetime::next(0)),
            forall|i: int| 0 <= i < policies.len() ==>
                prefix@[i] * policies@[i].width <= usize::MAX,
        ensures
            q.valid(self),
            q.config().policies == policies@.map_values(|a: CachePolicy| a@),
            q.config().keys == keys,
            q.session() == Session::open_at(q.config(), offsets(prefix@)),
    )]
    pub fn open(&self, policies: Vec<CachePolicy>, prefix: Vec<usize>) -> RequestKVState {
        let cursor = RequestKVState::starts(&policies, &prefix);
        let q = RequestKVState {
            #[cfg(verus_keep_ghost)]
            keys: verus_exec_expr!(Ghost(keys)),
            #[cfg(verus_keep_ghost)]
            permits: verus_exec_expr!(Tracked(Permits::empty(self.instance_id()))),
            policies,
            lengths: prefix,
            cursor,
            slots: Slots::new(),
            pending: None,
        };
        proof! {
            q.session().req.empty_held();
            assert(q.owns(self));
            assert forall|i: int| 0 <= i < policies.len() implies
                #[trigger] q.config().policies[i].valid(crate::adt::lifetime::next(0))
                by { assert(policies@[i]@.valid(crate::adt::lifetime::next(0))); }
            assert(q.session().valid(q.config()));
            assert(q.session().req.held().subset_of(self.state().refs));
            assert(q.session().cursor
                =~= Session::open_at(q.config(), offsets(prefix@)).cursor);
        }
        q
    }
}
