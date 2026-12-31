# Rust KV Cache 设计与接口

`vllm-kv-cache` 管理单线程调度下的完整块元数据。每个 `KVCacheManager`
管理一个物理池、一份前缀索引、所有请求的逻辑位置和已登记的在途任务。

| 模块 | 管理的关系 |
| --- | --- |
| `KVCacheManager` | 请求位置和在途任务 → 物理编号，协调引用变化 |
| `BlockPool` | 物理编号 → `Block` 及其引用计数 |
| `PrefixCache` | 前缀缓存键 → 持有该内容的物理编号集合 |

## 设计边界

物理块是否可分配、一个请求在什么位置使用它、它的内容能否命中前缀，是三个
独立的问题。例如请求结束后，已缓存的块仍可命中。只有完全空闲的块不足时才回收它。
此时 Offload 可以临时持有该块，无需创建请求。

当前每个请求只有一条逻辑序列，`group_id` 只区分前缀键。上层负责计算前缀哈希、
把 token 范围转换成逻辑块号，以及确认设备工作已完成。下文以省略方法体的
Rust 签名描述接口，组合示例说明调度器如何使用它们。当前范围不含部分块命中、
跨线程调度、GPU 存储分配或 Python 绑定。

## 1. Block

[`BlockId`](../src/lib.rs) 是池内编号，[`Block`](../src/pool.rs) 由物理池持有。

```rust
pub struct BlockId(pub u32);

pub struct Block {
    id: BlockId,
    ref_cnt: usize,
}

impl Block {
    pub fn id(&self) -> BlockId;
    pub fn ref_cnt(&self) -> usize;
}
```

`ref_cnt` 表示有多少份独立引用阻止该块被重新分配。请求和在途传输都可以
持有引用。复制编号、读取 `&Block` 和查询前缀索引都不改变计数。
物理块空闲时记录依然存在，计数为零。

## 2. 请求与在途任务

[KVCacheManager](../src/manager.rs) 私有地持有两张映射。一个请求编号在当前池中
对应一条逻辑块序列。调度器可以把外部请求 ID 映射成池内的整数编号。

```rust
pub type RequestId = usize;
pub type TaskId = usize;

pub struct KVCacheManager {
    pool: BlockPool,
    cache: PrefixCache,
    req_to_blocks: HashMap<RequestId, Vec<Option<BlockId>>>,
    in_flight: HashMap<TaskId, Vec<BlockId>>,
}
```

- `req_to_blocks[req][i]` 是请求在逻辑位置 i 使用的物理块。`Some(id)` 持有一份引用，
  `None` 表示空洞。任意两个请求可以在各自的位置引用同一个完整只读块。
- `in_flight[task]` 保存一次异步任务独立持有的编号。两个映射的编号空间独立，
  请求 7 和任务 7 可以同时存在。任务开始时转入整个编号向量，结束时按原记录释放。
- 每次出现都计数。例如请求 A 持有 `[Some(b), None]`，请求 B 持有 `[Some(b)]`，
  任务 C 持有 `[b, b]`，则 b 的引用计数为 4。释放 A 和 B 后还剩 2，完成 C 后归零。
- 上层通过 `blocks(req)` 借用只读切片。复制编号、返回分配结果、向 GPU 传递映射
  都不增加引用。需要延长块的生命周期时，先登记独立任务再移除请求引用。

## 3. BlockPool

```rust
impl BlockPool {
    pub fn new(num_blocks: usize) -> Self;
    pub fn block(&self, id: BlockId) -> Option<&Block>;
    pub fn num_free(&self) -> usize;
    pub fn is_free(&self, id: BlockId) -> bool;

    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>>;
    pub fn touch(&mut self, ids: &[BlockId]);
    pub fn free(&mut self, ids: &[BlockId]);
}
```

单独使用 [BlockPool](../src/pool.rs) 时，池管理未启用前缀缓存的物理块。
`new(num_blocks)` 只接收块数，每个块有池内唯一的 `BlockId`。实现用向量下标
作为编号，容量上限为 `u32::MAX`。调用方无需假设编号连续或按特定顺序分配。

- 初始所有块空闲，`num_free() == num_blocks`。`new(0)` 创建空池。未知编号的
  `block` 和 `is_free` 分别返回 `None` 和 `false`。
- `allocate(n)` 从 `Vec<BlockId>` 空闲栈末尾批量取出 n 个块，各持有一份引用。
  容量不足时返回 `None`，栈保持原状。`allocate(0)` 返回空向量。
- `touch(ids)` 为已经持有的块增加引用。完全空闲的块只能通过分配取得。
- `free(ids)` 为每个编号减少一份引用。未启用缓存时，最后一次释放直接入栈。

批次内每次出现都计数。例如对已有一份引用的块调用 `touch(&[id, id])` 后，
计数为 3。空批次无效果。调用方须保证编号属于本池、计数不溢出、每次释放
都交还自己持有的引用。违反前置条件可能触发 panic，无效批次不保证回滚。

启用缓存时，通过第 5 节的 Manager 操作。它私有地持有池和索引，决定计数
降到零的块进入空闲栈还是驱逐候选集合。

### 相关 Rust 实现

- [TGI RadixAllocator](https://github.com/huggingface/text-generation-inference/blob/main/backends/v3/src/radix.rs)
  从空闲向量末尾批量分配，不足时从前缀树回收。这里也先用空闲栈，驱逐策略由
  前缀索引单独维护。
- [Wasmtime 的索引分配器](https://github.com/bytecodealliance/wasmtime/blob/main/crates/wasmtime/src/runtime/vm/instance/allocator/pooling/index_allocator.rs#L114-L150)
  用槽位编号链接可复用的实例槽，适合按模块亲和性选择槽位。
- [DenseSlotMap](https://github.com/orlp/slotmap/blob/master/src/dense.rs#L373-L386)
  用反向下标支持从紧密数组中移除任意项。这里的空闲栈无需按编号移除。
- [rCore bitmap-allocator](https://github.com/rcore-os/bitmap-allocator/blob/master/src/lib.rs#L106-L161)
  通过分层位图定位空闲位置。若栈的内存开销成为瓶颈，可评估这种表示。

## 4. PrefixCache

```rust
pub struct CacheKey {
    pub group_id: usize,
    pub hash: Vec<u8>,
}

impl PrefixCache {
    pub fn new() -> Self;
    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    pub fn publish(&mut self, key: CacheKey, id: BlockId);
    pub fn evict(&mut self, id: BlockId);
}
```

`CacheKey` 包含前缀哈希和缓存组标识。索引初始为空，所有操作都不改变引用计数。

- `lookup` 枚举该键的所有副本，每个编号最多返回一次。未命中时迭代器为空。
- `publish` 添加一对键和编号。重复发布同一配对幂等，已有副本不受影响。
- `evict` 移除指定编号关联的所有键，保留同一键的其他副本。编号未发布时无效果。

[前缀索引](../src/prefix.rs) 的正向表用 `HashSet<BlockId>` 保存每个键的副本。
只有插入新副本时才把键追加到反向表中的 `Vec<CacheKey>`，所以每个块的别名
不会重复。驱逐时取出该块的所有别名，逐个删除对应副本。最后一个副本被驱逐时
删除该键。

### 缓存块的驱逐顺序

索引为每个可驱逐的物理编号保留一个候选位置，多个别名不重复计数。
候选使用 `hashlink::LinkedHashSet`，按最后一次释放的先后顺序排列。
`lookup` 只探测。真正命中时，Manager 通过 `touch` 移除候选。再次归零时
加入末尾。仅在需要新块且空闲栈容量不足时，从最早归还的候选开始回收。

## 5. KVCacheManager

```rust
impl KVCacheManager {
    pub fn new(num_blocks: usize) -> Self;
    pub fn block(&self, id: BlockId) -> Option<&Block>;
    pub fn blocks(&self, req: RequestId) -> &[Option<BlockId>];
    pub fn num_free(&self) -> usize;
    pub fn num_evictable(&self) -> usize;
    pub fn num_available(&self) -> usize;

    pub fn allocate(
        &mut self, req: RequestId, index: usize, n: usize,
    ) -> Option<Vec<BlockId>>;
    pub fn touch(&mut self, req: RequestId, index: usize, ids: &[BlockId]);
    pub fn remove(&mut self, req: RequestId, index: usize) -> Option<BlockId>;
    pub fn free(&mut self, req: RequestId);

    pub fn start_task(&mut self, task: TaskId, ids: Vec<BlockId>) -> bool;
    pub fn finish_task(&mut self, task: TaskId) -> bool;

    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    pub fn publish(&mut self, key: CacheKey, id: BlockId);
    pub fn evict(&mut self, id: BlockId);
}
```

### 请求和任务的生命周期

- `allocate(req, index, n)` 分配新块并写入请求。`touch(req, index, ids)`
  按给定顺序绑定已有引用的块或当前前缀命中块。两个方法都要求 `index` 不小于
  当前逻辑长度，且追加后的长度能用 `usize` 表示。跳过的位置补 `None`。
- `blocks(req)` 对未知请求返回空切片。`remove(req, index)` 释放指定位置，
  留下不可重新绑定的空洞。返回的编号不携带引用。空洞或越界返回 `None`。
- `free(req)` 删除整条请求记录，按逻辑位置顺序释放非空引用。未知请求无效果。
  请求结束后可以从位置零重新使用该请求编号。
- `start_task(task, ids)` 独立持有使用中或可驱逐的块。任务编号已在使用时返回
  `false`，原记录和计数不变。`finish_task(task)` 释放该任务的所有引用，
  未登记的任务返回 `false`。调用方须确保旧完成通知不会误用新任务的编号。

每次调度操作结束时，每个块恰好处于一种状态。

| 状态 | 引用计数 | 前缀索引 | 可分配容量 |
| --- | --- | --- | --- |
| 使用中 | 大于零 | 可有可无 | 不计入 |
| 可驱逐 | 零 | 有 | 计入 `num_evictable()` |
| 完全空闲 | 零 | 无 | 计入 `num_free()` |

```text
ref_cnt = 请求槽位中该编号出现的次数 + 在途任务独立持有的引用数
num_available = num_free + num_evictable
```

- 持有引用且整个块已写完时才能 `publish`。共享块只读，独占块若要覆盖
  已发布的内容，须先调用 `evict`。
- 最后一份引用释放时，有缓存键的块进入驱逐候选集合。其他块直接回到空闲栈。
- `touch` 可以增加已有引用，也可以重新占用命中的可驱逐块。完全空闲的块
  没有可复用的内容，对它调用 `touch` 会触发 panic。
- 显式 `evict(id)` 清除该块的所有键。可驱逐块立即回到空闲栈。使用中的块
  保留原引用，待最后一次释放后才能入栈。

### 只回收缺少的块

`allocate(req, index, n)` 先检查总容量。若 `n > num_available()`，返回 `None`，
保留所有引用、缓存键及驱逐顺序。否则只回收 `max(0, n - num_free())` 个候选。
每个候选先清除所有键，再进入空闲栈。最后由池一次取出 n 个块。

例如有 2 个完全空闲块、3 个可驱逐块。申请 2 个块保留全部前缀，申请 4 个块
仅驱逐两个最早归还的缓存块，申请 6 个块直接失败。这三个例子分别从同一状态出发。

### Prefill 命中前缀，decode 扩展尾部

先选中命中块并检查容量，再调用 `touch`，最后分配新块。新增块和命中列表中
去重后的可驱逐块都会占用可用容量。多个副本可选时，优先复用已有引用的块。
下例为新请求绑定一个前缀块，再分配两个新块。

```rust
fn prefill(
    manager: &mut KVCacheManager, req: RequestId, key: &CacheKey,
) -> Option<Vec<BlockId>> {
    let hit = manager.lookup(key)
        .min_by_key(|&id| manager.block(id).unwrap().ref_cnt() == 0)?;
    let needed = 2 + usize::from(manager.block(hit)?.ref_cnt() == 0);
    if manager.num_available() < needed {
        return None;
    }

    manager.touch(req, 0, &[hit]);
    manager.allocate(req, 1, 2)
}
```

`lookup` 不增加引用。若探测后可能发生驱逐或复用，上层须在绑定前重新确认
键与编号仍然匹配。上例在未命中或容量不足时保持原状态。一般情况下，多次
Manager 调用分别生效，后续分配失败不会撤销先前成功的 `touch`。

| 推理场景 | 上层操作 |
| --- | --- |
| Decode 跨过块边界 | 在 `blocks(req).len()` 处调用 `allocate` |
| 请求分叉 | 用子请求编号调用 `touch` 绑定共享的完整只读块 |
| 滑动窗口前移 | 确认设备不再依赖该位置的请求引用后调用 `remove` |
| 请求完成、抢占或取消 | 确认独立任务已登记且请求不再使用这些块后调用 `free(req)` |

### Offload 跨越请求结束

```rust
fn offload(key: CacheKey) {
    let mut manager = KVCacheManager::new(1);
    let id = manager.allocate(1, 0, 1).unwrap()[0];
    manager.publish(key.clone(), id);
    assert!(manager.start_task(7, vec![id]));
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 2);

    manager.free(1);
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 1);
    assert!(manager.allocate(2, 0, 1).is_none());

    // 设备确认任务 7 已完成。
    assert!(manager.finish_task(7));
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 0);
    assert_eq!(manager.num_evictable(), 1);
    assert_eq!(manager.lookup(&key).next(), Some(id));
    assert_eq!(manager.allocate(2, 0, 1).unwrap(), [id]);
    assert!(manager.lookup(&key).next().is_none());
    manager.free(2);
}
```

## 验证范围

### 引用计数等于实际持有次数

[所有权证明](../src/ownership.rs) 将每个 Rust `HashMap` 的数学视图中所有向量的
元素按出现次数相加，得到多重集合 `occurrences`。定义只依赖两个实际字段。
没有运行时影子计数，也没有从 `ref_cnt` 反推引用关系。

```text
actual_refs(b) = occurrences(req_to_blocks).count(Some(b))
               + occurrences(in_flight).count(b)

∀ b. pool.refs(b) = actual_refs(b)
```

`split_row` 对有限映射的大小归纳，证明任意一行的贡献都能从总数中单独分离。
修改请求或任务只需证明这一行改变了多少次引用，并保证其他行不变。
`None` 不会匹配 `Some(b)`，所以补空洞、重复移除空洞都不影响计数。
这些计算只在验证时使用。

[Manager](../src/manager.rs) 的 `consistent()` 在存储不变量上增加上述等式。
`block(id)` 的后置条件将实际返回的块计数与 `actual_refs(id)` 直接关联。
`live_iff_owned` 进一步证明，计数大于零当且仅当至少一个请求位置或任务记录
包含该块，且所有这样的编号都有效。因此所有请求与任务记录清空后，即使前缀
索引保留缓存，池中也不再有正引用计数。

### 三个模块共享的状态不变量

[Manager](../src/manager.rs) 的 `consistent()` 直接读取 Rust 字段的数学视图。
令 F 是 [BlockPool](../src/pool.rs) 的空闲栈，Q 是 [PrefixCache](../src/prefix.rs)
按归还顺序维护的候选队列。对任意物理编号 b 和任意缓存键 k，要求以下条件同时成立。

```text
b ∈ hits(k)  ⇔  b ∈ dom(links) ∧ k ∈ links[b]
b ∈ dom(links)  ⇒  valid(b)
b ∈ F  ⇔  valid(b) ∧ refs(b) = 0 ∧ b ∉ dom(links)
b ∈ Q  ⇔  refs(b) = 0 ∧ b ∈ dom(links)
```

`hits` 和 `links` 分别来自正向表和反向表。两个方向都没有空条目，每个别名
列表、F 和 Q 各自没有重复项。两条等价式保证 F 与 Q 互斥，也保证没有零引用块
遗漏在两个集合之外。因此 `num_available()` 恰好等于池内零引用块的数量，
且不超过物理块总数。`hit_is_reusable` 证明每个命中的编号都有效，且不在 F 中。

### 如何保持不变量

`KVCacheManager::new` 建立初始状态。每个修改状态的公开方法都以
`consistent()` 为前置条件和后置条件。由此对任意有限次符合调用契约的操作归纳，
每次返回后都能继续使用这个不变量。方法内部移交编号时允许短暂的中间状态，
期间调用方无法访问 Manager 的内部状态。

| 操作 | Verus 检查的关键性质 |
| --- | --- |
| `publish` | 只发布持有引用的块。正向表插入新配对时才更新反向表，引用数和队列不变 |
| `touch` | 追加到请求，每次出现加一。零引用的命中块退出 Q，所有前缀关联保留 |
| `remove` | 只清除目标位置，原来有块时才减一 |
| `free` | 删除指定请求，每个非空位置减一，其他请求和任务保持不变 |
| `start_task` | 新任务每个编号加一。已有任务不能被覆盖 |
| `finish_task` | 删除指定任务，每次出现减一。重复完成不再释放 |
| `evict` | 删除目标块的全部别名，保留其他副本。只有原来在 Q 中的块回到 F |
| `allocate` | 成功时移除 Q 的前缀，长度恰好等于缺口。向请求追加并返回 n 个不同的原零引用块，各有一份引用且没有旧键。其余块的引用和键不变 |
| 分配失败 | 当且仅当 n 大于可用容量时返回 `None`，整个 Manager 状态不变 |

批量增加和释放引用的循环不变量用已处理编号的多重集合描述计数差。
仅在最后一份引用释放时，根据是否有键加入 Q 的末尾或压入 F。
驱逐循环中，目标编号仍能命中的键恰好是还没处理的别名，其他编号的关联保持不变。
单独使用 `BlockPool` 时，`uncached()` 进一步要求所有零引用块都在 F 中。

### 前提与验证边界

- 使用 vstd 对标准容器的规格。`key_model()` 显式要求 `BlockId` 和 `CacheKey`
  满足 vstd 的哈希键契约。键的相等性按物理编号或缓存组与哈希字节验证。
- [Candidates](../src/candidates.rs) 是 `hashlink::LinkedHashSet` 的薄封装。
  Verus 依赖其构造、长度、读取队首、插入和删除五个操作的顺序语义。
  这些库操作的内部实现没有经过本项目证明。
- `lookup_set` 验证查询得到的副本集合。公开 `lookup` 的迭代器适配和
  `Default` 到 `new` 的转发在验证范围之外。
- 调用方须遵守追加位置、编号有效性及计数不溢出等前置条件。无效输入可能触发
  panic，证明不覆盖 panic 后的状态。前缀命中结果须仍有效。
- 等式覆盖 Manager 中登记的所有引用。调度器负责在设备使用期间保留请求引用或
  登记独立任务，并在收到完成通知后释放。证明不覆盖漏登记、任务最终能否完成、
  GPU 执行时序或哈希和实际 KV 内容的对应关系。

[集成测试](../tests/lifecycle.rs) 用真实容器覆盖命中后重新占用、移除队列中间的块、
多个副本及别名、容量不足、滑动窗口和传输期间的引用。

从 `rust/src/kv-cache` 运行以下命令。验证使用 Verus `0.2026.12.20.7c69201`
自带的 `cargo-verus` 和 Rust `1.100.1`，通过 Cargo 解析依赖。

```sh
cargo test --locked -p vllm-kv-cache
cargo clippy --locked -p vllm-kv-cache --all-targets -- -D warnings
cargo +1.100.1 verus verify --locked -p vllm-kv-cache
```
