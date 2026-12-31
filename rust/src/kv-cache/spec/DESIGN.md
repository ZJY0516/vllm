# Rust KV Cache 设计与接口

调度、请求状态与物理池的组合见 [KVCacheManager 的数学语义](MANAGER.md)。
物理池的抽象行为与完备性证明见[资源 ADT](ADT.md)。

`vllm-kv-cache` 管理单线程调度下的完整块元数据。每个 `KVCacheManager`
管理一组固定策略、一个物理池和一份前缀索引。调度器持有请求状态和异步任务的引用。

| 模块 | 管理的关系 |
| --- | --- |
| `KVCacheManager` | 协调调度准入、引用计数、前缀复用和驱逐 |
| `RequestCache` | 每组逻辑位置、进度、就绪标记和待提交工作 |
| `CachePolicy` | 每组读写需求及过期边界 |
| `BlockPool` | 物理编号 → `Block` 及其引用计数 |
| `PrefixCache` | 前缀缓存键 → 持有该内容的物理编号集合 |

## 设计边界

物理块是否可分配、一个请求在什么位置使用它、它的内容能否命中前缀，是三个
独立的问题。例如请求结束后，已缓存的块仍可命中。只有完全空闲的块不足时才回收它。
此时 Offload 可以临时持有该块，无需创建请求。

调度器给出每组 token 范围、计算前缀哈希并确认设备工作已完成。
管理器按各组策略计算逻辑块号并更新绑定。下文以省略方法体的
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

## 2. 引用凭证

普通 Rust 构建中，[KVCacheManager](../src/manager.rs) 只保存两个字段。

```rust
pub struct KVCacheManager {
    pool: BlockPool,
    cache: PrefixCache,
}
```

按[资源 ADT 的调用契约](ADT.md#在途任务的调用契约)，异步任务在提交前保存
实际访问的 `BlockId`，并独立持有每个块的引用。请求仍需保留绑定时，先调用
`touch` 取得新引用交给任务。请求放弃绑定时，也可直接转交原引用，避免双方
重复归还。任务不再查询请求映射，确认设备停止访问后才归还自己的引用。
Manager 无需登记请求或任务编号。

Verus 通过 `#[verus_spec(with ...)]` 为调用增加只在验证时存在的
`Tracked<Permits>`。一个批次按块号的**出现次数**持有凭证。例如 `[a, b, a]`
携带两份 a 和一份 b。凭证绑定到签发它的 Manager 实例，不能复制或跨池使用。
复制块号不会复制凭证。

| 操作 | 凭证变化 |
| --- | --- |
| `allocate(n)` | 成功时为每个新块签发一份。失败时返回空凭证批次 |
| `touch(ids)` | 每次出现都签发一份，允许同一编号重复出现 |
| `publish(key, id)` | 借用包含该块的凭证，发布后仍由调用方持有 |
| `free(ids)` | 消耗同一池中与 ids 多重集合完全相等的一批凭证 |
| 查询和驱逐 | 不签发也不消耗凭证 |

调用方可以移动整批凭证，也可以用 `MultisetToken::remove` 取出一份，再用
`insert` 放进同一池的另一批凭证。拆分和合并只改变凭证归属，不改变引用计数。
因此滑动窗口可以仅归还过期部分，同一批块也可以按不同于分配时的顺序归还。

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
    pub fn lookup(&self, key: &CacheKey) -> Option<BlockId>;
    pub fn publish(&mut self, key: CacheKey, id: BlockId);
    pub fn evict(&mut self, id: BlockId);
}
```

`CacheKey` 包含前缀哈希和缓存组标识。索引初始为空，所有操作都不改变引用计数。

- `lookup` 返回一个匹配的物理编号。存在多个副本时不保证选择顺序。
  驱逐一个副本后，只要仍有副本就会命中。全部失效后才返回 `None`。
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

### 请求接口

创建管理器时按组号传入策略，统一检查块宽和注意力参数。同一管理器下的
所有请求共享这份配置。不同管理器可以选择不同的组数、注意力模式和块宽。

调度器保存每个请求的 [RequestCache](../src/request.rs)，让同一物理池上的
请求交错执行。管理器只借用本次操作的请求。每个请求的
[稀疏映射](../src/slots.rs) 在每个已绑定位置保存编号和初始化标记。
各组的逻辑长度和 token 进度按请求独立维护，所有组共享一次准备结果。

```rust
pub type Position = (usize, usize);
pub enum Pattern { Full, Sliding(usize), Chunked(usize), Recurrent }
pub struct CachePolicy { pub pattern: Pattern, pub width: usize }
pub struct Step { pub end: usize, pub limit: usize, pub checkpoints: Vec<usize> }
pub struct Grant { pub positions: Vec<Position>, pub blocks: Vec<BlockId> }

impl RequestCache {
    pub fn cursor(&self) -> &[usize];
    pub fn block(&self, p: Position) -> Option<BlockId>;
    pub fn is_pending(&self) -> bool;
}

impl KVCacheManager {
    pub fn new(num_blocks: usize, policies: Vec<CachePolicy>) -> Self;
    pub fn open(&self, prefix: Vec<usize>) -> RequestCache;
    pub fn prepare(&mut self, q: &mut RequestCache, steps: Vec<Step>) -> Option<Grant>;
    pub fn commit(&self, q: &mut RequestCache);
    pub fn abort(&self, q: &mut RequestCache);
    pub fn clear(&mut self, q: &mut RequestCache);
    pub fn reuse(&mut self, q: &mut RequestCache, p: Position, k: &CacheKey, x: BlockId);
    pub fn publish_prefix(&mut self, q: &RequestCache, p: Position, k: CacheKey);
    pub fn evict_prefix(&mut self, q: &RequestCache, x: BlockId);
}
```

- `open` 为每组接收一个完整前缀块数。初始进度为 `prefix[g] * policies[g].width`。
  请求只能交回创建它的管理器。恢复位置初始为空。用 `manager.lookup(&key)` 查询，
  命中后调用 `manager.reuse(&mut q, p, &key, id)` 复查键与编号的关联并取得引用。
  查询只读物理索引，无需传入请求。
- 每个 `Step` 从该组当前进度开始，`end` 和 `limit` 都是绝对 token
  位置的开区间上界。循环状态组的检查点用 token 下标表示。
- `Some(grant)` 中两个向量按下标配对，只列新增绑定。两者为空也需提交或取消。
  `None` 表示本次调度无法满足，调用方可调整工作后重试。
- 调用方在设备完成写入后提交，取消前须确保不会再写且旧历史仍有效。
  复用、发布、驱逐和清空要求请求空闲。结束请求前调用 `clear` 归还所有绑定。
  直接丢弃请求不会归还引用。
- 下列物理接口仍用于独立资源操作。在组合协议内，请求持有的绑定由请求接口
  统一管理。异步任务按约定另行取得和归还引用。调用方不得绕过协议改变待写块的
  引用或可见性。[请求测试](../tests/request.rs) 演示了完整的调用顺序。

### 物理接口

```rust
impl KVCacheManager {
    pub fn block(&self, id: BlockId) -> Option<&Block>;
    pub fn num_free(&self) -> usize;
    pub fn num_evictable(&self) -> usize;
    pub fn num_available(&self) -> usize;

    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>>;
    pub fn touch(&mut self, ids: &[BlockId]);
    pub fn free(&mut self, ids: &[BlockId]);

    pub fn lookup(&self, key: &CacheKey) -> Option<BlockId>;
    pub fn publish(&mut self, key: CacheKey, id: BlockId);
    pub fn evict(&mut self, id: BlockId);
}
```

### 引用的生命周期

- `allocate(n)` 返回 n 个可写块。上层把编号写入相应的逻辑位置。
- `touch(ids)` 为使用中的块或仍然命中的缓存块增加引用。调用方须保证计数不溢出。
- `free(ids)` 按给定顺序逐份释放。调用方只能释放自己持有的引用。
  重复释放同一份引用违反契约。空批次无效果。

每次调度操作结束时，每个块恰好处于一种状态。

| 状态 | 引用计数 | 前缀索引 | 可分配容量 |
| --- | --- | --- | --- |
| 使用中 | 大于零 | 可有可无 | 不计入 |
| 可驱逐 | 零 | 有 | 计入 `num_evictable()` |
| 完全空闲 | 零 | 无 | 计入 `num_free()` |

```text
ref_cnt = 已签发且尚未归还的该块凭证数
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

`allocate(n)` 先检查总容量。若 `n > num_available()`，返回 `None`，
保留所有引用、缓存键及驱逐顺序。否则只回收 `max(0, n - num_free())` 个候选。
每个候选先清除所有键，再进入空闲栈。最后由池一次取出 n 个块。

例如有 2 个完全空闲块、3 个可驱逐块。申请 2 个块保留全部前缀，申请 4 个块
仅驱逐两个最早归还的缓存块，申请 6 个块直接失败。这三个例子分别从同一状态出发。

### Prefill 命中前缀，decode 扩展尾部

先选中命中块并检查容量，再调用 `touch`，最后分配新块。新增块和命中列表中
去重后的可驱逐块都会占用可用容量。
下例为新请求绑定一个前缀块，再分配两个新块。

```rust
fn prefill(manager: &mut KVCacheManager, key: &CacheKey) -> Option<Vec<BlockId>> {
    let hit = manager.lookup(key)?;
    let needed = 2 + usize::from(manager.block(hit)?.ref_cnt() == 0);
    if manager.num_available() < needed {
        return None;
    }

    manager.touch(&[hit]);
    let mut blocks = vec![hit];
    blocks.extend(manager.allocate(2).expect("capacity checked"));
    Some(blocks)
}
```

`lookup` 不增加引用。若探测后可能发生驱逐或复用，上层须在绑定前重新确认
键与编号仍然匹配。上例在未命中或容量不足时保持原状态。一般情况下，多次
Manager 调用分别生效，后续分配失败不会撤销先前成功的 `touch`。

| 推理场景 | 上层操作 |
| --- | --- |
| Decode 跨过块边界 | 将 `allocate` 返回的编号追加到请求 |
| 请求分叉 | 对共享的完整只读块调用 `touch`，把新引用交给子请求 |
| 滑动窗口前移 | 请求移出过期位置并归还自己的引用，在途任务继续持有独立引用 |
| 请求完成、抢占或取消 | 只归还请求仍持有的引用，任务按设备完成信号独立归还 |

### Offload 跨越请求结束

```rust
fn offload(key: CacheKey) {
    let mut manager = KVCacheManager::new(1, vec![]);
    let request = manager.allocate(1).unwrap();
    let id = request[0];
    manager.publish(key.clone(), id);
    let transfer = [id];
    manager.touch(&transfer);
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 2);

    manager.free(&request);
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 1);
    assert!(manager.allocate(1).is_none());

    // 设备确认传输已完成。
    manager.free(&transfer);
    assert_eq!(manager.block(id).unwrap().ref_cnt(), 0);
    assert_eq!(manager.num_evictable(), 1);
    assert_eq!(manager.lookup(&key), Some(id));
    let next = manager.allocate(1).unwrap();
    assert_eq!(next, [id]);
    assert!(manager.lookup(&key).is_none());
    manager.free(&next);
}
```

## 验证范围

### 从可执行代码到组合语义

验证构建直接引入 [adt.rs](adt.rs)。[refinement.rs](../src/refinement.rs)
给出抽象函数。物理块号映射为自然数，`ref_cnt` 映射为多重集中的出现次数，
反向索引的所有别名构成缓存关系。键按组号和字节串单射编码。
这个编码只存在于证明中。它保留给定键的相等性，实际内容到摘要的映射仍由调用方保证。

`RequestCache` 对应组合规格的 `Session`，其中 `RequestLayout` 只描述逻辑长度和绑定。
验证时，`Ghost<Config>` 将管理器的组策略和请求的前缀键函数组合起来。
`valid` 要求其中的策略等于管理器的策略，`same_manager` 保证操作前后池身份和策略不变。
普通 Rust 构建会擦除该证明字段，每个请求无需复制策略。

`represents` 要求物理池一致、每个请求的凭证对应其绑定、所有请求与外部引用
共同满足全局不变量。证明中的请求序列记录调用方持有的对象。运行时没有请求注册表。

1. `new` 建立空池，`open` 建立 `Session::open_at`。`start` 证明对任意匹配配置的
   请求集合，初态等于组合规格的 `open`，原有引用归外部持有。
2. [策略](../src/policy.rs) 计算输入、写入、预留和过期边界。
   [预检](../src/request/preview.rs) 只在临时表中扣减过期绑定的引用。
   每次扣减对应 `Take`，归零时才增加可用容量。其他请求或任务的引用仍然生效。
3. [计划](../src/request/plan.rs) 证明成功等价于 `fits`。扫描过的位置均满足
   输入和独占条件，收集的位置无重复，恰好等于已扫描范围内的 `missing`。
   [执行](../src/request/apply.rs) 在此之后才归还引用、增长、分配和绑定。
   拒绝时两个 Rust 对象原样保留。成功时，按实际返回顺序配对的位置和编号满足
   `Backing::prepare`。证明允许被回收的编号立即再次分配。
4. [提交和取消](../src/request/finish.rs) 及[前缀操作](../src/request/cache.rs)
   与准备一样，方法的后置条件直接给出 `Session::step`，包含实际返回值。
   提交只扫描本次写入区间，预留部分不因提交变为可读。
5. `lift` 将任一方法的局部结果放回原请求序列，证明抽象后继满足
   `KVCacheManager::step` 和 `contract`，保持 `represents` 及已有的键一致性。
   逐步应用即可连接到 `history_iff`。`task_acquired`、`task_completed`
   分别把底层 `touch` 和 `free` 的计数变化接到任务边界。

精化方向是每个合法具体调用产生一个允许的抽象结果。分配器可以固定选块顺序。
准备成功与可行性之间额外证明了双向等价。合法调用须满足
[组合接口前提](MANAGER.md)、同池归属、整数表示范围与设备完成契约。
没有验证调度器调用方、实际张量、并发访问或分配失败导致的进程中止。

### 引用计数等于未归还的凭证数

[凭证状态机](../src/permits.rs) 用 Verus 的 `tokenized_state_machine!` 为每个
Manager 建立一个独立实例。证明分两步进行。

1. 状态机的 `outstanding` 由 Manager 独占，`permits` 以多重集合形式分给调用方。
   不变量 `exact` 要求两者相等。初始时两者为空。`issue` 同时增加相同的多重集合。
   `redeem` 消耗调用方交回的凭证，证明其数量不超过未归还量，再从两边扣除。
   `covers` 用借用的凭证证明该块仍有引用。
2. [Manager](../src/manager.rs) 的 `consistent()` 将状态机和 Rust 物理池关联。
   对任意块 b，每次公开操作正常返回时均有以下等式。

```text
pool.refs(b) = outstanding.count(b) = permits.count(b)
```

`free` 的公开契约只要求 Manager 一致、凭证来自本池且与传入编号逐项计数相等。
由凭证推出编号有效且释放量不会超过物理计数，再调用内部释放循环。
`block(id)` 的后置条件也把返回的实际计数直接关联到 `outstanding`。

[已验证的调用示例](../src/permits.rs) 中，`offload_round_trip` 用
`proof_with!` 接收分配和共享产生的两批凭证，发布时借用请求凭证，再分别归还。
Verus 检查计数依次为 1、2、1、0。普通 Rust 构建擦除这部分证明和状态机字段。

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
| `publish` | 借用凭证发布持有引用的块。正向表插入新配对时才更新反向表，引用数和队列不变 |
| `touch` | 每次出现加一并签发凭证。零引用的命中块退出 Q，所有前缀关联保留 |
| `free` | 每份凭证减一，批次中的重复编号按出现次数释放 |
| `evict` | 删除目标块的全部别名，保留其他副本。只有原来在 Q 中的块回到 F |
| `allocate` | 成功时移除 Q 的前缀，长度恰好等于缺口。返回 n 个不同的原零引用块，各有一份引用且没有旧键。其余块的引用和键不变 |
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
- `lookup` 验证了从内部副本集合选择一个编号的过程。其返回值满足资源 ADT，
  对任意允许查询的请求也满足 `Session::step`。`Default` 到 `new` 的转发在验证范围之外。
- 凭证证明依赖 Verus 状态机宏生成的令牌接口和 vstd 的 `MultisetToken` 规格。
  独立使用的 `BlockPool` 只验证数值契约。Manager 的池为私有字段。
- `Tracked` 禁止重复使用已移动的凭证，但允许丢弃凭证。丢弃不会执行 `free`，
  该引用仍计入未归还量，可能导致容量泄漏。证明不保证引用最终都会归还。
- 普通 Rust 调用方只传块号。它必须遵守相同的所有权契约。若两方共享一个块，
  其中一方错误地释放两次，单靠运行时计数无法识别第二次释放属于另一方。
  上层如何保存凭证、设备是否已完成访问以及哈希是否匹配实际内容都需另行验证。
- 调用方须保证编号和命中结果仍有效，计数不溢出。无效输入可能触发 panic，
  证明不覆盖 panic 后的状态。

[集成测试](../tests/lifecycle.rs) 用真实容器覆盖命中后重新占用、移除队列中间的块、
多个副本及别名、容量不足、滑动窗口和传输期间的引用。

从 `rust/src/kv-cache` 运行以下命令。验证使用 Verus `0.2026.12.20.7c69201`
自带的 `cargo-verus` 和 Rust `1.100.1`，通过 Cargo 解析依赖。

```sh
cargo test --locked -p vllm-kv-cache
cargo clippy --locked -p vllm-kv-cache --all-targets -- -D warnings
cargo +1.100.1 verus verify --locked -p vllm-kv-cache
```
