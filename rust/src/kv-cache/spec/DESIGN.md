# Rust KV Cache 设计与接口

`vllm-kv-cache` 管理单线程调度下的完整块元数据。三个模块只共用池内物理编号 `BlockId`。
上层 KV Cache Manager 负责组合操作，并为每个物理池配一个独立的前缀索引。

| 模块 | 管理的关系 |
| --- | --- |
| `BlockTable` | 一个请求在一个缓存组内的逻辑位置 → 物理编号或空洞 |
| `BlockPool` | 物理编号 → `Block` 及其引用计数 |
| `PrefixCache` | 前缀缓存键 → 持有该内容的物理编号集合 |

## 设计边界

物理块是否可分配、一个请求在什么位置使用它、它的内容能否命中前缀，是三个
独立的问题。例如请求结束后，物理块可以同时处于空闲集合和前缀索引中。
此时 Offload 可以临时持有该块，整个过程都无需请求表。

本 crate 提供三个模块和组合分配函数。上层负责计算前缀哈希、选择缓存组、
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

## 2. BlockTable

```rust
impl BlockTable {
    pub fn new() -> Self;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn get(&self, index: usize) -> Option<BlockId>;
    pub fn slots(&self) -> &[Option<BlockId>];

    pub fn append(&mut self, index: usize, ids: &[BlockId]);
    pub fn remove(&mut self, index: usize) -> Option<BlockId>;
}
```

[块表](../src/table.rs) 只保存 `Vec<Option<BlockId>>`。可独立创建空表。所有操作只改变或读取映射，
不检查编号所属的池，也不改变引用计数。

- `len` 和 `slots` 包含空洞。`get` 对空洞或越界返回 `None`。
- `append` 要求 `index >= len()` 且 `index + ids.len()` 不溢出。从旧表尾到
  `index` 之间补空洞，再按输入顺序追加编号。例如空表调用
  `append(2, &[a, b])` 得到 `[None, None, Some(a), Some(b)]`。
- `remove` 移出编号并留下空洞，不改变长度或其他逻辑位置。空洞或越界返回
  `None`。移出编号后，调用方接管原引用。

`is_empty` 表示逻辑长度为零。删除最后一个有效映射后，已占用的逻辑位置仍然存在。
同一张表的逻辑长度单调不减。已有映射只能被移除，移除后不能重新填充。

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

`new(num_blocks)` 只接收物理块数量。池为每个块分配池内唯一的 `BlockId`，
编号可以不连续。所有块初始空闲，`num_free() == num_blocks`。
`new(0)` 创建空池。对未知编号，`block` 返回 `None`，`is_free` 返回 `false`。

| 操作 | 每个物理块的计数变化 | 空闲集合 |
| --- | --- | --- |
| `allocate(n)` | 选取 n 个不同的空闲块，各从 0 到 1 | 移出 |
| `touch(ids)` | 每出现一次加 1 | 从 0 变为正数时移出 |
| `free(ids)` | 每出现一次减 1 | 降到 0 时加入 |

`allocate` 返回的每个编号已对应一份引用。容量不足返回 `None`，池保持原状。
`allocate(0)` 返回 `Some(Vec::new())`。空批次的 `touch` 和 `free` 无效果。

`touch` 和 `free` 按出现次数处理重复编号。例如对空闲块调用
`touch(&[id, id])` 后计数为 2，只移出一次。`free(&[id])` 后计数为 1，仍不可分配。

调用方须使用本池的有效编号，保证计数不溢出，且每次 `free` 都交还自己持有的
一份引用。池只能看到总数，无法仅凭编号区分持有者。对池内编号，`is_free(id)` 等价于
`ref_cnt == 0`。空闲编号在 `free` 中恰好出现一次，其他编号不在其中。

[当前实现](../src/pool.rs) 使用向量下标作为编号，容量上限为 `u32::MAX`。
调用方不能依赖编号连续或分配顺序。

`append` 的位置非法、`touch` 或 `free` 使用未知编号、计数溢出或下溢均违反
接口前置条件，会触发 panic。上层不能依赖无效批次回滚。正常的容量不足返回
`None`，适合调度器重新选择请求。

### 为什么用稀疏集合

普通空闲栈可以批量取块和归还块。这里还需要按编号重新占用任意空闲块。
例如空闲集合的内部顺序为 `[a, b, c, d]`，前缀命中 `b` 时，只能取出 `b`。
设计不要求保留其他空闲块的相对顺序。

- `free: Vec<BlockId>` 紧密存储所有空闲编号。`allocate(n)` 从末尾用
  `split_off` 一次取出 n 个编号。剩余编号的位置不变。
- `position: Vec<u32>` 记录空闲编号对应的下标。对每个有效下标 j，
  `position[free[j]] == j`。占用期间不读取该块的反向下标。
- `touch(&[b])` 首次占用时用 `swap_remove` 得到 `[a, d, c]`，只更新
  `position[d]`。最后一次 `free(&[b])` 把 b 追加到末尾并记录新下标。

两张数组合计每块占用 8 字节的元素空间。批处理成本与输入长度成正比。
刚释放的缓存块可能马上被分配给新内容，即使还有其他空闲块。当前设计保证
前缀命中的内容有效，不保证缓存保留时间或淘汰顺序。

### 相关 Rust 实现

- [TGI RadixAllocator](https://github.com/huggingface/text-generation-inference/blob/main/backends/v3/src/radix.rs)
  从空闲向量末尾批量分配，不足时从前缀树驱逐。这里允许已缓存的块直接进入
  空闲集合，因此命中时还需要按编号删除。
- [Wasmtime 的索引分配器](https://github.com/bytecodealliance/wasmtime/blob/main/crates/wasmtime/src/runtime/vm/instance/allocator/pooling/index_allocator.rs#L114-L150)
  用槽位编号链接可复用的实例槽，支持按模块亲和性选择。需要维护复用顺序时
  可以采用这种结构，Rust 节点之间无需互相借用。
- [DenseSlotMap](https://github.com/orlp/slotmap/blob/master/src/dense.rs#L373-L386)
  删除紧密数组中的元素后修复被移动项的下标。这里沿用这个操作，物理编号保持不变。
- [rCore bitmap-allocator](https://github.com/rcore-os/bitmap-allocator/blob/master/src/lib.rs#L106-L161)
  通过分层位图定位空闲位置，也能按范围移除。若空闲集合的内存开销成为瓶颈，
  可评估这种表示。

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

[前缀索引](../src/prefix.rs) 用两个哈希表分别维护键到编号集合、编号到键集合
的映射。按编号驱逐时只访问关联键，最后一个副本被驱逐时删除空集合。正反两个方向
必须一致，即按键能查到某个编号，当且仅当按该编号能查到这个键。

## 5. 上层如何组合接口

Manager 负责把表、任务和索引关联到正确的物理池。每次调度操作结束时，
每个块的引用计数都应满足以下关系。

```text
ref_cnt = 请求表中该编号出现的次数 + 在途任务独立持有的引用数
```

索引命中的物理块必须包含对应前缀在该位置的完整 KV。上层持有有效引用并确认
整个块的 KV 已就绪后才可发布。共享块只读，独占块若要覆盖已发布的内容，须先
调用 `evict`。最后一次 `free` 保留索引，后续请求仍可命中。

### 为新内容分配时清除旧索引

[`allocate_fresh`](../src/lib.rs) 将分配和驱逐放在同一个操作中。取得编号后，先清除它们关联的旧键，
再返回给调用方。期间不能插入查询、让出调度权或写入新内容。

```rust
pub fn allocate_fresh(
    pool: &mut BlockPool, cache: &mut PrefixCache, n: usize,
) -> Option<Vec<BlockId>> {
    let ids = pool.allocate(n)?;
    for &id in &ids {
        cache.evict(id);
    }
    Some(ids)
}
```

分配失败时池和索引都保持原状。关闭前缀缓存时，上层可以直接调用 `pool.allocate`。

### Prefill 命中前缀，decode 扩展尾部

调度时先确认命中和容量，再 `touch` 命中块，最后为新内容分配块。所需空闲块数
等于命中列表中不同的空闲物理块数加上新增块数。顺序颠倒可能覆盖本轮要读的前缀。
下面以一个前缀块和两个新块为例。多个副本可选时，优先复用已被持有的块。

```rust
fn prefill(
    pool: &mut BlockPool, cache: &mut PrefixCache, key: &CacheKey,
) -> Option<BlockTable> {
    let hit = cache.lookup(key).min_by_key(|&id| pool.is_free(id))?;
    let needed = 2 + usize::from(pool.is_free(hit));
    if pool.num_free() < needed {
        return None;
    }

    pool.touch(&[hit]);
    let fresh = allocate_fresh(pool, cache, 2).expect("capacity checked");
    let mut table = BlockTable::new();
    table.append(0, &[hit]);
    table.append(1, &fresh);
    Some(table)
}

// 调用方已确认设备不再访问该请求的块。
fn finish(pool: &mut BlockPool, table: BlockTable) {
    let ids: Vec<_> = table.slots().iter().flatten().copied().collect();
    pool.free(&ids);
}
```

`lookup` 不占用块。若探测后可能发生驱逐或复用，上层须在 `touch` 前重新确认
键与编号仍然匹配。多个组共用一个池时，先汇总各组需求并保护所有命中块，
再分配新块。容量不足或未命中时，上例直接返回，池和索引保持原状。

| 推理场景 | 上层操作 |
| --- | --- |
| Decode 跨过块边界 | `allocate_fresh` 后从表尾 `append`，已有块无需再次 `touch` |
| 请求分叉 | 对共享的完整只读块调用 `touch`，再将编号追加到子请求的表 |
| 滑动窗口前移 | `remove` 移出旧编号，确认设备不再访问后 `free` |
| 请求完成、抢占或取消 | 消费整张表，将每个非空位置的引用释放或转交给在途任务 |

### Offload 独立持有空闲缓存块

即使所有请求都已结束，Offload 仍可选中一个空闲缓存块。传输期间需保护该块，
整个过程无需创建请求表。

```rust
fn offload(key: CacheKey) {
    let mut pool = BlockPool::new(1);
    let mut cache = PrefixCache::new();
    let ids = allocate_fresh(&mut pool, &mut cache, 1).unwrap();
    let id = ids[0];
    // 完整块写入完成后发布，随后请求结束。
    cache.publish(key.clone(), id);
    pool.free(&ids);
    assert!(pool.is_free(id));

    let src = cache.lookup(&key).next().unwrap();
    pool.touch(&[src]);
    assert_eq!(pool.block(src).unwrap().ref_cnt(), 1);

    // 收到传输完成通知后归还。旧前缀仍可命中。
    pool.free(&[src]);
    assert_eq!(cache.lookup(&key).next(), Some(src));

    // 池只有一个块，分配给新内容时旧前缀失效。
    let next = allocate_fresh(&mut pool, &mut cache, 1).unwrap();
    assert!(cache.lookup(&key).next().is_none());
    pool.free(&next);
}
```

如果任务直接接管了请求移出的引用，就只需延迟 `free`。只有新增一份独立引用时
才调用 `touch`。直接丢弃非空表或传输记录会漏减计数，取消路径也必须回收引用。

## 验证范围

[块表](../src/table.rs) 的 Verus 规格将实际存储映射到 `Seq<Option<BlockId>>`。
`append` 的后置条件分别约束原有位置、补齐的空洞和追加的编号。`remove` 的
后置条件只允许目标位置变为空洞。两者共同保证已有逻辑位置不会被重新绑定。

[块记录](../src/pool.rs) 的 Verus 规格约束单块计数变化。增减操作保留编号，
且返回值准确标识从零开始占用或最后一次归还。`remove_free` 的证明假定反向
下标正确且目标块空闲，证明执行后反向下标仍然正确，恰好移除目标块，其他块
的集合成员关系保持不变。

[集成测试](../tests/lifecycle.rs) 覆盖批量引用计数、空闲集合、前缀副本与别名、
滑动窗口、传输期间保留引用和物理块复用。整个池的批量操作、前缀双向索引和上层组合契约
尚未经过 Verus 证明。

从 `rust/src/kv-cache` 目录运行以下命令。Verus 版本为 `0.2026.12.20.7c69201`。

```sh
cargo test --locked -p vllm-kv-cache
cargo clippy --locked -p vllm-kv-cache --all-targets -- -D warnings
verus --crate-type lib src/lib.rs
```
