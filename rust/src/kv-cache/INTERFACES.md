# KV Cache 的 Rust 接口评审稿

本稿讨论单线程调度下的完整块前缀缓存。三个模块只共用池内物理编号 `BlockId`。
上层 KV Cache Manager 负责组合操作，并为每个物理池配一个独立的前缀索引。

| 模块 | 管理的关系 |
| --- | --- |
| `BlockTable` | 一个请求在一个缓存组内的逻辑位置 → 物理编号或空洞 |
| `BlockPool` | 物理编号 → `Block` 及其引用计数 |
| `PrefixCache` | 前缀缓存键 → 持有该内容的物理编号集合 |

## 1. Block

```rust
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
    pub fn get(&self, index: usize) -> Option<BlockId>;
    pub fn slots(&self) -> &[Option<BlockId>];

    pub fn append(&mut self, index: usize, ids: &[BlockId]);
    pub fn remove(&mut self, index: usize) -> Option<BlockId>;
}
```

表只保存 `Vec<Option<BlockId>>`。可独立创建空表。所有操作只改变或读取映射，
不检查编号所属的池，也不改变引用计数。

- `len` 和 `slots` 包含空洞。`get` 对空洞或越界返回 `None`。
- `append` 要求 `index >= len()` 且 `index + ids.len()` 不溢出。从旧表尾到
  `index` 之间补空洞，再按输入顺序追加编号。例如空表调用
  `append(2, &[a, b])` 得到 `[None, None, Some(a), Some(b)]`。
- `remove` 移出编号并留下空洞，不改变长度或其他逻辑位置。空洞或越界返回
  `None`。移出编号后，调用方接管原引用。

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

| 操作 | 每个物理块的计数变化 | 空闲队列 |
| --- | --- | --- |
| `allocate(n)` | 选取 n 个不同的空闲块，各从 0 到 1 | 出队 |
| `touch(ids)` | 每出现一次加 1 | 从 0 变为正数时出队 |
| `free(ids)` | 每出现一次减 1 | 降到 0 时入队 |

`allocate` 返回的每个编号已对应一份引用。容量不足返回 `None`，池保持原状。
`allocate(0)` 返回 `Some(Vec::new())`。空批次的 `touch` 和 `free` 无效果。

`touch` 和 `free` 按出现次数处理重复编号。例如对空闲块调用
`touch(&[id, id])` 后计数为 2，只出队一次。`free(&[id])` 后计数为 1，仍不可分配。

调用方须使用本池的有效编号，保证计数不溢出，且每次 `free` 都交还自己持有的
一份引用。池只能看到总数，无法仅凭编号区分持有者。对池内编号，`is_free(id)` 等价于
`ref_cnt == 0`。空闲块在队列中恰好出现一次，其他块不在队列中。

## 4. PrefixCache

```rust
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

索引内部可按编号反查关联键，避免复用物理块时扫描所有前缀。正反两个方向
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

Manager 将分配和驱逐放在同一个操作中。取得编号后，先清除它们关联的旧键，
再返回给调用方。期间不能插入查询、让出调度权或写入新内容。

```rust
fn allocate_fresh(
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
