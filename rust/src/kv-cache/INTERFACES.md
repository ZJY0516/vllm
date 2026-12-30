# KV Cache 的 Rust 接口评审稿

`BlockPool` 管理物理块，`BlockTable` 保存一个请求在一个 KV 缓存组内的逻辑映射。
两者只共用 `BlockId`。上层 KV Cache Manager 选择池和表，组合它们的操作。
本文约定单线程调度，Rust 签名省略方法体。

## 1. Block

```rust
pub struct Block {
    id: BlockId,
    hash: Option<CacheKey>,
    ref_cnt: usize,
}

impl Block {
    pub fn id(&self) -> BlockId;
    pub fn hash(&self) -> Option<&CacheKey>;
    pub fn ref_cnt(&self) -> usize;
}
```

- `id` 是池内物理编号。复制编号、查询块或将编号发给 GPU 都不改变计数。
- `hash` 是已发布的主缓存键，包含前缀哈希和缓存组标识。新块初始为 `None`。
- `ref_cnt` 表示有多少份独立引用阻止该块被重新分配。请求和在途传输都可以
  持有引用。缓存索引不持有引用。

池只向调用方借出 `&Block`。物理块空闲时记录依然存在，可以读到零计数和缓存键。

## 2. BlockTable

```rust
impl BlockTable {
    pub fn new() -> Self;
    pub fn len(&self) -> usize;
    pub fn get(&self, index: usize) -> Option<BlockId>;
    pub fn slots(&self) -> &[Option<BlockId>];

    pub fn extend(&mut self, ids: &[BlockId]);
    pub fn replace(&mut self, index: usize, id: BlockId) -> Option<BlockId>;
    pub fn take(&mut self, index: usize) -> Option<BlockId>;
    pub fn truncate(&mut self, len: usize) -> Vec<BlockId>;
}
```

表只保存 `Vec<Option<BlockId>>`。可独立创建空表。所有操作只改变或读取映射，
不检查编号所属的池，也不改变引用计数。

| 操作 | 语义 |
| --- | --- |
| `len` / `slots` | 逻辑长度和按顺序排列的槽位，包含空洞 |
| `get` | 借用表读取编号，空洞或越界返回 `None` |
| `extend` | 按输入顺序批量追加编号 |
| `replace` | 写入指定位置并返回旧编号，超出表尾时用空洞补齐 |
| `take` | 移出编号并留下空洞，保持其余逻辑位置。空洞或越界返回 `None` |
| `truncate` | 缩短表，按原顺序返回移出的非空编号，保留重复项。`len` 不小于当前长度时无变化 |

移出编号后，原引用由调用方接管。调用方可以把它转交给在途任务，或立即释放。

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

    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    pub fn publish(&mut self, id: BlockId, key: CacheKey);
    pub fn evict(&mut self, id: BlockId);
}
```

`new(num_blocks)` 只接收物理块数量。池为每个块分配池内唯一的 `BlockId`，
编号可以不连续。所有块初始空闲且无缓存键，`num_free() == num_blocks`。
`new(0)` 创建空池。对未知编号，`block` 返回 `None`，`is_free` 返回 `false`。

### 物理块的生命周期

| 操作 | 每个物理块的计数变化 | 缓存键 | 空闲队列 |
| --- | --- | --- | --- |
| `allocate(n)` | 为新内容选取 n 个不同的空闲块，各从 0 到 1 | 清除主键和别名 | 出队 |
| `touch(ids)` | 每出现一次加 1 | 保留 | 从 0 变为正数时出队 |
| `free(ids)` | 每出现一次减 1 | 保留 | 降到 0 时入队 |

`allocate` 返回的每个编号已对应一份引用。容量不足返回 `None`，池保持原状。
`allocate(0)` 返回 `Some(Vec::new())`。空批次的 `touch` 和 `free` 无效果。

`touch` 和 `free` 按出现次数处理重复编号。例如对空闲缓存块调用
`touch(&[id, id])` 后计数为 2，只出队一次。`free(&[id])` 后计数为 1，仍不可分配。

调用方须使用本池的有效编号，保证计数不溢出，且每次 `free` 都交还自己持有的
一份引用。池只能看到总数，无法仅凭编号区分持有者。对池内编号，`is_free(id)` 等价于
`ref_cnt == 0`。空闲块在队列中恰好出现一次，其他块不在队列中。队列支持按编号
直接摘除命中的块。

### 前缀缓存

- `lookup` 枚举一个键的所有副本，不占用块。调度器可先探测多个组，再决定
  共同可复用的前缀长度。
- `touch` 只操作编号。调用方要么持有有效引用，要么在同一调度步骤中确认
  选中的编号仍命中目标键，并在任何可能复用该块的操作之前调用 `touch`。
  先前探测的结果跨步骤使用时必须重新验证，失效时重新选择副本。
- `publish` 要求调用方持有该块，并确认 KV 内容已就绪。第一个键写入 `hash`，
  其他键作为别名维护。重复发布同一配对幂等。
- `evict` 清除指定块的主键和别名，保留其他副本。未知编号无影响。
  发布和驱逐都不改变计数。

## 4. 上层如何组合接口

每个请求表的每个非空位置对应一份引用。上层还要记录独立持有引用的在途任务。
在调度操作的边界，同一池的每个块都应满足以下关系。

```text
ref_cnt = 请求表中该编号出现的次数 + 在途任务独立持有的引用数
```

上层负责将表和任务关联到正确的池。计数按本次操作的增量更新，运行时无需扫描
所有请求来计算总数。

### Prefill 命中前缀，decode 扩展尾部

调度时先确认命中和容量，再 `touch` 命中块，最后 `allocate` 新块。所需空闲块数
等于命中列表中不同的空闲物理块数加上新增块数。顺序颠倒可能覆盖本轮要读的前缀。
下面以一个前缀块和两个新块为例。

```rust
fn prefill(pool: &mut BlockPool, key: &CacheKey) -> Option<BlockTable> {
    let hit = pool.lookup(key).next()?;
    let needed = 2 + usize::from(pool.is_free(hit));
    if pool.num_free() < needed {
        return None;
    }

    pool.touch(&[hit]);
    let fresh = pool.allocate(2).expect("capacity checked");
    let mut table = BlockTable::new();
    table.extend(&[hit]);
    table.extend(&fresh);
    Some(table)
}

// 调用方已确认设备不再访问该请求的块。
fn finish(pool: &mut BlockPool, mut table: BlockTable) {
    pool.free(&table.truncate(0));
}
```

容量不足或未命中时，此例直接返回，池保持原状。多个组共用一个池时，先汇总
各组需求并保护所有命中块，再分配新块。跨组调度策略由上层决定。

| 推理场景 | 上层操作 |
| --- | --- |
| Decode 跨过块边界 | `allocate` 新增块后 `extend`，已有块无需再次 `touch` |
| 请求分叉 | 对共享的只读块调用 `touch`，再将编号追加到子请求的表 |
| 滑动窗口前移 | `take` 移出旧编号，确认设备不再访问后 `free` |
| 推测解码回退 | 保留覆盖已接受 token 的块，`truncate` 后释放多余的整块 |
| 请求完成、抢占或取消 | `truncate(0)` 取回全部引用，释放或转交给在途任务 |

共享块只能读。改写共享尾块时，先分配新块，用 `replace` 取回旧引用，
等有效 KV 拷贝完成后再释放旧引用。新块分配失败时原绑定保持不变。
独占块若要覆盖已发布的内容，先调用 `evict`。

### Offload 独立持有空闲缓存块

即使所有请求都已结束，Offload 仍可选中一个空闲缓存块。传输期间需保护该块，
整个过程无需创建请求表。

```rust
fn offload(key: CacheKey) {
    let mut pool = BlockPool::new(1);
    let ids = pool.allocate(1).unwrap();
    let id = ids[0];
    // KV 写入完成后发布，随后请求结束。
    pool.publish(id, key.clone());
    pool.free(&ids);
    assert!(pool.is_free(id));

    let src = pool.lookup(&key).next().unwrap();
    pool.touch(&[src]);
    assert_eq!(pool.block(src).unwrap().ref_cnt(), 1);

    // 收到传输完成通知后归还。
    pool.free(&[src]);
    assert!(pool.is_free(src));
    assert!(pool.block(src).unwrap().hash().is_some());
}
```

如果任务直接接管了请求移出的引用，就只需延迟 `free`。只有新增一份独立引用时
才调用 `touch`。直接丢弃非空表或传输记录会漏减计数，取消路径也必须回收引用。
