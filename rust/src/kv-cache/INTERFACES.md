# KV Cache 的 Rust 接口评审稿

调度器在单线程上管理块。每个物理块只有一条 `Block` 记录，归 `BlockPool` 所有。
每个请求的每个 KV 缓存组使用一张 `BlockTable`，按逻辑块号保存物理编号。
**每绑定一个位置，池就给对应块的 `ref_cnt` 加一。每解除一个绑定，就减一。**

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
- `ref_cnt` 统计所有表中指向该块的非空位置，包括异步任务保留的位置。
  同一块出现在两个位置就计两次。前缀索引不计入其中。

池只向调用方借出 `&Block`。物理块空闲时记录依然存在，可以读到零计数和缓存键。

## 2. BlockTable

```rust
impl BlockTable {
    pub fn len(&self) -> usize;
    pub fn get(&self, index: usize) -> Option<BlockId>;
    pub fn slots(&self) -> &[Option<BlockId>];
}
```

表内部保存 `Vec<Option<BlockId>>` 和来源池标识。表不支持克隆或直接写入。
`len()` 包含空洞，`get` 对空洞和越界都返回 `None`。`slots()` 供上层按逻辑顺序
导出物理编号，滑动窗口移除旧块后其余位置保持不变。

请求管理器持有表。请求完成、抢占或取消时，调用方必须先用 `pool.truncate(table, 0)`
释放全部绑定。直接丢弃非空表会漏减计数。异步任务可以用一张独立的表保留读到的块，
任务完成后同样清空。这样所有引用都有可查的来源。

## 3. BlockPool

```rust
#[derive(Debug)]
pub enum TableError {
    StaleHit,
    NoCapacity,
    ForeignTable,
    InvalidRange,
    Overflow,
}

impl BlockPool {
    pub fn new(num_blocks: usize) -> Self;
    pub fn new_table(&self) -> BlockTable;
    pub fn block(&self, id: BlockId) -> Option<&Block>;
    pub fn num_free(&self) -> usize;
    pub fn is_free(&self, id: BlockId) -> bool;

    pub fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    pub fn publish(&mut self, table: &BlockTable, index: usize, key: CacheKey) -> bool;
    pub fn evict(&mut self, id: BlockId);

    pub fn bind(
        &mut self,
        table: &mut BlockTable,
        start: usize,
        hits: &[(&CacheKey, BlockId)],
        fresh: usize,
    ) -> Result<(), TableError>;
    pub fn share(
        &mut self, src: &BlockTable, range: Range<usize>, dst: &mut BlockTable,
    ) -> Result<(), TableError>;
    pub fn release(
        &mut self, table: &mut BlockTable, range: Range<usize>,
    ) -> Result<(), TableError>;
    pub fn truncate(
        &mut self, table: &mut BlockTable, len: usize,
    ) -> Result<(), TableError>;
}
```

`new(num_blocks)` 只接收物理块数量。池为每个块分配池内唯一的 `BlockId`，
编号可以不连续。调用方通过块表读取实际编号。所有块初始空闲且无缓存键，
`num_free() == num_blocks`。`new(0)` 创建空池。

`new_table` 创建属于本池的空表。对池内编号，`is_free` 等价于 `ref_cnt == 0`。
对未知编号，`block` 返回 `None`，`is_free` 返回 `false`。

### 前缀匹配与发布

1. 调度器用 `lookup` 探测各组，确定共同可复用的前缀长度并选择副本。
   探测不占用块。尚未调度的请求不会消耗空闲容量。
2. `bind` 重新检查每个键是否仍指向选中的编号。编号可能已被其他请求复用。
   匹配失效时返回 `StaleHit`，调用方重新探测。
3. 上层确认 KV 已就绪且可以共享后，才对相应位置调用 `publish`。
   第一个键写入 `hash`，其他键由池索引作为别名维护。重复发布同一配对幂等成功。
   跨池或空位置返回 `false`。发布和查询均不改变计数。
4. `evict` 清除指定块的主键和别名，保留其他副本及已有绑定。未知编号无影响。

### 绑定与释放

`bind` 从 `start` 开始，依次写入命中的块和 `fresh` 个新块。允许覆盖旧位置，
向表尾以外写入时中间留空。一次调用只更新一张表。

- 先验证全部命中。所需空闲块数等于命中列表中不同的空闲物理块数加上
  `fresh`。容量不足返回 `NoCapacity`。计算时不提前回收即将被替换的旧块。
- 先保留命中块，再从空闲队列为新内容分配不同的块。命中保留缓存键，
  新分配清除该块的主键和所有别名。
- 按位置更新绑定并释放被替换的旧引用。同一位置重新绑定同一块时计数不变。
  命中列表为空且 `fresh == 0` 时，表保持原状。

`share` 将来源表指定范围内的块追加到目标表末尾，每个位置增加一份引用。
它适用于请求分叉或异步拷贝。来源范围必须连续有效且无空洞。

位置或引用计数溢出返回 `Overflow`。来源范围无效或区间起点大于终点时返回
`InvalidRange`。所有表操作失败时，表、计数、空闲队列和缓存索引全部保持原状。

`release` 清空指定半开区间，保留逻辑长度。`truncate` 释放尾部并缩短表，
可用于回退未接受的推测块。两者跳过空洞及越界位置，重复释放不会重复减计数。
调用方必须使用来源池，跨池调用返回 `ForeignTable`。

### 引用计数与空闲队列

每次操作结束时，对每个物理块都应满足以下条件。

- `ref_cnt` 等于所有请求表和任务表中该编号出现的次数。
- 计数为零的块在空闲队列中恰好出现一次。计数大于零的块不在队列中。
- 首次绑定时出队，最后一次解绑时入队。归零保留缓存键，`num_free()` 包含这些块。

这些条件用于检查正确性。运行时按变动的位置增减计数，空闲队列支持按编号直接
摘除命中的块。Decode 追加一个块时无需扫描已有前缀、其他请求或整个空闲队列。

例如池里只剩一个空闲块 7，它恰好命中前缀 K。请求还需要一个新块时，
`bind` 返回 `NoCapacity`，K 仍可命中。若 7 已被另一请求持有，则共享 7
不消耗空闲容量，另有一个空闲块就能完成这次绑定。

## 推理示例

### Prefill 命中前缀，decode 扩展尾部

假设池中有一个命中的完整前缀块和足够的空闲块。示例用断言标明成功路径。

```rust
fn infer(pool: &mut BlockPool, key: &CacheKey) {
    let mut request = pool.new_table();
    let hit = pool.lookup(key).next().unwrap();
    pool.bind(&mut request, 0, &[(key, hit)], 2).unwrap();
    assert_eq!(request.get(0), Some(hit));

    // Decode 跨过块边界时，只分配新增的块。
    let tail = request.len();
    pool.bind(&mut request, tail, &[], 1).unwrap();
    assert_eq!(request.len(), 4);

    // 滑动窗口移除旧块，后续逻辑块号不变。
    pool.release(&mut request, 0..1).unwrap();
    assert_eq!(request.get(0), None);
    assert_eq!(request.len(), 4);
    pool.truncate(&mut request, 0).unwrap();
}
```

### 拷贝尚未完成时请求结束

```rust
fn copy(key: CacheKey) {
    let mut pool = BlockPool::new(1);
    assert_eq!(pool.num_free(), 1);
    let mut request = pool.new_table();
    let mut pending = pool.new_table();
    pool.bind(&mut request, 0, &[], 1).unwrap();
    let id = request.get(0).unwrap();

    // KV 写入完成后发布。提交拷贝前保留源块。
    assert!(pool.publish(&request, 0, key));
    pool.share(&request, 0..1, &mut pending).unwrap();
    assert_eq!(pool.block(id).unwrap().ref_cnt(), 2);

    pool.truncate(&mut request, 0).unwrap();
    assert_eq!(pool.block(id).unwrap().ref_cnt(), 1);

    // 收到拷贝完成通知后释放。
    pool.truncate(&mut pending, 0).unwrap();
    let block = pool.block(id).unwrap();
    assert_eq!(block.ref_cnt(), 0);
    assert!(pool.is_free(id));
    assert!(block.hash().is_some());
}
```

共享块只能读。需要改写共享尾块时，上层先保留源块，再绑定新块并复制有效 KV。
确认设备完成后才释放拷贝所需的绑定。独占块若要覆盖已发布的内容，先调用 `evict`。

本稿只约定块级操作。调度器负责将 token 范围转换为各组的块范围、协调多组容量、
确定可发布的前缀和处理设备完成通知。跨组原子提交及淘汰顺序留待单独评审。
