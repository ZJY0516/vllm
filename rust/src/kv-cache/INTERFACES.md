# KV Cache 的 Rust 接口评审稿

单线程下，调用方只接触三个核心类型。下文省略方法体。
`BlockId` 是池内物理编号，`CacheKey` 由前缀哈希和缓存组标识组成。

| 类型 | 职责 | 调用方的操作 |
| --- | --- | --- |
| `Block` | 持有物理块的一份共享所有权 | 读取编号、哈希和引用计数，克隆或释放 |
| `BlockTable` | 保存一个请求在一个组内的逻辑位置映射 | 借用、替换、取走 |
| `BlockPool` | 管理物理块的分配、归还和缓存复用 | 分配新块、探测、命中、发布、驱逐 |

## 两个请求和一次拷贝

假设池里只有一个物理块。请求 A 写好 KV 后发布前缀键，请求 B 共享这份数据。
拷贝任务还要在两个请求结束后读取这个块。

```rust
fn example(pool: &mut BlockPool, key: CacheKey) -> Result<(), Block> {
    let mut a = pool.new_table();
    let mut b = pool.new_table();

    let block = pool.allocate().expect("one free block");
    let id = block.id();
    assert!(block.hash().is_none());
    assert_eq!(block.ref_cnt(), 1);
    assert!(a.replace(0, block)?.is_none());

    let source = a.get(0).unwrap();
    // KV 写入完成后发布。
    assert!(pool.publish(key, source));
    let published = source.hash().unwrap();
    assert!(b.replace(3, source.clone())?.is_none());
    let pending_copy = source.clone();
    assert_eq!(source.ref_cnt(), 3);

    drop(a);
    drop(b);
    assert_eq!(pending_copy.ref_cnt(), 1);
    assert_eq!(pool.num_free(), 0);

    drop(pending_copy);
    assert!(pool.is_free(id));
    assert!(pool.lookup(&published).any(|candidate| candidate == id));
    assert!(pool.is_free(id));
    Ok(())
}
```

移入 A 后有一份引用，B 和拷贝任务各增加一份。销毁两张表后，拷贝任务仍持有
最后一份引用。任务完成时释放它，块才归还给池。此时仍能查到前缀，查询不占用块。

## 1. Block

```rust
impl Clone for Block {
    fn clone(&self) -> Self;
}

impl Block {
    fn id(&self) -> BlockId;
    fn hash(&self) -> Option<CacheKey>;
    fn ref_cnt(&self) -> usize;
}
```

- `id()` 返回池内编号。编号可以重复分配，复制编号不会延长块的寿命。
- `hash()` 返回当前发布的主缓存键。新分配或已驱逐的块返回 `None`。
  所有共享同一物理块的 `Block` 都能看到发布和驱逐的结果。
- `ref_cnt()` 返回本次占用中存活的 `Block` 数量，包括表中和临时持有的块。
  `clone()` 增加一份，`drop` 或离开作用域释放一份。移动和借用不改变计数。

只有池可以发起一次新的占用。`Block` 实现 `Clone`，不实现 `Copy`。
克隆共享同一块 KV 数据。最后一份 `Block` 释放时，物理块归还给来源池。

### 内部表示

`Block` 的私有字段为 `inner: Rc<BlockInner>`。`ref_cnt()` 直接读取
`Rc::strong_count(&self.inner)`，无需单独维护计数器。
池用 `Weak<BlockInner>` 查找活跃的占用，缓存索引不增加引用计数。
`BlockInner::drop` 负责归还物理块，每次占用只归还一次。

池按物理编号保留缓存键，`BlockInner` 可访问这份共享元数据。这样即使计数
降到零，前缀匹配仍能找到该块。`Block` 无需长期借用 `&BlockPool`。

## 2. BlockTable

```rust
impl BlockTable {
    fn get(&self, index: usize) -> Option<&Block>;
    fn replace(&mut self, index: usize, block: Block) -> Result<Option<Block>, Block>;
    fn take(&mut self, index: usize) -> Option<Block>;
}
```

调用方按请求和组找到表，表内只使用逻辑下标。每张表由来源池创建。

| 操作 | 返回值和所有权 |
| --- | --- |
| `get(i)` | 借用已有块，不增加计数。空洞或未设置的位置返回 `None` |
| `replace(i, block)` | 移入新块并返回旧块。空位置返回 `Ok(None)` |
| 跨池替换 | 返回 `Err(block)`，调用方拿回传入的块，表保持原样 |
| `take(i)` | 移出原块并留下空洞。位置为空时返回 `None` |
| 销毁表 | 释放表内持有的所有块 |

`get` 返回 `&Block`，因此调用方既能直接读取编号，也能显式克隆给另一个
请求。`take` 和 `replace` 返回的旧块可以继续交给异步任务。

替换已有位置时，先申请新块。即使原位置独占旧块，满池时也保留原绑定。

```rust
fn replace_fresh(
    pool: &mut BlockPool, table: &mut BlockTable, index: usize,
) -> Result<bool, Block> {
    let Some(next) = pool.allocate() else { return Ok(false) };
    let previous = table.replace(index, next)?;
    drop(previous);
    Ok(true)
}
```

## 3. BlockPool

```rust
impl BlockPool {
    fn new(ids: &[BlockId]) -> Self;
    fn new_table(&self) -> BlockTable;
    fn num_free(&self) -> usize;
    fn is_free(&self, id: BlockId) -> bool;

    fn allocate(&mut self) -> Option<Block>;
    fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    fn acquire_cached(
        &mut self, key: &CacheKey, exclude: Option<BlockId>,
    ) -> Option<Block>;
    fn publish(&mut self, key: CacheKey, source: &Block) -> bool;
    fn evict(&mut self, id: BlockId);
}
```

- `new` 接收初始空闲的物理编号，重复编号只计一次。`num_free` 统计所有空闲块，
  包括仍有缓存键的块。`is_free` 对未知编号返回 `false`。
  `new_table` 创建空表，池不保存请求表。
- 对池内编号，`is_free(id)` 返回 `true` 当且仅当引用计数为零。调用 `block.ref_cnt()` 时
  至少有这份 `Block` 存活，因此只能通过池观察到块变为空闲。
- `allocate` 为新内容选择空闲块，返回前清除该块的全部缓存键。
  满池返回 `None`，已有绑定和缓存关系不变。
- `lookup` 只探测当前副本，适合跨组前缀匹配。返回的编号不保留块。
  `acquire_cached` 重新检查键，排除可选的当前块，从剩余副本中取得一个 `Block`。
  没有合适副本才返回 `None`。
- `publish` 借用已经就绪的块。首次发布的键成为 `hash()` 返回的主键。
  后续发布的其他键作为别名，同样可以命中该块。一个键也可以指向多个副本。
  重复发布同一配对幂等成功，跨池发布返回 `false` 且不改变状态。
- `evict` 清除该编号的主键和所有别名，保留其他副本和已有的 `Block`。
  未知编号或没有缓存键时不改变状态。

### 空闲块也能命中前缀

假设池里只有块 7。下表中的计数包括调用方持有的所有 `Block`。

| 操作 | 引用计数 | `is_free(7)` | `lookup(K)` 能找到 7 吗 |
| --- | --- | --- | --- |
| 分配块 7，发布键 K | 1 | 否 | 是 |
| 最后一份 `Block` 释放 | 0 | 是 | 是 |
| 用 K 命中空闲的 7 | 1 | 否 | 是 |
| 另一个请求也命中 K | 2 | 否 | 是 |
| 两个请求都释放块 | 0 | 是 | 是 |
| 为新内容分配块 7 | 1 | 否 | 否 |

命中空闲块时，池必须重新占用该键指向的物理块，保留主键和别名。
命中活跃块时，池共享已有占用。两种情况下都不能用无关的空闲块替代。

## 待评审的取舍

1. 块表是否需要单独记录逻辑长度？目前空洞和越界的查询结果相同。
2. 是否有调用方需要只探测副本编号？如果所有调用方都会立即取得 `Block`，
   可以只保留 `acquire_cached`，省掉 `lookup`。

本稿只约定单线程下的所有权与缓存接口。设备完成通知、跨线程传递、批量回滚和
淘汰顺序另行讨论。
