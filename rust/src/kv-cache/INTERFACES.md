# KV Cache 的 Rust 接口评审稿

单线程下，调用方只接触三个核心类型。下文省略方法体，`Rc` 来自 `std::rc`。
`BlockId` 是池内物理编号，`CacheKey` 是包含组标识的缓存键。

| 类型 | 职责 | 调用方的操作 |
| --- | --- | --- |
| `Block` | 表示一个物理块的本次占用 | 读取编号，使用 `Rc::clone` 共享 |
| `BlockTable` | 保存一个请求在一个组内的逻辑位置映射 | 借用、替换、取走 |
| `BlockPool` | 管理物理块的分配、归还和缓存复用 | 分配新块、探测、命中、发布、驱逐 |

## 两个请求和一次拷贝

假设池里只有一个空闲块。请求 A 的第 0 个位置与请求 B 的第 3 个位置共享它。
拷贝任务还要在两个请求结束后读取这个块。

```rust
fn example(pool: &mut BlockPool) -> Result<(), Rc<Block>> {
    let mut a = pool.new_table();
    let mut b = pool.new_table();

    let block = pool.allocate().expect("one free block");
    let id = block.id();
    assert!(a.replace(0, block)?.is_none());

    let source = a.get(0).unwrap();
    assert!(b.replace(3, Rc::clone(source))?.is_none());
    let pending_copy = Rc::clone(source);

    drop(a);
    drop(b);
    assert_eq!(pool.num_free(), 0);

    drop(pending_copy);
    assert!(pool.is_free(id));
    Ok(())
}
```

移入 A 后有一份引用，B 和拷贝任务各增加一份。销毁两张表后，拷贝任务仍持有
最后一份引用。任务完成时释放它，块才归还给池。临时持有者无需申请逻辑位置。

## 1. Block

```rust
impl Block {
    fn id(&self) -> BlockId;
}
```

- 只有池可以创建 `Block`。`Block` 本身不实现 `Copy` 或 `Clone`。
  移动 `Rc<Block>` 转交一份引用，`Rc::clone` 共享同一个块。
- `Block::drop` 将物理编号归还给来源池。按约定使用 `Rc` 时，最后一个强引用
  销毁就会触发归还。调用方可以提前 `drop(block)`，也可以让引用自然离开作用域。
- 同一编号可多次分配。复制编号不会延长块的寿命，也不能凭编号释放或取得引用。
  在同时存活的引用之间，可以用 `Rc::ptr_eq` 判断是否共享同一次分配。

归还所需的状态由块内部管理。引用不长期借用 `&BlockPool`，这样请求表和池可以由
同一协调器持有。池也不能通过缓存索引永久持有块的强引用。

## 2. BlockTable

```rust
impl BlockTable {
    fn get(&self, index: usize) -> Option<&Rc<Block>>;
    fn replace(
        &mut self, index: usize, block: Rc<Block>,
    ) -> Result<Option<Rc<Block>>, Rc<Block>>;
    fn take(&mut self, index: usize) -> Option<Rc<Block>>;
}
```

调用方按请求和组找到表，表内只使用逻辑下标。每张表由来源池创建。

| 操作 | 返回值和所有权 |
| --- | --- |
| `get(i)` | 借用已有引用，不增加计数。空洞或未设置的位置返回 `None` |
| `replace(i, block)` | 移入新引用，将旧引用移出并返回。空位置返回 `Ok(None)` |
| 跨池替换 | 返回 `Err(block)`，调用方拿回传入的引用，表保持原样 |
| `take(i)` | 移出原引用并留下空洞。位置为空时返回 `None` |
| 销毁表 | 释放仍在表内的所有引用 |

`get` 返回 `&Rc<Block>`，因此调用方既能直接读取编号，也能显式克隆给另一个
请求。`take` 和 `replace` 返回的旧引用可以继续交给异步任务。

替换已有位置时，先申请新块。即使原位置独占旧块，满池时也保留原绑定。

```rust
fn replace_fresh(
    pool: &mut BlockPool, table: &mut BlockTable, index: usize,
) -> Result<bool, Rc<Block>> {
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

    fn allocate(&mut self) -> Option<Rc<Block>>;
    fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    fn acquire_cached(
        &mut self, key: &CacheKey, exclude: Option<BlockId>,
    ) -> Option<Rc<Block>>;
    fn publish(&mut self, key: CacheKey, source: &Block) -> bool;
    fn evict(&mut self, id: BlockId);
}
```

- `new` 接收初始空闲的物理编号，重复编号只计一次。`num_free` 统计所有空闲块，
  包括仍有缓存键的块。`is_free` 对未知编号返回 `false`。
  `new_table` 创建空表，池不保存请求表。
- `allocate` 为新内容选择空闲块，返回前清除该块的全部缓存键。
  满池返回 `None`，已有绑定和缓存关系不变。
- `lookup` 只探测当前副本，适合跨组前缀匹配。返回的编号不保留块。
  `acquire_cached` 重新检查键，排除可选的当前块，从剩余副本中取得一份强引用。
  没有合适副本才返回 `None`。
- `publish` 借用已经就绪的块。跨池返回 `false`，重复发布同一配对幂等成功。
  一个键可以有多个副本，一个块可以有多个键。
- `evict` 清除指向该编号的全部键，保留其他副本和已有强引用。
  未知编号或没有缓存键时不改变状态。

### 最后一份引用消失后，缓存仍能命中

例如键 K 指向块 7。块的占用状态和键的有效性可以独立变化。

| 操作 | 块 7 的占用 | K 还指向 7 吗 |
| --- | --- | --- |
| 发布 K 后，最后一份引用释放 | 空闲 | 是 |
| 用 K 命中空闲的 7 | 重新占用 | 是 |
| 另一个请求也命中 K | 共享本次占用 | 是 |
| 所有引用释放后，池为新内容选中 7 | 新一次占用 | 否 |

池内部可以用 `Weak<Block>` 找到仍被持有的块。弱引用失效时，池必须同时确认
该块已归还、缓存键仍指向它，才能重新占用它。不能用其他空闲块代替命中的副本。
选块顺序和空闲集合的维护都留在池内。

直接暴露 `Rc<Block>` 需要一条调用约定。调用方只移动、克隆或释放引用，不能用
`Rc::try_unwrap` 等操作取出内部的 `Block`。取出后弱引用会失效，但块仍被占用。
Rust 类型系统无法通过当前签名强制这条约定。

## 待评审的取舍

1. 块表是否需要单独记录逻辑长度？目前空洞和越界的查询结果相同。
2. 是否有调用方需要只探测副本编号？如果所有调用方都会立即取得强引用，
   可以只保留 `acquire_cached`，省掉 `lookup`。

本稿只约定单线程下的所有权与缓存接口。设备完成通知、跨线程传递、批量回滚和
淘汰顺序另行讨论。
