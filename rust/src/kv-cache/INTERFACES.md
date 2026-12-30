# KV Cache 的 Rust 接口评审稿

这份草案讨论单个物理池内的顺序操作。签名省略方法体，供评审使用。
请求的位置只出现在块表里，临时持有者也能直接持有块。

| 角色 | 知道什么 | 哪些操作会改变它 |
| --- | --- | --- |
| Arena | 指定物理块是否空闲 | 分配、归还 |
| BlockHandle | 自己持有哪一次分配 | 克隆、析构 |
| BlockTable | 本请求组各位置持有什么 | 移入、换出、取走 |
| BlockPool | 哪些块可复用、哪些缓存键仍有效 | 命中、新分配、发布、驱逐 |

## 先看调用方

假设池里只有块 7。请求 A 的第 0 块和请求 B 的第 3 块共享它。
拷贝任务还要在两个请求结束后读取这个块。

```rust
fn example(pool: &mut BlockPool) -> Result<(), WrongArena> {
    let mut a = pool.new_table();
    let mut b = pool.new_table();

    let block = pool.allocate().expect("one free block");
    let id = block.id();
    assert!(a.replace(0, block)?.is_none());

    let source = a.get(0).unwrap();
    assert!(b.replace(3, source.clone())?.is_none());
    let pending_copy = source.clone();

    drop(a);
    drop(b);
    assert!(pool.allocate().is_none());

    drop(pending_copy);
    assert_eq!(pool.allocate().unwrap().id(), id);
    Ok(())
}
```

| 操作完成后 | A 持有 | B 持有 | 临时持有 | 块 7 可分配 |
| --- | --- | --- | --- | --- |
| 分配并移入 A | 1 | 0 | 0 | 否 |
| 克隆给 B | 1 | 1 | 0 | 否 |
| 克隆给拷贝任务 | 1 | 1 | 1 | 否 |
| 两个请求结束 | 0 | 0 | 1 | 否 |
| 拷贝完成 | 0 | 0 | 0 | 是 |

请求管理器知道位置。拷贝任务只保存一个句柄。两者都无需调用
`inc_ref`、`share` 或按物理 ID 释放。

## 1. Arena 只分配和归还物理块

```rust
impl Arena {
    fn new(ids: &[BlockId]) -> Self;
    fn num_free(&self) -> usize;
    fn is_free(&self, id: BlockId) -> bool;
    fn allocate(&mut self, id: BlockId) -> Option<Allocation>;
}

impl Allocation {
    fn id(&self) -> BlockId;
    fn free(self);
}
```

- `BlockId` 是池内编号，可以复制。编号本身没有释放权限。
- `allocate` 只取指定块。编号未知或已占用就返回 `None`，不换一个块。
  例如命中块 7 时，换成空闲的块 8 会读到不同内容。选块由上层负责。
- `Allocation` 表示一次物理分配，不能复制或克隆。它记得归还给哪个 Arena。
  `free(self)` 消耗它，未显式归还时由析构代劳。接口不接受 `free(id)`。
- Arena 不接收请求、逻辑位置、缓存键或引用数。多个句柄共享一次分配。

## 2. BlockHandle 负责共享生命周期

```rust
impl From<Allocation> for BlockHandle {
    fn from(allocation: Allocation) -> Self;
}

impl Clone for BlockHandle {
    fn clone(&self) -> Self;
}

impl BlockHandle {
    fn id(&self) -> BlockId;
    fn downgrade(&self) -> WeakBlockHandle;
}

impl WeakBlockHandle {
    fn upgrade(&self) -> Option<BlockHandle>;
}
```

转换消耗分配凭证。移动句柄转交已有引用，克隆增加一个引用，析构减少一个引用。
最后一个句柄析构时才归还底层分配。没有从裸 ID 构造句柄的入口。
句柄可独立存放在请求表、待完成的拷贝或检查点中。读取 ID 不延长块的寿命。

弱句柄只供池内部查找活跃分配。它不占用块，也不能单凭 ID 重新取得块。
若所有强句柄都已释放，旧弱句柄永久失效，即使同一编号再次分配也返回 `None`。

建议句柄拥有归还所需的状态，避免在类型上长期借用 `&Arena`。
当协调器同时拥有池和多个请求管理器时，若管理器中的表长期借用
同一协调器里的池，就会引入自引用问题。这里暂不指定引用计数的存储方式。

## 3. BlockTable 负责一个请求组内的位置

```rust
impl BlockTable {
    fn get(&self, index: usize) -> Option<&BlockHandle>;
    fn replace(
        &mut self, index: usize, incoming: BlockHandle,
    ) -> Result<Option<BlockHandle>, WrongArena>;
    fn take(&mut self, index: usize) -> Option<BlockHandle>;
}
```

每张表属于一个池。调用方按请求和组找到表，表内只需要逻辑下标。

- `get` 借用当前位置。空洞和从未设置过的位置都返回 `None`。
- `replace` 接受任意逻辑下标，移入新句柄并返回旧句柄。旧位置为空则返回
  `Ok(None)`。跨池写入返回 `Err(WrongArena(incoming))`，表和输入所有权都保留。
- `take` 把句柄移出并留下空洞。返回值还活着时，块仍被持有。
  直接丢弃返回值才会释放这份引用。销毁整张表会释放所有仍在表中的句柄。

例如，替换时先取得新块，避免满池失败时丢失原绑定。

```rust
fn replace_fresh(
    pool: &mut BlockPool, table: &mut BlockTable, index: usize,
) -> Result<bool, WrongArena> {
    let Some(next) = pool.allocate() else { return Ok(false) };
    let previous = table.replace(index, next)?;
    drop(previous);
    Ok(true)
}
```

## 4. BlockPool 组合分配与缓存

以下签名只描述上述接口需要支持的调用方。缓存索引和淘汰策略的内部接口留待单独评审。

```rust
impl BlockPool {
    fn new_table(&self) -> BlockTable;
    fn allocate(&mut self) -> Option<BlockHandle>;
    fn lookup(&self, key: &CacheKey) -> impl Iterator<Item = BlockId> + '_;
    fn acquire_cached(
        &mut self, key: &CacheKey, exclude: Option<BlockId>,
    ) -> Option<BlockHandle>;
    fn publish(
        &mut self, key: CacheKey, source: &BlockHandle,
    ) -> Result<(), ForeignBlock>;
    fn evict(&mut self, id: BlockId);
}
```

只有 BlockPool 可以调底层的 `Arena::allocate`，避免绕过旧缓存键的清理。
`BlockPool::allocate` 自行选块，满池返回 `None`。它与精确取块的 `Arena::allocate(id)`
承担不同职责。

`new_table` 只确定表所属的池，池不保存请求表。`lookup` 返回当前副本的编号，
不保留它们。真正使用前通过 `acquire_cached` 重新检查键并取得句柄。
替换已有位置时可用 `exclude` 排除当前块，其余副本仍可命中。

| 场景 | 取得句柄的方式 | 缓存键 |
| --- | --- | --- |
| 命中仍有持有者的块 | 从池内非持有型引用取得一份强引用 | 保留 |
| 命中零引用的块 | 让 Arena 精确分配该块，创建首个句柄 | 保留 |
| 为新内容分配 | 策略选空闲块，Arena 精确分配 | 返回前清除该块的全部旧键 |

例如，键 K 指向块 7。最后一个句柄销毁后，块 7 空闲，K 仍可命中。
此时池重新分配 7，记录新的弱句柄。如果 7 先被用于新内容，K 到 7 的关系就会消失。
此后命中 K 只能取得其他仍有效的副本，没有副本则返回 `None`。

`publish` 借用本池的活跃句柄，跨池返回 `ForeignBlock`。发布者负责确认内容已就绪。
`evict` 按本池当前编号移除所有别名，不影响活跃句柄。驱逐和物理归还是两件事。

## 评审重点

1. 是否同意让 `Allocation` 独占一次物理分配，`BlockHandle` 独占其中一份引用？
   如果调用方永远只用析构归还，显式的 `Allocation::free` 也可以省掉。
2. 是否需要块表单独记录逻辑长度？草案只表达位置是否有绑定。
   如果调用方要区分尾部空洞和越界，就要补充长度及截断契约。
3. 是否需要同时支持只读探测和直接取得句柄？单次命中只需 `acquire_cached`。
   跨组前缀匹配可能需要先探测多个组，再决定共同可复用的长度。

本轮暂不决定存储容器、并发模型、批量回滚、设备完成协议或 Verus 的表示方式。
