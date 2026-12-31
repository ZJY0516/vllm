# Rust KV Cache 接口

[设计文档](spec/DESIGN.md) 包含完整 Rust 签名、前置条件、状态变化和推理示例。

| 接口 | 职责 |
| --- | --- |
| [Block](spec/DESIGN.md#1-block) | 物理编号和引用计数 |
| [BlockPool](spec/DESIGN.md#3-blockpool) | 物理块分配、引用计数和空闲栈 |
| [PrefixCache](spec/DESIGN.md#4-prefixcache) | 前缀查询、发布和驱逐候选 |
| [KVCacheManager](spec/DESIGN.md#5-kvcachemanager) | 管理块的引用归属，协调物理池和前缀索引 |

[引用持有者](spec/DESIGN.md#2-引用持有者) 说明每份引用的归属。
[调用示例](spec/DESIGN.md#prefill-命中前缀decode-扩展尾部) 覆盖前缀命中、分配和 Offload。
[引用计数证明](spec/DESIGN.md#引用计数等于实际持有次数) 说明 Verus 如何核对持有者映射与物理块计数。
