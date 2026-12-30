# Rust KV Cache 接口

[设计文档](spec/DESIGN.md) 包含完整 Rust 签名、前置条件、状态变化和推理示例。

| 接口 | 职责 |
| --- | --- |
| [Block](spec/DESIGN.md#1-block) | 物理编号和引用计数 |
| [BlockTable](spec/DESIGN.md#2-blocktable) | 请求内的逻辑位置映射 |
| [BlockPool](spec/DESIGN.md#3-blockpool) | 物理块分配、引用计数和空闲栈 |
| [PrefixCache](spec/DESIGN.md#4-prefixcache) | 前缀查询、发布和驱逐候选 |
| [KVCacheManager](spec/DESIGN.md#5-上层如何组合接口) | 组合物理池和前缀索引，按需驱逐 |

[上层组合示例](spec/DESIGN.md#5-上层如何组合接口) 覆盖前缀命中、分配、释放和 Offload。
