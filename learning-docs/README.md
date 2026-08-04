# Megatron Core v0.10 系统学习路线

这套文档不是 API 清单，而是一条从单卡 Transformer 心智模型逐步走到多维并行训练源码的
阅读路线。目标是读完后能回答三个问题：一次训练迭代如何穿过数据、模型、调度器和优化器；
每一种并行维度切分了什么；遇到吞吐、显存或数值问题时应该沿哪些符号定位。

## 推荐顺序

| 阶段 | 章节 | 学完后的可检验结果 |
|---|---|---|
| 0. 固定语境 | [00 版本与边界](00-version-and-scope.md) | 能确认正在读的就是 `core_v0.10.0`，并区分 MCore 与 legacy |
| 1. 建立骨架 | [01 心智模型](01-mental-model.md) | 能画出一次训练迭代的五层结构 |
| 2. 读懂组装 | [02 配置与 ModuleSpec](02-config-and-module-spec.md) | 能从 `TransformerConfig` 和 spec 找到实际算子实现 |
| 3. 跟踪计算 | [03 GPT 前向路径](03-gpt-forward-path.md) | 能从 token 跟到 loss，并写出关键张量形状 |
| 4. 理解切分 | [04 多维并行](04-parallelism.md) | 能说明 TP/PP/DP/CP/EP 分别切什么、在哪里通信 |
| 5. 理解时序 | [05 流水线与训练迭代](05-pipeline-and-training-step.md) | 能手画 warmup、1F1B、cooldown 时序 |
| 6. 补齐两端 | [06 数据](06-data-pipeline.md)、[07 梯度与优化器](07-gradients-and-optimizer.md) | 能连接 batch 产生与参数更新 |
| 7. 完整生命周期 | [08 Checkpoint 与推理](08-checkpoint-and-inference.md) | 能解释分片状态如何保存，以及训练模型如何进入生成循环 |
| 8. 动手验证 | [09 源码实验](09-source-reading-labs.md) | 完成不依赖 GPU 的结构实验和需要 GPU 的可选实验 |

遇到术语时查阅 [术语表](glossary.md)。自动生成文档可作为横向百科：CodeWiki 适合查看
模块关系和长篇说明，RepoWiki 适合快速浏览文件级摘要；本课程负责给出主线和取舍。
完成阅读路线后，进入 [六个开发型教程](../tutorials/README.md)，在真实中文维基数据、单卡
4090 和 8 卡 `super` 上把这些结构逐一跑通。

## 阅读方法

每章都按“问题 → 原理 → 源码锚点 → 易错点 → 自测”组织。建议在另一个窗口打开
`Megatron-LM/megatron/core`，先读本章列出的入口符号，再向下追一层，不要一开始逐文件阅读。

源码图谱已由 CodeGraph 建好。结构问题优先使用：

```text
定义在哪里        → codegraph_search
某区域如何工作    → codegraph_context
A 如何到达 B      → codegraph_trace
改动 X 影响什么   → codegraph_impact
```

注意：静态调用图会在 `ModuleSpec`、`nn.Module.__call__` 和回调处出现动态分派断点。这不是
索引错误，恰好是 Megatron Core 可插拔架构的重要特征；此时回到 spec 与实例字段继续追踪。
