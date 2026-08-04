# 功能覆盖矩阵

覆盖标准：必须同时具备源码航标、学习者亲手修改和可重复的运行断言。按此标准，六篇教程
覆盖 21 个功能域中的 20 个，即 **95.2%**。S3 数据后端需要额外对象存储服务，本课程只做
源码导航，不计为已覆盖。

| # | Megatron-Core 功能域 | 教程 | 实际证据 |
|---:|---|---|---|
| 1 | 配置、初始化、parallel state、日志、timer、microbatch、rerun | 2/3/5 | 单卡与 8-rank 生命周期、rerun 故障注入 |
| 2 | IndexedDataset 与 tokenizer | 1 | `.bin/.idx` 往返校验与 SHA256 manifest |
| 3 | GPT/BERT/T5/blended 数据集 | 1/4 | 固定 batch 与模型 smoke |
| 4 | multimodal/RETRO 数据 | 1/4 | 微型图片/邻居索引 fixture |
| 5 | TransformerConfig、ModuleSpec、扩展机制 | 2/4 | 自定义层 spec 和临时 worktree 测试 |
| 6 | attention、MLP、norm、RoPE、packed sequence、MLA | 2/4 | forward/backward 和形状断言 |
| 7 | fusions、JIT/CUDA Graph、activation recompute | 3/4 | kernel/graph/recompute 实测 |
| 8 | Transformer Engine、BF16、FP8 | 4 | Ada 上真实 FP8 路径，无静默回退 |
| 9 | GPTModel | 2 | 中文 MiniGPT 训练 loss 下降 |
| 10 | BERT/T5 | 4 | 微型模型 forward/backward |
| 11 | Vision/LLaVA/RETRO 模型 | 4 | 合成输入 smoke |
| 12 | Mamba/SSM | 4 | Mamba kernel 和一轮反向传播 |
| 13 | TP/SP | 3 | TP=2、sequence parallel 与单卡 loss 对照 |
| 14 | PP/P2P/虚拟交错流水线 | 3 | PP=2 与 virtual pipeline 训练步 |
| 15 | DP、MCore DDP、FSDP、grad buffer | 2/3 | DP=8、DDP/FSDP 对比 |
| 16 | Context Parallel | 3 | CP=2 长序列训练步 |
| 17 | MoE、router、dispatcher、EP/ETP、upcycling | 4 | 8 卡 token 守恒与非零 expert 梯度 |
| 18 | optimizer、distributed optimizer、scheduler | 2/3 | 参数更新和分片 optimizer 状态 |
| 19 | distributed checkpointing | 5 | 同拓扑/跨拓扑恢复与损坏回退 |
| 20 | inference、KV cache、scheduler、ModelOpt、export、TRT-LLM | 6 | 动态批处理、PTQ、engine build 和输出对照 |
| 21 | S3 IndexedDataset 后端 | 未覆盖 | 仅阅读 `datasets/utils_s3.py`，不计入 |
