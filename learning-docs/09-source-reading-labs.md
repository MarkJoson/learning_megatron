# 09｜源码阅读与验证实验

这些实验按风险和环境需求递增。前四个不要求安装 Megatron GPU 运行环境；后两个需要合适的
PyTorch/CUDA/NCCL/Transformer Engine 环境，不在当前工作区的完成范围内。

## Lab 1：版本与工作树验收（CPU）

```bash
git -C Megatron-LM describe --tags --exact-match
git -C Megatron-LM rev-parse HEAD
git -C Megatron-LM status --short
```

预期依次得到 `core_v0.10.0`、固定 commit、空状态。思考：为什么 `.codegraph/` 没出现在状态中？

## Lab 2：重建并查询结构索引（CPU）

```bash
cd Megatron-LM
codegraph status
```

然后在支持 CodeGraph 的客户端依次查询：

1. `GPTModel` 在哪里定义？
2. 获取 `initialize_model_parallel` 的签名。
3. 跟踪 `GPTModel.forward` 到 `TransformerLayer.forward`。

第三步应观察到动态分派断点。根据本课程第 02/03 章，用 spec 和构造字段人工桥接路径。这一实验
的目标不是强求图谱生成不存在的静态边，而是识别运行时模块组合。

## Lab 3：画进程坐标（纸笔/脚本均可）

选择 `world_size=32, TP=2, PP=4, CP=2, EP=1`：

1. 推导 DP size。
2. 为 global rank 0–31 写出 `(tp, cp, dp, pp)` 坐标。
3. 圈出 rank 0 的 TP、PP、CP、DP peers。
4. 对照 `initialize_model_parallel` 的 `order` 参数，解释改变 order 为什么会改变 rank 邻接而不改变
   各维 world size。

扩展：加入 EP 后，不再使用简单坐标猜测，列出需要调用的 `parallel_state` 查询 API。

## Lab 4：手工模拟 1F1B（CPU）

设 `PP=4, microbatches=8`。画出每个 stage 的 warmup、steady、cooldown；对每个 microbatch 标注
激活发送与梯度返回。再回答：

- stage 0 与 stage 3 的 warmup 数为何不同？
- 哪一时刻允许最后一次 microbatch 累加后启动完整 DP grad sync？
- 若 microbatches 小于 PP，会发生什么利用率问题？

最后对照 `forward_backward_pipelining_without_interleaving`，只找对应阶段边界，不要从第一行
逐分支抄读。

## Lab 5：追踪一个参数分片（CPU 静态实验）

阅读 `DistributedOptimizer._build_model_gbuf_param_range_map`，自己构造一个例子：grad buffer
长度 32，DP=4，某参数占全局区间 `[6, 14)`。求每个 DP rank 拥有的相交区间，以及参数内部的
子区间。这个实验能解释为什么 range map 需要同时记录 global、bucket、local、param 四套坐标。

## Lab 6：最小多 GPU 正确性实验（可选）

在独立、匹配 v0.10 的运行环境中，用极小 GPT 配置分别跑：

1. 单卡基线；
2. TP=2；
3. PP=2 且多个 microbatches；
4. DP=2 + distributed optimizer。

固定数据和随机种子，比对若干步 loss、梯度 norm 与 checkpoint 恢复后的下一步结果。先验证正确性，
再打开 overlap、recompute、sequence parallel 等性能选项，每次只改一个变量。

## Lab 7：性能剖析（可选）

用 Nsight Systems 或 PyTorch profiler 标注 forward/backward、P2P、DP collective 与 optimizer：

- 查 PP bubble 是否符合手算；
- 查 bucket collective 是否与反向重叠；
- 查 param all-gather 是否进入下一步关键路径；
- 查小 kernel/collective 是否过多。

最终报告同时记录吞吐、暴露通信时间、峰值显存和数值结果，避免只用 tokens/s 做单指标结论。
