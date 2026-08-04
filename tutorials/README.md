# Megatron-Core v0.10：六次从问题出发的源码探索

这套教程面向已经会写普通 PyTorch `nn.Module` 和训练循环、但第一次系统接触
Megatron-Core 的开发者。六篇教程共同构建一个中文 MiniGPT 平台，但真正的主线不是把平台
“装出来”，而是让读者逐步获得解释它、质疑它和修改它的能力。每一篇从开发现场中的矛盾开始，
先形成预测，再把源码与运行结果当作调查材料；自动脚本只负责保存事实，不替读者得出理解。

源码固定为 `core_v0.10.0`：
`7ee599a25ca15f042c1087176b73ebddb0566d02`。

## 六个问题，六次能力变化

| # | 进入教程时的问题 | 离开时能独立做什么 | 学习时间 | 运行位置 |
|---|---|---|---:|---|
| 1 | [一个训练样本凭什么可复现、可解释？](01-data-product.md) | 从 batch 追溯到原文，安全修改清洗、切分与 tokenizer | 7.25 小时 | 本机 |
| 2 | [forward、backward 与更新究竟由谁控制？](02-single-gpu-trainer.md) | 根据责任边界替换模型、loss 或 microbatch 策略 | 9 小时 | 本机 RTX 4090 |
| 3 | [八张 GPU 应该切开什么？](03-eight-gpu-parallelism.md) | 从内存与通信瓶颈反推出 topology | 11.25 小时 | `super` |
| 4 | [怎样改模型而不复制整座 Transformer？](04-model-plugins.md) | 用 ModuleSpec 设计插件，并解释 MoE/Mamba 等结构 | 11.75 小时 | 本机 + `super` |
| 5 | [怎样证明故障后的第 18 步还是同一步？](05-checkpoint-recovery.md) | 设计跨 topology checkpoint 与恢复决策树 | 8.5 小时 | `super` |
| 6 | [模型换了执行形态后还是同一个模型吗？](06-inference-export.md) | 为 cache、batching、FP8 和 engine 建立等价性证据 | 10.5 小时 | 本机 + `super` |

“学习时间”包含阅读、亲手输入/修改代码、实验和复盘；首次拉取或编译训练容器与
TensorRT-LLM 容器不计入。每篇的机器执行耗时会另行写入 `evidence/`。

## 怎样让实验帮助你思考

每节第一次看到观察数字或断言时，先停下来写一个预测：张量会是什么 shape，哪一类状态应该被
保留，结果改变可能来自哪一层。然后从 `tutorials/labs/tutorial-XX/starter` 修改代码，运行实验，
最后才与正文中的实跑观察和 `solution` 对照。预测错误并不妨碍完成教程；无法解释为什么错，才
说明还需要回到源码。

开始第一篇前，用下面的命令排除源码或环境版本不一致：

```bash
./tooling/check_docs.sh
./tutorials/environment/build_images.sh train
./tutorials/environment/run_local.sh \
  python tutorials/environment/preflight.py --stack train
```

两套镜像的版本边界、远端同步规则和可传入变量见
[environment/README.md](environment/README.md)。

文档中的 `path=... step=...` 代码块说明实验发生在哪里，`solution/run*.sh` 保存已经跑通的参照
实现。它们的意义是让你在怀疑环境或代码抄写时有一个稳定对照，而不是提供一条无需理解的
“正确路线”。`tutorials/scripts/verify_all.sh` 会检查代码、路径引用和 evidence 契约。

涉及修改 Megatron 源码的练习由 `tutorials/scripts/new_worktree.sh` 创建 detached 临时
worktree，不会污染固定的上游 checkout。所有运行产物进入被忽略的 `tutorials/runs/`；
只有脱敏后的运行清单进入 `tutorials/evidence/`。

## 两条导航线

- “为什么这样设计”：从 [人工学习路线](../learning-docs/README.md) 进入。
- “这个符号在哪里、谁调用它”：从 CodeWiki/RepoWiki 或本地 CodeGraph 进入。

教程中的“源码航标”全部指向 `Megatron-LM/megatron/core`，不会以
`megatron/legacy` 或 `megatron.training` 作为实现主线。

## 为什么仍然保留严格的自动验收

教程需要容纳疑问，但实验事实不能含糊：命令应可复制执行，GPU 功能不能用 mock、CPU 回退或
“仅导入成功”代替。每个计入覆盖率的功能域都有源码航标、学习者代码修改和真实运行断言，完整
对应关系见 [coverage-matrix.md](coverage-matrix.md)。这些约束负责证明“现象确实发生过”；正文
则负责帮助读者理解它为什么发生，以及下一次没有现成脚本时该怎样调查。
