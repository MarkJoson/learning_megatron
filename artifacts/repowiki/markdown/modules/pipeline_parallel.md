# pipeline_parallel

> 提供 GPU 优化的流水线并行训练组件，支持跨多个 GPU 的模型分片与高效的前向/反向传播调度。

该模块实现了流水线并行（pipeline parallelism）的核心机制，包括跨 GPU 的点对点通信（p2p_communication）和多种前向/反向传播调度策略（schedules）。它支持非均匀序列长度、虚拟流水线并行（virtual pipeline parallelism）、激活检查点（activation checkpointing）以及环形交换通信（ring exchange）。模块通过 get_forward_backward_func 根据并行配置返回合适的调度函数，并处理张量形状通信、梯度同步和 MoE 辅助损失缩放等细节。

## Files

### `__init__.py`

模块入口，导出 get_forward_backward_func 函数。

- `get_forward_backward_func` (function) - 从 schedules 模块导入并重新导出，用于获取流水线并行前向/反向传播调度函数。

### `p2p_communication.py`

实现流水线并行阶段之间的点对点张量通信，包括形状通信和实际数据通信。

- `_communicate_shapes` (function) - 在发送实际张量前，通过点对点通信交换张量形状，支持非均匀序列长度。使用 ring_exchange 或 batch_isend_irecv 进行通信。
- `recv_forward` (function) - 从流水线前一个阶段接收前向传播所需的张量。
- `recv_backward` (function) - 从流水线后一个阶段接收反向传播所需的梯度张量。
- `send_forward` (function) - 将前向传播的输出张量发送到流水线后一个阶段。
- `send_backward` (function) - 将反向传播的梯度张量发送到流水线前一个阶段。
- `send_forward_recv_backward` (function) - 同时发送前向输出并接收反向梯度，用于流水线调度中的同步操作。
- `send_backward_recv_forward` (function) - 同时发送反向梯度并接收前向输出，用于流水线调度中的同步操作。

### `schedules.py`

定义流水线并行的前向/反向传播调度策略，包括非交错和交错模式。

- `get_forward_backward_func` (function) - 根据流水线并行大小和虚拟流水线并行大小，返回合适的 forward_backward 函数。
- `forward_backward_pipelining_with_interleaving` (function) - 实现交错式流水线调度（virtual pipeline parallelism），将模型分为多个虚拟阶段，提高负载均衡。
- `forward_backward_pipelining_without_interleaving` (function) - 实现非交错式流水线调度，每个 GPU 负责一个连续模型块，使用 1F1B 调度策略。
- `forward_backward_no_pipelining` (function) - 无流水线并行时的前向/反向传播，用于单 GPU 或数据并行场景。

## Key Concepts

- **流水线并行 (Pipeline Parallelism)**: 将模型按层切分到多个 GPU，每个 GPU 负责一部分层，通过点对点通信传递中间激活和梯度。
- **虚拟流水线并行 (Virtual Pipeline Parallelism)**: 将每个 GPU 的模型块进一步切分为多个虚拟阶段，通过交错调度提高 GPU 利用率，减少空闲时间。
- **1F1B 调度 (One-Forward-One-Backward)**: 非交错流水线中常用的调度策略，每个微批次先执行前向传播，再执行反向传播，以平衡内存和通信开销。
- **环形交换通信 (Ring Exchange)**: 一种高效的集体通信原语，允许同时向相邻 rank 发送和接收数据，减少通信延迟。
- **激活检查点 (Activation Checkpointing)**: 在反向传播时重新计算前向激活，以节省内存，但增加计算开销。调度函数支持部分微批次的激活检查点。

## Internal Relationships

- `__init__.py` → `schedules.py`: __init__.py 从 schedules.py 导入 get_forward_backward_func 作为模块公共 API。
- `schedules.py` → `p2p_communication.py`: schedules.py 调用 p2p_communication 中的函数（如 send_forward, recv_backward 等）来实现阶段间通信。
