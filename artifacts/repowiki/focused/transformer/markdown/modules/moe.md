# moe

> 实现高性能 MoE 模型训练所需的专家并行、路由、令牌调度与负载均衡等核心模块。

该模块是 Megatron-Core 中 MoE（Mixture of Experts）训练的核心实现，提供从专家层定义、路由器、令牌调度器到分布式检查点转换的完整工具链。它支持多种并行策略组合（如专家并行与张量/数据/序列/流水线并行），并集成了负载均衡算法（如 aux loss 和 Sinkhorn）、性能优化（如 GroupedGEMM、FP8）以及从稠密模型到 MoE 模型的运行时转换（upcycling）。模块内各文件协同工作：experts.py 定义专家网络结构，router.py 负责路由决策，token_dispatcher.py 处理令牌在专家间的分发与回收，moe_layer.py 将三者组装为完整的 MoE 层，moe_utils.py 提供辅助函数，shared_experts.py 实现共享专家，upcycling_utils.py 支持模型转换。

## Files

### `moe/README.md`

提供 MoE 模块的功能概述、并行策略说明、用户指南和参数列表。

### `moe/experts.py`

定义专家网络的具体实现，包括 GroupedMLP（基于 GroupedGEMM 的高效实现）、SequentialMLP（顺序执行多个专家）和 TEGroupedMLP（基于 TransformerEngine 的版本），并处理专家层的分布式检查点。

- `expert_dist_ckpt_decorator` (function) - 装饰器，用于在专家层共享状态字典时临时切换张量并行状态为专家张量并行状态，以支持专家层与注意力层不同的 TP 大小。
- `GroupedMLP` (class) - 使用 GroupedGEMM 并行执行多个专家，提高计算效率，支持 gated linear unit 和多种激活函数。
- `SequentialMLP` (class) - 顺序执行多个专家，每个专家独立前向传播，适用于专家数量较少或未启用 GroupedGEMM 的场景。
- `TEGroupedMLP` (class) - 基于 TransformerEngine 的 GroupedMLP 实现，利用 TE 的 GroupedLinear 优化性能。

### `moe/grouped_gemm_util.py`

提供 GroupedGEMM 库的可用性检查和断言，并暴露操作接口。

- `grouped_gemm_is_available` (function) - 检查 grouped_gemm 库是否已安装。
- `assert_grouped_gemm_is_available` (function) - 断言 grouped_gemm 可用，否则抛出异常并提示安装命令。

### `moe/legacy_a2a_token_dispatcher.py`

实现基于 AlltoAll 的旧版令牌调度器（MoEAlltoAllSEQTokenDispatcher），在序列级别进行令牌分发，支持令牌丢弃和填充。

- `MoEAlltoAllSEQTokenDispatcher` (class) - 旧版 AlltoAll 调度器，将整个序列分发到专家，隐藏状态被分区，支持容量控制和令牌丢弃。

### `moe/moe_layer.py`

定义 MoE 层的组装逻辑，包括路由器、专家网络和令牌调度器的初始化与组合，以及前向传播流程。

- `BaseMoELayer` (class) - MoE 层的抽象基类，负责计算本地专家数量、索引和并行组信息。
- `MoELayer` (class) - 具体的 MoE 层实现，根据配置选择路由器、专家类型和令牌调度器，并执行前向传播。

### `moe/moe_utils.py`

提供 MoE 训练中常用的辅助函数，包括负载均衡损失、z-loss、Sinkhorn 路由、容量计算、令牌置换与反置换等。

- `switch_load_balancing_loss_func` (function) - 计算 Switch Transformer 中的辅助负载均衡损失。
- `z_loss_func` (function) - 计算 z-loss，鼓励路由器 logits 保持较小以增强稳定性。
- `sinkhorn` (function) - 实现 Sinkhorn 算法，用于 S-BASE 路由的负载均衡。
- `get_capacity` (function) - 根据令牌数、专家数和容量因子计算每个专家的容量。
- `permute` (function) - 根据路由映射对令牌进行置换，以便分发到对应专家。
- `unpermute` (function) - 将专家输出反置换回原始令牌顺序。

### `moe/router.py`

实现路由器，负责根据输入令牌计算路由概率和专家选择，支持 TopK 路由和多种负载均衡策略。

- `Router` (class) - 路由器抽象基类，定义门控权重和路由接口。
- `TopKRouter` (class) - 实现 TopK 路由，支持 aux loss、Sinkhorn 和 z-loss 等负载均衡方法。

### `moe/shared_experts.py`

实现共享专家 MLP，可与其他专家并行执行，支持门控机制和与令牌调度器的重叠执行。

- `SharedExpertMLP` (class) - 共享专家 MLP，继承自 MLP，支持门控和流重叠优化。

### `moe/token_dispatcher.py`

定义令牌调度器的抽象基类及两种实现：AllGather 和 AlltoAll，负责令牌在专家间的分发与回收，并支持共享专家的集成。

- `MoETokenDispatcher` (class) - 令牌调度器抽象基类，定义 token_permutation 和 token_unpermutation 接口。
- `MoEAllGatherTokenDispatcher` (class) - 基于 AllGather 的调度器，在 TP*EP 通信域内收集所有令牌，然后本地路由。
- `MoEAlltoAllTokenDispatcher` (class) - 基于 AlltoAll 的调度器，将令牌直接发送到对应专家所在的设备，减少通信量。

### `moe/upcycling_utils.py`

提供将稠密模型转换为 MoE 模型的运行时工具，处理状态字典的键重映射和权重复制。

- `_get_keys_endswith` (function) - 从状态字典中获取以指定后缀结尾的所有键。
- `_covert_to_moe_state_dict` (function) - 将稠密模型的状态字典转换为 MoE 模型的状态字典，处理权重和偏置的复制与重命名。

## Key Concepts

- **专家并行 (Expert Parallelism)**: 将专家网络分布到不同设备上，每个设备处理一部分专家和一部分训练样本，通过令牌调度器实现令牌在专家间的分发。
- **令牌调度 (Token Dispatch)**: 根据路由器的决策，将令牌从输入序列分发到对应的专家设备，并收集专家输出，支持 AllGather 和 AlltoAll 两种通信模式。
- **负载均衡 (Load Balancing)**: 通过辅助损失（aux loss）或 Sinkhorn 算法，确保令牌均匀分配给各专家，避免某些专家过载。
- **GroupedGEMM**: 一种将多个专家的小矩阵乘法合并为一个大矩阵乘法的高效实现，提高 GPU 利用率，适用于本地专家数量大于 1 的场景。
- **Upcycling**: 将预训练的稠密模型转换为 MoE 模型，通过复制稠密 MLP 的权重到多个专家并初始化路由器，实现模型规模的扩展。

## Internal Relationships

- `moe/moe_layer.py` → `moe/router.py`: moe_layer.py 导入 TopKRouter 来初始化路由器。
- `moe/moe_layer.py` → `moe/experts.py`: moe_layer.py 根据配置选择 GroupedMLP、SequentialMLP 或 TEGroupedMLP 作为专家网络。
- `moe/moe_layer.py` → `moe/token_dispatcher.py`: moe_layer.py 根据配置选择 MoEAllGatherTokenDispatcher 或 MoEAlltoAllTokenDispatcher 作为令牌调度器。
- `moe/moe_layer.py` → `moe/legacy_a2a_token_dispatcher.py`: moe_layer.py 在配置指定 alltoall_seq 时使用 MoEAlltoAllSEQTokenDispatcher。
- `moe/moe_layer.py` → `moe/shared_experts.py`: moe_layer.py 在启用共享专家时初始化 SharedExpertMLP 并传递给令牌调度器。
- `moe/router.py` → `moe/moe_utils.py`: router.py 使用 moe_utils.py 中的负载均衡损失、Sinkhorn 和 z-loss 函数。
- `moe/token_dispatcher.py` → `moe/moe_utils.py`: token_dispatcher.py 使用 moe_utils.py 中的 permute、unpermute 和 get_capacity 函数。
- `moe/experts.py` → `moe/grouped_gemm_util.py`: experts.py 使用 grouped_gemm_util.py 来检查 GroupedGEMM 可用性。
- `moe/upcycling_utils.py` → `moe/experts.py`: upcycling_utils.py 依赖 experts.py 中的 GroupedMLP 结构来正确重映射权重。
