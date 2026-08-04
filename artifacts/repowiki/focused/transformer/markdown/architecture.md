# Architecture

**Type:** framework

该代码库是 Megatron-Core 中 MoE（混合专家）模块的框架实现，提供专家并行、路由、令牌分发、负载均衡和性能优化等核心功能。它通过模块化设计将 MoE 层、路由器、令牌分发器和专家网络解耦，支持多种并行策略和配置选项。

## Component Diagram

```mermaid
graph TD
  A[MoELayer] --> B[Router]
  A --> C[TokenDispatcher]
  A --> D[Experts]
  B --> E[MoEUtils]
  C --> E
  D --> F[GroupedGEMM]
  D --> G[SharedExperts]
  A --> H[UpcyclingUtils]
```

## Components

### MoELayer

MoE 层的核心实现，负责协调路由器、令牌分发器和专家网络，处理输入输出。

Files: `moe/moe_layer.py`

### Router

实现 Top-K 路由和负载均衡算法（aux_loss、sinkhorn），决定每个令牌分配给哪些专家。

Files: `moe/router.py`

### TokenDispatcher

负责令牌在专家之间的分发和收集，支持 allgather、alltoall 等策略。

Files: `moe/token_dispatcher.py`, `moe/legacy_a2a_token_dispatcher.py`

### Experts

定义专家网络的结构，支持 GroupedGEMM 优化和共享专家。

Files: `moe/experts.py`, `moe/shared_experts.py`, `moe/grouped_gemm_util.py`

### MoEUtils

提供辅助工具函数，如辅助损失计算、令牌置换等。

Files: `moe/moe_utils.py`

### UpcyclingUtils

支持模型 upcycling 和 granular upcycling 功能。

Files: `moe/upcycling_utils.py`

## Sequence Diagram

```mermaid
sequenceDiagram
  participant Input
  participant MoELayer
  participant Router
  participant TokenDispatcher
  participant Experts
  participant Output
  Input->>MoELayer: 输入张量
  MoELayer->>Router: 路由请求
  Router->>MoELayer: 路由决策（top-k 专家索引和权重）
  MoELayer->>TokenDispatcher: 分发令牌
  TokenDispatcher->>Experts: 发送令牌到对应专家
  Experts->>TokenDispatcher: 返回处理结果
  TokenDispatcher->>MoELayer: 收集结果
  MoELayer->>Output: 输出张量
```

## Data Flow

输入张量进入 MoELayer，Router 根据令牌特征计算路由权重，TokenDispatcher 根据路由结果将令牌分发到对应的专家网络，专家网络处理后再由 TokenDispatcher 收集结果并还原顺序，最终输出。整个过程支持多种并行策略和负载均衡算法。
