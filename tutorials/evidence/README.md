# 已验收运行证据

只有真实通过的运行清单才会从被忽略的 `tutorials/runs/` 复制到这里。清单不得包含环境变量、
API key、用户名目录或模型权重；允许记录源码 commit、容器 image ID、GPU、命令、耗时、数值
阈值和小型产物 SHA256。

若某篇目录尚不存在，表示该篇尚未完成硬件验收，不能根据文档或静态检查推断为已跑通。

先用默认输出目录完成调试；整篇脚本通过后，设置
`MCORE_EVIDENCE_ROOT=tutorials/evidence` 重跑最终验收。以下命令会拒绝 fixture-only 数据、CPU
运行、错误源码 commit、缺少的并行拓扑、未激活的功能开关和不达标的数值指标：

```bash
./tutorials/scripts/verify_all.sh --require-evidence
```
