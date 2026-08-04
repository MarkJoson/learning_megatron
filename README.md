# LearningMegatron

这是一个面向 **Megatron Core v0.10** 的本地源码学习工作区。源码固定在 NVIDIA
Megatron-LM 的 `core_v0.10.0` 标签；自动文档由 RepoWiki 和 CodeWiki 生成，人工整理的
中文课程位于 `learning-docs/`。

## 从这里开始

1. 阅读 [`learning-docs/README.md`](learning-docs/README.md)，按推荐路线学习。
2. 进入 [`tutorials/README.md`](tutorials/README.md)，完成六个可运行的开发项目；也可以运行
   `./tooling/serve_docs.sh`，打开 `http://127.0.0.1:8000/tutorials-web/` 使用网页版本。
3. 同一个文档服务器的 `http://127.0.0.1:8000/codewiki/` 提供 CodeWiki 源码百科；RepoWiki
   位于启动输出中提示的另一个地址。
4. 在 `.env` 中配置 `DEEPSEEK_API_KEY` 后运行 `tooling/generate_repowiki.sh`，生成 RepoWiki 的
   Markdown 与 HTML 版本；脚本会自动加载该文件。

## 目录

| 路径 | 内容 |
|---|---|
| `Megatron-LM/` | 固定到 `core_v0.10.0` 的上游源码，以及本地 `.codegraph/` 索引 |
| `learning-docs/` | 中文“原理 → 实现 → 实验”课程 |
| `tutorials/` | 六篇 4–12 小时、包含代码快照和真实验收的开发教程 |
| `tutorials/web/` | 从 Markdown 生成教程网页的构建器、样式与交互 |
| `artifacts/codewiki/` | CodeWiki 自动生成的开发者文档与静态站点 |
| `artifacts/repowiki/` | RepoWiki 自动生成的 Markdown/HTML 文档 |
| `artifacts/tutorials-web/` | 可直接浏览的六篇教程静态站点 |
| `.venvs/` | RepoWiki 与 CodeWiki 的隔离 Python 环境 |
| `tooling/` | 安装、配置、生成和验收脚本 |

## 常用命令

```bash
# 重新安装固定版本的工具
./tooling/bootstrap_tools.sh

# 配置 CodeWiki 使用当前 Codex 订阅
./tooling/configure_codewiki.sh

# 重建/同步 Megatron-LM 的 CodeGraph 索引
./tooling/init_codegraph.sh

# 单独生成两套 Wiki
./tooling/generate_codewiki.sh
./tooling/generate_repowiki.sh

# 或一次生成全部（需要先导出 DEEPSEEK_API_KEY）
./tooling/generate_wikis.sh

# 验收源码、工具和文档产物
./tooling/check_docs.sh

# 构建教程网页，并在本机启动全部文档站点（可选参数为端口）
./tooling/serve_docs.sh 8000
```

`.env` 已被 `.gitignore` 排除，不会提交到版本库；也可以在当前 shell 中导出
`DEEPSEEK_API_KEY`。示例见 [`tooling/env.example`](tooling/env.example)。版本与已知上游差异见
[`tooling/VERSIONS.md`](tooling/VERSIONS.md)。
