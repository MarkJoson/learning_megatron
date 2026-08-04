# 可复现版本清单

生成日期：2026-08-02。

| 组件 | 固定版本 | 验证信息 |
|---|---|---|
| Megatron-LM | tag `core_v0.10.0` | commit `7ee599a25ca15f042c1087176b73ebddb0566d02` |
| RepoWiki | PyPI `repowiki[web]==0.2.0` | distribution metadata 为 `0.2.0` |
| CodeWiki | commit `050dd263c211fee36fd34eb45790cf0a8eab77ee` | CLI/package `1.0.1` |
| CodeWiki provider | `codex` | 使用本机 `codex login` 的 ChatGPT 订阅 |
| CodeWiki model | `gpt-5.6-sol` | 主模型与聚类模型一致 |
| Python | `3.12.13` | 两套独立 `uv` 虚拟环境 |

## 已知上游细节

- RepoWiki 0.2.0 的 wheel 元数据正确，但其 `repowiki --version` 仍打印 `0.1.0`。
  本项目以 `importlib.metadata.version("repowiki") == "0.2.0"` 作为安装验收依据。
- RepoWiki 0.2.0 的全局缓存键遗漏了输出语言，可能让已有英文缓存覆盖 `--lang zh`。
  `bootstrap_tools.sh` 会应用 `repowiki-language-cache.patch`，把语言与 schema 版本加入四类分析
  缓存键，并加强简体中文 system prompt；这同时避免 DeepSeek 在部分模块退回英文说明。
- CodeWiki 导入时需要 `tiktoken` 的 `cl100k_base` 数据。本项目把缓存固定在
  `.cache/tiktoken/`，避免每次运行都访问网络。
- CodeWiki 固定版本所带 CAW Codex provider 把完整 prompt 放入单个命令行参数，较大的
  `transformer_core` 会触发 Linux `E2BIG`。安装脚本应用 `codewiki-codex-stdin.patch`，改为
  通过 stdin 传递 prompt，内容不变且绕开 argv 长度上限。
- CodeWiki 配置文件由上游 CLI 写入用户目录 `~/.codewiki/config.json`；工作区脚本
  `configure_codewiki.sh` 可以重建同样的非敏感配置。
- RepoWiki 的 DeepSeek 密钥从环境变量读取；生成脚本也会自动加载被 `.gitignore` 排除的
  工作区 `.env`，不会把密钥写入生成文档或版本库。
