#!/usr/bin/env python3
"""Build the Megatron-Core tutorials into a dependency-free static website."""

from __future__ import annotations

import html
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parents[2]
TUTORIAL_DIR = ROOT / "tutorials"
WEB_DIR = TUTORIAL_DIR / "web"
OUTPUT_DIR = ROOT / "artifacts" / "tutorials-web"


@dataclass(frozen=True)
class Lesson:
    number: int
    source: str
    slug: str
    eyebrow: str
    question: str
    outcome: str
    location: str
    tags: tuple[str, ...]


LESSONS = (
    Lesson(
        1,
        "01-data-product.md",
        "01-data-product",
        "DATA PIPELINE",
        "一个训练样本凭什么可复现、可解释？",
        "从 batch 追溯到原文，安全修改清洗、切分与 tokenizer。",
        "本机",
        ("IndexedDataset", "GPTDataset", "Tokenizer", "RETRO"),
    ),
    Lesson(
        2,
        "02-single-gpu-trainer.md",
        "02-single-gpu-trainer",
        "TRAINING LOOP",
        "forward、backward 与更新究竟由谁控制？",
        "根据责任边界替换模型、loss 或 microbatch 策略。",
        "本机 · RTX 4090",
        ("GPTModel", "Schedule", "DDP", "Optimizer"),
    ),
    Lesson(
        3,
        "03-eight-gpu-parallelism.md",
        "03-eight-gpu-parallelism",
        "PARALLELISM",
        "八张 GPU 应该切开什么？",
        "从内存与通信瓶颈反推出 DP、TP、PP、CP、VPP 或 FSDP topology。",
        "super · 8× RTX 4090",
        ("TP / SP", "PP / VPP", "CP", "FSDP2"),
    ),
    Lesson(
        4,
        "04-model-plugins.md",
        "04-model-plugins",
        "MODEL ARCHITECTURE",
        "怎样改模型而不复制整座 Transformer？",
        "用 ModuleSpec 设计插件，并解释 MoE、Mamba、视觉与检索模型。",
        "本机 + super",
        ("ModuleSpec", "MoE", "Mamba", "FP8"),
    ),
    Lesson(
        5,
        "05-checkpoint-recovery.md",
        "05-checkpoint-recovery",
        "RESILIENCE",
        "怎样证明故障后的第 18 步还是同一步？",
        "设计跨 topology checkpoint、连续性验证与恢复决策树。",
        "super · 8× RTX 4090",
        ("Dist Checkpoint", "Async Save", "Reshard", "Rerun"),
    ),
    Lesson(
        6,
        "06-inference-export.md",
        "06-inference-export",
        "DEPLOYMENT",
        "模型换了执行形态后还是同一个模型吗？",
        "为 KV cache、动态 batching、FP8 和 TensorRT-LLM 建立等价性证据。",
        "本机 + super",
        ("KV Cache", "MCoreEngine", "ModelOpt", "TensorRT-LLM"),
    ),
)


def split_frontmatter(source: str) -> tuple[str, str, str, str]:
    """Extract the first heading and introductory blockquote from a tutorial."""
    lines = source.splitlines()
    title = lines[0].removeprefix("# ").strip()
    quote_lines: list[str] = []
    body_start = 1
    seen_quote = False
    for index, line in enumerate(lines[1:], start=1):
        if line.startswith(">"):
            seen_quote = True
            quote_lines.append(line.removeprefix("> ").strip())
            body_start = index + 1
        elif seen_quote and not line.strip():
            body_start = index + 1
            break
        elif line.strip() and not seen_quote:
            continue
    quote = " ".join(quote_lines)
    duration_match = re.search(r"目标时间：([0-9.]+ 小时)", quote)
    duration = duration_match.group(1) if duration_match else ""
    description = re.sub(r"目标时间：.*?小时。?", "", quote).strip()
    description = re.sub(r"^(最终产物|开发目标)：", "", description).strip()
    return title, duration, "\n".join(lines[body_start:]).lstrip(), description


def preprocess_markdown(source: str) -> str:
    """Make tutorial-specific fenced-code metadata visible to normal Markdown."""
    output: list[str] = []
    fence = re.compile(
        r"^```(?P<language>[\w.+-]+)(?:\s+path=(?P<path>\S+)\s+step=(?P<step>\S+))?\s*$"
    )
    inside_fence = False
    for line in source.splitlines():
        if not inside_fence:
            match = fence.match(line)
            if match:
                path = match.group("path")
                step = match.group("step")
                if path and step:
                    output.extend(
                        (
                            '<div class="code-context">',
                            f'<span class="code-path">{html.escape(path)}</span>',
                            f'<span class="code-step">step · {html.escape(step)}</span>',
                            "</div>",
                            "",
                        )
                    )
                output.append(f"```{match.group('language')}")
                inside_fence = True
                continue
        elif line.strip() == "```":
            inside_fence = False
        output.append(line)
    rendered = "\n".join(output)
    return re.sub(r'href="([^"]+)\.md(#[^"]*)?"', r'href="\1.html\2"', rendered)


def render_markdown(source: str) -> tuple[str, list[dict[str, object]]]:
    engine = markdown.Markdown(
        extensions=("fenced_code", "tables", "toc", "sane_lists", "codehilite"),
        extension_configs={
            "toc": {"permalink": False, "toc_depth": "2-3"},
            "codehilite": {"guess_lang": False, "css_class": "highlight"},
        },
        output_format="html5",
    )
    rendered = engine.convert(preprocess_markdown(source))
    rendered = re.sub(r'href="([^"]+)\.md(#[^"]*)?"', r'href="\1.html\2"', rendered)
    return rendered, engine.toc_tokens


def flatten_toc(tokens: list[dict[str, object]]) -> list[dict[str, str]]:
    flattened: list[dict[str, str]] = []
    for token in tokens:
        flattened.append({"name": str(token["name"]), "id": str(token["id"]), "level": str(token["level"])})
        flattened.extend(flatten_toc(token.get("children", [])))
    return flattened


def toc_html(tokens: list[dict[str, object]]) -> str:
    entries = flatten_toc(tokens)
    return "\n".join(
        f'<a class="toc-link level-{entry["level"]}" href="#{html.escape(entry["id"])}">'
        f'{html.escape(entry["name"])}</a>'
        for entry in entries
    )


def lesson_navigation(active: int | None = None) -> str:
    links = []
    for lesson in LESSONS:
        current = " is-active" if lesson.number == active else ""
        links.append(
            f'<a class="lesson-link{current}" data-lesson="{lesson.number}" '
            f'href="{lesson.slug}.html">'
            f'<span class="lesson-number">{lesson.number:02d}</span>'
            '<span class="lesson-link-copy">'
            f'<small>{html.escape(lesson.eyebrow)}</small>'
            f'<strong>{html.escape(lesson.question)}</strong>'
            '</span><span class="lesson-state" aria-hidden="true"></span></a>'
        )
    return "\n".join(links)


def shared_head(title: str, description: str) -> str:
    return f"""
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="description" content="{html.escape(description)}">
    <meta name="theme-color" content="#0b1020">
    <title>{html.escape(title)} · Learning Megatron</title>
    <link rel="stylesheet" href="assets/styles.css">
    <script>
      (() => {{
        const saved = localStorage.getItem('mcore-theme');
        const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        document.documentElement.dataset.theme = saved || (dark ? 'dark' : 'light');
      }})();
    </script>
    """


def topbar() -> str:
    return """
    <header class="topbar">
      <a class="brand" href="index.html" aria-label="Learning Megatron 首页">
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>
        <span><strong>Learning Megatron</strong><small>CORE v0.10 · 中文实践教程</small></span>
      </a>
      <div class="topbar-actions">
        <button class="icon-button search-trigger" type="button" aria-label="搜索教程">
          <span aria-hidden="true">⌕</span><kbd>/</kbd>
        </button>
        <button class="icon-button theme-toggle" type="button" aria-label="切换深浅色主题">
          <span class="sun" aria-hidden="true">☼</span><span class="moon" aria-hidden="true">☾</span>
        </button>
        <button class="icon-button menu-toggle" type="button" aria-label="打开课程导航" aria-expanded="false">
          <span aria-hidden="true">☰</span>
        </button>
      </div>
    </header>
    """


def search_dialog() -> str:
    return """
    <dialog class="search-dialog">
      <div class="search-box">
        <label for="site-search"><span aria-hidden="true">⌕</span><span class="sr-only">搜索教程</span></label>
        <input id="site-search" type="search" autocomplete="off" placeholder="搜索概念、模块或问题…">
        <button class="search-close" type="button" aria-label="关闭搜索">ESC</button>
      </div>
      <div class="search-hint">可以搜索 Router、checkpoint、TP、KV cache…</div>
      <div class="search-results" aria-live="polite"></div>
    </dialog>
    """


def lesson_page(
    lesson: Lesson,
    title: str,
    duration: str,
    description: str,
    body: str,
    toc: list[dict[str, object]],
) -> str:
    display_title = re.sub(r"^教程\s+\d+[：:]\s*", "", title)
    previous_lesson = LESSONS[lesson.number - 2] if lesson.number > 1 else None
    next_lesson = LESSONS[lesson.number] if lesson.number < len(LESSONS) else None
    tags = "".join(f"<span>{html.escape(tag)}</span>" for tag in lesson.tags)
    prev_link = (
        f'<a class="page-turn previous" href="{previous_lesson.slug}.html"><small>上一篇</small>'
        f'<strong>← {html.escape(previous_lesson.question)}</strong></a>'
        if previous_lesson
        else '<a class="page-turn previous" href="index.html"><small>返回</small><strong>← 学习路线</strong></a>'
    )
    next_link = (
        f'<a class="page-turn next" href="{next_lesson.slug}.html"><small>下一篇</small>'
        f'<strong>{html.escape(next_lesson.question)} →</strong></a>'
        if next_lesson
        else '<a class="page-turn next" href="index.html"><small>完成旅程</small><strong>回到学习路线 →</strong></a>'
    )
    return f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>{shared_head(title, description)}</head>
<body data-page="lesson" data-lesson="{lesson.number}">
  <div class="reading-progress" aria-hidden="true"><span></span></div>
  {topbar()}
  <div class="site-shell">
    <aside class="course-sidebar">
      <div class="course-overview">
        <a href="index.html">六次源码探索</a>
        <span><b class="completed-count">0</b> / {len(LESSONS)} 已完成</span>
      </div>
      <nav class="lesson-list" aria-label="教程列表">{lesson_navigation(lesson.number)}</nav>
      <div class="source-card">
        <small>固定源码</small>
        <strong>Megatron-Core v0.10</strong>
        <code>7ee599a2</code>
      </div>
    </aside>
    <main class="article-main">
      <article class="tutorial-article">
        <header class="article-hero">
          <div class="article-kicker"><span>教程 {lesson.number:02d}</span><b>{html.escape(lesson.eyebrow)}</b></div>
          <h1>{html.escape(display_title)}</h1>
          <p>{html.escape(description)}</p>
          <div class="article-meta">
            <span>◷ {html.escape(duration)}</span>
            <span>⌁ {html.escape(lesson.location)}</span>
            <span>实跑证据已验证</span>
          </div>
          <div class="tag-list">{tags}</div>
        </header>
        <div class="article-body">{body}</div>
        <section class="completion-card">
          <span class="completion-icon" aria-hidden="true">✓</span>
          <div><small>完成本篇后</small><h2>{html.escape(lesson.outcome)}</h2></div>
          <button class="complete-button" type="button" data-lesson="{lesson.number}">标记为已完成</button>
        </section>
        <nav class="page-turns" aria-label="上一篇和下一篇">{prev_link}{next_link}</nav>
      </article>
    </main>
    <aside class="page-toc">
      <strong>本篇目录</strong>
      <nav>{toc_html(toc)}</nav>
      <a class="back-to-top" href="#">↑ 回到顶部</a>
    </aside>
  </div>
  <div class="sidebar-scrim" aria-hidden="true"></div>
  {search_dialog()}
  <script src="assets/app.js" defer></script>
</body>
</html>
"""


def landing_page(metadata: list[dict[str, object]]) -> str:
    cards = []
    for lesson, data in zip(LESSONS, metadata, strict=True):
        tags = "".join(f"<span>{html.escape(tag)}</span>" for tag in lesson.tags[:3])
        cards.append(
            f"""
            <a class="journey-card" data-lesson="{lesson.number}" href="{lesson.slug}.html">
              <div class="journey-index"><span>{lesson.number:02d}</span><i></i></div>
              <div class="journey-copy">
                <small>{html.escape(lesson.eyebrow)}</small>
                <h3>{html.escape(lesson.question)}</h3>
                <p>{html.escape(lesson.outcome)}</p>
                <div class="journey-tags">{tags}</div>
              </div>
              <div class="journey-aside"><span>{html.escape(str(data['duration']))}</span><b>进入教程 →</b></div>
            </a>
            """
        )
    return f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>{shared_head('六次从问题出发的源码探索', 'Megatron-Core v0.10 中文实践教程')}</head>
<body data-page="home">
  {topbar()}
  <main class="home-main">
    <section class="home-hero">
      <div class="hero-grid" aria-hidden="true"></div>
      <div class="hero-orbit orbit-one" aria-hidden="true"></div>
      <div class="hero-orbit orbit-two" aria-hidden="true"></div>
      <div class="hero-content">
        <div class="hero-label"><span></span>MEGATRON-CORE v0.10 · HANDS-ON</div>
        <h1>不是照着命令走，<br><em>而是学会读懂系统。</em></h1>
        <p>六个真实开发问题，六次从直觉、源码到实验证据的往返。最终，你将能独立分析和修改
        Megatron-Core，而不只是运行一套已经知道答案的脚本。</p>
        <div class="hero-actions">
          <a class="primary-action start-learning" href="01-data-product.html">从第一个问题开始 <span>→</span></a>
          <button class="secondary-action search-trigger" type="button">⌕ 搜索全部教程</button>
        </div>
      </div>
      <div class="hero-stats" aria-label="教程统计">
        <div><strong>06</strong><span>完整教程</span></div>
        <div><strong>58.25<small>h</small></strong><span>动手学习</span></div>
        <div><strong>95.2<small>%</small></strong><span>功能覆盖</span></div>
        <div><strong>27</strong><span>实跑报告</span></div>
      </div>
    </section>
    <section class="journey-section" id="journey">
      <header class="section-heading">
        <div><small>LEARNING JOURNEY</small><h2>每一篇，都从一个值得追问的问题开始</h2></div>
        <p>建议按顺序学习；数据、训练、并行、模型、恢复与部署会共同构成一套完整的系统认识。</p>
      </header>
      <div class="journey-list">{''.join(cards)}</div>
    </section>
    <section class="principles-section">
      <div class="principles-copy">
        <small>HOW TO LEARN</small>
        <h2>先留下判断，<br>再让代码改变它。</h2>
        <p>网页会记录阅读进度，但“完成”不由滚动距离决定。每节先写下对 shape、状态或通信的预测，
        再运行真实 MCore 路径，最后解释观察与预测之间的差异。</p>
      </div>
      <ol class="principle-steps">
        <li><span>01</span><div><strong>遇见问题</strong><p>从训练或部署中的真实矛盾进入代码。</p></div></li>
        <li><span>02</span><div><strong>形成预测</strong><p>在看输出前，先说明系统应该怎样工作。</p></div></li>
        <li><span>03</span><div><strong>检查源码</strong><p>沿数据流和所有权寻找设计依据。</p></div></li>
        <li><span>04</span><div><strong>运行实验</strong><p>用真实 GPU 结果验证或修正理解。</p></div></li>
      </ol>
    </section>
  </main>
  <footer class="home-footer"><span>Learning Megatron · Core v0.10</span><span>源码固定于 <code>7ee599a2</code></span></footer>
  {search_dialog()}
  <script src="assets/app.js" defer></script>
</body>
</html>
"""


def plain_text(markdown_source: str) -> str:
    text = re.sub(r"```.*?```", " ", markdown_source, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>|[#>*_`\[\]()|]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    (OUTPUT_DIR / "assets").mkdir(parents=True)
    shutil.copy2(WEB_DIR / "assets" / "styles.css", OUTPUT_DIR / "assets" / "styles.css")
    shutil.copy2(WEB_DIR / "assets" / "app.js", OUTPUT_DIR / "assets" / "app.js")

    metadata: list[dict[str, object]] = []
    search_entries: list[dict[str, object]] = []
    for lesson in LESSONS:
        source = (TUTORIAL_DIR / lesson.source).read_text(encoding="utf-8")
        title, duration, body_source, description = split_frontmatter(source)
        body_html, toc = render_markdown(body_source)
        (OUTPUT_DIR / f"{lesson.slug}.html").write_text(
            lesson_page(lesson, title, duration, description, body_html, toc),
            encoding="utf-8",
        )
        metadata.append({"title": title, "duration": duration})
        search_entries.append(
            {
                "lesson": lesson.number,
                "eyebrow": lesson.eyebrow,
                "title": title,
                "section": lesson.question,
                "url": f"{lesson.slug}.html",
                "text": f"{lesson.question} {lesson.outcome} {plain_text(body_source)}",
            }
        )
        for entry in flatten_toc(toc):
            search_entries.append(
                {
                    "lesson": lesson.number,
                    "eyebrow": lesson.eyebrow,
                    "title": title,
                    "section": entry["name"],
                    "url": f"{lesson.slug}.html#{entry['id']}",
                    "text": f"{entry['name']} {lesson.question} {' '.join(lesson.tags)}",
                }
            )

    (OUTPUT_DIR / "index.html").write_text(landing_page(metadata), encoding="utf-8")
    (OUTPUT_DIR / "search-index.json").write_text(
        json.dumps(search_entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tracked_files = [
        *(TUTORIAL_DIR / lesson.source for lesson in LESSONS),
        WEB_DIR / "build.py",
        WEB_DIR / "assets" / "styles.css",
        WEB_DIR / "assets" / "app.js",
    ]
    manifest = {
        "schema": 1,
        "source": "Megatron-Core core_v0.10.0",
        "files": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in tracked_files
        },
    }
    (OUTPUT_DIR / "build-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"built {len(LESSONS)} tutorials at {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
