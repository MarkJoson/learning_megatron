#!/usr/bin/env python3
"""Verify generated tutorial pages, internal links, and source freshness."""

from __future__ import annotations

import hashlib
import json
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "artifacts" / "tutorials-web"
PAGES = ["index.html", *(f"0{number}-{name}.html" for number, name in (
    (1, "data-product"),
    (2, "single-gpu-trainer"),
    (3, "eight-gpu-parallelism"),
    (4, "model-plugins"),
    (5, "checkpoint-recovery"),
    (6, "inference-export"),
))]


class Document(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.assets: list[str] = []
        self.h1_count = 0
        self.lesson_links = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if element_id := values.get("id"):
            self.ids.add(element_id)
        if tag == "a" and (href := values.get("href")):
            self.hrefs.append(href)
            if values.get("data-lesson"):
                self.lesson_links += 1
        if tag == "h1":
            self.h1_count += 1
        if tag == "script" and (src := values.get("src")):
            self.assets.append(src)
        if tag == "link" and (href := values.get("href")):
            self.assets.append(href)


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def main() -> None:
    errors: list[str] = []
    manifest_path = SITE / "build-manifest.json"
    if not manifest_path.is_file():
        fail(errors, "missing build-manifest.json; run python tutorials/web/build.py")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for source, expected in manifest.get("files", {}).items():
            path = ROOT / source
            if not path.is_file():
                fail(errors, f"missing website source: {source}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                fail(errors, f"stale website output after source changed: {source}")

    parsed: dict[str, Document] = {}
    for filename in PAGES:
        path = SITE / filename
        if not path.is_file() or path.stat().st_size < 4000:
            fail(errors, f"missing or empty website page: {filename}")
            continue
        text = path.read_text(encoding="utf-8")
        bad_markers = ("[LLM " + "Error]", "TO" + "DO:")
        if any(marker in text for marker in bad_markers):
            fail(errors, f"placeholder content in website page: {filename}")
        document = Document()
        document.feed(text)
        parsed[filename] = document
        if document.h1_count != 1:
            fail(errors, f"expected one h1 in {filename}, got {document.h1_count}")
        for asset in document.assets:
            parts = urlsplit(asset)
            if parts.scheme or parts.netloc:
                fail(errors, f"remote runtime asset in {filename}: {asset}")
            elif not (SITE / parts.path).is_file():
                fail(errors, f"missing asset in {filename}: {asset}")

    for filename, document in parsed.items():
        for href in document.hrefs:
            parts = urlsplit(href)
            if parts.scheme in {"http", "https", "mailto"} or parts.netloc:
                continue
            target_name = unquote(parts.path) or filename
            target = SITE / target_name
            if not target.is_file():
                fail(errors, f"broken link in {filename}: {href}")
                continue
            if parts.fragment and target_name.endswith(".html"):
                target_doc = parsed.get(target_name)
                if target_doc and unquote(parts.fragment) not in target_doc.ids:
                    fail(errors, f"broken fragment in {filename}: {href}")

    index_doc = parsed.get("index.html")
    if index_doc and index_doc.lesson_links != 6:
        fail(errors, f"homepage should link six lessons, got {index_doc.lesson_links}")

    entries: list[dict[str, object]] = []
    search_path = SITE / "search-index.json"
    if not search_path.is_file():
        fail(errors, "missing search-index.json")
    else:
        entries = json.loads(search_path.read_text(encoding="utf-8"))
        lessons = {entry.get("lesson") for entry in entries}
        if lessons != set(range(1, 7)) or len(entries) < 50:
            fail(errors, "search index does not cover all tutorial sections")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"tutorial website passed: {len(PAGES)} pages, {len(entries)} search entries")


if __name__ == "__main__":
    main()
