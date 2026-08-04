#!/usr/bin/env python3
"""Rebuild CodeWiki's static viewer from finalized local metadata."""

from pathlib import Path
import sys

from codewiki.cli.html_generator import HTMLGenerator


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: rebuild_codewiki_html.py DOCS_DIR REPO_DIR")

    docs_dir = Path(sys.argv[1]).resolve()
    repo_dir = Path(sys.argv[2]).resolve()
    generator = HTMLGenerator()
    repo_info = generator.detect_repository_info(repo_dir)
    generator.generate(
        output_path=docs_dir / "index.html",
        title=repo_info["name"],
        repository_url=repo_info["url"],
        github_pages_url=repo_info["github_pages_url"],
        docs_dir=docs_dir,
    )


if __name__ == "__main__":
    main()
