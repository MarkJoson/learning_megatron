(() => {
  const root = document.documentElement;
  const body = document.body;
  const storageKey = "mcore-completed-lessons";
  const lastLessonKey = "mcore-last-lesson";

  const readCompleted = () => {
    try {
      return new Set(JSON.parse(localStorage.getItem(storageKey) || "[]").map(Number));
    } catch (_) {
      return new Set();
    }
  };

  const writeCompleted = (completed) => {
    localStorage.setItem(storageKey, JSON.stringify([...completed].sort()));
  };

  const updateProgressUI = () => {
    const completed = readCompleted();
    document.querySelectorAll("[data-lesson]").forEach((element) => {
      const lesson = Number(element.dataset.lesson);
      element.classList.toggle("is-complete", completed.has(lesson));
    });
    document.querySelectorAll(".complete-button").forEach((button) => {
      const done = completed.has(Number(button.dataset.lesson));
      button.classList.toggle("is-complete", done);
      button.textContent = done ? "✓ 已完成" : "标记为已完成";
    });
    document.querySelectorAll(".completed-count").forEach((node) => {
      node.textContent = String(completed.size);
    });
  };

  document.querySelectorAll(".complete-button").forEach((button) => {
    button.addEventListener("click", () => {
      const completed = readCompleted();
      const lesson = Number(button.dataset.lesson);
      completed.has(lesson) ? completed.delete(lesson) : completed.add(lesson);
      writeCompleted(completed);
      updateProgressUI();
    });
  });

  const currentLesson = Number(body.dataset.lesson || 0);
  if (currentLesson) {
    localStorage.setItem(lastLessonKey, String(currentLesson));
  }
  document.querySelectorAll(".start-learning").forEach((link) => {
    const last = Number(localStorage.getItem(lastLessonKey) || 0);
    if (last >= 1 && last <= 6) {
      const target = document.querySelector(`.journey-card[data-lesson="${last}"]`);
      if (target) {
        link.href = target.getAttribute("href");
        link.firstChild.textContent = `继续教程 ${String(last).padStart(2, "0")} `;
      }
    }
  });
  updateProgressUI();

  document.querySelectorAll(".theme-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      localStorage.setItem("mcore-theme", next);
    });
  });

  const menuButton = document.querySelector(".menu-toggle");
  const closeMenu = () => {
    body.classList.remove("sidebar-open");
    menuButton?.setAttribute("aria-expanded", "false");
  };
  menuButton?.addEventListener("click", () => {
    const open = body.classList.toggle("sidebar-open");
    menuButton.setAttribute("aria-expanded", String(open));
  });
  document.querySelector(".sidebar-scrim")?.addEventListener("click", closeMenu);
  document.querySelectorAll(".lesson-link").forEach((link) => link.addEventListener("click", closeMenu));

  const progressBar = document.querySelector(".reading-progress span");
  const updateReadingProgress = () => {
    if (!progressBar) return;
    const article = document.querySelector(".tutorial-article");
    if (!article) return;
    const start = article.offsetTop;
    const total = Math.max(article.offsetHeight - window.innerHeight, 1);
    const progress = Math.min(1, Math.max(0, (window.scrollY - start) / total));
    progressBar.style.width = `${progress * 100}%`;
  };
  document.addEventListener("scroll", updateReadingProgress, { passive: true });
  updateReadingProgress();

  const tocLinks = [...document.querySelectorAll(".toc-link")];
  if (tocLinks.length) {
    const sections = tocLinks
      .map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1))))
      .filter(Boolean);
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (!visible.length) return;
        tocLinks.forEach((link) => link.classList.remove("is-active"));
        const active = tocLinks.find((link) => decodeURIComponent(link.hash.slice(1)) === visible[0].target.id);
        active?.classList.add("is-active");
      },
      { rootMargin: "-90px 0px -72% 0px", threshold: [0, 1] }
    );
    sections.forEach((section) => observer.observe(section));
  }

  document.querySelectorAll(".article-body pre").forEach((pre) => {
    if (pre.querySelector(".copy-code")) return;
    const button = document.createElement("button");
    button.className = "copy-code";
    button.type = "button";
    button.textContent = "复制";
    button.addEventListener("click", async () => {
      const code = pre.querySelector("code")?.innerText || pre.innerText;
      await navigator.clipboard.writeText(code.replace(/复制$/, ""));
      button.textContent = "已复制";
      window.setTimeout(() => (button.textContent = "复制"), 1200);
    });
    pre.appendChild(button);
  });

  const searchDialog = document.querySelector(".search-dialog");
  const searchInput = document.querySelector("#site-search");
  const results = document.querySelector(".search-results");
  let searchIndex = null;

  const loadSearch = async () => {
    if (!searchIndex) searchIndex = await fetch("search-index.json").then((response) => response.json());
    return searchIndex;
  };

  const renderResults = async (query) => {
    const index = await loadSearch();
    const normalized = query.trim().toLocaleLowerCase();
    if (!normalized) {
      results.innerHTML = '<div class="search-empty">输入关键词，查找六篇教程中的概念和章节。</div>';
      return;
    }
    const words = normalized.split(/\s+/).filter(Boolean);
    const matches = index
      .map((entry) => {
        const haystack = `${entry.title} ${entry.section} ${entry.text}`.toLocaleLowerCase();
        const score = words.reduce((total, word) => total + (haystack.includes(word) ? 1 : 0), 0);
        return { entry, score };
      })
      .filter(({ score }) => score === words.length)
      .slice(0, 12);
    results.innerHTML = matches.length
      ? matches
          .map(
            ({ entry }) =>
              `<a class="search-result" href="${entry.url}"><span>${String(entry.lesson).padStart(2, "0")}</span>` +
              `<div><strong>${entry.section}</strong><small>${entry.eyebrow} · ${entry.title}</small></div></a>`
          )
          .join("")
      : '<div class="search-empty">没有找到结果。试试更短的模块名或概念。</div>';
  };

  const openSearch = async () => {
    if (!searchDialog) return;
    searchDialog.showModal();
    await loadSearch();
    searchInput.focus();
    renderResults(searchInput.value);
  };
  const closeSearch = () => searchDialog?.close();
  document.querySelectorAll(".search-trigger").forEach((button) => button.addEventListener("click", openSearch));
  document.querySelector(".search-close")?.addEventListener("click", closeSearch);
  searchInput?.addEventListener("input", (event) => renderResults(event.target.value));
  searchDialog?.addEventListener("click", (event) => {
    if (event.target === searchDialog) closeSearch();
  });
  document.addEventListener("keydown", (event) => {
    const typing = /INPUT|TEXTAREA/.test(document.activeElement?.tagName || "");
    if (event.key === "/" && !typing) {
      event.preventDefault();
      openSearch();
    }
  });
})();
