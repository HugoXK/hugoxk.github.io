// Bilingual essays are bundled for file:// previews. Single-language Markdown
// entries can still use blog/posts/<slug>.md.
(function () {
  "use strict";
  const byId = id => document.getElementById(id);
  const currentLang = () => document.documentElement.lang === "zh" ? "zh" : "en";
  const label = (en, zh) => currentLang() === "zh" ? zh : en;
  const posts = window.BLOG_POSTS.slice().sort((a, b) => b.date.localeCompare(a.date));
  const slug = new URLSearchParams(location.search).get("slug");
  const index = posts.findIndex(post => post.slug === slug);
  const title = post => label(post.title, post.titleZh || post.title);
  const link = post => "blog.html?slug=" + encodeURIComponent(post.slug);
  let parser;
  let revision = 0;

  function loadParser() {
    if (!parser) {
      parser = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "js/marked.min.js";
        script.onload = () => resolve(window.marked);
        script.onerror = reject;
        document.head.appendChild(script);
      });
    }
    return parser;
  }

  function element(tag, className, text) {
    const el = document.createElement(tag);
    el.className = className;
    el.textContent = text;
    return el;
  }

  function renderList() {
    const list = byId("post-list");
    list.replaceChildren();
    byId("blog-empty").hidden = !!posts.length;
    for (const post of posts) {
      const entry = element("a", "post-card", "");
      entry.href = link(post);
      const date = element("time", "post-card-date", post.date);
      date.dateTime = post.date;
      const copy = element("div", "entry-copy", "");
      copy.append(element("h2", "post-card-title", title(post)));
      if (post.summary) {
        copy.append(element("p", "post-card-summary", label(post.summary, post.summaryZh || post.summary)));
      }
      entry.append(date, copy);
      list.append(entry);
    }
  }

  function adjacent() {
    const nav = byId("adjacent");
    nav.replaceChildren();
    for (const offset of [-1, 1]) {
      const post = posts[index + offset];
      if (!post) continue;
      const a = element("a", offset < 0 ? "newer" : "older", "");
      a.href = link(post);
      a.append(element("small", "", offset < 0 ? label("← Newer", "← 较新") : label("Older →", "较早 →")),
        element("span", "", title(post)));
      nav.append(a);
    }
  }

  async function markdown(post) {
    if (post.body) return label(post.body, post.bodyZh || post.body);
    if (!/^[a-z0-9-]+$/.test(post.slug)) throw Error("Invalid slug");
    const response = await fetch("blog/posts/" + post.slug + ".md");
    if (!response.ok) throw Error("Missing post");
    return response.text();
  }

  async function renderPost() {
    const id = ++revision;
    const post = posts[index];
    document.title = title(post) + label(" — Ke Xu", " — 许可");
    byId("post-title").textContent = title(post);
    const date = element("time", "", label("Written ", "写于 ") + post.date);
    date.dateTime = post.date;
    byId("post-meta").replaceChildren(date);
    adjacent();
    initComments(post.slug);
    const body = byId("post-body");
    try {
      const [marked, md] = await Promise.all([loadParser(), markdown(post)]);
      if (id !== revision) return;
      body.innerHTML = marked.parse(md);
      if (post.url) {
        const ref = element("aside", "reading", "");
        const source = element("a", "", post.source + " ↗");
        source.href = post.url;
        ref.append(element("small", "", label("Reading", "参考阅读")), source);
        body.append(ref);
      }
    } catch {
      if (id === revision) body.textContent = label("Could not load this essay.", "暂时无法加载文章。");
    }
  }

  function initComments(slug) {
    var container = document.getElementById("giscus-container");
    if (!container) { return; }
    container.innerHTML = "";

    var cfg = (typeof BLOG_GISCUS !== "undefined") ? BLOG_GISCUS : null;
    if (!cfg || !cfg.repoId || !cfg.categoryId) {
      container.parentElement.hidden = true;
      return;
    }
    container.parentElement.hidden = false;

    var s = document.createElement("script");
    s.src = "https://giscus.app/client.js";
    s.crossOrigin = "anonymous";
    s.async = true;
    s.setAttribute("data-repo", cfg.repo);
    s.setAttribute("data-repo-id", cfg.repoId);
    s.setAttribute("data-category", cfg.category);
    s.setAttribute("data-category-id", cfg.categoryId);
    s.setAttribute("data-mapping", "specific");
    s.setAttribute("data-term", "blog-" + slug);
    s.setAttribute("data-strict", "0");
    s.setAttribute("data-reactions-enabled", "1");
    s.setAttribute("data-emit-metadata", "0");
    s.setAttribute("data-input-position", "top");
    s.setAttribute("data-theme", "light");
    s.setAttribute("data-lang", (currentLang() === "zh") ? "zh-CN" : "en");
    container.appendChild(s);
  }

  function render() {
    const detail = index !== -1;
    byId("view-list").hidden = detail;
    byId("view-post").hidden = !detail;
    const back = byId("journal-back");
    back.href = detail ? "blog.html" : "index.html";
    back.textContent = detail ? label("← All essays", "← 全部文章") : label("← Ke Xu", "← 返回主页");
    if (detail) renderPost();
    else renderList();
  }

  // i18n dispatches langchange for the initial language as well as toggles.
  document.addEventListener("langchange", render);
})();
