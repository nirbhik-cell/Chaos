"""Build the project page from README.md, in the layout of nirbhik-cell.github.io.

The page is served from https://nirbhik-cell.github.io/Chaos/, the same origin as the
main site, so it loads the main site's stylesheet, fonts, scripts and KaTeX from /assets/...
and picks up the same theme, navigation and dark/light toggle.

Usage:
    pip install markdown pygments
    python docs/build_site.py                      # writes site/, for deployment
    ASSET_BASE=https://nirbhik-cell.github.io python docs/build_site.py   # for local preview

Math is written as $...$ and $$...$$ and converted to the \\( \\) and \\[ \\] delimiters
the main site's math.js expects.
"""

import html
import os
import re
import shutil
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("ASSET_BASE", "").rstrip("/")  # "" means root-relative (same origin)
REPO = "https://github.com/nirbhik-cell/Chaos"
SITE = "https://nirbhik-cell.github.io"
PAGE_URL = SITE + "/Chaos/"
TITLE = "Maps, flows and chaos"

readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()

# The page supplies its own title, author block and table of contents.
start = readme.find("## Abstract")
if start < 0:
    sys.exit("README abstract not found")
body = re.sub(r"## Contents\n.*?(?=\n## )", "", readme[start:], flags=re.S)
lede = ("A numerical study of chaos in maps and flows, from the logistic map to the Lorenz attractor. "
        "Summer research with Dr. Sudeshna Sinha at IISER Mohali, expanded since.")

# ---- protect math from the markdown parser -------------------------------------------------
maths = []
TOKEN = re.compile(
    r"(?P<code>```.*?```|`[^`\n]*`)"        # code is left alone
    r"|\$\$(?P<disp>.+?)\$\$"
    r"|\$(?P<inl>(?!\s)[^$\n]+?(?<!\s))\$",
    re.S,
)


def protect(match):
    if match.group("code") is not None:
        return match.group(0)
    if match.group("disp") is not None:
        maths.append(("disp", match.group("disp").strip()))
        return "\n\nzzmath%dzz\n\n" % (len(maths) - 1)
    maths.append(("inl", match.group("inl")))
    return "zzmath%dzz" % (len(maths) - 1)


body = TOKEN.sub(protect, body)

# GitHub starts a list straight after a paragraph and nests at 3 spaces; python-markdown does neither.
out, fenced = [], False
for line in body.splitlines():
    if line.startswith("```"):
        fenced = not fenced
    elif not fenced:
        item = re.match(r"( *)(?:[-*]|1\.) ", line)
        if item and not item.group(1) and out and out[-1] and not re.match(r"\s|[-*] |\d+\. ", out[-1]):
            out.append("")
        if re.match(r"   [-*] ", line):
            line = " " + line
    out.append(line)
body = chr(10).join(out)


# ---- markdown -> html ----------------------------------------------------------------------
def slugify(value, sep):
    """Match GitHub's heading anchors so the README's own #links keep working."""
    value = re.sub(r"[^\w\- ]", "", value.strip().lower())
    return value.replace(" ", sep)


md = markdown.Markdown(
    extensions=["tables", "fenced_code", "toc", "codehilite", "sane_lists"],
    extension_configs={
        "toc": {"slugify": slugify, "permalink": "#", "permalink_title": "Link to this section"},
        "codehilite": {"css_class": "codehilite", "guess_lang": False},
    },
)
content = md.convert(body)

# ---- restore math with the delimiters math.js renders ---------------------------------------


def restore(match):
    kind, tex = maths[int(match.group(1))]
    tex = html.escape(tex, quote=False)
    if kind == "disp":
        return '<div class="arithmatex">\\[\n%s\n\\]</div>' % tex
    return '<span class="arithmatex">\\(%s\\)</span>' % tex


content = re.sub(r"<p>zzmath(\d+)zz</p>", restore, content)   # display math sits in its own paragraph
content = re.sub(r"zzmath(\d+)zz", restore, content)

# ---- links: files in the repo go to GitHub; figures are published next to the page ------------
content = re.sub(r'href="((?:chaos|experiments|tests|docs)/[^"]*)"',
                 lambda m_: 'href="%s/blob/main/%s"' % (REPO, m_.group(1)), content)

# ---- table of contents from the h2 headings ----------------------------------------------------
heads = re.findall(r'<h2 id="([^"]+)">(.*?)<a class="headerlink"', content, re.S)
toc = "".join(
    '<li><a href="#%s">%s</a></li>' % (i, re.sub(r"^\d+\.\s*", "", re.sub(r"<[^>]+>", "", t).strip()))
    for i, t in heads
)

A = BASE  # prefix for the main site's assets

page = f"""<!doctype html>
<html lang="en" data-theme="dark">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{TITLE} | Nirbhik Gupta</title>
    <meta name="description" content="{html.escape(lede, quote=True)}">
    <meta name="color-scheme" content="dark light">
    <meta name="theme-color" content="#07090b">
    <link rel="canonical" href="{PAGE_URL}">
    <meta property="og:site_name" content="Nirbhik Gupta">
    <meta property="og:title" content="{TITLE}">
    <meta property="og:description" content="{html.escape(lede, quote=True)}">
    <meta property="og:url" content="{PAGE_URL}">
    <meta property="og:type" content="article">
    <meta property="og:image" content="{PAGE_URL}figures/flows/lorenz_3d.png">
    <link rel="icon" href="{A}/assets/images/favicon.svg" type="image/svg+xml">
    <script>
      (function () {{
        var root = document.documentElement;
        try {{
          var saved = localStorage.getItem("theme");
          root.dataset.theme = saved === "light" || saved === "dark"
            ? saved
            : (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
          var tc = document.querySelector('meta[name="theme-color"]');
          if (tc && root.dataset.theme === "light") tc.setAttribute("content", "#f4f1e8");
        }} catch (e) {{}}
        root.classList.add("js");
      }})();
    </script>
    <link rel="preload" href="{A}/assets/fonts/newsreader-var.woff2" as="font" type="font/woff2" crossorigin>
    <link rel="preload" href="{A}/assets/fonts/jetbrains-mono-var.woff2" as="font" type="font/woff2" crossorigin>
    <link rel="stylesheet" href="{A}/assets/css/main.css">
    <link rel="stylesheet" href="{A}/assets/vendor/katex/katex.min.css">
    <style>
      /* project page extras that the main stylesheet does not cover */
      .keynums {{ font: 500 0.82rem var(--font-mono); letter-spacing: 0.04em; color: var(--text-dim); margin-top: 0.4rem; }}
      /* matplotlib figures have white backgrounds, so keep them framed in both themes */
      .article__body img {{ border: 1px solid var(--line); background: #fff; }}
      .article__body .arithmatex, .article__body table {{ position: relative; }}
      .article__body .arithmatex {{ overflow-x: auto; }}
      .article__body table {{ display: block; overflow-x: auto; }}
      .article__body div.arithmatex {{ margin: 1.2rem 0; }}
      .article__body :not(pre) > code {{ overflow-wrap: anywhere; }}
      @media (max-width: 700px) {{
        .article__body span.arithmatex {{ display: inline-block; max-width: 100%; overflow: auto hidden; vertical-align: bottom; }}
        .article__body .katex-display > .katex > .katex-html > .tag {{ position: static; padding-left: 1em; }}
        .article__body, .article__body li {{ min-width: 0; overflow-wrap: break-word; }}
      }}
      .article__body .katex {{ font-size: 1.02em; }}
      .article__body div.arithmatex .katex {{ font-size: 0.95em; }}
    </style>
  </head>
  <body>
    <a class="skip-link" href="#main">Skip to content</a>
    <div class="sweep" aria-hidden="true"></div>
    <div class="shell">
      <header class="rail" id="rail">
        <div class="rail__bar">
          <a class="wordmark" href="/" aria-label="Nirbhik Gupta, home">Nirbhik Gupta</a>
          <button class="menu-button" type="button" aria-expanded="false" aria-controls="site-nav">
            <span class="menu-button__label">Menu</span>
          </button>
        </div>
        <div class="rail__panel" id="site-nav">
          <nav aria-label="Primary">
            <ul class="rail__group">
              <li><a class="rail__link" href="/projects/" aria-current="page">Projects &amp; Publications</a></li>
              <li><a class="rail__link" href="/blog/">Blog</a></li>
              <li><a class="rail__link" href="/cv/">CV</a></li>
              <li><a class="rail__link" href="/contact/">Contact</a></li>
            </ul>
          </nav>
          <div class="rail__foot">
            <button class="theme-toggle" type="button" role="switch" aria-checked="true" aria-label="Dark theme">
              <span class="switch" aria-hidden="true">
                <svg class="switch__icon switch__icon--sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
                <svg class="switch__icon switch__icon--moon" viewBox="0 0 24 24"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z"/></svg>
                <span class="switch__thumb"></span>
              </span>
              <span class="theme-toggle__label" aria-hidden="true">Dark</span>
            </button>
          </div>
        </div>
      </header>
      <div class="main">
        <main id="main" tabindex="-1">
<article class="article">
  <header class="article__header">
    <a class="back-link" href="/projects/">&larr; Back to projects</a>
    <p class="eyebrow">Computational physics &middot; Nonlinear dynamics &middot; 2025&ndash;2026</p>
    <h1>{TITLE}</h1>
    <p class="article__lede">{html.escape(lede)}</p>
    <p class="article__links"><a href="{REPO}" target="_blank" rel="noopener">Source on GitHub</a></p>
    <p class="keynums">Nirbhik Gupta &nbsp;&middot;&nbsp; supervised by Dr. Sudeshna Sinha &nbsp;&middot;&nbsp; 33 experiment scripts &nbsp;&middot;&nbsp; 87 figures</p>
  </header>
  <nav class="toc" aria-labelledby="toc-title">
    <h2 id="toc-title">On this page</h2>
    <ol>{toc}</ol>
  </nav>
  <div class="article__body">
{content}
  </div>
</article>
        </main>
        <footer class="site-footer">
          <div class="site-footer__top">
            <p>Light travels 299,792,458 m/s. This page tried its best.</p>
            <ul class="social-links" aria-label="Contact links">
              <li><a class="social-link" href="https://www.github.com/nirbhik-cell" aria-label="GitHub" target="_blank" rel="noopener me"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.18-3.37-1.18-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02A9.57 9.57 0 0 1 12 7.85c.85 0 1.71.12 2.51.36 1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2Z"/></svg></a> </li>
              <li><a class="social-link" href="https://www.linkedin.com/in/nirbhik-gupta" aria-label="LinkedIn" target="_blank" rel="noopener me"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.3 3.5a2.3 2.3 0 1 1 0 4.6 2.3 2.3 0 0 1 0-4.6ZM3.3 9h4v11.7h-4V9Zm6.5 0h3.8v1.6h.05c.53-1 1.83-2 3.77-2 4.03 0 4.78 2.65 4.78 6.1v6h-4v-5.32c0-1.27-.02-2.9-1.77-2.9s-2.05 1.38-2.05 2.8v5.42h-4V9Z"/></svg></a> </li>
            </ul>
          </div>
          <div class="site-footer__base">
            <span>&copy; 2026 Nirbhik Gupta</span>
            <a class="to-top" href="#main">Back to top &uarr;</a>
          </div>
        </footer>
      </div>
    </div>
    <script src="{A}/assets/js/site.js" defer></script>
    <script src="{A}/assets/vendor/katex/katex.min.js" defer></script>
    <script src="{A}/assets/vendor/katex/auto-render.min.js" defer></script>
    <script src="{A}/assets/js/math.js" defer></script>
  </body>
</html>
"""

out_dir = os.path.join(ROOT, "site")
os.makedirs(out_dir, exist_ok=True)
shutil.copytree(os.path.join(ROOT, "figures"), os.path.join(out_dir, "figures"), dirs_exist_ok=True)
with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
    f.write(page)
print("wrote", os.path.join(out_dir, "index.html"), "with", len(maths), "math pieces,", len(heads), "sections")
