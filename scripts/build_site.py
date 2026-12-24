#!/usr/bin/env python3
"""Build a zero-dependency interactive Model Atlas, KaTeX Reader & 59-Figure Gallery
for `stat-learning-numpy`.

Automatically discovers every `ch*/` directory (`model.md`, `model.py`, `demo.py`,
and `fig/*.png`) so adding new chapters requires zero site-code edits.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent

CHAPTER_META: Dict[str, Dict[str, str]] = {
    "ch02-perceptron": {"en": "Ch. 02 · Perceptron (Primal & Dual)", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch03-knn": {"en": "Ch. 03 · k-Nearest Neighbors & KD-Tree", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch04a-naive-bayes": {"en": "Ch. 04a · Naive Bayes (MLE)", "group": "supervised-gen", "groupZh": "监督 · 生成与序列模型", "groupEn": "Supervised · Generative & Sequence"},
    "ch04b-bayes-estimation": {"en": "Ch. 04b · Bayesian Estimation (Laplace)", "group": "supervised-gen", "groupZh": "监督 · 生成与序列模型", "groupEn": "Supervised · Generative & Sequence"},
    "ch05-decision-tree": {"en": "Ch. 05 · Decision Trees (ID3 / C4.5 / CART)", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch06-logistic-maxent": {"en": "Ch. 06 · Logistic Regression & MaxEnt", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch07-svm": {"en": "Ch. 07 · Support Vector Machines (SMO & Kernels)", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch08-boosting": {"en": "Ch. 08 · AdaBoost Ensemble", "group": "supervised-disc", "groupZh": "监督 · 判别模型", "groupEn": "Supervised · Discriminative"},
    "ch09-em": {"en": "Ch. 09 · EM Algorithm & Gaussian Mixtures", "group": "supervised-gen", "groupZh": "监督 · 生成与序列模型", "groupEn": "Supervised · Generative & Sequence"},
    "ch10-hmm": {"en": "Ch. 10 · Hidden Markov Models (HMM)", "group": "supervised-gen", "groupZh": "监督 · 生成与序列模型", "groupEn": "Supervised · Generative & Sequence"},
    "ch11-crf": {"en": "Ch. 11 · Linear-Chain CRF", "group": "supervised-gen", "groupZh": "监督 · 生成与序列模型", "groupEn": "Supervised · Generative & Sequence"},
    "ch14-clustering": {"en": "Ch. 14 · Clustering (K-Means / AGNES / DBSCAN)", "group": "unsupervised", "groupZh": "无监督 · 聚类与矩阵分解", "groupEn": "Unsupervised · Clustering & Matrix"},
    "ch15-svd": {"en": "Ch. 15 · Singular Value Decomposition (SVD)", "group": "unsupervised", "groupZh": "无监督 · 聚类与矩阵分解", "groupEn": "Unsupervised · Clustering & Matrix"},
    "ch16-pca": {"en": "Ch. 16 · Principal Component Analysis (PCA)", "group": "unsupervised", "groupZh": "无监督 · 聚类与矩阵分解", "groupEn": "Unsupervised · Clustering & Matrix"},
    "ch17-lsa": {"en": "Ch. 17 · Latent Semantic Analysis (LSA)", "group": "topic-graph", "groupZh": "主题模型 · MCMC 与图排序", "groupEn": "Topic Models · MCMC & Graph"},
    "ch18-plsa": {"en": "Ch. 18 · Probabilistic LSA (pLSA)", "group": "topic-graph", "groupZh": "主题模型 · MCMC 与图排序", "groupEn": "Topic Models · MCMC & Graph"},
    "ch19-mcmc": {"en": "Ch. 19 · MCMC (Metropolis-Hastings & Gibbs)", "group": "topic-graph", "groupZh": "主题模型 · MCMC 与图排序", "groupEn": "Topic Models · MCMC & Graph"},
    "ch20-lda": {"en": "Ch. 20 · Latent Dirichlet Allocation (LDA)", "group": "topic-graph", "groupZh": "主题模型 · MCMC 与图排序", "groupEn": "Topic Models · MCMC & Graph"},
    "ch21-pagerank": {"en": "Ch. 21 · PageRank Graph Ranking", "group": "topic-graph", "groupZh": "主题模型 · MCMC 与图排序", "groupEn": "Topic Models · MCMC & Graph"},
}


def extract_symbols(source: str) -> List[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
            out.append(node.name)
    return out


def discover_chapters(out_dir: Path) -> List[Dict[str, Any]]:
    chapters: List[Dict[str, Any]] = []
    for ch_dir in sorted(p for p in ROOT.glob("ch*") if p.is_dir()):
        cid = ch_dir.name
        md_path = ch_dir / "model.md"
        model_path = ch_dir / "model.py"
        demo_path = ch_dir / "demo.py"
        if not (md_path.exists() and model_path.exists()):
            continue

        md_text = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        model_code = model_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        demo_code = demo_path.read_text(encoding="utf-8").replace("\r\n", "\n") if demo_path.exists() else ""

        m_h1 = re.search(r"^#\s+(.+)$", md_text, re.M)
        title_zh = m_h1.group(1).strip() if m_h1 else cid
        meta = CHAPTER_META.get(
            cid,
            {"en": cid, "group": "extension", "groupZh": "扩展章节", "groupEn": "Extended Chapters"},
        )

        # Extract short summary paragraph right after H1
        body_after_h1 = md_text[m_h1.end() :].strip() if m_h1 else md_text
        first_para = body_after_h1.split("\n\n", 1)[0].replace("\n", " ").strip()

        # Copy all real matplotlib figures
        figs: List[Dict[str, str]] = []
        fig_dir = ch_dir / "fig"
        if fig_dir.exists():
            dst_fig_dir = out_dir / "figs" / cid
            dst_fig_dir.mkdir(parents=True, exist_ok=True)
            for png in sorted(fig_dir.glob("*.png")):
                shutil.copy2(png, dst_fig_dir / png.name)
                caption = png.stem.replace("_", " ").title()
                figs.append({"name": png.name, "src": f"./figs/{cid}/{png.name}", "caption": caption})

        # Rewrite relative `fig/...` image links inside model.md to `./figs/<cid>/...`
        rewritten_md = re.sub(r"\(fig/([^)]+)\)", rf"(./figs/{cid}/\1)", md_text)

        chapters.append(
            {
                "id": cid,
                "titleZh": title_zh,
                "titleEn": meta["en"],
                "group": meta["group"],
                "groupZh": meta["groupZh"],
                "groupEn": meta["groupEn"],
                "summary": first_para[:220],
                "symbols": extract_symbols(model_code),
                "modelLines": len(model_code.splitlines()),
                "demoLines": len(demo_code.splitlines()),
                "figures": figs,
                "markdown": rewritten_md,
                "modelCode": model_code,
                "demoCode": demo_code,
            }
        )
    return chapters


FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <rect x="2" y="2" width="60" height="60" rx="12" fill="#1b3b6f"/>
  <text x="32" y="46" text-anchor="middle" font-family="Georgia, 'Times New Roman', serif" font-weight="700" font-size="38" fill="#fcfbf9">Σ</text>
</svg>
"""

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="icon" type="image/svg+xml" href="./favicon.svg" />
  <title>stat-learning-numpy — Pure-NumPy Statistical Learning Atlas &amp; Gallery</title>
  <meta name="description" content="Pure-NumPy implementations of 19 statistical learning models from Li Hang's Statistical Learning Method (2nd Ed.) with KaTeX derivations, 59 real matplotlib plots, source explorer, and strict regression tests." />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="stat-learning-numpy — Pure-NumPy Statistical Learning Atlas" />
  <meta property="og:description" content="19 classic ML algorithms from scratch in pure NumPy (Perceptron, kNN, CART, SVM, AdaBoost, EM, HMM, CRF, SVD, PCA, MCMC, LDA, PageRank) with 59 real plots and KaTeX notes." />
  <meta property="og:url" content="https://yuze-li2026.github.io/stat-learning-numpy/" />
  <link rel="canonical" href="https://yuze-li2026.github.io/stat-learning-numpy/" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css" crossorigin="anonymous" />
  <link rel="stylesheet" href="./styles.css" />
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "SoftwareSourceCode",
    "name": "stat-learning-numpy — Pure-NumPy Statistical Learning Method Implementations",
    "programmingLanguage": "Python",
    "codeRepository": "https://github.com/Yuze-Li2026/stat-learning-numpy",
    "url": "https://yuze-li2026.github.io/stat-learning-numpy/",
    "license": "https://opensource.org/licenses/MIT",
    "author": { "@type": "Person", "name": "Yuze Li", "url": "https://yuze-li2026.github.io/" }
  }
  </script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <a class="brand" href="#/atlas">
        <span class="brand-mark">Σ</span>
        <span class="brand-text">
          <strong>stat-learning-numpy</strong>
          <small data-i18n="subtitle">统计学习方法 · 纯 NumPy 图鉴</small>
        </span>
      </a>
      <nav class="eco-crumbs" aria-label="Curriculum ecosystem">
        <a href="https://yuze-li2026.github.io/" target="_blank" rel="noopener">Yuze Li Hub</a>
        <span>/</span>
        <a href="https://yuze-li2026.github.io/linear-algebra-map/" target="_blank" rel="noopener">18.06 Linear Algebra</a>
        <span>/</span>
        <a href="https://yuze-li2026.github.io/machine-learning-dojo/" target="_blank" rel="noopener">ML Dojo</a>
      </nav>
    </div>
    <div class="topbar-right">
      <input id="search-input" class="search-input" type="search" autocomplete="off" placeholder="搜索 19 章算法、类接口或图谱… (/)" />
      <a class="pill-btn" href="#/gallery" data-i18n="galleryBtn">59 图墙</a>
      <button id="lang-btn" class="pill-btn" type="button">EN</button>
      <button id="theme-btn" class="icon-btn" type="button" title="Toggle theme">◐</button>
      <a class="pill-btn" href="https://github.com/Yuze-Li2026/stat-learning-numpy" target="_blank" rel="noopener">GitHub</a>
    </div>
  </header>

  <main id="app" class="container"></main>

  <dialog id="lightbox" class="lightbox">
    <div class="lb-head">
      <strong id="lb-caption"></strong>
      <form method="dialog"><button class="icon-btn" aria-label="Close">✕</button></form>
    </div>
    <img id="lb-img" alt="" />
  </dialog>

  <script src="https://cdn.jsdelivr.net/npm/marked@15.0.7/marked.min.js" crossorigin="anonymous"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.js" crossorigin="anonymous"></script>
  <script type="module" src="./app.js"></script>
</body>
</html>
"""

STYLES_CSS = """:root {
  --bg: #fcfbf9;
  --surface: #ffffff;
  --subtle: #f4f1ea;
  --border: #e4dfd5;
  --ink: #14181f;
  --ink-2: #4b5563;
  --ink-3: #6b7280;
  --accent: #1b3b6f;
  --accent-soft: #eaf0f8;
  --teal: #0f766e;
  --teal-soft: #e6f4f1;
  --terra: #9a3412;
  --code-bg: #f6f4ef;
  --shadow: 0 1px 3px rgba(20, 24, 31, 0.06);
  --font-serif: Georgia, 'Noto Serif SC', 'Songti SC', serif;
  --font-sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
[data-theme="dark"] {
  --bg: #0d1117;
  --surface: #161b22;
  --subtle: #1c222b;
  --border: #30363d;
  --ink: #e6edf3;
  --ink-2: #9da7b3;
  --ink-3: #7d8590;
  --accent: #6ba3ff;
  --accent-soft: rgba(107, 163, 255, 0.14);
  --teal: #34d399;
  --teal-soft: rgba(52, 211, 153, 0.14);
  --terra: #f59e0b;
  --code-bg: #1c222b;
  --shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
}

* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--font-sans); font-size: 15px; line-height: 1.72;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }

.topbar {
  position: sticky; top: 0; z-index: 40; height: 56px; padding: 0 18px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  background: var(--surface); border-bottom: 1px solid var(--border);
}
.topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand { display: flex; align-items: center; gap: 10px; color: var(--ink); text-decoration: none !important; }
.brand-mark {
  width: 32px; height: 32px; border-radius: 8px; background: var(--accent); color: #fcfbf9;
  display: inline-flex; align-items: center; justify-content: center;
  font-family: var(--font-serif); font-weight: 700; font-size: 19px; flex-shrink: 0;
}
[data-theme="dark"] .brand-mark { color: #0d1117; }
.brand-text { display: flex; flex-direction: column; line-height: 1.15; }
.brand-text strong { font-size: 14.5px; }
.brand-text small { font-size: 11.5px; color: var(--ink-3); }
.eco-crumbs {
  display: flex; align-items: center; gap: 6px; margin-left: 10px; padding-left: 10px;
  border-left: 1px solid var(--border); font-size: 12.2px; color: var(--ink-3); white-space: nowrap;
}
.eco-crumbs a { color: var(--ink-2); }

.search-input {
  width: 240px; padding: 6px 11px; border: 1px solid var(--border); border-radius: 8px;
  background: var(--subtle); color: var(--ink); font-size: 13px; outline: none;
}
.search-input:focus { border-color: var(--accent); background: var(--surface); }

.icon-btn, .pill-btn {
  border: 1px solid var(--border); background: var(--surface); color: var(--ink);
  border-radius: 7px; cursor: pointer; font-size: 12.8px; height: 32px;
  display: inline-flex; align-items: center; justify-content: center; padding: 0 11px;
  text-decoration: none !important; white-space: nowrap;
}
.icon-btn { width: 32px; padding: 0; font-size: 15px; }
.icon-btn:hover, .pill-btn:hover { background: var(--subtle); border-color: var(--accent); color: var(--accent); }

.container { max-width: 1260px; margin: 0 auto; padding: 26px 22px 64px; }

.hero {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; box-shadow: var(--shadow); margin-bottom: 22px;
}
.hero-kicker { font-family: var(--font-mono); font-size: 12px; color: var(--teal); letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 6px; }
.hero h1 { font-family: var(--font-serif); font-size: 27px; margin: 0 0 8px; line-height: 1.25; }
.hero p { margin: 0 0 14px; color: var(--ink-2); max-width: 820px; }
.stats-row { display: flex; flex-wrap: wrap; gap: 10px; }
.stat-chip { background: var(--subtle); border: 1px solid var(--border); border-radius: 7px; padding: 5px 11px; font-size: 12.8px; }
.stat-chip strong { color: var(--accent); font-family: var(--font-mono); }

.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.filter-pill {
  border: 1px solid var(--border); background: var(--surface); color: var(--ink-2);
  border-radius: 99px; padding: 5px 13px; font-size: 13px; cursor: pointer;
}
.filter-pill.active { background: var(--accent); border-color: var(--accent); color: #fcfbf9; }
[data-theme="dark"] .filter-pill.active { color: #0d1117; }

.cards-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 18px; }
.model-card {
  display: flex; flex-direction: column;
  background: var(--surface); border: 1px solid var(--border); border-radius: 11px;
  overflow: hidden; box-shadow: var(--shadow); text-decoration: none !important; color: var(--ink);
  transition: transform 0.14s ease, border-color 0.14s ease;
}
.model-card:hover { transform: translateY(-2px); border-color: var(--accent); }
.card-thumb {
  height: 175px; background: #ffffff; border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: center; overflow: hidden; padding: 8px;
}
.card-thumb img { max-width: 100%; max-height: 100%; object-fit: contain; }
.card-body { padding: 14px 16px 16px; display: flex; flex-direction: column; gap: 7px; flex: 1; }
.card-meta { display: flex; justify-content: space-between; align-items: center; font-family: var(--font-mono); font-size: 11.5px; color: var(--teal); }
.card-title { font-family: var(--font-serif); font-size: 16.5px; font-weight: 700; color: var(--ink); line-height: 1.3; }
.card-en { font-size: 12.2px; color: var(--ink-3); }
.sym-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: auto; padding-top: 6px; }
.sym-tag {
  font-family: var(--font-mono); font-size: 11px;
  background: var(--subtle); border: 1px solid var(--border); color: var(--ink-2);
  padding: 2px 7px; border-radius: 5px;
}

/* Chapter Detail View */
.detail-top {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  margin-bottom: 18px;
}
.detail-shell {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  box-shadow: var(--shadow); overflow: hidden;
}
.detail-header {
  padding: 22px 26px 18px; border-bottom: 1px solid var(--border); background: var(--subtle);
}
.detail-header h1 { font-family: var(--font-serif); font-size: 25px; margin: 4px 0; }
.tabs { display: flex; gap: 4px; padding: 0 22px; background: var(--surface); border-bottom: 1px solid var(--border); }
.tab-btn {
  border: none; background: transparent; color: var(--ink-2); font-size: 14px; font-weight: 600;
  padding: 12px 16px; cursor: pointer; border-bottom: 2px solid transparent;
}
.tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
.tab-panel { padding: 24px 28px 34px; }

.md-body h1 { display: none; }
.md-body h2 { font-family: var(--font-serif); font-size: 19px; margin: 26px 0 10px; padding-bottom: 5px; border-bottom: 1px solid var(--border); }
.md-body h3 { font-size: 16px; margin: 18px 0 8px; color: var(--accent); }
.md-body code { font-family: var(--font-mono); font-size: 0.88em; background: var(--code-bg); padding: 2px 5px; border-radius: 4px; }
.md-body pre { background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px; padding: 14px; overflow-x: auto; }
.md-body pre code { background: none; padding: 0; }
.math-block { overflow-x: auto; padding: 6px 0; margin: 10px 0; text-align: center; }

.fig-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 18px; }
.fig-card {
  border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--bg); cursor: zoom-in;
}
.fig-card img { width: 100%; height: auto; display: block; background: #ffffff; }
.fig-cap { padding: 9px 12px; font-size: 12.6px; color: var(--ink-2); display: flex; justify-content: space-between; gap: 8px; }

.code-toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 8px; flex-wrap: wrap; }
.code-pre {
  background: var(--code-bg); border: 1px solid var(--border); border-radius: 9px;
  padding: 16px 18px; overflow-x: auto; font-family: var(--font-mono); font-size: 12.8px; line-height: 1.55;
  margin: 0 0 22px;
}

.lightbox {
  border: 1px solid var(--border); border-radius: 12px; padding: 0; background: var(--surface); color: var(--ink);
  max-width: 94vw; max-height: 92vh; overflow: hidden;
}
.lightbox::backdrop { background: rgba(0,0,0,0.68); }
.lb-head { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; border-bottom: 1px solid var(--border); }
.lightbox img { display: block; max-width: 90vw; max-height: 80vh; object-fit: contain; background: #ffffff; }

@media (max-width: 820px) {
  .eco-crumbs { display: none; }
  .search-input { width: 145px; }
  .tab-panel { padding: 18px 16px; }
  .fig-grid { grid-template-columns: 1fr; }
}
"""

APP_JS = """const STORAGE_THEME = 'sln_theme_v1';
const STORAGE_LANG = 'sln_lang_v1';

const I18N = {
  zh: {
    subtitle: '统计学习方法 · 纯 NumPy 图鉴',
    galleryBtn: '59 图墙',
    searchPlaceholder: '搜索 19 章算法、类接口或图谱… (/)',
    heroTitle: '《统计学习方法》(第2版) 纯 NumPy 实现与实验图鉴',
    heroDesc: '逐章从零复现李航《统计学习方法》19 个核心算法（无 scikit-learn / SciPy / PyTorch），附完整 KaTeX 数学推导、59 张 Matplotlib 实测图表与严格 RuntimeWarning 回归测试。',
    allFilter: '全部 19 章',
    modelsStat: '纯 NumPy 算法章节',
    figsStat: '张实测实验图',
    locStat: '行纯 NumPy 源码',
    backAtlas: '← 返回 19 章总览',
    tabTheory: '公式与推导 (model.md)',
    tabPlots: '实验图表',
    tabCode: '纯 NumPy 源码',
    copyBtn: '复制代码',
    copied: '已复制',
    galleryTitle: '全部实验可视化图墙（点击放大）',
    openChapter: '进入本章 →',
    prev: '上一章',
    next: '下一章',
  },
  en: {
    subtitle: 'Pure-NumPy Statistical Learning Atlas',
    galleryBtn: '59-Plot Gallery',
    searchPlaceholder: 'Search 19 models, Python classes… (/)',
    heroTitle: 'Statistical Learning Method (2nd Ed.) — Pure-NumPy Atlas & Plot Gallery',
    heroDesc: 'From-scratch NumPy implementations of 19 classic algorithms from Li Hang’s textbook (no scikit-learn, SciPy, or PyTorch), paired with KaTeX derivations, 59 real Matplotlib plots, and strict RuntimeWarning tests.',
    allFilter: 'All 19 Models',
    modelsStat: 'Pure-NumPy Chapters',
    figsStat: 'Real Matplotlib Plots',
    locStat: 'Lines of NumPy Code',
    backAtlas: '← Back to All Models',
    tabTheory: 'Theory & Math (model.md)',
    tabPlots: 'Experimental Plots',
    tabCode: 'Pure-NumPy Source',
    copyBtn: 'Copy Code',
    copied: 'Copied',
    galleryTitle: 'All Experimental Plots (Click to Zoom)',
    openChapter: 'Open Chapter →',
    prev: 'Previous',
    next: 'Next',
  },
};

let atlas = null;
let byId = new Map();
let activeGroup = 'all';
let searchQuery = '';
let activeTab = 'theory';
let lang = localStorage.getItem(STORAGE_LANG) || 'zh';
let theme = localStorage.getItem(STORAGE_THEME) || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

function t(k) { return (I18N[lang] || I18N.zh)[k] || k; }
function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }

function applyTheme() { document.documentElement.setAttribute('data-theme', theme); localStorage.setItem(STORAGE_THEME, theme); }
function applyLang() {
  localStorage.setItem(STORAGE_LANG, lang);
  document.getElementById('lang-btn').textContent = lang === 'zh' ? 'EN' : '中';
  document.getElementById('search-input').placeholder = t('searchPlaceholder');
  document.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
}

function openLightbox(src, caption) {
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-caption').textContent = caption;
  document.getElementById('lightbox').showModal();
}

function renderMdMath(md) {
  const tokens = [];
  const put = (h) => { const k = `@@K${tokens.length}@@`; tokens.push(h); return k; };
  let s = md.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, l, c) => put(`<pre><code>${esc(c)}</code></pre>`));
  s = s.replace(/`([^`\n]+)`/g, (_, c) => put(`<code>${esc(c)}</code>`));
  s = s.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => put(`<div class="math-block">${katex.renderToString(tex.trim(), { displayMode: true, throwOnError: false })}</div>`));
  s = s.replace(/(?<!\\)\$([^$\n]+?)\$/g, (_, tex) => put(katex.renderToString(tex.trim(), { displayMode: false, throwOnError: false })));
  let html = marked.parse(s, { gfm: true });
  return html.replace(/@@K(\d+)@@/g, (_, i) => tokens[Number(i)] ?? '');
}

function renderAtlas() {
  const q = searchQuery.trim().toLowerCase();
  const groups = new Map();
  for (const ch of atlas.chapters) {
    if (!groups.has(ch.group)) groups.set(ch.group, lang === 'en' ? ch.groupEn : ch.groupZh);
  }
  const filtered = atlas.chapters.filter((ch) => {
    if (activeGroup !== 'all' && ch.group !== activeGroup) return false;
    if (!q) return true;
    const hay = `${ch.id} ${ch.titleZh} ${ch.titleEn} ${ch.symbols.join(' ')} ${ch.summary}`.toLowerCase();
    return hay.includes(q);
  });

  document.getElementById('app').innerHTML = `
    <section class="hero">
      <div class="hero-kicker">Pure NumPy · Zero ML Frameworks · Li Hang 2nd Ed.</div>
      <h1>${t('heroTitle')}</h1>
      <p>${t('heroDesc')}</p>
      <div class="stats-row">
        <span class="stat-chip"><strong>${atlas.stats.chapters}</strong> ${t('modelsStat')}</span>
        <span class="stat-chip"><strong>${atlas.stats.figures}</strong> ${t('figsStat')}</span>
        <span class="stat-chip"><strong>${atlas.stats.modelLines.toLocaleString()}</strong> ${t('locStat')}</span>
        <span class="stat-chip"><strong>20 / 20</strong> RuntimeWarning-Free Tests</span>
      </div>
    </section>

    <div class="filter-bar">
      <button class="filter-pill ${activeGroup === 'all' ? 'active' : ''}" data-g="all">${t('allFilter')}</button>
      ${[...groups.entries()].map(([g, label]) => `<button class="filter-pill ${activeGroup === g ? 'active' : ''}" data-g="${esc(g)}">${esc(label)}</button>`).join('')}
    </div>

    <div class="cards-grid">
      ${filtered.map((ch) => `
        <a class="model-card" href="#/chapter/${encodeURIComponent(ch.id)}">
          <div class="card-thumb">
            ${ch.figures[0] ? `<img src="${esc(ch.figures[0].src)}" alt="${esc(ch.titleEn)}" loading="lazy" />` : ''}
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>${esc(ch.id)}</span>
              <span>${ch.figures.length} figs · ${ch.modelLines} LOC</span>
            </div>
            <div class="card-title">${esc(lang === 'en' ? ch.titleEn : ch.titleZh)}</div>
            <div class="card-en">${esc(lang === 'en' ? ch.titleZh : ch.titleEn)}</div>
            <div class="sym-row">
              ${ch.symbols.slice(0, 4).map((s) => `<span class="sym-tag">${esc(s)}</span>`).join('')}
            </div>
          </div>
        </a>
      `).join('')}
    </div>
  `;

  document.querySelectorAll('.filter-pill').forEach((btn) => {
    btn.addEventListener('click', () => { activeGroup = btn.dataset.g; renderAtlas(); });
  });
  document.title = 'stat-learning-numpy — Pure-NumPy Statistical Learning Atlas';
}

function renderGallery() {
  const items = [];
  for (const ch of atlas.chapters) {
    for (const f of ch.figures) items.push({ ch, f });
  }
  document.getElementById('app').innerHTML = `
    <div class="detail-top">
      <a class="pill-btn" href="#/atlas">${t('backAtlas')}</a>
      <strong style="font-family:var(--font-serif);font-size:18px;">${t('galleryTitle')} (${items.length})</strong>
    </div>
    <div class="fig-grid">
      ${items.map(({ ch, f }) => `
        <div class="fig-card" data-src="${esc(f.src)}" data-cap="${esc(ch.id + ' · ' + f.caption)}">
          <img src="${esc(f.src)}" alt="${esc(f.caption)}" loading="lazy" />
          <div class="fig-cap">
            <span><strong>${esc(ch.id)}</strong> · ${esc(f.name)}</span>
            <a href="#/chapter/${encodeURIComponent(ch.id)}" onclick="event.stopPropagation()">${t('openChapter')}</a>
          </div>
        </div>
      `).join('')}
    </div>
  `;
  document.querySelectorAll('.fig-card').forEach((card) => {
    card.addEventListener('click', () => openLightbox(card.dataset.src, card.dataset.cap));
  });
}

function renderChapter(id) {
  const idx = atlas.chapters.findIndex((c) => c.id === id);
  const ch = atlas.chapters[idx];
  if (!ch) { renderAtlas(); return; }
  const prev = idx > 0 ? atlas.chapters[idx - 1] : null;
  const next = idx < atlas.chapters.length - 1 ? atlas.chapters[idx + 1] : null;
  const ghDir = `https://github.com/Yuze-Li2026/stat-learning-numpy/tree/main/${ch.id}`;

  let panelHtml = '';
  if (activeTab === 'theory') {
    panelHtml = `<div class="md-body">${renderMdMath(ch.markdown)}</div>`;
  } else if (activeTab === 'plots') {
    panelHtml = `<div class="fig-grid">${ch.figures.map((f) => `
      <div class="fig-card" data-src="${esc(f.src)}" data-cap="${esc(ch.id + ' · ' + f.caption)}">
        <img src="${esc(f.src)}" alt="${esc(f.caption)}" />
        <div class="fig-cap"><span>${esc(f.name)}</span><span>${esc(f.caption)}</span></div>
      </div>
    `).join('')}</div>`;
  } else {
    panelHtml = `
      <div class="code-toolbar">
        <strong>${esc(ch.id)}/model.py (${ch.modelLines} lines · pure NumPy)</strong>
        <button class="pill-btn" data-copy="model">${t('copyBtn')}</button>
      </div>
      <pre class="code-pre"><code>${esc(ch.modelCode)}</code></pre>
      ${ch.demoCode ? `
        <div class="code-toolbar">
          <strong>${esc(ch.id)}/demo.py (${ch.demoLines} lines)</strong>
          <button class="pill-btn" data-copy="demo">${t('copyBtn')}</button>
        </div>
        <pre class="code-pre"><code>${esc(ch.demoCode)}</code></pre>
      ` : ''}
    `;
  }

  document.getElementById('app').innerHTML = `
    <div class="detail-top">
      <a class="pill-btn" href="#/atlas">${t('backAtlas')}</a>
      <div style="display:flex;gap:8px;">
        ${prev ? `<a class="pill-btn" href="#/chapter/${prev.id}">← ${t('prev')}: ${prev.id}</a>` : ''}
        ${next ? `<a class="pill-btn" href="#/chapter/${next.id}">${t('next')}: ${next.id} →</a>` : ''}
        <a class="pill-btn" href="${ghDir}" target="_blank" rel="noopener">GitHub ↗</a>
      </div>
    </div>

    <div class="detail-shell">
      <div class="detail-header">
        <div class="hero-kicker">${esc(lang === 'en' ? ch.groupEn : ch.groupZh)} · ${esc(ch.id)}</div>
        <h1>${esc(ch.titleZh)}</h1>
        <div style="font-size:13.5px;color:var(--ink-2);">${esc(ch.titleEn)}</div>
        <div class="sym-row" style="margin-top:10px;">
          ${ch.symbols.map((s) => `<span class="sym-tag">${esc(s)}</span>`).join('')}
        </div>
      </div>

      <div class="tabs">
        <button class="tab-btn ${activeTab === 'theory' ? 'active' : ''}" data-tab="theory">${t('tabTheory')}</button>
        <button class="tab-btn ${activeTab === 'plots' ? 'active' : ''}" data-tab="plots">${t('tabPlots')} (${ch.figures.length})</button>
        <button class="tab-btn ${activeTab === 'code' ? 'active' : ''}" data-tab="code">${t('tabCode')}</button>
      </div>

      <div class="tab-panel">${panelHtml}</div>
    </div>
  `;

  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.addEventListener('click', () => { activeTab = b.dataset.tab; renderChapter(id); });
  });
  document.querySelectorAll('.fig-card').forEach((card) => {
    card.addEventListener('click', () => openLightbox(card.dataset.src, card.dataset.cap));
  });
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const src = btn.dataset.copy === 'model' ? ch.modelCode : ch.demoCode;
      await navigator.clipboard.writeText(src);
      btn.textContent = t('copied');
      setTimeout(() => { btn.textContent = t('copyBtn'); }, 1500);
    });
  });

  document.title = `${ch.titleZh} · stat-learning-numpy`;
}

function handleRoute() {
  const h = location.hash || '#/atlas';
  const m = h.match(/^#\/chapter\/([^/]+)$/);
  if (m) renderChapter(decodeURIComponent(m[1]));
  else if (h === '#/gallery') renderGallery();
  else renderAtlas();
}

async function init() {
  applyTheme();
  applyLang();
  const res = await fetch('./data/atlas.json');
  atlas = await res.json();
  for (const c of atlas.chapters) byId.set(c.id, c);

  const search = document.getElementById('search-input');
  search.addEventListener('input', () => {
    searchQuery = search.value;
    if (location.hash !== '#/atlas' && location.hash !== '') location.hash = '#/atlas';
    else renderAtlas();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== search) { e.preventDefault(); search.focus(); }
  });

  document.getElementById('theme-btn').addEventListener('click', () => { theme = theme === 'dark' ? 'light' : 'dark'; applyTheme(); });
  document.getElementById('lang-btn').addEventListener('click', () => { lang = lang === 'zh' ? 'en' : 'zh'; applyLang(); handleRoute(); });

  window.addEventListener('hashchange', handleRoute);
  handleRoute();
}

init();
"""


def build_llms_txt(chapters: List[Dict[str, Any]], total_figs: int) -> str:
    lines = [
        "# stat-learning-numpy — Pure-NumPy Implementations of Statistical Learning Method (2nd Ed.)",
        "",
        f"> From-scratch pure-NumPy implementations of {len(chapters)} statistical learning models from Li Hang's textbook with KaTeX derivations, {total_figs} real Matplotlib plots, and strict unittest regression checks.",
        "",
        "- Interactive Atlas & 59-Plot Gallery (GitHub Pages): https://yuze-li2026.github.io/stat-learning-numpy/",
        "- GitHub Repository: https://github.com/Yuze-Li2026/stat-learning-numpy",
        "- Portfolio Hub: https://yuze-li2026.github.io/",
        "- License: MIT",
        "",
        "## Chapters",
    ]
    for ch in chapters:
        lines.append(f"- {ch['id']} ({ch['titleEn']}): classes={', '.join(ch['symbols'])}, plots={len(ch['figures'])}")
    return "\n".join(lines) + "\n"


def build_site(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)

    chapters = discover_chapters(out_dir)
    if not chapters:
        raise RuntimeError("No chapter directories found.")

    total_figs = sum(len(c["figures"]) for c in chapters)
    total_loc = sum(c["modelLines"] for c in chapters)

    payload = {
        "chapters": chapters,
        "stats": {"chapters": len(chapters), "figures": total_figs, "modelLines": total_loc},
    }
    (out_dir / "data" / "atlas.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    (out_dir / "styles.css").write_text(STYLES_CSS, encoding="utf-8")
    (out_dir / "app.js").write_text(APP_JS, encoding="utf-8")
    (out_dir / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    (out_dir / "llms.txt").write_text(build_llms_txt(chapters, total_figs), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    svg_src = ROOT / "assets" / "stat-learning-map.svg"
    if svg_src.exists():
        shutil.copy2(svg_src, out_dir / "assets" / svg_src.name)

    print(f"[build_site] Built {out_dir} | chapters={len(chapters)} | figs={total_figs} | model_loc={total_loc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build stat-learning-numpy interactive atlas & plot gallery")
    parser.add_argument("--out", type=Path, default=ROOT / "_site", help="Output directory")
    args = parser.parse_args()
    build_site(args.out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
