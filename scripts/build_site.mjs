#!/usr/bin/env node
/**
 * Zero-CDN static academic monograph & 59-plot gallery builder for `stat-learning-numpy`.
 * Auto-discovers every `ch*` directory, pre-renders all Markdown + KaTeX equations at
 * build time, copies real Matplotlib figures and local KaTeX CSS/fonts into `_site/`.
 */
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const katex = require('katex');
const { marked } = require('marked');

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const outArgIdx = process.argv.indexOf('--out');
const OUT_DIR = resolve(ROOT, outArgIdx !== -1 && process.argv[outArgIdx + 1] ? process.argv[outArgIdx + 1] : '_site');

const META = {
  'ch02-perceptron': { en: 'Ch. 02 · Perceptron', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch03-knn': { en: 'Ch. 03 · k-Nearest Neighbors & KD-Tree', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch04a-naive-bayes': { en: 'Ch. 04a · Naive Bayes (MLE)', groupZh: '监督 · 生成与序列', groupEn: 'Supervised · Generative & Sequence' },
  'ch04b-bayes-estimation': { en: 'Ch. 04b · Bayesian Estimation', groupZh: '监督 · 生成与序列', groupEn: 'Supervised · Generative & Sequence' },
  'ch05-decision-tree': { en: 'Ch. 05 · Decision Trees (ID3 / C4.5 / CART)', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch06-logistic-maxent': { en: 'Ch. 06 · Logistic Regression & MaxEnt', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch07-svm': { en: 'Ch. 07 · Support Vector Machines (SMO)', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch08-boosting': { en: 'Ch. 08 · AdaBoost', groupZh: '监督 · 判别模型', groupEn: 'Supervised · Discriminative' },
  'ch09-em': { en: 'Ch. 09 · EM Algorithm & GMM', groupZh: '监督 · 生成与序列', groupEn: 'Supervised · Generative & Sequence' },
  'ch10-hmm': { en: 'Ch. 10 · Hidden Markov Models', groupZh: '监督 · 生成与序列', groupEn: 'Supervised · Generative & Sequence' },
  'ch11-crf': { en: 'Ch. 11 · Linear-Chain CRF', groupZh: '监督 · 生成与序列', groupEn: 'Supervised · Generative & Sequence' },
  'ch14-clustering': { en: 'Ch. 14 · Clustering (K-Means / AGNES / DBSCAN)', groupZh: '无监督 · 聚类与分解', groupEn: 'Unsupervised · Clustering & Matrix' },
  'ch15-svd': { en: 'Ch. 15 · Singular Value Decomposition', groupZh: '无监督 · 聚类与分解', groupEn: 'Unsupervised · Clustering & Matrix' },
  'ch16-pca': { en: 'Ch. 16 · Principal Component Analysis', groupZh: '无监督 · 聚类与分解', groupEn: 'Unsupervised · Clustering & Matrix' },
  'ch17-lsa': { en: 'Ch. 17 · Latent Semantic Analysis', groupZh: '主题模型 · MCMC 与图', groupEn: 'Topic Models · MCMC & Graph' },
  'ch18-plsa': { en: 'Ch. 18 · Probabilistic LSA', groupZh: '主题模型 · MCMC 与图', groupEn: 'Topic Models · MCMC & Graph' },
  'ch19-mcmc': { en: 'Ch. 19 · MCMC (MH & Gibbs)', groupZh: '主题模型 · MCMC 与图', groupEn: 'Topic Models · MCMC & Graph' },
  'ch20-lda': { en: 'Ch. 20 · Latent Dirichlet Allocation', groupZh: '主题模型 · MCMC 与图', groupEn: 'Topic Models · MCMC & Graph' },
  'ch21-pagerank': { en: 'Ch. 21 · PageRank', groupZh: '主题模型 · MCMC 与图', groupEn: 'Topic Models · MCMC & Graph' },
};

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function preRenderMarkdown(md, cid) {
  const tokens = [];
  const put = (h) => { const k = `@@M${tokens.length}@@`; tokens.push(h); return k; };

  let s = md.replace(/\r\n/g, '\n').replace(/\(fig\/([^)]+)\)/g, `(./figs/${cid}/$1)`);
  s = s.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, _l, code) => put(`<pre><code>${esc(code)}</code></pre>`));
  s = s.replace(/`([^`\n]+)`/g, (_, code) => put(`<code>${esc(code)}</code>`));
  s = s.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => {
    const html = katex.renderToString(tex.trim(), { displayMode: true, throwOnError: false, strict: false });
    return put(`<div class="math-display">${html}</div>`);
  });
  s = s.replace(/(?<!\\)\$([^$\n]+?)\$/g, (_, tex) => {
    const html = katex.renderToString(tex.trim(), { displayMode: false, throwOnError: false, strict: false });
    return put(html);
  });

  let html = marked.parse(s, { gfm: true });
  return html.replace(/@@M(\d+)@@/g, (_, i) => tokens[Number(i)] ?? '');
}

function extractSymbols(pyCode) {
  const out = [];
  for (const m of pyCode.matchAll(/^(?:class|def)\s+([A-Za-z][A-Za-z0-9_]*)\b/gm)) {
    if (!m[1].startsWith('_')) out.push(m[1]);
  }
  return out;
}

function copyKatexVendor(outDir) {
  const katexDist = dirname(require.resolve('katex/dist/katex.min.css'));
  const dst = join(outDir, 'vendor', 'katex');
  const fontsDst = join(dst, 'fonts');
  mkdirSync(fontsDst, { recursive: true });
  copyFileSync(join(katexDist, 'katex.min.css'), join(dst, 'katex.min.css'));
  copyFileSync(join(katexDist, '..', 'LICENSE'), join(dst, 'LICENSE'));
  copyFileSync(join(ROOT, 'licenses', 'KaTeX-fonts-OFL-1.1.txt'), join(fontsDst, 'OFL-1.1.txt'));
  for (const f of readdirSync(join(katexDist, 'fonts'))) {
    if (f.endsWith('.woff2')) copyFileSync(join(katexDist, 'fonts', f), join(fontsDst, f));
  }
}

function discoverChapters(outDir) {
  const dirs = readdirSync(ROOT).filter((d) => d.startsWith('ch') && statSync(join(ROOT, d)).isDirectory()).sort();
  const chapters = [];
  for (const cid of dirs) {
    const chPath = join(ROOT, cid);
    const mdPath = join(chPath, 'model.md');
    const pyPath = join(chPath, 'model.py');
    const demoPath = join(chPath, 'demo.py');
    if (!existsSync(mdPath) || !existsSync(pyPath)) continue;

    const md = readFileSync(mdPath, 'utf8').replace(/\r\n/g, '\n');
    const modelCode = readFileSync(pyPath, 'utf8').replace(/\r\n/g, '\n');
    const demoCode = existsSync(demoPath) ? readFileSync(demoPath, 'utf8').replace(/\r\n/g, '\n') : '';
    const h1 = md.match(/^#\s+(.+)$/m)?.[1]?.trim() || cid;
    const meta = META[cid] || { en: cid, groupZh: '扩展章节', groupEn: 'Extensions' };

    const figs = [];
    const figDir = join(chPath, 'fig');
    if (existsSync(figDir)) {
      const dstFig = join(outDir, 'figs', cid);
      mkdirSync(dstFig, { recursive: true });
      for (const f of readdirSync(figDir).filter((x) => x.endsWith('.png')).sort()) {
        copyFileSync(join(figDir, f), join(dstFig, f));
        figs.push({ name: f, src: `./figs/${cid}/${f}`, caption: f.replace(/\.png$/, '').replace(/_/g, ' ') });
      }
    }

    chapters.push({
      id: cid,
      titleZh: h1,
      titleEn: meta.en,
      groupZh: meta.groupZh,
      groupEn: meta.groupEn,
      symbols: extractSymbols(modelCode),
      modelLines: modelCode.split('\n').length,
      demoLines: demoCode ? demoCode.split('\n').length : 0,
      figures: figs,
      html: preRenderMarkdown(md, cid),
      modelCode,
      demoCode,
    });
  }
  return chapters;
}

const FAVICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <rect x="2" y="2" width="60" height="60" rx="12" fill="#1b365d"/>
  <text x="32" y="45" text-anchor="middle" font-family="Georgia, 'Times New Roman', serif" font-weight="700" font-size="38" fill="#faf9f5">Σ</text>
</svg>
`;

const INDEX_HTML = `<!doctype html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="icon" type="image/svg+xml" href="./favicon.svg" />
  <title>Statistical Learning · Pure NumPy</title>
  <meta name="description" content="Pure-NumPy implementations of 19 chapters from Li Hang's Statistical Learning Method (2nd Ed.), pre-rendered with KaTeX derivations and 59 real Matplotlib plots." />
  <link rel="canonical" href="https://yuze-li2026.github.io/stat-learning-numpy/" />
  <link rel="stylesheet" href="./vendor/katex/katex.min.css" />
  <link rel="stylesheet" href="./styles.css?v=7" />
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <button id="menu-btn" class="text-btn menu-btn" type="button" aria-label="Toggle chapter index">☰</button>
      <a class="book-title" href="#/chapter/ch02-perceptron">
        <span class="book-num" data-i18n="bookName">Statistical Learning</span>
        <span class="book-sep">·</span>
        <span>Pure NumPy</span>
      </a>
    </div>
    <nav class="topbar-nav">
      <button id="nav-chapters" class="nav-tab active" type="button" data-i18n="tabChapters">Chapters</button>
      <button id="nav-gallery" class="nav-tab" type="button" data-i18n="tabGallery">All Plots</button>
      <a class="nav-tab guide-tab" href="https://github.com/Yuze-Li2026/stat-learning-numpy/blob/main/STUDY.md" target="_blank" rel="noopener" data-i18n="studyGuide">Study guide</a>
    </nav>
    <div class="topbar-right">
      <button id="lang-btn" class="text-btn" type="button">中文</button>
      <span class="dot">·</span>
      <button id="theme-btn" class="text-btn" type="button" aria-label="Theme">◐</button>
      <span class="dot">·</span>
      <a class="text-link" href="https://github.com/Yuze-Li2026/stat-learning-numpy" target="_blank" rel="noopener">GitHub</a>
    </div>
  </header>

  <div class="shell">
    <aside id="sidebar" class="sidebar" aria-label="Chapters">
      <div class="side-intro"><h2 data-i18n="indexHeading">Chapter index</h2><a class="guide-link" href="https://github.com/Yuze-Li2026/stat-learning-numpy/blob/main/STUDY.md" target="_blank" rel="noopener"><span data-i18n="studyGuide">Study guide</span><span aria-hidden="true">↗</span></a><p data-i18n="independent">Independent AI-assisted notes</p><a class="text-link" href="https://github.com/Yuze-Li2026/stat-learning-numpy/blob/main/NOTICE.md" target="_blank" rel="noopener" data-i18n="licenseNotice">Sources &amp; licenses</a></div>
      <div class="side-search">
        <input id="search-input" type="search" aria-label="Filter study topics" autocomplete="off" placeholder="Filter 19 models or classes…" />
      </div>
      <nav id="chapter-nav"></nav>
    </aside>

    <main id="main" class="main" tabindex="-1"><p role="status" aria-live="polite">正在载入学习资料 / Loading study notes…</p></main>
  </div>

  <dialog id="lightbox" class="lightbox">
    <div class="lb-head">
      <span id="lb-caption"></span>
      <form method="dialog"><button class="text-btn" aria-label="Close">✕</button></form>
    </div>
    <img id="lb-img" alt="" />
  </dialog>

  <script type="module" src="./app.js?v=7"></script>
</body>
</html>
`;

const STYLES_CSS = `:root {
  color-scheme: light;
  --bg: #faf9f5;
  --surface: #ffffff;
  --tint: #f3f0e8;
  --rule: #e4dfd4;
  --ink: #1a1917;
  --ink-2: #57534e;
  --ink-3: #857f76;
  --accent: #1b365d;
  --font-serif: "Iowan Old Style", "Palatino Linotype", Georgia, "Songti SC", "Noto Serif SC", serif;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
[data-theme="dark"] {
  color-scheme: dark;
  --bg: #111317;
  --surface: #161920;
  --tint: #1b202a;
  --rule: #252b36;
  --ink: #e6e4de;
  --ink-2: #9ca3af;
  --ink-3: #6b7280;
  --accent: #7ea8e8;
}

* { box-sizing: border-box; scrollbar-width: thin; scrollbar-color: var(--rule) transparent; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--rule); border-radius: 99px; }
body {
  margin: 0;
  border-top: 2px solid var(--accent);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 15.5px;
  line-height: 1.82;
  -webkit-font-smoothing: antialiased;
}
a {
  color: var(--accent);
  text-decoration: underline;
  text-decoration-thickness: 1px;
  text-underline-offset: 3px;
  text-decoration-color: color-mix(in srgb, currentColor 30%, transparent);
}
a:hover { text-decoration-color: currentColor; }
.mono { font-family: var(--font-mono); font-size: 12px; color: var(--ink-3); }

.topbar {
  position: sticky; top: 0; z-index: 30;
  height: 52px; padding: 0 24px;
  background: var(--bg); border-bottom: 1px solid var(--rule);
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
}
.topbar-left, .topbar-right, .topbar-nav { display: flex; align-items: center; gap: 12px; }
.book-title {
  font-family: var(--font-serif); font-size: 16px; color: var(--ink); text-decoration: none;
  display: inline-flex; align-items: baseline; gap: 7px;
}
.book-num { font-weight: 600; }
.book-sep, .dot { color: var(--ink-3); opacity: 0.6; }

.nav-tab {
  background: none; border: none; padding: 15px 4px; font: inherit; font-size: 13.8px;
  color: var(--ink-2); cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px;
}
.nav-tab:hover { color: var(--ink); }
.nav-tab.active { color: var(--accent); font-weight: 600; border-bottom-color: var(--accent); }

.text-btn, .text-link {
  background: none; border: none; padding: 0; font: inherit; font-size: 13.5px;
  color: var(--ink-2); cursor: pointer; text-decoration: none;
}
.text-btn:hover, .text-link:hover { color: var(--ink); }
.menu-btn { display: none; }

.shell {
  max-width: 1200px; margin: 0 auto;
  display: grid; grid-template-columns: 264px minmax(0, 1fr);
  min-height: calc(100vh - 54px);
}
.sidebar {
  border-right: 1px solid var(--rule);
  padding: 18px 14px 40px;
  position: sticky; top: 52px; height: calc(100vh - 52px); overflow-y: auto;
}
.side-search input {
  width: 100%; padding: 6px 10px; border: 1px solid var(--rule); border-radius: 5px;
  background: var(--surface); color: var(--ink); font-size: 13px; outline: none; margin-bottom: 14px;
}
.side-search input:focus { border-color: var(--accent); }
.nav-group { margin-bottom: 14px; }
.nav-group-label { font-size: 11.5px; font-weight: 600; color: var(--ink-3); padding: 3px 7px; }
.nav-item {
  display: flex; align-items: baseline; justify-content: space-between; gap: 6px;
  padding: 5px 7px; border-radius: 5px; font-size: 13.3px; color: var(--ink-2); text-decoration: none; line-height: 1.4;
}
.nav-item:hover { color: var(--ink); background: var(--tint); }
.nav-item.active { color: var(--accent); font-weight: 600; background: var(--tint); }

.main {
  max-width: 820px; width: 100%; margin: 0 auto;
  padding: 36px 46px 84px; min-width: 0;
}

.ch-head { padding-bottom: 16px; margin-bottom: 20px; border-bottom: 1px solid var(--rule); }
.ch-head h1 { font-family: var(--font-serif); font-size: 28px; font-weight: 600; margin: 4px 0; line-height: 1.25; }
.ch-en { font-size: 14px; color: var(--ink-3); margin-bottom: 10px; }
.ch-symbols { font-family: var(--font-mono); font-size: 12.2px; color: var(--ink-2); }

.sub-tabs {
  display: flex; gap: 20px; border-bottom: 1px solid var(--rule); margin-bottom: 24px;
}
.sub-tab {
  background: none; border: none; padding: 8px 0; font: inherit; font-size: 14px;
  color: var(--ink-2); cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px;
}
.sub-tab:hover { color: var(--ink); }
.sub-tab.active { color: var(--accent); font-weight: 600; border-bottom-color: var(--accent); }

/* Monograph Prose + Booktabs Tables */
.prose h1 { display: none; }
.prose h2 { font-family: var(--font-serif); font-size: 19.5px; font-weight: 600; margin: 32px 0 10px; padding-bottom: 5px; border-bottom: 1px solid var(--rule); }
.prose h3 { font-family: var(--font-serif); font-size: 16.5px; font-weight: 600; margin: 22px 0 8px; color: var(--accent); }
.prose p { margin: 0 0 14px; }
.prose ul, .prose ol { padding-left: 22px; margin: 0 0 14px; }
.prose code { font-family: var(--font-mono); font-size: 0.87em; background: var(--tint); padding: 1.5px 5px; border-radius: 3px; }
.prose pre { background: var(--tint); border: 1px solid var(--rule); border-radius: 5px; padding: 14px 16px; overflow-x: auto; line-height: 1.55; }
.prose pre code { background: none; padding: 0; }
.prose table {
  width: 100%; border-collapse: collapse; margin: 18px 0; font-size: 14px;
  border-top: 1.5px solid var(--ink); border-bottom: 1.5px solid var(--ink); display: block; overflow-x: auto;
}
.prose thead th { border-bottom: 1px solid var(--ink); padding: 8px 12px; text-align: left; }
.prose td { padding: 7px 12px; border-bottom: 1px solid color-mix(in srgb, var(--rule) 55%, transparent); }
.math-display { overflow-x: auto; padding: 8px 0; margin: 12px 0; text-align: center; }
.katex { font-size: 1.04em; }

/* Figure Plates */
.fig-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 22px; }
.fig-plate {
  margin: 0; cursor: zoom-in; border: 1px solid var(--rule); border-radius: 6px;
  overflow: hidden; background: var(--surface);
}
.fig-plate img { width: 100%; height: auto; display: block; background: #ffffff; }
[data-theme="dark"] .fig-plate img, [data-theme="dark"] .lightbox img { filter: brightness(0.92) contrast(1.03); }
.fig-plate figcaption {
  padding: 9px 12px; font-size: 12.6px; color: var(--ink-2);
  border-top: 1px solid var(--rule); display: flex; justify-content: space-between; gap: 8px;
}

.code-head {
  display: flex; justify-content: space-between; align-items: baseline; margin: 0 0 8px;
  font-family: var(--font-mono); font-size: 12.8px; color: var(--ink-2);
}
.code-pre {
  background: var(--tint); border: 1px solid var(--rule); border-radius: 6px;
  padding: 16px 18px; overflow-x: auto; font-family: var(--font-mono); font-size: 12.6px; line-height: 1.55;
  margin: 0 0 26px;
}

.pager {
  margin-top: 44px; padding-top: 20px; border-top: 1px solid var(--rule);
  display: flex; justify-content: space-between; gap: 16px; font-size: 14px;
}
.pager a { text-decoration: none; color: var(--ink); }
.pager a:hover { color: var(--accent); }
.pager small { display: block; font-size: 12px; color: var(--ink-3); }

.lightbox {
  border: 1px solid var(--rule); border-radius: 8px; padding: 0;
  background: var(--surface); color: var(--ink); max-width: 92vw; max-height: 90vh; overflow: hidden;
}
.lightbox::backdrop { background: rgba(15, 18, 24, 0.65); }
.lb-head { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; border-bottom: 1px solid var(--rule); font-size: 13.5px; }
.lightbox img { display: block; max-width: 88vw; max-height: 78vh; object-fit: contain; background: #ffffff; }

@media (max-width: 860px) {
  .menu-btn { display: inline; }
  .shell { grid-template-columns: 1fr; }
  .sidebar {
    position: fixed; left: 0; top: 52px; bottom: 0; width: 268px; z-index: 40;
    background: var(--bg); transform: translateX(-100%); transition: transform 0.2s ease;
  }
  .sidebar.open { transform: translateX(0); }
  .main { padding: 24px 20px 64px; }
  .fig-grid { grid-template-columns: 1fr; }
}
`;

const APP_JS = readFileSync(join(ROOT, 'scripts', 'app-client.js'), 'utf8');

function buildLlms(chapters) {
  return [
    '# stat-learning-numpy — Pure-NumPy Statistical Learning Method (2nd Ed.)',
    '',
    '- Online Atlas: https://yuze-li2026.github.io/stat-learning-numpy/',
    '- Repository: https://github.com/Yuze-Li2026/stat-learning-numpy',
    '',
    ...chapters.map((c) => `- ${c.id} (${c.titleEn}): ${c.symbols.join(', ')}`),
  ].join('\n') + '\n';
}

if (existsSync(OUT_DIR)) rmSync(OUT_DIR, { recursive: true, force: true });
mkdirSync(join(OUT_DIR, 'data'), { recursive: true });

const chapters = discoverChapters(OUT_DIR);
copyKatexVendor(OUT_DIR);
writeFileSync(join(OUT_DIR, 'data', 'atlas.json'), JSON.stringify({ chapters }));
writeFileSync(join(OUT_DIR, 'index.html'), INDEX_HTML);
copyFileSync(join(ROOT, 'NOTICE.md'), join(OUT_DIR, 'NOTICE.md'));
mkdirSync(dirname(join(OUT_DIR, 'LICENSE')), {recursive: true});
copyFileSync(join(ROOT, 'LICENSE'), join(OUT_DIR, 'LICENSE'));
mkdirSync(dirname(join(OUT_DIR, 'data/README.md')), {recursive: true});
copyFileSync(join(ROOT, 'data/README.md'), join(OUT_DIR, 'data/README.md'));
mkdirSync(dirname(join(OUT_DIR, 'licenses/KaTeX-fonts-OFL-1.1.txt')), {recursive: true});
copyFileSync(join(ROOT, 'licenses/KaTeX-fonts-OFL-1.1.txt'), join(OUT_DIR, 'licenses/KaTeX-fonts-OFL-1.1.txt'));
writeFileSync(join(OUT_DIR, 'styles.css'), STYLES_CSS + '\n' + readFileSync(join(ROOT, 'scripts', 'academic-reader.css'), 'utf8'));
writeFileSync(join(OUT_DIR, 'app.js'), APP_JS);
writeFileSync(join(OUT_DIR, 'favicon.svg'), FAVICON_SVG);
writeFileSync(join(OUT_DIR, 'llms.txt'), buildLlms(chapters));
writeFileSync(join(OUT_DIR, '.nojekyll'), '');

const figsTotal = chapters.reduce((s, c) => s + c.figures.length, 0);
const katexHits = chapters.reduce((s, c) => s + (c.html.match(/class="katex"/g) || []).length, 0);
const kErr = chapters.reduce((s, c) => s + (c.html.match(/katex-error/g) || []).length, 0);
if (kErr > 0) { console.error('[build_site] KaTeX errors:', kErr); process.exit(1); }
console.log(`[build_site] Zero-CDN stat-learning atlas built -> ${OUT_DIR} | chapters=${chapters.length} | figs=${figsTotal} | pre-rendered KaTeX=${katexHits}`);
