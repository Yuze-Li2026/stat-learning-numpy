const K_THEME = 'sln_theme_v4';
const K_LANG = 'sln_lang_v3';

function safeGet(key, fallback) {
  try { return localStorage.getItem(key) || fallback; } catch { return fallback; }
}
function safeSet(key, value) {
  try { localStorage.setItem(key, value); } catch {}
}

const I18N = {
  en: {
    licenseNotice: "Sources & licenses",
    indexHeading: "Chapter index",
    studyGuide: "Start / Exercises",
    independent: "Independent AI-assisted notes",
    bookName: 'Statistical Learning',
    tabChapters: 'Chapters',
    tabGallery: 'All Plots',
    searchPh: 'Filter 19 models or classes… (/)',
    subNotes: 'Notes & Math',
    subPlots: 'Plots',
    subCode: 'Source',
    copy: 'Copy',
    copied: 'Copied',
    prev: 'Previous',
    next: 'Next',
    galleryTitle: 'Experimental Plots',
    openCh: 'Open →',
    source: 'GitHub',
  },
  zh: {
    licenseNotice: "来源与许可",
    indexHeading: "章节目录",
    studyGuide: "学习与自测",
    independent: "独立 AI 辅助资料 · 非官方",
    bookName: '统计学习方法',
    tabChapters: '章节笔记',
    tabGallery: '全部实验图',
    searchPh: '筛选 19 章模型或类名…',
    subNotes: '笔记与推导',
    subPlots: '实验图',
    subCode: '源码',
    copy: '复制',
    copied: '已复制',
    prev: '上一章',
    next: '下一章',
    galleryTitle: '全部实验图',
    openCh: '打开本章 →',
    source: 'GitHub',
  },
};

let atlas = null;
const byId = new Map();
let activeId = 'ch02-perceptron';
let viewMode = 'chapter';
let subTab = 'notes';
let query = '';
let lang = safeGet(K_LANG, 'en');
let theme = safeGet(K_THEME, 'light');

const t = (k) => (I18N[lang] || I18N.en)[k] || k;
const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function applyTheme() {
  document.documentElement.setAttribute('data-theme', theme);
  safeSet(K_THEME, theme);
}

function applyLang() {
  safeSet(K_LANG, lang);
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.getElementById('lang-btn').textContent = lang === 'en' ? '中文' : 'EN';
  document.getElementById('search-input').placeholder = t('searchPh');
  document.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
}

function openLightbox(src, cap) {
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-caption').textContent = cap;
  document.getElementById('lightbox').showModal();
}

function renderSidebar() {
  const q = query.trim().toLowerCase();
  const groups = new Map();
  for (const ch of atlas.chapters) {
    if (q) {
      const hay = `${ch.id} ${ch.titleZh} ${ch.titleEn} ${ch.symbols.join(' ')}`.toLowerCase();
      if (!hay.includes(q)) continue;
    }
    const g = lang === 'en' ? ch.groupEn : ch.groupZh;
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(ch);
  }
  let html = '';
  for (const [g, list] of groups) {
    html += `<div class="nav-group"><div class="nav-group-label">${esc(g)}</div>`;
    for (const ch of list) {
      const label = lang === 'en' ? ch.titleEn : ch.titleZh;
      html += `<a class="nav-item ${viewMode === 'chapter' && activeId === ch.id ? 'active' : ''}" href="#/chapter/${ch.id}">
        <span>${esc(label)}</span>
      </a>`;
    }
    html += '</div>';
  }
  document.getElementById('chapter-nav').innerHTML = html;
}

function renderChapter() {
  const idx = atlas.chapters.findIndex((c) => c.id === activeId);
  const ch = atlas.chapters[idx >= 0 ? idx : 0];
  activeId = ch.id;
  const prev = idx > 0 ? atlas.chapters[idx - 1] : null;
  const next = idx >= 0 && idx < atlas.chapters.length - 1 ? atlas.chapters[idx + 1] : null;
  const ghUrl = `https://github.com/Yuze-Li2026/stat-learning-numpy/tree/main/${ch.id}`;

  let bodyHtml = '';
  if (subTab === 'notes') {
    bodyHtml = `<article class="prose">${ch.html}</article>`;
  } else if (subTab === 'plots') {
    bodyHtml = `<div class="fig-grid">${ch.figures.map((f) => `
      <figure class="fig-plate" tabindex="0" role="button" aria-label="Open figure" data-src="${esc(f.src)}" data-cap="${esc(`${ch.id} · ${f.name}`)}">
        <img src="${esc(f.src)}" alt="${esc(f.caption)}" />
        <figcaption><span>${esc(f.name)}</span></figcaption>
      </figure>
    `).join('')}</div>`;
  } else {
    bodyHtml = `
      <div class="code-head">
        <span>${esc(ch.id)}/model.py (${ch.modelLines} lines)</span>
        <button class="text-btn" type="button" data-copy="model">${t('copy')}</button>
      </div>
      <pre class="code-pre"><code>${esc(ch.modelCode)}</code></pre>
      ${ch.demoCode ? `
        <div class="code-head">
          <span>${esc(ch.id)}/demo.py (${ch.demoLines} lines)</span>
          <button class="text-btn" type="button" data-copy="demo">${t('copy')}</button>
        </div>
        <pre class="code-pre"><code>${esc(ch.demoCode)}</code></pre>
      ` : ''}
    `;
  }

  const mainTitle = lang === 'en' ? ch.titleEn : ch.titleZh;
  const subTitle = lang === 'en' ? ch.titleZh : ch.titleEn;

  document.getElementById('main').innerHTML = `
    <header class="ch-head">
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;">
        <span class="mono">${esc(ch.id)} · ${esc(lang === 'en' ? ch.groupEn : ch.groupZh)}</span>
        <a class="text-link" href="${ghUrl}" target="_blank" rel="noopener">${t('source')} ↗</a>
      </div>
      <h1>${esc(mainTitle)}</h1>
      <div class="ch-en">${esc(subTitle)}</div>
      ${ch.symbols.length ? `<div class="ch-symbols">${ch.symbols.join(' · ')}</div>` : ''}
    </header>

    <div class="sub-tabs">
      <button class="sub-tab ${subTab === 'notes' ? 'active' : ''}" data-sub="notes">${t('subNotes')}</button>
      <button class="sub-tab ${subTab === 'plots' ? 'active' : ''}" data-sub="plots">${t('subPlots')} (${ch.figures.length})</button>
      <button class="sub-tab ${subTab === 'code' ? 'active' : ''}" data-sub="code">${t('subCode')}</button>
    </div>

    ${bodyHtml}

    <nav class="pager">
      ${prev ? `<a href="#/chapter/${prev.id}"><small>← ${t('prev')}</small>${esc(lang === 'en' ? prev.titleEn : prev.titleZh)}</a>` : '<span></span>'}
      ${next ? `<a href="#/chapter/${next.id}" style="text-align:right;"><small>${t('next')} →</small>${esc(lang === 'en' ? next.titleEn : next.titleZh)}</a>` : '<span></span>'}
    </nav>
  `;

  document.querySelectorAll('.sub-tab').forEach((b) => {
    b.addEventListener('click', () => { subTab = b.dataset.sub; renderChapter(); });
  });
  document.querySelectorAll('.fig-plate').forEach((el) => {
    el.addEventListener('click', () => openLightbox(el.dataset.src, el.dataset.cap));
    el.addEventListener('keydown', (e) => { if (e.target === el && ['Enter',' '].includes(e.key)) { e.preventDefault(); openLightbox(el.dataset.src, el.dataset.cap); } });
  });
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(btn.dataset.copy === 'model' ? ch.modelCode : ch.demoCode);
        btn.textContent = t('copied');
        setTimeout(() => { btn.textContent = t('copy'); }, 1400);
      } catch {}
    });
  });

  document.title = `${mainTitle} · stat-learning-numpy`;
  window.scrollTo({ top: 0, behavior: 'instant' });
}

function renderGallery() {
  const items = [];
  for (const ch of atlas.chapters) for (const f of ch.figures) items.push({ ch, f });
  document.getElementById('main').innerHTML = `
    <header class="ch-head">
      <h1>${t('galleryTitle')} (${items.length})</h1>
    </header>
    <div class="fig-grid">
      ${items.map(({ ch, f }) => `
        <figure class="fig-plate" tabindex="0" role="button" aria-label="Open figure" data-src="${esc(f.src)}" data-cap="${esc(`${ch.id} · ${f.name}`)}">
          <img src="${esc(f.src)}" alt="${esc(f.caption)}" loading="lazy" />
          <figcaption>
            <span class="mono">${esc(ch.id)} · ${esc(f.name)}</span>
            <a href="#/chapter/${ch.id}" onclick="event.stopPropagation()">${t('openCh')}</a>
          </figcaption>
        </figure>
      `).join('')}
    </div>
  `;
  document.querySelectorAll('.fig-plate').forEach((el) => {
    el.addEventListener('click', () => openLightbox(el.dataset.src, el.dataset.cap));
    el.addEventListener('keydown', (e) => { if (e.target === el && ['Enter',' '].includes(e.key)) { e.preventDefault(); openLightbox(el.dataset.src, el.dataset.cap); } });
  });
}

function route() {
  document.getElementById('sidebar').classList.remove('open');
  const h = location.hash || '#/chapter/ch02-perceptron';
  if (h === '#/gallery') {
    viewMode = 'gallery';
  } else {
    viewMode = 'chapter';
    const m = h.match(/^#\/chapter\/([^/]+)$/);
    if (m && byId.has(m[1])) activeId = m[1];
  }
  document.getElementById('nav-chapters').classList.toggle('active', viewMode === 'chapter');
  document.getElementById('nav-gallery').classList.toggle('active', viewMode === 'gallery');
  renderSidebar();
  if (viewMode === 'gallery') renderGallery();
  else renderChapter();
}

async function init() {
  applyTheme();
  applyLang();
  const res = await fetch('./data/atlas.json?v=7');
  if (!res.ok) throw new Error("Study data could not load");
  atlas = await res.json();
  for (const c of atlas.chapters) byId.set(c.id, c);

  const searchInput = document.getElementById('search-input');
  searchInput.addEventListener('input', (e) => { query = e.target.value; renderSidebar(); });
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== searchInput && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName || '')) {
      e.preventDefault();
      searchInput.focus();
      searchInput.select();
    } else if (e.key === 'Escape' && document.activeElement === searchInput) {
      searchInput.value = '';
      query = '';
      renderSidebar();
      searchInput.blur();
    }
  });
  const lb = document.getElementById('lightbox');
  lb.addEventListener('click', (e) => { if (e.target === lb) lb.close(); });
  document.getElementById('nav-chapters').addEventListener('click', () => { location.hash = `#/chapter/${activeId}`; });
  document.getElementById('nav-gallery').addEventListener('click', () => { location.hash = '#/gallery'; });
  document.getElementById('menu-btn').addEventListener('click', () => document.getElementById('sidebar').classList.toggle('open'));
  document.getElementById('theme-btn').addEventListener('click', () => { theme = theme === 'dark' ? 'light' : 'dark'; applyTheme(); });
  document.getElementById('lang-btn').addEventListener('click', () => { lang = lang === 'en' ? 'zh' : 'en'; applyLang(); route(); });
  window.addEventListener('hashchange', route);
  route();
}

init().catch(() => {
  const main = document.getElementById("main");
  main.innerHTML = '<section role="alert"><h1>暂时无法载入 / Unable to load notes</h1><p>请刷新页面重试。Try reloading, or open the repository links above.</p><button class="text-btn" type="button" id="retry-load">重新加载 / Reload</button></section>';
  document.getElementById("retry-load").addEventListener("click", () => location.reload());
});
