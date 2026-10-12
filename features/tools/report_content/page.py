"""Page shell: styles, the small script, the table of contents.

Design notes. One column of prose with a sticky table of contents on wide screens
and a folding contents bar on narrow ones. Light and dark themes come from colour
tokens. Wide tables and diagrams scroll inside their own box. The page works with
JavaScript off: the script only adds filters, sorting, a theme switch and a
highlight in the contents.
"""
from __future__ import annotations

import html

CSS = r"""
:root{
  --bg:#f5f6f8; --surface:#ffffff; --surface-2:#eef1f5; --ink:#12161c; --ink-2:#444d5a; --muted:#66707f;
  --line:#d9dee6; --line-2:#e8ebf0; --accent:#1c5cab; --accent-soft:#e3edf9; --accent-ink:#ffffff;
  --note:#1c5cab; --note-bg:#e8f0fb; --warn:#7a4f00; --warn-bg:#fff2d2; --bad:#a12828; --bad-bg:#fde8e8;
  --ok:#006300; --ok-bg:#e6f4e6; --code-bg:#eef1f5;
  --c-qa:#2a78d6; --c-qc:#eb6834; --c-cs:#1baf7a; --c-cf:#eda100; --c-pm:#e87ba4; --c-pl:#008300;
  --ramp-1:#cde2fb; --ramp-2:#9ec5f4; --ramp-3:#5598e7; --ramp-4:#256abf; --ramp-5:#104281;
  --grid:#e1e0d9; --axis:#c3c2b7; --gray-fill:#b8bec8;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,"Cascadia Code","SF Mono",Consolas,Menlo,monospace;
  color-scheme:light;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#0f1318; --surface:#161b22; --surface-2:#1d242d; --ink:#e8edf3; --ink-2:#b6bfcb; --muted:#8e99a8;
    --line:#2a323c; --line-2:#222a33; --accent:#6da7ec; --accent-soft:#16283f; --accent-ink:#0b1420;
    --note:#6da7ec; --note-bg:#14233a; --warn:#f0c15a; --warn-bg:#2b2410; --bad:#ff9a9a; --bad-bg:#331a1a;
    --ok:#7fd07f; --ok-bg:#12281a; --code-bg:#1d242d;
    --c-qa:#3987e5; --c-qc:#d95926; --c-cs:#199e70; --c-cf:#c98500; --c-pm:#d55181; --c-pl:#008300;
    --ramp-1:#184f95; --ramp-2:#256abf; --ramp-3:#3987e5; --ramp-4:#6da7ec; --ramp-5:#b7d3f6;
    --grid:#2c2c2a; --axis:#383835; --gray-fill:#4b5563;
    color-scheme:dark;
  }
}
:root[data-theme="dark"]{
    --bg:#0f1318; --surface:#161b22; --surface-2:#1d242d; --ink:#e8edf3; --ink-2:#b6bfcb; --muted:#8e99a8;
    --line:#2a323c; --line-2:#222a33; --accent:#6da7ec; --accent-soft:#16283f; --accent-ink:#0b1420;
    --note:#6da7ec; --note-bg:#14233a; --warn:#f0c15a; --warn-bg:#2b2410; --bad:#ff9a9a; --bad-bg:#331a1a;
    --ok:#7fd07f; --ok-bg:#12281a; --code-bg:#1d242d;
    --c-qa:#3987e5; --c-qc:#d95926; --c-cs:#199e70; --c-cf:#c98500; --c-pm:#d55181; --c-pl:#008300;
    --ramp-1:#184f95; --ramp-2:#256abf; --ramp-3:#3987e5; --ramp-4:#6da7ec; --ramp-5:#b7d3f6;
    --grid:#2c2c2a; --axis:#383835; --gray-fill:#4b5563;
    color-scheme:dark;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:4.5rem;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 var(--sans);overflow-wrap:break-word}
a{color:var(--accent)}
a:focus-visible,button:focus-visible,summary:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
code,kbd,pre{font-family:var(--mono);font-size:.88em}
code{background:var(--code-bg);padding:.05em .3em;border-radius:3px;overflow-wrap:anywhere}
pre{background:var(--code-bg);padding:.8rem 1rem;border-radius:6px;overflow-x:auto;line-height:1.45;margin:0}
pre code{background:none;padding:0;overflow-wrap:normal}
.codewrap{overflow-x:auto;margin:.8rem 0;max-width:100%}
.sr{position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden}
.skip{position:absolute;left:-999px;top:0;background:var(--accent);color:var(--accent-ink);padding:.5rem 1rem;z-index:50}
.skip:focus{left:0}

/* top bar */
.topbar{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--line);
  display:flex;align-items:center;gap:.75rem;padding:.45rem max(16px,3vw)}
.topbar .brand{font-weight:650;letter-spacing:.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;flex:1}
.topbar button,.btn{font:inherit;font-size:.85rem;border:1px solid var(--line);background:var(--surface-2);color:var(--ink);
  border-radius:6px;padding:.3rem .7rem;cursor:pointer}
.topbar button:hover,.btn:hover{border-color:var(--accent)}
.toc-top{display:none;position:relative}
.toc-top>summary{list-style:none;cursor:pointer;font-size:.85rem;border:1px solid var(--line);background:var(--surface-2);
  border-radius:6px;padding:.3rem .7rem}
.toc-top>summary::-webkit-details-marker{display:none}
.toc-top .toc-panel{position:absolute;right:0;top:calc(100% + .4rem);width:min(22rem,90vw);max-height:70vh;overflow:auto;
  background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:.6rem .8rem;box-shadow:0 8px 24px rgba(0,0,0,.18)}

/* layout */
.layout{display:grid;grid-template-columns:minmax(0,1fr);gap:0 2.2rem;max-width:88rem;margin:0 auto;padding:1.2rem max(16px,3vw) 4rem}
.toc-side{display:none}
@media (min-width:70rem){
  .layout{grid-template-columns:17rem minmax(0,1fr)}
  .toc-side{display:block;position:sticky;top:3.4rem;align-self:start;max-height:calc(100vh - 4rem);overflow:auto;
    padding:.2rem .6rem 1rem 0;font-size:.86rem}
}
@media (max-width:69.99rem){ .toc-top{display:block} }
.toc ol,.toc ul{list-style:none;margin:0;padding:0}
.toc li{margin:0}
.toc a{display:block;text-decoration:none;color:var(--ink-2);padding:.2rem .5rem;border-left:3px solid transparent;line-height:1.35}
.toc a:hover{background:var(--surface-2);color:var(--ink)}
.toc a.on{border-left-color:var(--accent);color:var(--ink);font-weight:600;background:var(--accent-soft)}
.toc .sub a{padding-left:1.4rem;font-size:.92em}
.toc .sub2 a{padding-left:2.3rem;font-size:.88em}
.toc .grp{font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:.9rem .5rem .2rem}
main{min-width:0}

/* prose */
h1,h2,h3,h4,h5,h6{line-height:1.25;text-wrap:balance;margin:1.6em 0 .5em;font-weight:650}
h1{font-size:2rem;margin-top:.3em}
h2{font-size:1.5rem;border-top:2px solid var(--line);padding-top:.9rem;margin-top:2.6rem}
h3{font-size:1.2rem}
h4{font-size:1.05rem}
h5,h6{font-size:.95rem}
.partno{display:inline-block;min-width:2.2em;color:var(--muted);font-weight:500;font-variant-numeric:tabular-nums}
p,ul,ol,dl{max-width:48rem;margin:.7em 0}
li{margin:.25em 0}
main>section>*,.appendix-body>*{max-width:100%}
.lede{font-size:1.08rem;color:var(--ink-2);max-width:50rem}
.meta{color:var(--muted);font-size:.86rem}
.small{font-size:.86rem}
.muted{color:var(--muted)}
strong{font-weight:650}
.deadlink{border-bottom:1px dotted var(--muted);cursor:help}

/* callouts */
.callout{border:1px solid var(--line);border-left-width:5px;border-radius:6px;padding:.6rem .9rem;margin:1rem 0;background:var(--surface);max-width:50rem}
.callout .tag{display:block;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.09em;margin-bottom:.15rem}
.callout p{margin:.35em 0}
.callout.note{border-left-color:var(--note);background:var(--note-bg)} .callout.note .tag{color:var(--note)}
.callout.warning{border-left-color:var(--warn);background:var(--warn-bg)} .callout.warning .tag{color:var(--warn)}
.callout.decision{border-left-color:var(--accent);background:var(--surface)} .callout.decision .tag{color:var(--accent)}
.callout.limit{border-left-color:var(--bad);background:var(--bad-bg)} .callout.limit .tag{color:var(--bad)}
.callout.source{border-left-color:var(--muted);background:var(--surface-2)} .callout.source .tag{color:var(--muted)}

/* tables */
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--surface);margin:1rem 0;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:.86rem;line-height:1.4}
caption{caption-side:top;text-align:left;font-weight:650;padding:.5rem .7rem;font-size:.9rem}
th,td{padding:.38rem .6rem;border-bottom:1px solid var(--line-2);vertical-align:top;text-align:left}
th{background:var(--surface-2);font-weight:650;white-space:nowrap}
td.num,th.num,td.a-right,th.a-right{text-align:right;font-variant-numeric:tabular-nums}
td.a-center,th.a-center{text-align:center}
table.md td{min-width:5rem}
table.md td:first-child{min-width:8rem}
tbody tr:last-child td{border-bottom:none}
td .strong{font-weight:700}
.nowrap{white-space:nowrap}

/* figures */
figure{margin:1.4rem 0;padding:0;max-width:100%}
figure>figcaption.title{font-weight:650;margin-bottom:.4rem;max-width:50rem}
figure .chart{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--surface);padding:.4rem}
figure svg{display:block;width:100%;height:auto;min-width:var(--minw,640px)}
figure .fignote{color:var(--muted);font-size:.82rem;margin:.4rem 0 0;max-width:50rem}
figure details.twin{margin-top:.4rem;font-size:.86rem}
figure details.twin>summary{cursor:pointer;color:var(--accent)}
svg text{fill:var(--ink-2);font-family:var(--sans)}
svg .t-strong{fill:var(--ink);font-weight:650}
svg .t-muted{fill:var(--muted)}
svg .t-title{font-size:13px;fill:var(--ink);font-weight:650}
svg .axis{stroke:var(--axis);stroke-width:1;fill:none}
svg .grid{stroke:var(--grid);stroke-width:1;fill:none}
svg .ref{stroke:var(--ink-2);stroke-width:1.5;fill:none}
svg .box{fill:var(--surface-2);stroke:var(--line);stroke-width:1.2}
svg .box-acc{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.2}
svg .arrow{stroke:var(--ink-2);stroke-width:1.6;fill:none}
svg .arrowhead{fill:var(--ink-2)}
svg .dash{stroke:var(--muted);stroke-width:1.4;fill:none;stroke-dasharray:5 4}
svg .hatch-line{stroke:var(--muted);stroke-width:1.4}
svg .f-qa{fill:var(--c-qa)} svg .f-qc{fill:var(--c-qc)} svg .f-cs{fill:var(--c-cs)}
svg .f-cf{fill:var(--c-cf)} svg .f-pm{fill:var(--c-pm)} svg .f-pl{fill:var(--c-pl)}
svg .s-qa{stroke:var(--c-qa)} svg .s-qc{stroke:var(--c-qc)} svg .s-cs{stroke:var(--c-cs)}
svg .s-cf{stroke:var(--c-cf)} svg .s-pm{stroke:var(--c-pm)} svg .s-pl{stroke:var(--c-pl)}
svg .r-1{fill:var(--ramp-1)} svg .r-2{fill:var(--ramp-2)} svg .r-3{fill:var(--ramp-3)} svg .r-4{fill:var(--ramp-4)} svg .r-5{fill:var(--ramp-5)}
svg .gray{fill:var(--gray-fill)}
svg .mono{font-family:var(--mono)}
svg .ring{stroke:var(--surface);stroke-width:1.5}
svg .hit{fill:transparent}
.swatch{display:inline-block;width:.9em;height:.9em;border-radius:2px;vertical-align:-.1em;margin-right:.3em;border:1px solid var(--line)}
.legend{display:flex;flex-wrap:wrap;gap:.2rem 1.1rem;font-size:.82rem;color:var(--ink-2);margin:.4rem 0 .2rem}

/* glossary and key figures */
dl.gloss{display:grid;grid-template-columns:minmax(8rem,14rem) minmax(0,1fr);gap:.4rem 1.2rem;max-width:56rem}
dl.gloss dt{font-weight:650}
dl.gloss dd{margin:0}
@media (max-width:40rem){dl.gloss{grid-template-columns:minmax(0,1fr)}dl.gloss dd{margin-bottom:.5rem}}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(8.2rem,1fr));gap:.6rem;margin:1rem 0;max-width:56rem}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:.5rem .7rem}
.kpi b{display:block;font-size:1.6rem;line-height:1.15;font-weight:650}
.kpi span{display:block;font-size:.8rem;line-height:1.3;color:var(--muted)}
.pill{display:inline-block;padding:.02em .5em;border-radius:99px;font-size:.78rem;border:1px solid var(--line);white-space:nowrap}
.pill.ranker{background:var(--accent-soft);border-color:var(--accent);color:var(--ink)}
.pill.interface{background:var(--surface-2);border-style:dashed;color:var(--ink)}
.pill.dropped{background:transparent;color:var(--muted);text-decoration:line-through}
.fam{display:inline-flex;align-items:center;gap:.3em;white-space:nowrap}
.fam i{display:inline-block;width:.75em;height:.75em;border-radius:2px}
.fam-qa i{background:var(--c-qa)} .fam-qc i{background:var(--c-qc)} .fam-cs i{background:var(--c-cs)}
.fam-cf i{background:var(--c-cf)} .fam-pm i{background:var(--c-pm)} .fam-pl i{background:var(--c-pl)}

/* feature table */
.controls{display:flex;flex-wrap:wrap;gap:.5rem .8rem;align-items:end;margin:1rem 0;padding:.7rem;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
.controls label{display:flex;flex-direction:column;font-size:.74rem;color:var(--muted);gap:.15rem}
.controls input,.controls select{font:inherit;font-size:.86rem;padding:.3rem .45rem;border:1px solid var(--line);border-radius:5px;
  background:var(--bg);color:var(--ink);min-width:7rem;max-width:100%}
.controls input[type=search]{min-width:14rem}
.ftable-wrap{overflow:auto;max-height:78vh;border:1px solid var(--line);border-radius:6px;background:var(--surface);margin:.6rem 0}
table.ft{font-size:.82rem;min-width:62rem}
table.ft thead th{position:sticky;top:0;z-index:2;box-shadow:0 1px 0 var(--line)}
table.ft th button{all:unset;cursor:pointer;font-weight:650}
table.ft th button:hover{color:var(--accent)}
table.ft th button:focus-visible{outline:2px solid var(--accent)}
table.ft tbody.feat td{border-bottom:none}
table.ft tbody.feat tr.det td{padding-top:0;border-bottom:1px solid var(--line)}
table.ft tbody.feat:nth-of-type(even){background:var(--surface-2)}
table.ft .nm{font-family:var(--mono);font-size:.95em;font-weight:600;white-space:nowrap}
table.ft details>summary{cursor:pointer;color:var(--accent);font-size:.8rem}
table.ft dl{display:grid;grid-template-columns:7.5rem minmax(0,1fr);gap:.2rem .8rem;margin:.4rem 0;max-width:none}
table.ft dt{color:var(--muted);font-size:.78rem}
table.ft dd{margin:0;white-space:pre-wrap}
@media (max-width:40rem){table.ft dl{grid-template-columns:minmax(0,1fr)}}
.sig{font-weight:700}
.dim{color:var(--muted)}
.count-line{font-size:.86rem;color:var(--ink-2);margin:.3rem 0}

/* appendices */
details.appendix{border:1px solid var(--line);border-radius:8px;background:var(--surface);margin:1rem 0}
details.appendix>summary{cursor:pointer;padding:.7rem 1rem;font-weight:650;display:flex;flex-wrap:wrap;gap:.2rem .8rem;align-items:baseline}
details.appendix>summary .meta{font-weight:400}
details.appendix[open]>summary{border-bottom:1px solid var(--line)}
.appendix-body{padding:.2rem 1rem 1rem;overflow-wrap:anywhere}
.appendix-body h3{font-size:1.25rem;margin-top:1.4em}
.appendix-body h4{font-size:1.1rem}
.appendix-body h2,.appendix-body h1{border:none;padding:0}
.srcbanner{border:1px dashed var(--muted);border-radius:6px;padding:.5rem .8rem;margin:.8rem 0;font-size:.84rem;color:var(--ink-2);background:var(--surface-2);max-width:none}
.srcbanner b{color:var(--ink)}

/* build info */
.hashes td.h{font-family:var(--mono);font-size:.78rem;word-break:break-all}

@media (max-width:40rem){
  body{font-size:15.5px}
  h1{font-size:1.6rem} h2{font-size:1.3rem}
  .controls input[type=search]{min-width:10rem;width:100%}
}
@media print{
  :root{--bg:#fff;--surface:#fff}
  body{background:#fff;color:#000;font-size:10.5pt}
  .topbar,.toc-side,.toc-top,.controls,.skip,.noprint,.btn{display:none !important}
  .layout{display:block;padding:0}
  .tablewrap,.ftable-wrap,figure .chart,.codewrap{overflow:visible;max-height:none}
  figure svg{min-width:0 !important}
  figure,table,pre,.callout{break-inside:avoid}
  h2,h3,h4{break-after:avoid}
  a{color:inherit;text-decoration:none}
  table.ft{min-width:0}
  details.appendix{border:none}
}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
"""

JS = r"""
(function () {
  'use strict';
  var root = document.documentElement;
  function $(s, c) { return (c || document).querySelector(s); }
  function $$(s, c) { return Array.prototype.slice.call((c || document).querySelectorAll(s)); }

  /* theme: auto, light, dark */
  var key = 'casmi-report-theme';
  function applyTheme(t) {
    if (t === 'light' || t === 'dark') { root.setAttribute('data-theme', t); } else { root.removeAttribute('data-theme'); }
    var b = $('#theme-btn'); if (b) { b.textContent = 'Theme: ' + (t === 'light' || t === 'dark' ? t : 'auto'); }
  }
  var saved = null;
  try { saved = window.localStorage.getItem(key); } catch (e) { saved = null; }
  applyTheme(saved);
  var tb = $('#theme-btn');
  if (tb) {
    tb.hidden = false;
    tb.addEventListener('click', function () {
      var cur = root.getAttribute('data-theme');
      var next = cur === 'light' ? 'dark' : (cur === 'dark' ? 'auto' : 'light');
      applyTheme(next);
      try { if (next === 'auto') { window.localStorage.removeItem(key); } else { window.localStorage.setItem(key, next); } } catch (e) {}
    });
  }

  /* open the folded boxes that hold the link target */
  function revealHash() {
    var id = decodeURIComponent((location.hash || '').replace(/^#/, ''));
    if (!id) { return; }
    var el = document.getElementById(id);
    if (!el) { return; }
    var p = el.parentElement;
    while (p) { if (p.tagName === 'DETAILS') { p.open = true; } p = p.parentElement; }
    el.scrollIntoView();
  }
  window.addEventListener('hashchange', revealHash);
  $$('.toc a, .toc-top a').forEach(function (a) { a.addEventListener('click', function () {
    var d = $('.toc-top'); if (d) { d.open = false; }
    setTimeout(revealHash, 0);
  }); });
  if (location.hash) { setTimeout(revealHash, 50); }

  /* highlight the current part in the contents */
  if ('IntersectionObserver' in window) {
    var links = {};
    $$('.toc-side a[href^="#"]').forEach(function (a) { links[a.getAttribute('href').slice(1)] = a; });
    var secs = $$('main section[id]');
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var a = links[e.target.id]; if (!a) { return; }
        if (e.isIntersecting) { $$('.toc-side a.on').forEach(function (x) { x.classList.remove('on'); }); a.classList.add('on'); }
      });
    }, { rootMargin: '-10% 0px -80% 0px' });
    secs.forEach(function (s) { io.observe(s); });
  }

  /* expand or collapse folded boxes */
  $$('[data-expand]').forEach(function (b) {
    b.addEventListener('click', function () {
      var open = b.getAttribute('data-open') === '1';
      $$(b.getAttribute('data-expand')).forEach(function (d) { d.open = open; });
    });
  });
  window.addEventListener('beforeprint', function () {
    $$('details.appendix, details.twin').forEach(function (d) { d.setAttribute('data-was', d.open ? '1' : '0'); d.open = true; });
  });
  window.addEventListener('afterprint', function () {
    $$('details.appendix, details.twin').forEach(function (d) { d.open = d.getAttribute('data-was') === '1'; });
  });

  /* feature table: filters and sort */
  var ft = $('#ftable');
  if (ft) {
    var rows = $$('tbody.feat', ft);
    var ctl = { q: $('#f-q'), family: $('#f-family'), level: $('#f-level'), status: $('#f-status'),
                group: $('#f-group'), cost: $('#f-cost'), lib: $('#f-lib'), prior: $('#f-prior') };
    var counter = $('#f-count');
    function norm(s) { return (s || '').toLowerCase(); }
    rows.forEach(function (tb) { tb.dataset.text = norm(tb.textContent); });
    function matches(tb, f) {
      var d = tb.dataset;
      if (f.family && d.family !== f.family) { return false; }
      if (f.level && d.level !== f.level) { return false; }
      if (f.status && d.status !== f.status) { return false; }
      if (f.group && d.group !== f.group) { return false; }
      if (f.cost && d.cost !== f.cost) { return false; }
      if (f.lib && d.lib !== f.lib) { return false; }
      if (f.prior && d.prior !== f.prior) { return false; }
      if (f.terms.length) { for (var i = 0; i < f.terms.length; i++) { if (d.text.indexOf(f.terms[i]) < 0) { return false; } } }
      return true;
    }
    function apply() {
      var f = { family: ctl.family.value, level: ctl.level.value, status: ctl.status.value, group: ctl.group.value,
                cost: ctl.cost.value, lib: ctl.lib.value, prior: ctl.prior.value,
                terms: norm(ctl.q.value).split(/\s+/).filter(Boolean) };
      var n = 0;
      rows.forEach(function (tb) { var ok = matches(tb, f); tb.hidden = !ok; if (ok) { n++; } });
      if (counter) { counter.textContent = n + ' of ' + rows.length + ' rows shown'; }
    }
    Object.keys(ctl).forEach(function (k) { if (ctl[k]) { ctl[k].addEventListener('input', apply); ctl[k].addEventListener('change', apply); } });
    var rb = $('#f-reset');
    if (rb) { rb.addEventListener('click', function () {
      Object.keys(ctl).forEach(function (k) { if (ctl[k]) { ctl[k].value = ''; } }); apply(); }); }
    var sortState = { key: null, dir: 1 };
    $$('th button[data-sort]', ft).forEach(function (b) {
      b.addEventListener('click', function () {
        var k = b.getAttribute('data-sort'), numeric = b.getAttribute('data-num') === '1';
        sortState.dir = sortState.key === k ? -sortState.dir : 1; sortState.key = k;
        var body = ft, arr = rows.slice();
        arr.sort(function (a, c) {
          var x = a.dataset[k], y = c.dataset[k];
          if (numeric) {
            var nx = parseFloat(x), ny = parseFloat(y);
            var ex = isNaN(nx), ey = isNaN(ny);
            if (ex && ey) { return 0; } if (ex) { return 1; } if (ey) { return -1; }
            return (nx - ny) * sortState.dir;
          }
          return (x < y ? -1 : (x > y ? 1 : 0)) * sortState.dir;
        });
        arr.forEach(function (tb) { body.appendChild(tb); });
        $$('th button[data-sort]', ft).forEach(function (o) { o.removeAttribute('aria-sort'); });
        b.setAttribute('aria-sort', sortState.dir === 1 ? 'ascending' : 'descending');
      });
    });
    apply();
  }

  /* generic text filter for tables marked data-filter */
  $$('input[data-filter-for]').forEach(function (inp) {
    var t = document.getElementById(inp.getAttribute('data-filter-for'));
    if (!t) { return; }
    var body = $$('tbody tr', t);
    var cnt = inp.parentElement.querySelector('.fcount');
    function run() {
      var terms = norm(inp.value).split(/\s+/).filter(Boolean), n = 0;
      body.forEach(function (tr) {
        var txt = norm(tr.textContent), ok = true;
        for (var i = 0; i < terms.length; i++) { if (txt.indexOf(terms[i]) < 0) { ok = false; break; } }
        tr.hidden = !ok; if (ok) { n++; }
      });
      if (cnt) { cnt.textContent = n + ' of ' + body.length + ' rows shown'; }
    }
    function norm(s) { return (s || '').toLowerCase(); }
    inp.addEventListener('input', run);
  });
  $$('.needs-js').forEach(function (e) { e.hidden = false; });
})();
"""


def render_page(title: str, brand: str, toc_html: str, body_html: str, description: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{html.escape(description)}">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<a class="skip" href="#main">Skip to the report</a>
<header class="topbar">
  <div class="brand">{html.escape(brand)}</div>
  <button type="button" id="theme-btn" hidden>Theme: auto</button>
  <details class="toc-top toc"><summary>Contents</summary><div class="toc-panel">{toc_html}</div></details>
</header>
<div class="layout">
  <nav class="toc toc-side" aria-label="Contents">{toc_html}</nav>
  <main id="main">
{body_html}
  </main>
</div>
<script>{JS}</script>
</body>
</html>
"""
