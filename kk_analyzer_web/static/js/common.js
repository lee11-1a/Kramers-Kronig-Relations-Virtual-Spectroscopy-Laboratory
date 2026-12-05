/* =========================================================================
   common.js — 共享工具:Plotly 统一主题、滑杆绑定、解析模型、杂项
   ========================================================================= */

"use strict";

/* =========================================================================
   1. Plotly 统一主题(Okabe–Ito 色盲友好色板)
   ========================================================================= */

const KKC = {
  n:     "#0072B2",  // 蓝
  k:     "#D55E00",  // 朱红
  eps1:  "#009E73",  // 绿
  eps2:  "#E69F00",  // 橙
  R:     "#CC79A7",  // 品红
  theta: "#56B4E9",  // 天蓝
  exact: "#8a93a3",  // 解析参考灰
  A:     "#8a93a3",
  accent: "#2563eb",
};

// 对比模式的配置区分色
const COMP_PALETTE = ["#2563eb", "#d97706", "#0d9488", "#9333ea"];

const FONT_STACK = '-apple-system, "Segoe UI", "Microsoft YaHei", Roboto, sans-serif';

function plotLayout(extra = {}) {
  const axis = (title) => ({
    title: { text: title, font: { size: 13, color: "#475569" }, standoff: 8 },
    gridcolor: "#eef2f7",
    zerolinecolor: "#e2e8f0",
    linecolor: "#e2e8f0",
    tickcolor: "#e2e8f0",
    ticks: "outside",
    tickfont: { size: 11.5, color: "#64748b" },
    automargin: true,
  });
  return Object.assign({
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    font: { family: FONT_STACK, color: "#334155", size: 12 },
    margin: { l: 58, r: 24, t: 30, b: 46 },
    xaxis: axis("能量 (eV)"),
    yaxis: axis(""),
    hovermode: "x unified",
    hoverlabel: {
      bgcolor: "#ffffff", bordercolor: "#e2e8f0",
      font: { color: "#0f172a", size: 12, family: FONT_STACK },
    },
    legend: {
      orientation: "h", x: 0, y: 1.12,
      bgcolor: "rgba(255,255,255,0)",
      font: { size: 11.5 },
    },
    showlegend: true,
  }, extra);
}

// 双 y 轴布局(θ 叠加)
function plotLayoutDual(extra = {}) {
  return plotLayout(Object.assign({
    yaxis2: {
      title: { text: "θ (rad)", font: { size: 13, color: "#475569" } },
      overlaying: "y", side: "right",
      gridcolor: "rgba(0,0,0,0)", tickfont: { size: 11.5, color: "#64748b" },
      showlegend: false,
    },
  }, extra));
}

// 解析参考线样式(灰色虚线/点线)
function exactLine(dash) {
  return { color: KKC.exact, width: 1.6, dash: dash || "dash" };
}

// 通用线 trace
function lineTrace(x, y, name, color, w, dash) {
  return { x, y, name, line: { color, width: w, dash }, mode: "lines", type: "scatter" };
}

/* =========================================================================
   2. 渲染与布局
   ========================================================================= */

const PLOT_CFG = { responsive: true, displayModeBar: false, doubleClick: "reset" };

function renderPlot(divId, traces, layoutExtra) {
  const el = document.getElementById(divId);
  if (!el || !el.offsetParent) return; // 隐藏面板不渲染(切换时再画)
  if (!window.Plotly) return;          // 图表库未就绪(加载失败时避免报错)
  el.style.width = "100%";
  el.style.height = "100%";
  Plotly.react(el, traces, plotLayout(layoutExtra), PLOT_CFG)
    .catch(() => { /* 尺寸尚未就绪时忽略,切 tab 会重画 */ });
}

function emptyHint(text) {
  return [{
    x: [0, 1], y: [0, 1], mode: "text",
    text: [[text]], textfont: { size: 13, color: "#94a3b8" },
    hoverinfo: "skip", showlegend: false,
  }];
}

/* =========================================================================
   3. 杂项工具
   ========================================================================= */

/* ---- CDN 动态加载(多源回退,课堂弱网兜底) ---- */

const KK_NO_CDN = (() => {
  try { return localStorage.getItem("kk_no_cdn") === "1"; } catch (_) { return false; }
})();

function loadScript(url) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = url;
    s.onload = res;
    s.onerror = () => rej(new Error("加载失败: " + url));
    document.head.appendChild(s);
  });
}

function loadCSS(url) {
  // CSS 失败不阻断流程(仅公式字体退化),故统一 resolve
  return new Promise((res) => {
    const l = document.createElement("link");
    l.rel = "stylesheet";
    l.href = url;
    l.onload = res;
    l.onerror = res;
    document.head.appendChild(l);
  });
}

/* ---- KaTeX:jsdelivr → BootCDN → unpkg,全失败由调用方走纯 HTML 兜底 ---- */

let _katexPromise = null;

function ensureKatex() {
  if (window.renderMathInElement) return Promise.resolve(true);
  if (KK_NO_CDN) return Promise.resolve(false);
  if (!_katexPromise) {
    const bases = [
      "https://cdn.jsdelivr.net/npm/katex@0.16.9/dist",
      "https://cdn.bootcdn.net/ajax/libs/KaTeX/0.16.9",
      "https://unpkg.com/katex@0.16.9/dist",
    ];
    _katexPromise = (async () => {
      for (const base of bases) {
        try {
          loadCSS(base + "/katex.min.css");
          await loadScript(base + "/katex.min.js");
          await loadScript(base + "/contrib/auto-render.min.js");
          if (window.renderMathInElement) return true;
        } catch (_) { /* 尝试下一个 CDN */ }
      }
      return false;
    })();
  }
  return _katexPromise;
}

/**
 * withKatex(renderFn, fallbackFn)
 *  - KaTeX 就绪 → renderFn();全部 CDN 失败 → fallbackFn()(纯 HTML 公式)
 */
function withKatex(renderFn, fallbackFn) {
  ensureKatex().then(ok => ok ? renderFn() : fallbackFn());
}

/* ---- Plotly:页面 head 已含 cdnjs 标签,失败后走 BootCDN/unpkg 兜底 ---- */

function whenPlotly(cb, onFail) {
  if (window.Plotly) return cb();
  const kick = () => {
    if (window.Plotly) return cb();
    if (KK_NO_CDN) return onFail && onFail();
    const bases = [
      "https://cdn.bootcdn.net/ajax/libs/plotly.js/2.27.0/plotly.min.js",
      "https://unpkg.com/plotly.js@2.27.0/dist/plotly.min.js",
    ];
    let i = 0;
    const step = () => {
      if (window.Plotly) return cb();
      if (i >= bases.length) return onFail && onFail();
      loadScript(bases[i++]).then(step, step);
    };
    step();
  };
  if (document.readyState === "complete") setTimeout(kick, 300);
  else window.addEventListener("load", () => setTimeout(kick, 300));
}

function debounce(fn, ms) {
  let t = null;
  const wrapped = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => clearTimeout(t);
  return wrapped;
}

function $(id) { return document.getElementById(id); }

function fmt(x, d = 3) {
  if (!isFinite(x)) return "—";
  const ax = Math.abs(x);
  if (ax !== 0 && (ax < 1e-3 || ax >= 1e4)) return x.toExponential(2);
  return x.toFixed(d);
}

function pct(x, d = 2) { return (100 * x).toFixed(d) + "%"; }

async function fetchJSON(url, body, signal) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    signal,
  });
  if (!res.ok) {
    let msg = "请求失败 (" + res.status + ")";
    try { const e = await res.json(); if (e.error) msg = e.error; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg, type = "", ms = 2600) {
  const box = $("toastBox");
  if (!box) return;
  const el = document.createElement("div");
  el.className = "toast " + type;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.3s";
    setTimeout(() => el.remove(), 320);
  }, ms);
}

/* =========================================================================
   4. 滑杆绑定:range + number 双向同步 + 轨道进度填充
   ========================================================================= */

function paintTrack(rangeEl) {
  const min = parseFloat(rangeEl.min) || 0;
  const max = parseFloat(rangeEl.max) || 1;
  const v = parseFloat(rangeEl.value);
  const p = 100 * (v - min) / (max - min);
  rangeEl.style.setProperty("--range-bg",
    `linear-gradient(90deg, var(--accent) 0%, var(--accent) ${p}%, #e2e8f0 ${p}%, #e2e8f0 100%)`);
}

/**
 * bindSlider(rangeId, numId, onChange, opts)
 *  - range 与 number 双向同步,变化时回调 onChange(value)
 *  - opts.fmt: number 显示位数(默认与 step 匹配)
 */
function bindSlider(rangeId, numId, onChange, opts = {}) {
  const r = $(rangeId), n = $(numId);
  if (!r || !n) return;
  const step = parseFloat(r.step) || 1;
  const dec = (opts.dec !== undefined) ? opts.dec
    : (String(step).split(".")[1] || "").length;

  const sync = (src) => {
    let v = parseFloat(src.value);
    if (!isFinite(v)) return;
    v = Math.min(Math.max(v, parseFloat(r.min)), parseFloat(r.max));
    r.value = v;
    n.value = v.toFixed(dec);
    paintTrack(r);
  };

  r.addEventListener("input", () => { sync(r); onChange(parseFloat(r.value)); });
  n.addEventListener("change", () => { sync(n); onChange(parseFloat(n.value)); });
  sync(r);
}

/* =========================================================================
   5. 解析模型(与后端 app.py 公式一致,前端即时计算用)
   ========================================================================= */

function _nk_from_eps(eps1, eps2) {
  const mod = eps1.map((e1, i) => Math.hypot(e1, eps2[i]));
  const n = mod.map((m, i) => Math.sqrt((m + eps1[i]) / 2));
  const k = mod.map((m, i) => Math.sqrt(Math.max((m - eps1[i]) / 2, 0)));
  return { n, k, mod };
}

function _fresnel_normal(nArr, kArr) {
  // r = (ñ−1)/(ñ+1), |r|²
  const R = [], th = [];
  for (let i = 0; i < nArr.length; i++) {
    const nr = nArr[i], ni = kArr[i];
    const dr = nr - 1, di = ni;            // 分子
    const er = nr + 1, ei = ni;            // 分母
    const den = er * er + ei * ei;
    const rr = (dr * er + di * ei) / den;
    const ri = (di * er - dr * ei) / den;
    R.push(rr * rr + ri * ri);
    th.push(Math.atan2(ri, rr));
  }
  return { R, theta: th };
}

function lorentzJS(omega, wp, w0, gamma) {
  const eps1 = [], eps2 = [];
  for (const w of omega) {
    const den = (w0 * w0 - w * w) ** 2 + (gamma * w) ** 2;
    eps1.push(1 + wp * wp * (w0 * w0 - w * w) / den);
    eps2.push(wp * wp * gamma * w / den);
  }
  const { n, k } = _nk_from_eps(eps1, eps2);
  const { R, theta } = _fresnel_normal(n, k);
  return { eps1, eps2, n, k, R, theta };
}

function drudeJS(omega, wp, gamma) {
  const eps1 = [], eps2 = [];
  for (const w of omega) {
    eps1.push(1 - wp * wp / (w * w + gamma * gamma));
    eps2.push(wp * wp * gamma / (w * (w * w + gamma * gamma)));
  }
  const { n, k } = _nk_from_eps(eps1, eps2);
  const { R, theta } = _fresnel_normal(n, k);
  return { eps1, eps2, n, k, R, theta };
}

/* ---- 斜入射 Fresnel(复数运算移植自 app.py) ---- */

function _cdiv(a, b) { // [re,im] / [re,im]
  const den = b[0] * b[0] + b[1] * b[1];
  return [(a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den];
}

function _csqrt(a) { // 主值平方根
  const m = Math.hypot(a[0], a[1]);
  return [Math.sqrt((m + a[0]) / 2), Math.sign(a[1] || 1) * Math.sqrt((m - a[0]) / 2)];
}

function fresnelRJS(nArr, kArr, angleDeg, pol) {
  const th = angleDeg * Math.PI / 180;
  if (Math.abs(angleDeg) < 1e-3) return _fresnel_normal(nArr, kArr).R;
  const si = Math.sin(th), ci = Math.cos(th);
  const R = [];
  for (let i = 0; i < nArr.length; i++) {
    const nt = [nArr[i], kArr[i]];
    const sinT = _cdiv([si, 0], nt);                    // sinθᵢ / ñ
    const cosT = _csqrt([1 - sinT[0] * sinT[0] + sinT[1] * sinT[1], -2 * sinT[0] * sinT[1]]);
    let r;
    if (pol === "s") {
      // r_s = (cosθi − ñ cosθt) / (cosθi + ñ cosθt)
      const nct = [nt[0] * cosT[0] - nt[1] * cosT[1], nt[0] * cosT[1] + nt[1] * cosT[0]];
      r = _cdiv([ci - nct[0], -nct[1]], [ci + nct[0], nct[1]]);
    } else if (pol === "p") {
      // r_p = (ñ cosθi − cosθt) / (ñ cosθi + cosθt)
      const nci = [nt[0] * ci, nt[1] * ci];
      const a = [nci[0] - cosT[0], nci[1] - cosT[1]];
      const b = [nci[0] + cosT[0], nci[1] + cosT[1]];
      r = _cdiv(a, b);
    } else {
      const aS = [ci - (nt[0] * cosT[0] - nt[1] * cosT[1]), -(nt[0] * cosT[1] + nt[1] * cosT[0])];
      const bS = [ci + (nt[0] * cosT[0] - nt[1] * cosT[1]), (nt[0] * cosT[1] + nt[1] * cosT[0])];
      const aP = [nt[0] * ci - cosT[0], nt[1] * ci - cosT[1]];
      const bP = [nt[0] * ci + cosT[0], nt[1] * ci + cosT[1]];
      const rs = _cdiv(aS, bS), rp = _cdiv(aP, bP);
      R.push(Math.min(Math.max(0.5 * (rs[0] ** 2 + rs[1] ** 2 + rp[0] ** 2 + rp[1] ** 2), 0), 1));
      continue;
    }
    R.push(Math.min(Math.max(r[0] * r[0] + r[1] * r[1], 0), 1));
  }
  return R;
}

/* ---- 吸收介质中折射波的真实传播角(移植自 app.py) ---- */

function refractedAngleJS(nArr, kArr, angleDeg) {
  const out = new Array(nArr.length).fill(0);
  if (Math.abs(angleDeg) < 1e-3) return out;
  const si = Math.sin(angleDeg * Math.PI / 180);
  for (let i = 0; i < nArr.length; i++) {
    const nt = [nArr[i], kArr[i]];
    // s = ñ² − sin²θi
    const s = [nt[0] * nt[0] - nt[1] * nt[1] - si * si, 2 * nt[0] * nt[1]];
    const absS = Math.hypot(s[0], s[1]);
    const reSqrt = Math.sqrt(Math.max((absS + s[0]) / 2, 0));
    out[i] = reSqrt > 1e-30 ? Math.atan(si / reSqrt) * 180 / Math.PI : 0;
  }
  return out;
}
