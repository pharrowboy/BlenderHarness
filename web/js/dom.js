// Small DOM helpers. Everything that comes from the model or the harness is inserted
// as text nodes - never as HTML - so model output cannot inject markup into the page.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'class') el.className = value;
      else if (key === 'dataset') Object.assign(el.dataset, value);
      else if (key === 'style' && typeof value === 'object') Object.assign(el.style, value);
      else if (key.startsWith('on') && typeof value === 'function') el.addEventListener(key.slice(2).toLowerCase(), value);
      else if (key in el && key !== 'list' && key !== 'form') el[key] = value;
      else el.setAttribute(key, value === true ? '' : String(value));
    }
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : '-';
}

export function fmtNum(n, digits = 3) {
  if (!Number.isFinite(n)) return '-';
  const s = n.toFixed(digits);
  return s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s;
}

export function fmtSeconds(seconds) {
  if (!Number.isFinite(seconds)) return '';
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${fmtNum(seconds, 1)} s`;
}

export function fmtDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '';
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m < 60 ? `${m} min ${String(s).padStart(2, '0')} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function fmtClock(epochSeconds) {
  const d = new Date(epochSeconds * 1000);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function fmtAgo(epochSeconds) {
  const s = Date.now() / 1000 - epochSeconds;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(epochSeconds * 1000).toLocaleDateString([], { month: 'short', day: 'numeric' });
}

export function toast(message, kind = '') {
  const box = $('#toasts');
  const el = h('div', { class: `toast ${kind}` }, message);
  box.append(el);
  setTimeout(() => el.remove(), kind === 'bad' || kind === 'warn' ? 7000 : 3500);
}

// ---------------------------------------------------------------- python highlighting (token spans, no HTML strings)

const KEYWORDS = new Set(['def', 'for', 'in', 'if', 'elif', 'else', 'return', 'import', 'from', 'as', 'while', 'not', 'and',
  'or', 'lambda', 'None', 'True', 'False', 'with', 'try', 'except', 'pass', 'break', 'continue', 'class', 'is', 'range',
  'len', 'print', 'enumerate', 'zip', 'min', 'max', 'abs', 'round']);
const TOKEN = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+\.?\d*(?:e[+-]?\d+)?\b)|(\bhh\.[A-Za-z_]\w*)|(\b[A-Za-z_]\w*\b)/g;

export function highlightPython(code) {
  const frag = document.createDocumentFragment();
  let last = 0;
  const push = (text, cls) => {
    if (!text) return;
    frag.append(cls ? h('span', { class: cls }, text) : document.createTextNode(text));
  };
  for (const m of code.matchAll(TOKEN)) {
    push(code.slice(last, m.index));
    last = m.index + m[0].length;
    if (m[1]) push(m[0], 'tok-com');
    else if (m[2]) push(m[0], 'tok-str');
    else if (m[3]) push(m[0], 'tok-num');
    else if (m[4]) push(m[0], 'tok-hh');
    else if (KEYWORDS.has(m[0])) push(m[0], 'tok-kw');
    else push(m[0]);
  }
  push(code.slice(last));
  return frag;
}

export function codeBlock(code, lang = 'python') {
  const pre = h('pre', { class: 'code' });
  if (lang === 'python' && code.length < 60000) pre.append(highlightPython(code));
  else pre.textContent = code;
  return pre;
}

// Splits a model reply into prose and fenced code blocks.
export function renderReply(text) {
  const frag = document.createDocumentFragment();
  const parts = text.split(/```/);
  parts.forEach((part, i) => {
    if (i % 2 === 0) {
      const prose = part.trim();
      if (prose) frag.append(h('div', { class: 'prose' }, prose));
      return;
    }
    const nl = part.indexOf('\n');
    const lang = (nl >= 0 ? part.slice(0, nl) : '').trim().toLowerCase();
    const body = (nl >= 0 ? part.slice(nl + 1) : part).replace(/\s+$/, '');
    if (!body) return;
    const isPy = ['python', 'py', 'python3', ''].includes(lang);
    frag.append(codeBlock(body, isPy ? 'python' : lang));
  });
  return frag;
}

export function swatch(hex) {
  return /^#[0-9a-fA-F]{6}$/.test(hex || '') ? h('span', { class: 'swatch', style: { background: hex }, title: hex }) : null;
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied', 'good');
  } catch {
    toast('Copy failed - select the text and copy it manually', 'bad');
  }
}
