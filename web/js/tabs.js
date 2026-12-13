// The Spatial, Views, Code and Log tabs for the scene that is selected in the timeline.

import { $, $$, h, clear, append, codeBlock, fmtInt, fmtNum, fmtClock, fmtSeconds, swatch, copyText } from './dom.js';
import { fileUrl, downloadUrl } from './api.js';
import { state, scene, job, styleInfo } from './state.js';

let onImage = () => {};
export function configureTabs(handlers) {
  onImage = handlers.onImage || onImage;
}

export function setTab(name) {
  state.tab = name;
  for (const b of $$('.tab')) b.classList.toggle('on', b.dataset.tab === name);
  for (const name2 of ['activity', 'spatial', 'views', 'code', 'log']) $(`#tab-${name2}`).hidden = name2 !== name;
  renderTab();
}

export function renderTab() {
  if (state.tab === 'spatial') renderSpatial();
  else if (state.tab === 'views') renderViews();
  else if (state.tab === 'code') renderCode();
}

export function updateIssueCount() {
  const tab = $('.tab[data-tab=spatial]');
  const s = scene();
  const n = s ? (s.issues || []).filter((i) => i.level !== 'info').length : 0;
  append(clear(tab), ['Spatial', n ? h('span', { class: 'count' }, String(n)) : null]);
}

function placeholder(el, text) {
  clear(el).append(h('div', { class: 'placeholder' }, text));
}

function stat(value, label) {
  return h('div', { class: 'stat' }, h('div', { class: 'v' }, value), h('div', { class: 'k' }, label));
}

function vec(v, digits = 2) {
  return Array.isArray(v) ? v.map((c) => fmtNum(c, digits)).join('  ') : '-';
}

// ---------------------------------------------------------------- spatial

function renderSpatial() {
  const el = $('#tab-spatial');
  const s = scene();
  if (!s) return placeholder(el, 'Spatial measurements appear here after the first step: what touches what, what floats, how the silhouette compares with the reference.');
  clear(el);
  const sum = s.summary || {};
  const size = sum.size || [];
  const style = styleInfo(job()?.style);
  const warns = (s.issues || []).filter((i) => i.level !== 'info');
  const infos = (s.issues || []).filter((i) => i.level === 'info');

  el.append(h('div', { class: 'section-title' }, s.label || 'Scene'));
  el.append(h('div', { class: 'stat-row' },
    stat(fmtInt(sum.objects || 0), 'objects'),
    stat(fmtInt(sum.tris || 0), 'triangles'),
    stat(size.length ? size.map((v) => fmtNum(v, 2)).join(' × ') : '-', 'W × D × H (m)'),
    stat(String(warns.length), warns.length === 1 ? 'issue' : 'issues')));

  if (style && style.tri_budget && s.kind !== 'blockout') {
    const frac = (sum.tris || 0) / style.tri_budget;
    el.append(h('div', { class: 'section-title' }, `${style.label} triangle budget`));
    el.append(h('div', { class: 'muted' }, `${fmtInt(sum.tris || 0)} of ${fmtInt(style.tri_budget)}`));
    el.append(h('div', { class: `meter ${frac > 1 ? 'over' : ''}` }, h('i', { style: { width: `${Math.min(100, frac * 100).toFixed(1)}%` } })));
  }

  if (s.metrics) {
    el.append(h('div', { class: 'section-title' }, 'Silhouette vs reference'));
    el.append(h('div', { class: 'muted' }, `overlap ${Math.round(s.metrics.iou * 100)}% · width/height ${fmtNum(s.metrics.model_aspect, 2)} (reference ${fmtNum(s.metrics.ref_aspect, 2)})`));
    el.append(h('div', { class: 'meter' }, h('i', { style: { width: `${Math.round(s.metrics.iou * 100)}%` } })));
    const rows = (s.metrics.bands || []).map((b) => h('tr', null, h('td', { class: 'name' }, b.band),
      h('td', null, fmtNum(b.reference, 2)), h('td', null, fmtNum(b.model, 2))));
    el.append(h('table', { class: 'grid' }, h('thead', null, h('tr', null, h('th', null, 'height band'), h('th', null, 'reference width'), h('th', null, 'model width'))),
      h('tbody', null, rows)));
  }

  el.append(h('div', { class: 'section-title' }, 'Issues'));
  if (!warns.length && !infos.length) el.append(h('div', { class: 'issue info' }, h('span', { class: 'mark' }, '✓'), h('span', null, 'Nothing floating, hidden or off the ground.')));
  for (const i of warns) el.append(h('div', { class: 'issue warn' }, h('span', { class: 'mark' }, '!'), h('span', null, i.text)));
  for (const i of infos) el.append(h('div', { class: 'issue info' }, h('span', { class: 'mark' }, 'i'), h('span', null, i.text)));
  for (const p of s.problems || []) el.append(h('div', { class: 'issue err' }, h('span', { class: 'mark' }, '!'), h('span', null, p)));

  if ((s.objects || []).length) {
    el.append(h('div', { class: 'section-title' }, 'Objects'));
    const rows = s.objects.map((o) => h('tr', null,
      h('td', null, String(o.id ?? '')),
      h('td', { class: 'name' }, h('div', null, (o.colors || []).map((c) => swatch(c)), o.name),
        h('div', { class: 'sub' }, (o.touches || []).length ? `touches ${o.touches.join(', ')}` : 'touches nothing')),
      h('td', { class: 'num' }, vec(o.size)), h('td', { class: 'num' }, vec(o.center)), h('td', { class: 'num' }, fmtInt(o.tris || 0))));
    el.append(h('table', { class: 'grid' }, h('thead', null, h('tr', null, ...['#', 'object', 'size x y z (m)', 'centre x y z (m)', 'tris'].map((t) => h('th', null, t)))),
      h('tbody', null, rows)));
  }

  const bp = state.blueprint;
  if (bp) {
    el.append(h('div', { class: 'section-title' }, 'Spatial blueprint'));
    el.append(h('div', { class: 'muted' }, `${bp.subject} · camera az ${fmtNum(bp.view?.azimuth, 0)}° el ${fmtNum(bp.view?.elevation, 0)}° · `
      + `${(bp.dimensions || []).map((v) => fmtNum(v, 3)).join(' × ')} m`));
    if ((bp.palette || []).length) el.append(h('div', { class: 'kv' }, bp.palette.map((c) => h('span', { class: 'pill' }, swatch(c), c))));
    // a tilted part has its size measured before it is turned: say so, or the numbers look wrong
    const tilt = (p) => ((p.rot || []).some((a) => Math.abs(a) > 0.5)
      ? h('div', { class: 'sub' }, `tilted ${p.rot.map((a) => fmtNum(a, 0)).join(', ')}°`) : null);
    const rows = (bp.parts || []).map((p) => h('tr', null, h('td', { class: 'name' }, p.color ? swatch(p.color) : null, p.name), h('td', null, p.shape, tilt(p)),
      h('td', { class: 'num' }, vec(p.size)), h('td', { class: 'num' }, vec(p.center))));
    el.append(h('table', { class: 'grid' }, h('thead', null, h('tr', null, ...['part', 'shape', 'size x y z (m), before tilting', 'centre x y z (m)'].map((t) => h('th', null, t)))),
      h('tbody', null, rows)));
  }

  if (s.report) {
    el.append(h('details', { class: 'fold', style: { marginTop: '16px' } }, h('summary', null, 'report exactly as the model reads it'),
      h('pre', { class: 'report' }, s.report + (s.silhouette ? `\n${s.silhouette}` : ''))));
  }
  return null;
}

// ---------------------------------------------------------------- views

function renderViews() {
  const el = $('#tab-views');
  const s = scene();
  if (!state.jobId || (!s && !state.reference)) return placeholder(el, 'Rendered views appear here: the annotated multi-view sheet the model sees after each step.');
  clear(el);
  const img = (rel, version, alt) => {
    const url = fileUrl(state.jobId, rel, version);
    return h('img', { class: 'views-img', src: url, alt, loading: 'lazy', onclick: () => onImage(url) });
  };
  if (s && s.render) {
    el.append(h('div', { class: 'section-title' }, 'Final render'));
    el.append(img(s.render, s.seq, 'final render'));
  }
  if (s && s.sheet) {
    el.append(h('div', { class: 'section-title' }, `${s.label} - what the model sees`));
    el.append(img(s.sheet, s.seq, 'feedback sheet'));
    el.append(h('div', { class: 'hint' }, 'Tile 1 reference · 2 matched camera · 3 rear · 4-6 orthographic views with metre rulers and numbered parts.'));
  }
  if (s && s.closeups) {
    el.append(h('div', { class: 'section-title' }, 'Close-ups - reference and model, region by region'));
    el.append(img(s.closeups, s.seq, 'close-ups'));
    el.append(h('div', { class: 'hint' }, 'Shown to the model during the detail pass: the same parts of the reference and of the model, magnified.'));
  }
  if (state.reference) {
    el.append(h('div', { class: 'section-title' }, 'Reference'));
    el.append(h('div', { class: 'views-pair' },
      h('figure', null, img(state.reference.image, 1, 'reference'), h('figcaption', null, 'as uploaded')),
      h('figure', null, img(state.reference.grid, 1, 'reference with grid'), h('figcaption', null, 'with the 0-100 measurement grid the model uses'))));
    const colours = (state.reference.palette || []).filter((c) => /^#[0-9a-f]{6}$/i.test(c.hex || ''));
    if (colours.length) {
      const of = colours[0].of === 'subject' ? 'subject' : 'picture';
      el.append(h('div', { class: 'section-title' }, 'Colours measured in the reference'));
      el.append(h('div', { class: 'palette' }, colours.map((c) => {
        const role = c.role === 'background' ? 'background' : c.role === 'outside' ? `floor or shadow, ${c.where}` : `subject, ${c.where}`;
        return h('span', { class: 'pill', title: `${Math.max(1, Math.round(c.share * 100))}% of the ${of}` },
          swatch(c.hex), h('b', null, c.hex), ` ${role}`);
      })));
      el.append(h('div', { class: 'hint' }, 'Given to the model with the planning request, so that it takes the colours of the parts from the picture.'));
    }
  }
  return null;
}

// ---------------------------------------------------------------- code

function renderCode() {
  const el = $('#tab-code');
  const s = scene();
  if (!s) return placeholder(el, 'The Blender Python the model writes appears here, step by step.');
  clear(el);
  let code = '';
  let title = '';
  let lang = 'python';
  if (s.kind === 'step') {
    code = state.codes.get(s.step) || '';
    title = `Step ${s.step}`;
  } else if (s.kind === 'blockout') {
    code = JSON.stringify(s.blueprint || state.blueprint || {}, null, 2);
    title = 'Blueprint (JSON)';
    lang = 'json';
  } else {
    const steps = [...state.codes.keys()].sort((a, b) => a - b);
    code = steps.map((n) => `# ---- step ${n}\n${state.codes.get(n)}`).join('\n\n');
    title = `All ${steps.length} steps`;
  }
  const bar = h('div', { class: 'code-bar' }, h('span', { class: 'grow' }, title),
    h('button', { class: 'btn small', type: 'button', onclick: () => copyText(code) }, 'Copy'));
  if (state.final?.files?.script) {
    bar.append(h('a', { class: 'btn small', href: downloadUrl(state.jobId, state.final.files.script), download: '' }, 'Download build script'));
  }
  el.append(bar);
  if (!code) el.append(h('div', { class: 'placeholder' }, 'No code recorded for this scene.'));
  else {
    const pre = codeBlock(code, lang);
    pre.style.maxHeight = 'none';
    el.append(pre);
  }
  return null;
}

// ---------------------------------------------------------------- log

export function resetLog() {
  clear($('#log'));
}

export function logLine(t, level, text) {
  const box = $('#tab-log');
  const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  $('#log').append(h('span', { class: 'ts' }, `${fmtClock(t)}  `), h('span', { class: `lv-${level}` }, text), '\n');
  if (stick && state.tab === 'log') box.scrollTop = box.scrollHeight;
}

export function logEvent(ev) {
  const t = ev.t || Date.now() / 1000;
  switch (ev.type) {
    case 'log': return logLine(t, ev.level || 'info', ev.text || '');
    case 'job.status': return logLine(t, ev.status === 'failed' ? 'error' : 'info', `job ${ev.status}${ev.message ? `: ${ev.message}` : ''}`);
    case 'phase': return logLine(t, 'info', `phase: ${ev.label || ev.phase}`);
    case 'detail.start': return logLine(t, 'info', `detail pass after step ${ev.step}: ${ev.steps} steps`
      + ((ev.candidates || []).length ? `, flush candidates: ${ev.candidates.join(', ')}` : ''));
    case 'blender': return logLine(t, 'info', `Blender ${ev.blender} (python ${ev.python})`);
    case 'reference': return logLine(t, 'info', `reference ${ev.size?.join('x')} px, subject mask: ${ev.mask || 'none'}`);
    case 'llm.start': return logLine(t, 'info', `model turn ${ev.turn} (${ev.purpose}): about ${fmtInt(ev.context_tokens)} tokens of context, ${ev.images} images`);
    case 'llm.message': {
      const u = ev.usage || {};
      return logLine(t, 'info', `model turn ${ev.turn} done in ${fmtNum(ev.seconds, 1)} s: prompt ${fmtInt(u.prompt_tokens || 0)}`
        + ` (${fmtInt(u.cached_tokens || 0)} cached), completion ${fmtInt(u.completion_tokens || 0)}, finish=${ev.finish_reason}`);
    }
    case 'llm.error': return logLine(t, 'error', `model: ${ev.message}`);
    case 'step.result': return logLine(t, ev.ok ? 'info' : 'warn', ev.ok ? `step ${ev.step} ok (${fmtSeconds(ev.seconds)})` : `step ${ev.step} failed: ${ev.error?.type}: ${ev.error?.message}`);
    case 'step.rejected': return logLine(t, 'warn', `code guard: ${(ev.violations || []).join('; ')}`);
    case 'scene': return logLine(t, 'info', `${ev.label}: ${ev.summary?.objects || 0} objects, ${fmtInt(ev.summary?.tris || 0)} triangles`);
    case 'final': return logLine(t, 'info', `final files: ${Object.values(ev.files || {}).join(', ')}`);
    case 'error': return logLine(t, 'error', ev.message || 'error');
    default: return null;
  }
}
