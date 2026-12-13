// The Activity tab: a readable transcript of what the model and the harness do.

import { $, h, clear, codeBlock, renderReply, fmtInt, fmtNum, fmtSeconds, swatch } from './dom.js';
import { fileUrl } from './api.js';
import { state } from './state.js';

const PURPOSE = { blueprint: 'planning the blueprint', build: 'modeling' };
let onImage = () => {};
let onSceneClick = () => {};

const feedEl = () => $('#feed');

// The transcript stays pinned to its end until the reader scrolls up, and is pinned again
// when they scroll back down. Content that grows later (images) must not unpin it.
let follow = true;
let lastTop = 0;

export function configureFeed(handlers) {
  onImage = handlers.onImage || onImage;
  onSceneClick = handlers.onSceneClick || onSceneClick;
  const box = $('#tab-activity');
  box.addEventListener('scroll', () => {
    if (box.hidden || !box.clientHeight) return;
    const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
    if (gap < 48) follow = true;
    else if (box.scrollTop < lastTop - 2) follow = false;
    lastTop = box.scrollTop;
  }, { passive: true });
  new ResizeObserver(() => syncScroll()).observe(feedEl());
}

function nearBottom() {
  return follow;
}

function add(el, stick) {
  feedEl().append(el);
  if (stick) syncScroll();
  return el;
}

/** Scroll to the end if the reader is following the transcript. */
export function syncScroll() {
  const box = $('#tab-activity');
  if (!follow || box.hidden) return;
  box.scrollTop = box.scrollHeight;
  lastTop = box.scrollTop;
}

export function scrollToEnd() {
  follow = true;
  syncScroll();
}

export function resetFeed() {
  clear(feedEl());
  follow = true;
  lastTop = 0;
}

export function feedPlaceholder(text) {
  clear(feedEl()).append(h('div', { class: 'placeholder' }, text));
}

function entry(cls, who, sub, right) {
  const head = h('div', { class: 'entry-head' }, h('span', { class: 'who' }, who), sub ? h('span', null, sub) : null,
    right ? h('span', { class: 'right' }, right) : null);
  return h('div', { class: `entry ${cls}` }, head);
}

function image(rel, seq, cls = 'sheet-thumb', alt = 'rendered views') {
  const url = fileUrl(state.jobId, rel, seq);
  return h('img', { class: cls, src: url, loading: 'lazy', alt, title: alt, onclick: () => onImage(url) });
}

function issueRow(issue) {
  const level = issue.level === 'info' ? 'info' : 'warn';
  return h('div', { class: `issue ${level}` }, h('span', { class: 'mark' }, level === 'info' ? 'i' : '!'), h('span', null, issue.text));
}

// ---------------------------------------------------------------- model replies

function streamEntry(turn, purpose) {
  const think = h('div', { class: 'think-body' });
  const summary = h('summary', null, 'Thinking ...');
  const details = h('details', { class: 'think', open: true, hidden: true }, summary, think);
  const body = h('div', { class: 'prose' });
  const el = entry('model streaming', 'Model', PURPOSE[purpose] || purpose || '', `turn ${turn}`);
  el.append(details, body);
  return { turn, el, details, summary, think, body, right: el.querySelector('.right'), chars: 0 };
}

export function streamStart(ev, stick) {
  state.stream = streamEntry(ev.turn, ev.purpose);
  add(state.stream.el, stick);
}

export function streamDelta(ev) {
  if (!state.stream || state.stream.turn !== ev.turn) {
    state.stream = streamEntry(ev.turn, '');
    add(state.stream.el, nearBottom());
  }
  const s = state.stream;
  const stick = nearBottom();
  if (ev.kind === 'reasoning') {
    s.details.hidden = false;
    const pinned = s.think.scrollHeight - s.think.scrollTop - s.think.clientHeight < 60;
    s.think.append(ev.text);
    s.chars += ev.text.length;
    if (pinned) s.think.scrollTop = s.think.scrollHeight;
  } else {
    if (s.details.open && s.chars) s.details.open = false;
    s.body.append(ev.text);
  }
  if (stick) syncScroll();
}

// The reply that is being streamed broke off and is asked for again: what arrived of it is void.
export function streamReset(turn) {
  const s = state.stream;
  if (!s || (turn && s.turn !== turn)) return;
  clear(s.think);
  clear(s.body);
  s.chars = 0;
  s.details.hidden = true;
  s.details.open = true;
}

export function streamRestore(partial) {
  if (!partial) return;
  state.stream = streamEntry(partial.turn, '');
  add(state.stream.el, true);
  if (partial.reasoning) streamDelta({ turn: partial.turn, kind: 'reasoning', text: partial.reasoning });
  if (partial.content) streamDelta({ turn: partial.turn, kind: 'content', text: partial.content });
}

export function streamEnd(ev, stick) {
  let s = state.stream && state.stream.turn === ev.turn ? state.stream : null;
  if (!s) {
    s = streamEntry(ev.turn, ev.purpose);
    add(s.el, false);
  }
  state.stream = null;
  s.el.classList.remove('streaming');
  clear(s.think);
  if (ev.reasoning) {
    s.details.hidden = false;
    s.think.textContent = ev.reasoning;
    s.summary.textContent = `Thinking (${fmtInt(ev.reasoning.length)} characters)`;
  } else {
    s.details.hidden = true;
  }
  s.details.open = false;
  clear(s.body);
  s.body.className = '';
  const text = ev.content || '';
  if (text.trim()) s.body.append(renderReply(text));
  else s.body.append(h('div', { class: 'prose muted' }, ev.reasoning ? '(the reply contained only reasoning)' : '(empty reply)'));
  const usage = ev.usage || {};
  const bits = [];
  if (Number.isFinite(ev.seconds)) bits.push(`${fmtNum(ev.seconds, 1)} s`);
  if (usage.completion_tokens) bits.push(`${fmtInt(usage.completion_tokens)} tok`);
  if (ev.tokens_per_second) bits.push(`${fmtNum(ev.tokens_per_second, 0)} tok/s`);
  if (ev.truncated || ev.finish_reason === 'length') bits.push('cut off');
  s.right.textContent = bits.join(' · ');
  s.right.title = `prompt ${fmtInt(usage.prompt_tokens || 0)} tokens` + (usage.cached_tokens ? `, ${fmtInt(usage.cached_tokens)} cached` : '');
  if (stick) syncScroll();
}

export function streamFail(ev, stick) {
  const s = state.stream;
  state.stream = null;
  if (s) s.el.classList.remove('streaming');
  const el = entry('error', 'Model server error', ev.kind || '');
  el.append(h('div', { class: 'prose' }, ev.message || ''));
  add(el, stick);
}

// ---------------------------------------------------------------- everything else

const HARNESS_LABEL = {
  pinned: 'task and reference images', feedback: 'measurements and rendered views', error: 'error report',
  nudge: 'instruction', note: 'note',
};

const MAP_NAMES = { basecolor: 'base colour', normal: 'normal', orm: 'occlusion/roughness/metallic' };

export function feedEvent(ev, replay) {
  const stick = !replay && nearBottom();
  switch (ev.type) {
    case 'job.created': {
      const el = entry('user', 'You', `${ev.style_label || ev.style} style`);
      el.append(h('div', { class: 'prose' }, ev.notes ? `Reference image "${ev.source}" - ${ev.notes}` : `Reference image "${ev.source}"`));
      return add(el, stick);
    }
    case 'phase':
      return add(h('div', { class: 'phase' }, ev.label || ev.phase), stick);
    case 'llm.start':
      return streamStart(ev, stick);
    case 'llm.message':
      return streamEnd(ev, stick);
    case 'llm.error':
      return streamFail(ev, stick);
    case 'harness.message': {
      const el = entry('harness', 'Harness', `to model: ${HARNESS_LABEL[ev.kind] || ev.kind || 'message'}`);
      const body = h('pre', { class: 'code wrap' }, ev.text || '');
      const fold = h('details', { class: 'fold' }, h('summary', null, `show what the model was told (${fmtInt((ev.text || '').length)} characters`
        + ((ev.images || []).length ? `, ${ev.images.length} image${ev.images.length > 1 ? 's' : ''}` : '') + ')'), body);
      el.append(fold);
      return add(el, stick);
    }
    case 'steps.planned': {
      const el = entry('harness', 'Step plan', ev.own ? 'chosen by the model' : 'the default - the model named no number');
      el.append(h('div', { class: 'kv' },
        h('span', { class: 'pill' }, h('b', null, `${ev.steps}`), ' steps planned'),
        ev.own && ev.asked > ev.steps ? h('span', { class: 'pill warn' }, `it asked for ${ev.asked}`) : null,
        ev.limit
          ? h('span', { class: 'pill' }, 'it can go on up to step ', h('b', null, `${ev.limit}`))
          : h('span', { class: 'pill' }, 'no step limit: it goes on until it is done')));
      return add(el, stick);
    }
    case 'steps.extended': {
      const text = ev.asked > 0
        ? `The model asked for ${ev.asked} more step${ev.asked === 1 ? '' : 's'}${ev.by < ev.asked ? ` and got ${ev.by}` : ''}`
        : 'The model kept working past its plan';
      return add(h('div', { class: 'phase note' }, `${text} - now ${ev.total} steps${ev.limit && ev.total >= ev.limit ? ' (the limit of this job)' : ''}`), stick);
    }
    case 'detail.start': {
      const el = entry('harness', 'Detail pass', ev.forced ? 'the steps of the main build are used up' : 'the main forms are done');
      el.append(h('div', { class: 'kv' },
        h('span', { class: 'pill' }, h('b', null, `${ev.steps}`), ' steps'),
        (ev.candidates || []).length
          ? h('span', { class: 'pill warn' }, h('b', null, `${ev.candidates.length}`), ` part${ev.candidates.length > 1 ? 's' : ''} that may need to be flush: ${ev.candidates.slice(0, 6).join(', ')}`)
          : null));
      el.append(h('div', { class: 'prose muted' }, 'The model now compares close-ups with the reference, makes colour markings flush with the surface, blends joins and adds the small details.'));
      if (ev.closeups) el.append(image(ev.closeups, ev.seq, 'sheet-thumb closeups', 'close-ups: reference and model side by side'));
      return add(el, stick);
    }
    case 'blueprint': {
      const bp = ev.blueprint || {};
      const el = entry('ok', `Spatial blueprint ${ev.round || ''}`.trim(), bp.subject || '');
      const dims = (bp.dimensions || []).map((d) => fmtNum(d, 3)).join(' x ');
      el.append(h('div', { class: 'kv' },
        h('span', { class: 'pill' }, h('b', null, `${(bp.parts || []).filter((p) => p.shape !== 'patch').length}`), ' parts'),
        (bp.parts || []).some((p) => p.shape === 'patch')
          ? h('span', { class: 'pill' }, h('b', null, `${bp.parts.filter((p) => p.shape === 'patch').length}`), ' flush colour patches') : null,
        h('span', { class: 'pill' }, h('b', null, dims), ' m'),
        h('span', { class: 'pill' }, 'camera ', h('b', null, `az ${fmtNum(bp.view?.azimuth, 0)}° el ${fmtNum(bp.view?.elevation, 0)}°`)),
        h('span', { class: 'pill' }, 'symmetry ', h('b', null, bp.symmetry === 'x' ? 'left/right' : 'none'))));
      if (bp.summary) el.append(h('div', { class: 'prose muted' }, bp.summary));
      for (const note of ev.notes || []) el.append(issueRow({ level: 'info', text: note }));
      return add(el, stick);
    }
    case 'step.result': {
      if (ev.ok) {
        const el = entry('ok', `Step ${ev.step} ran`, '', fmtSeconds(ev.seconds));
        const made = (ev.created || []).length ? `created ${ev.created.join(', ')}` : 'no new objects';
        const gone = (ev.removed || []).length ? ` · removed ${ev.removed.join(', ')}` : '';
        el.append(h('div', { class: 'prose muted' }, made + gone));
        if ((ev.stdout || '').trim()) {
          el.append(h('details', { class: 'fold' }, h('summary', null, 'output'), h('pre', { class: 'code wrap' }, ev.stdout.trim())));
        }
        for (const n of ev.notes || []) el.append(issueRow({ level: 'info', text: n }));
        return add(el, stick);
      }
      const err = ev.error || {};
      const el = entry('fail', `Step ${ev.step} failed`, 'scene rolled back', err.type || '');
      el.append(h('div', { class: 'prose' }, (err.line ? `line ${err.line}: ` : '') + (err.message || '')));
      if (err.source) el.append(h('pre', { class: 'code' }, err.source));
      if (err.traceback) el.append(h('details', { class: 'fold' }, h('summary', null, 'traceback'), h('pre', { class: 'code wrap' }, err.traceback)));
      return add(el, stick);
    }
    case 'texture.start':
      return add(h('div', { class: 'phase note' },
        `${ev.again ? 'Making texture' : 'Generating texture'} "${ev.name}"${ev.again ? ' anew' : ''} with Codex's image skill ...`), stick);
    case 'texture.ready': {
      const el = entry('ok', `Texture ${ev.name}`, ev.again ? 'made anew by the image generator' : 'made by the image generator',
        fmtSeconds(ev.seconds));
      if (ev.description) el.append(h('div', { class: 'prose muted' }, ev.description));
      el.append(h('div', { class: 'kv' },
        ev.mean ? h('span', { class: 'pill' }, swatch(ev.mean), ` average ${ev.mean}`) : null,
        ev.size ? h('span', { class: 'pill', title: 'The size of one repeat of the texture' },
          h('b', null, (ev.shape && ev.shape[0] !== ev.shape[1]) ? `${ev.shape[0]} x ${ev.shape[1]}` : `${ev.size}`), ' px') : null,
        ev.mended ? h('span', { class: 'pill', title: 'Its edges did not continue each other. A regular pattern was cut after whole repeats, another surface had its two sides blended - so that it repeats without a seam.' }, 'edges mended to repeat') : null,
        ev.limit ? h('span', { class: 'pill' }, h('b', null, `${ev.made}`), ` of ${ev.limit} in this run`) : null));
      const full = fileUrl(state.jobId, ev.file || ev.view, ev.seq);
      el.append(h('img', { class: 'sheet-thumb texture', src: fileUrl(state.jobId, ev.view || ev.file, ev.seq), loading: 'lazy',
        alt: `texture ${ev.name}`, title: `texture ${ev.name}`, onclick: () => onImage(full) }));
      return add(el, stick);
    }
    case 'texture.failed': {
      const el = entry('fail', `Texture ${ev.name}`, 'could not be made', fmtSeconds(ev.seconds));
      if (ev.description) el.append(h('div', { class: 'prose muted' }, ev.description));
      el.append(h('div', { class: 'prose' }, ev.message || ''));
      el.append(h('div', { class: 'prose muted' }, 'What was to wear it is plain grey for now; the model has been told.'));
      return add(el, stick);
    }
    case 'step.rejected': {
      const el = entry('fail', 'Step rejected by the code guard', 'nothing was run');
      for (const v of ev.violations || []) el.append(issueRow({ level: 'warn', text: v }));
      el.append(h('details', { class: 'fold' }, h('summary', null, 'rejected code'), codeBlock(ev.code || '')));
      return add(el, stick);
    }
    case 'scene': {
      const s = ev.summary || {};
      const el = entry(ev.kind === 'blockout' ? 'harness' : 'ok', ev.label || 'Scene',
        ev.kind === 'blockout' ? 'the blueprint as plain solids' : (ev.detail ? 'detail pass: measured, rendered and compared close up' : 'measured and rendered'));
      const warns = (ev.issues || []).filter((i) => i.level !== 'info');
      el.append(h('div', { class: 'kv' },
        h('span', { class: 'pill' }, h('b', null, fmtInt(s.objects || 0)), ' objects'),
        h('span', { class: 'pill' }, h('b', null, fmtInt(s.tris || 0)), ' triangles'),
        ev.metrics ? h('span', { class: 'pill' }, 'silhouette ', h('b', null, `${Math.round(ev.metrics.iou * 100)}%`)) : null,
        h('span', { class: `pill ${warns.length ? 'warn' : 'good'}` }, warns.length ? `${warns.length} issue${warns.length > 1 ? 's' : ''}` : 'no issues')));
      for (const i of warns.slice(0, 6)) el.append(issueRow(i));
      for (const p of ev.problems || []) el.append(issueRow({ level: 'warn', text: p }));
      if (ev.sheet) el.append(image(ev.sheet, ev.seq));
      if (ev.closeups) el.append(image(ev.closeups, ev.seq, 'sheet-thumb closeups', 'close-ups: reference and model side by side'));
      el.addEventListener('dblclick', () => onSceneClick(ev));
      return add(el, stick);
    }
    case 'user.note':
    case 'user.request': {
      const el = entry('user', 'You', ev.type === 'user.note' ? 'note for the model (delivered with the next feedback)' : 'change request');
      el.append(h('div', { class: 'prose' }, ev.text || ''));
      return add(el, stick);
    }
    case 'final': {
      const el = entry('final', 'Model ready', `${ev.steps} steps`, ev.reason || '');
      const s = ev.summary || {};
      el.append(h('div', { class: 'kv' },
        h('span', { class: 'pill' }, h('b', null, fmtInt(s.objects || 0)), ' objects'),
        h('span', { class: 'pill' }, h('b', null, fmtInt(s.tris || 0)), ' triangles'),
        h('span', { class: 'pill' }, 'model time ', h('b', null, `${fmtNum((ev.stats || {}).llm_seconds || 0, 0)} s`)),
        h('span', { class: 'pill' }, h('b', null, fmtInt((ev.stats || {}).completion_tokens || 0)), ' tokens written'),
        (ev.stats || {}).textures
          ? h('span', { class: 'pill', title: `Images from Codex's image skill, made in ${fmtNum(ev.stats.texture_seconds || 0, 0)} s` },
            h('b', null, `${ev.stats.textures}`), ` generated texture${ev.stats.textures === 1 ? '' : 's'}`) : null));
      const maps = ev.textures;
      if (maps || ev.mesh_detail > 1) {
        el.append(h('div', { class: 'kv' },
          ev.mesh_detail > 1 ? h('span', { class: 'pill' }, 'mesh detail ', h('b', null, `${fmtNum(ev.mesh_detail, ev.mesh_detail % 1 ? 1 : 0)}x`)) : null,
          maps ? h('span', { class: 'pill good' }, h('b', null, `${Math.round(maps.size / 1024)}K`), ` textures: ${(maps.maps || []).map((m) => MAP_NAMES[m] || m).join(', ')}`) : null,
          maps && maps.asked > maps.size ? h('span', { class: 'pill warn', title: 'The larger bake failed - most often for lack of memory. See the log.' }, `${Math.round(maps.asked / 1024)}K could not be baked`) : null,
          maps && (maps.finishes || []).length ? h('span', { class: 'pill' }, `made of: ${maps.finishes.join(', ')}`) : null,
          maps && maps.seconds ? h('span', { class: 'pill' }, 'baked in ', h('b', null, `${fmtNum(maps.seconds, 0)} s`)) : null));
      }
      if (ev.files?.render) el.append(image(ev.files.render, ev.seq));
      return add(el, stick);
    }
    case 'error': {
      const el = entry('error', 'Problem', '');
      el.append(h('div', { class: 'prose' }, ev.message || 'unknown error'));
      if (ev.detail) el.append(h('details', { class: 'fold' }, h('summary', null, 'details'), h('pre', { class: 'code wrap' }, ev.detail)));
      return add(el, stick);
    }
    case 'job.status': {
      if (ev.status === 'queued') {
        return add(h('div', { class: 'phase' }, ev.position > 1 ? `Queued (position ${ev.position})` : 'Queued'), stick);
      }
      if (ev.status === 'running' && ev.run === 'followup') return add(h('div', { class: 'phase' }, 'Continuing'), stick);
      return null;
    }
    default:
      return null;
  }
}

export { swatch };
