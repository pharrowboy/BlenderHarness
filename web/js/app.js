// Headless Harness web UI - wiring: jobs, live events, timeline and the 3D viewer.

import { $, $$, h, clear, toast, fmtInt, fmtNum, fmtDuration, fmtAgo } from './dom.js';
import { api, fileUrl, downloadUrl, Live } from './api.js';
import { Viewer } from './viewer.js';
import { state, ui, job, scene, latestScene, isActive, resetJobView } from './state.js';
import { configureFeed, feedEvent, feedPlaceholder, resetFeed, scrollToEnd, syncScroll, streamDelta, streamReset, streamRestore } from './feed.js';
import { configureTabs, setTab, renderTab, updateIssueCount, logEvent, resetLog } from './tabs.js';
import { initSettings, checkServer, renderBlenderChip, ensureOption, effortChoices } from './settings.js';

const STYLE_ICONS = {
  realistic: 'M16 5c5 0 9 3 9 7 0 6-5 6-5 11H12c0-5-5-5-5-11 0-4 4-7 9-7zM12 26h8',
  cartoon: 'M16 6a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 14v2M20 14v2M11.5 19.5c2.5 3 6.5 3 9 0',
  lowpoly: 'M16 4 27 12 23 26H9L5 12zM16 4 9 26M16 4l7 22M5 12h22',
  stylized: 'M9 26c0-9 2-17 7-21 5 4 7 12 7 21zM12 17h8M11 22h10',
};

// ---------------------------------------------------------------- lightbox

function openLightbox(url) {
  $('#lightbox-img').src = url;
  $('#lightbox').showModal();
}

// ---------------------------------------------------------------- status pill

let statusTimer = null;
const WAITING_FOR_MODEL = 'The model is not ready - waiting for it';

function setActivity(text, mode = 'busy') {
  state.activity = text ? { text, mode, since: Date.now() } : null;
  paintStatus();
}

function paintStatus() {
  const box = $('#viewer-status');
  const meta = job();
  if (!meta) {
    box.hidden = true;
    return;
  }
  const spinner = $('#status-spinner');
  let text = '';
  let mode = 'idle';
  if (isActive(meta)) {
    mode = 'busy';
    if (meta.status === 'queued') text = 'Waiting in the queue';
    else if (state.activity) {
      const secs = Math.floor((Date.now() - state.activity.since) / 1000);
      text = state.activity.text + (secs >= 3 ? `  ·  ${fmtDuration(secs)}` : '');
    } else text = meta.phase || 'Working';
    if (meta.max_steps && meta.status === 'running') text += `  ·  step ${meta.step || 0}/${meta.max_steps}`;
  } else if (meta.status === 'done') {
    const took = meta.finished && meta.started ? `  ·  ${fmtDuration(meta.finished - meta.started)}` : '';
    text = `Done  ·  ${meta.step || 0} steps${took}`;
  } else if (meta.status === 'failed') {
    mode = 'fail';
    text = `Failed: ${meta.error || 'see the activity log'}`;
  } else if (meta.status === 'partial') {
    text = `Ended early with a partial model: ${meta.error || ''}`;
  } else if (meta.status === 'stopped') {
    text = meta.step ? `Stopped after ${meta.step} steps` : 'Stopped';
  } else if (meta.status === 'interrupted') {
    mode = 'fail';
    text = 'Interrupted - the harness was closed while this job ran';
  }
  box.hidden = !text;
  spinner.className = `spinner ${mode === 'busy' ? '' : mode}`;
  $('#status-text').textContent = text;
  box.title = text;
}

// ---------------------------------------------------------------- history

function jobTitle(meta) {
  return meta.title || meta.source || 'Untitled';
}

function renderHistory() {
  const box = $('#history');
  const jobs = [...state.jobs.values()].sort((a, b) => (b.created || 0) - (a.created || 0));
  clear(box);
  if (!jobs.length) {
    box.append(h('div', { class: 'history-empty' }, 'Finished models are kept here.'));
    return;
  }
  for (const meta of jobs) {
    const del = h('button', { class: 'job-row-del', type: 'button', title: 'Delete this job and its files' }, '✕');
    del.addEventListener('click', (ev) => {
      ev.stopPropagation();
      if (!del.classList.contains('sure')) {
        del.classList.add('sure');
        del.textContent = 'Delete?';
        setTimeout(() => { del.classList.remove('sure'); del.textContent = '✕'; }, 3000);
        return;
      }
      api(`/api/jobs/${meta.id}`, { method: 'DELETE' }).catch((err) => toast(err.message, 'bad'));
    });
    const sub = [h('span', { class: `badge s-${meta.status}` }, meta.status), h('span', null, meta.style_label || meta.style)];
    if (meta.step) sub.push(h('span', null, `· ${meta.step} steps`));
    const row = h('div', { class: `job-row ${meta.id === state.jobId ? 'on' : ''}`, role: 'button', tabIndex: 0, dataset: { id: meta.id } },
      h('img', { src: fileUrl(meta.id, 'thumb.jpg', Math.round(meta.finished || meta.created || 0)), alt: '', loading: 'lazy' }),
      h('div', { style: { minWidth: 0 } }, h('div', { class: 'job-row-title', title: `${jobTitle(meta)} - ${fmtAgo(meta.created)}` }, jobTitle(meta)),
        h('div', { class: 'job-row-sub' }, sub)),
      del);
    row.addEventListener('click', () => openJob(meta.id));
    row.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') openJob(meta.id); });
    box.append(row);
  }
}

// ---------------------------------------------------------------- job header, composer, downloads

function renderHead() {
  const meta = job();
  const head = $('#job-head');
  const composer = $('#composer');
  if (!meta) {
    head.hidden = true;
    composer.hidden = true;
    $('#downloads').hidden = true;
    paintStatus();
    return;
  }
  head.hidden = false;
  $('#job-title').textContent = jobTitle(meta);
  const bits = [h('span', { class: `badge s-${meta.status}` }, meta.status), h('span', null, meta.style_label || meta.style)];
  if (meta.max_steps) bits.push(h('span', null, `step ${meta.step || 0}/${meta.max_steps}`));
  if (meta.model) bits.push(h('span', null, meta.model));
  if (meta.blender) bits.push(h('span', null, meta.blender));
  clear($('#job-meta')).append(...bits);
  const active = isActive(meta);
  $('#btn-stop').hidden = !active;
  $('#btn-stop').textContent = meta.status === 'queued' ? 'Remove from queue' : 'Stop';
  const canTalk = meta.status === 'running' || (!active && (meta.step || 0) > 0);
  composer.hidden = !canTalk;
  $('#composer-text').placeholder = meta.status === 'running'
    ? 'Steer the model - your note is delivered with the next feedback (e.g. "the legs are too thin")'
    : 'Ask for a change - the model continues from this result (e.g. "make it taller and paint it blue")';
  $('#composer-send').textContent = meta.status === 'running' ? 'Send note' : 'Continue';
  renderDownloads();
  paintStatus();
}

function renderDownloads() {
  const box = $('#downloads');
  const files = state.final?.files;
  if (!files || !state.jobId) {
    box.hidden = true;
    return;
  }
  clear(box);
  box.hidden = false;
  const link = (label, rel, title) => h('a', { class: 'btn small', href: downloadUrl(state.jobId, rel), download: '', title }, label);
  box.append(h('span', { class: 'label' }, 'Download'));
  const maps = state.final?.textures;
  const sizeName = (px) => `${Math.round(px / 1024)}K`;
  if (files.glb) {
    box.append(link('GLB', files.glb, maps
      ? `Binary glTF with ${sizeName(maps.viewer_size || maps.size)} texture maps - works in engines, viewers and the web`
      : 'Binary glTF - works in engines, viewers and the web'));
  }
  if (files.glb_full) {
    const size = (/_(\d+)k\.glb$/.exec(files.glb_full) || [])[1];
    box.append(link(`GLB ${size ? `${size}K` : 'full'}`, files.glb_full, `The same model with the full ${size ? `${size}K ` : ''}texture maps (a large file)`));
  }
  if (files.textures) box.append(link('Textures', files.textures, 'The texture maps on their own (zip): base colour, normal, occlusion/roughness/metallic'));
  if (files.blend) box.append(link('.blend', files.blend, 'Blender file including the render studio'));
  if (files.render) box.append(link('Render', files.render, 'Studio render (PNG)'));
  if (files.script) box.append(link('Script', files.script, 'The Blender Python the model wrote'));
  const select = h('select', { title: 'Convert with Blender' }, h('option', { value: '' }, 'Export as ...'),
    (state.config.export_formats || []).map((f) => h('option', { value: f }, f.toUpperCase())));
  select.addEventListener('change', async () => {
    const fmt = select.value;
    if (!fmt) return;
    select.disabled = true;
    toast(`Exporting ${fmt.toUpperCase()} with Blender ...`);
    try {
      const res = await api(`/api/jobs/${state.jobId}/export`, { method: 'POST', json: { format: fmt } });
      const a = h('a', { href: downloadUrl(state.jobId, res.file), download: '' });
      document.body.append(a);
      a.click();
      a.remove();
    } catch (err) {
      toast(err.message, 'bad');
    } finally {
      select.disabled = false;
      select.value = '';
    }
  });
  box.append(select);
}

// ---------------------------------------------------------------- scenes & timeline

function renderTimeline() {
  const box = $('#timeline');
  clear(box);
  for (const s of state.scenes) {
    const warn = (s.issues || []).some((i) => i.level !== 'info') && s.kind === 'step';
    const tick = h('button', { class: `tick ${s.kind} ${s.detail ? 'detail' : ''} ${s.key === state.selected ? 'on' : ''}`, type: 'button', role: 'tab',
      title: s.detail ? `${s.label} (detail pass)` : s.label,
      onclick: () => selectScene(s.key, true) }, warn ? h('span', { class: 'pip' }) : null, s.short);
    box.append(tick);
  }
  const last = latestScene();
  $('#btn-live').hidden = !(last && state.selected !== last.key && isActive(job()));
  const on = box.querySelector('.tick.on');
  if (on) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

function paintInfo() {
  const s = scene();
  const el = $('#viewer-info');
  if (!s) {
    el.textContent = '';
    return;
  }
  const sum = s.summary || {};
  const size = (sum.size || []).map((v) => fmtNum(v, 2)).join(' × ');
  el.textContent = `${s.label}\n${fmtInt(sum.objects || 0)} objects · ${fmtInt(sum.tris || 0)} triangles${size ? `\n${size} m` : ''}`;
}

async function selectScene(key, byUser = false) {
  const s = scene(key);
  if (!s) return;
  state.selected = key;
  const last = latestScene();
  if (byUser) state.follow = !!last && last.key === key;
  renderTimeline();
  paintInfo();
  updateIssueCount();
  renderTab();
  $('#viewer-empty').hidden = true;
  if (!s.glb) return;
  try {
    await ui.viewer.load(fileUrl(state.jobId, s.glb, s.seq));
  } catch (err) {
    if (state.selected === key) toast(`Could not load the 3D preview: ${err.message || err}`, 'bad');
  }
}

function addScene(s, replay) {
  const at = state.scenes.findIndex((x) => x.key === s.key);
  if (at >= 0) state.scenes.splice(at, 1);
  state.scenes.push(s);
  if (replay) return;
  if (state.follow || !state.selected) selectScene(s.key);
  else renderTimeline();
}

function sceneFromEvent(ev) {
  if (ev.type === 'final') {
    const prev = [...state.scenes].reverse().find((x) => x.kind === 'step');
    return { ...(prev || {}), key: 'final', kind: 'final', detail: false, short: 'Final', label: 'Final model', glb: ev.files?.glb, render: ev.files?.render,
      sheet: prev?.sheet, closeups: prev?.closeups, seq: ev.seq, summary: ev.summary || prev?.summary || {} };
  }
  const blockouts = state.scenes.filter((x) => x.kind === 'blockout').length;
  const key = ev.kind === 'blockout' ? `b${blockouts + 1}` : `s${ev.step}`;
  return { key, kind: ev.kind, step: ev.step, short: ev.kind === 'blockout' ? `Blockout ${blockouts + 1}` : String(ev.step), label: ev.label,
    glb: ev.glb, sheet: ev.sheet, closeups: ev.closeups, detail: !!ev.detail, report: ev.report, issues: ev.issues || [],
    summary: ev.summary || {}, silhouette: ev.silhouette,
    metrics: ev.metrics, objects: ev.objects || [], problems: ev.problems || [], seq: ev.seq, blueprint: ev.kind === 'blockout' ? state.blueprint : null };
}

// ---------------------------------------------------------------- applying events

function applyEvent(ev, replay) {
  logEvent(ev);
  // the wait for the model is over as soon as the job reports anything but another warning
  if (state.activity?.text === WAITING_FOR_MODEL && !(ev.type === 'log' && ev.level === 'warn')) {
    setActivity(job()?.phase || 'Working');
    checkServer(true, true);
  }
  switch (ev.type) {
    case 'reference': {
      state.reference = ev;
      const img = $('#ref-image');
      img.src = fileUrl(state.jobId, ev.image, 1);
      $('#ref-float').hidden = false;
      $('#ref-toggle').classList.remove('on');
      break;
    }
    case 'phase':
      setActivity(ev.label);
      break;
    case 'llm.start':
      setActivity(ev.purpose === 'blueprint' ? 'The model is planning in 3D' : 'The model is thinking');
      break;
    case 'llm.message':
      setActivity('Reading the reply');
      break;
    case 'blueprint':
      state.blueprint = ev.blueprint;
      break;
    case 'step.start':
      state.codes.set(ev.step, ev.code);
      setActivity(`Running step ${ev.step} in Blender`);
      break;
    case 'step.result':
      setActivity(ev.ok ? `Measuring and rendering step ${ev.step}` : `Step ${ev.step} failed - asking the model to fix it`);
      break;
    case 'texture.start':
      setActivity(`Generating texture "${ev.name}" (about half a minute)`);
      break;
    case 'texture.ready':
    case 'texture.failed':
      setActivity(job()?.phase || 'Working');
      break;
    case 'scene':
      addScene(sceneFromEvent(ev), replay);
      break;
    case 'final':
      state.final = ev;
      addScene(sceneFromEvent(ev), replay);
      renderDownloads();
      break;
    case 'job.status':
      if (ev.status === 'running') {
        state.final = null;
        state.follow = true;
        renderDownloads();
      }
      if (!['running', 'queued'].includes(ev.status)) setActivity(null);
      break;
    default:
      break;
  }
  feedEvent(ev, replay);
}

function onLiveMessage(msg) {
  if (msg.op === 'replay') {
    if (msg.job !== state.jobId) return;
    if (msg.missing) {
      toast('That job no longer exists.', 'bad');
      closeJob();
      return;
    }
    const first = state.awaitingReplay;
    state.awaitingReplay = false;
    if (first) resetFeed();
    for (const ev of msg.events) {
      if (ev.seq <= state.lastSeq) continue;
      state.lastSeq = ev.seq;
      applyEvent(ev, true);
    }
    ui.live.progress(state.lastSeq);
    if (msg.partial && !state.stream) streamRestore(msg.partial);
    if (first && !msg.events.length) feedPlaceholder('Waiting for the job to start ...');
    const last = latestScene();
    if (last && (first || state.follow)) selectScene(last.key);
    else renderTimeline();
    renderHead();
    if (first) scrollToEnd();
    return;
  }
  if (msg.type === 'jobs.changed') {
    state.jobs.set(msg.meta.id, msg.meta);
    renderHistory();
    if (msg.meta.id === state.jobId) renderHead();
    return;
  }
  if (msg.type === 'jobs.removed') {
    state.jobs.delete(msg.id);
    if (msg.id === state.jobId) closeJob();
    renderHistory();
    return;
  }
  if (msg.job !== state.jobId || state.awaitingReplay) return;
  if (msg.type === 'llm.wait') {              // the model is away: the server is down or loading, Codex tries again
    if (msg.discard) streamReset(msg.turn);
    if (state.activity?.text !== WAITING_FOR_MODEL) setActivity(WAITING_FOR_MODEL);
    checkServer(true);
    return;
  }
  if (msg.type === 'llm.delta') {
    if (state.activity?.text === WAITING_FOR_MODEL) {
      setActivity('The model is thinking');
      checkServer(true, true);
    }
    streamDelta(msg);
    return;
  }
  if (!Number.isInteger(msg.seq) || msg.seq <= state.lastSeq) return;
  state.lastSeq = msg.seq;
  ui.live.progress(msg.seq);
  applyEvent(msg, false);
}

// ---------------------------------------------------------------- opening / closing jobs

function closeJob() {
  state.jobId = null;
  resetJobView();
  ui.live.watch(null);
  ui.viewer.clear();
  resetFeed();
  resetLog();
  feedPlaceholder('Open a job from the history, or start a new one.');
  $('#viewer-empty').hidden = false;
  $('#ref-float').hidden = true;
  clear($('#timeline'));
  $('#btn-live').hidden = true;
  paintInfo();
  renderHead();
  renderHistory();
  updateIssueCount();
  renderTab();
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
}

function openJob(id) {
  if (!state.jobs.has(id)) return;
  if (id === state.jobId && !state.awaitingReplay) return;
  state.jobId = id;
  resetJobView();
  state.awaitingReplay = true;
  ui.viewer.clear();
  resetFeed();
  resetLog();
  feedPlaceholder('Loading ...');
  clear($('#timeline'));
  $('#viewer-empty').hidden = false;
  $('#ref-float').hidden = true;
  paintInfo();
  renderHead();
  renderHistory();
  updateIssueCount();
  renderTab();
  history.replaceState(null, '', `#${id}`);
  ui.live.watch(id, 0);
}

// ---------------------------------------------------------------- new job form

function setImage(file) {
  if (!file || !file.type.startsWith('image/')) {
    toast('Please choose an image file (PNG, JPEG, WebP ...).', 'bad');
    return;
  }
  const limit = (state.config?.max_upload_mb || 30) * 1024 * 1024;
  if (file.size > limit) {
    toast(`That image is larger than ${state.config.max_upload_mb} MB.`, 'bad');
    return;
  }
  state.newJob.file = file;
  const img = $('#drop-preview');
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  img.hidden = false;
  $('#dropzone').classList.add('has-image');
  clear($('#drop-hint')).append(h('div', { class: 'muted' }, `${file.name} · click or drop to replace`));
  $('#btn-generate').disabled = false;
  $('#job-error').hidden = true;
}

function renderStyles() {
  const grid = $('#style-grid');
  clear(grid);
  const tag = h('div', { class: 'style-tag' });
  for (const s of state.config.styles) {
    const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    icon.setAttribute('viewBox', '0 0 32 32');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', STYLE_ICONS[s.key] || STYLE_ICONS.stylized);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', 'currentColor');
    path.setAttribute('stroke-width', '1.8');
    path.setAttribute('stroke-linejoin', 'round');
    path.setAttribute('stroke-linecap', 'round');
    icon.append(path);
    const card = h('button', { class: 'style-card', type: 'button', role: 'radio', dataset: { style: s.key }, title: s.tagline },
      icon, h('span', { class: 'style-name' }, s.label));
    card.addEventListener('click', () => {
      state.newJob.style = s.key;
      for (const c of $$('.style-card', grid)) {
        c.classList.toggle('on', c === card);
        c.setAttribute('aria-checked', c === card ? 'true' : 'false');
      }
      tag.textContent = s.tagline;
      localStorage.setItem('hh.style', s.key);
    });
    grid.append(card);
  }
  grid.append(tag);
  const saved = localStorage.getItem('hh.style');
  const initial = state.config.styles.some((s) => s.key === saved) ? saved : state.config.default_style;
  grid.querySelector(`[data-style="${initial}"]`)?.click();
}

// The step limit only means something while the model may extend its steps.
function syncStepOptions() {
  const auto = $('#opt-auto-steps').checked;
  $('#opt-step-limit').disabled = !auto;
  $('#opt-step-limit').closest('label').classList.toggle('off', !auto);
}

// The reasoning efforts on offer depend on the provider and, with Codex, on the model: known once it answered.
function fillEfforts() {
  clear($('#job-efforts')).append(...effortChoices().map((value) => h('option', { value })));
}

function fillJobOptions() {
  const s = state.config.settings;
  const codex = s.provider === 'codex';
  $('#opt-max-steps').value = s.max_steps;
  $('#opt-step-limit').value = s.step_limit > 0 ? s.step_limit : '';      // empty = no limit
  $('#opt-auto-steps').checked = !!s.auto_steps;
  ensureOption($('#opt-mesh-detail'), s.mesh_detail);
  ensureOption($('#opt-texture-size'), s.texture_size);
  syncStepOptions();
  $('#opt-reasoning').value = (codex ? s.codex_effort : s.reasoning_effort) || '';
  $('#opt-reasoning').placeholder = codex ? 'as Codex is set' : 'server default';
  fillEfforts();
  $('#opt-blueprint').checked = !!s.blueprint;
  $('#opt-final-check').checked = !!s.final_check;
  $('#opt-detail-pass').checked = !!s.detail_pass;
  $('#opt-image-textures').checked = !!s.image_textures && s.max_textures > 0;
}

async function generate() {
  const errBox = $('#job-error');
  errBox.hidden = true;
  if (!state.newJob.file) return;
  const btn = $('#btn-generate');
  btn.disabled = true;
  const form = new FormData();
  form.append('image', state.newJob.file, state.newJob.file.name);
  form.append('style', state.newJob.style || state.config.default_style);
  form.append('notes', $('#job-notes').value);
  const effort = state.config.settings.provider === 'codex' ? 'codex_effort' : 'reasoning_effort';
  form.append('options', JSON.stringify({
    max_steps: Number($('#opt-max-steps').value) || undefined,
    step_limit: Math.max(0, Number($('#opt-step-limit').value) || 0),       // empty = 0 = no limit
    auto_steps: $('#opt-auto-steps').checked,
    mesh_detail: Number($('#opt-mesh-detail').value) || undefined,
    texture_size: Number($('#opt-texture-size').value),
    [effort]: $('#opt-reasoning').value.trim(),
    blueprint: $('#opt-blueprint').checked,
    final_check: $('#opt-final-check').checked,
    detail_pass: $('#opt-detail-pass').checked,
    image_textures: $('#opt-image-textures').checked,
    // ticked here while the settings allow none: the usual number
    ...($('#opt-image-textures').checked && !(state.config.settings.max_textures > 0) ? { max_textures: 8 } : {}),
  }));
  try {
    const res = await api('/api/jobs', { method: 'POST', form });
    // The live channel may already have delivered a newer state of this job (it can start at once).
    const known = state.jobs.get(res.job.id);
    if (!known || (known.updated || 0) <= (res.job.updated || 0)) state.jobs.set(res.job.id, res.job);
    renderHistory();
    setTab('activity');
    openJob(res.job.id);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.hidden = false;
  } finally {
    btn.disabled = !state.newJob.file;
  }
}

function initNewJob() {
  const zone = $('#dropzone');
  const input = $('#file-input');
  $('#opt-auto-steps').addEventListener('change', syncStepOptions);
  input.addEventListener('change', () => { if (input.files[0]) setImage(input.files[0]); input.value = ''; });
  zone.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); input.click(); } });
  const over = (ev) => { ev.preventDefault(); zone.classList.add('over'); };
  const leave = () => zone.classList.remove('over');
  for (const target of [zone, $('#viewer')]) {
    target.addEventListener('dragover', over);
    target.addEventListener('dragleave', leave);
    target.addEventListener('drop', (ev) => {
      ev.preventDefault();
      leave();
      const file = [...(ev.dataTransfer?.files || [])].find((f) => f.type.startsWith('image/'));
      if (file) setImage(file);
    });
  }
  window.addEventListener('dragover', (ev) => ev.preventDefault());
  window.addEventListener('drop', (ev) => ev.preventDefault());
  document.addEventListener('paste', (ev) => {
    const file = [...(ev.clipboardData?.files || [])].find((f) => f.type.startsWith('image/'));
    if (file) setImage(file);
  });
  $('#btn-generate').addEventListener('click', generate);
}

// ---------------------------------------------------------------- viewer tools & misc

function initViewerTools() {
  const viewerEl = $('#viewer');
  const toggle = (name, button) => {
    const on = !ui.viewer.opts[name];
    ui.viewer.set(name, on);
    button.classList.toggle('on', on);
    if (name === 'light') viewerEl.classList.toggle('light', on);
  };
  for (const button of $$('#viewer-tools button')) {
    const tool = button.dataset.tool;
    button.addEventListener('click', () => {
      if (tool === 'fit') {
        ui.viewer.userMoved = false;
        ui.viewer.fit(true);
      } else if (tool === 'matched') {
        const view = state.blueprint?.view || { azimuth: 25, elevation: 12 };
        ui.viewer.setView(view.azimuth, view.elevation);
      } else toggle(tool, button);
    });
  }
  document.addEventListener('keydown', (ev) => {
    if (ev.target.closest('input, textarea, select, dialog') || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const map = { f: 'fit', w: 'wire', g: 'grid' };
    const tool = map[ev.key.toLowerCase()];
    if (tool) $(`#viewer-tools button[data-tool=${tool}]`).click();
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
      const i = state.scenes.findIndex((s) => s.key === state.selected);
      const next = state.scenes[i + (ev.key === 'ArrowRight' ? 1 : -1)];
      if (next) selectScene(next.key, true);
    }
  });
  $('#ref-image').addEventListener('click', () => openLightbox($('#ref-image').src));
  $('#ref-toggle').addEventListener('click', () => {
    if (!state.reference) return;
    const on = $('#ref-toggle').classList.toggle('on');
    $('#ref-image').src = fileUrl(state.jobId, on ? state.reference.grid : state.reference.image, 1);
  });
  $('#lightbox').addEventListener('click', () => $('#lightbox').close());
  $('#btn-live').addEventListener('click', () => {
    state.follow = true;
    const last = latestScene();
    if (last) selectScene(last.key);
  });
}

function initJobControls() {
  $('#btn-stop').addEventListener('click', async () => {
    if (!state.jobId) return;
    try {
      await api(`/api/jobs/${state.jobId}/stop`, { method: 'POST', json: {} });
      toast('Stopping - the model built so far is kept.');
    } catch (err) {
      toast(err.message, 'bad');
    }
  });
  const text = $('#composer-text');
  const send = async () => {
    const value = text.value.trim();
    if (!value || !state.jobId) return;
    try {
      const res = await api(`/api/jobs/${state.jobId}/message`, { method: 'POST', json: { text: value } });
      text.value = '';
      if (res.result === 'followup') toast('Continuing the job with your request.');
    } catch (err) {
      toast(err.message, 'bad');
    }
  };
  $('#composer').addEventListener('submit', (ev) => { ev.preventDefault(); send(); });
  text.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey) {
      ev.preventDefault();
      send();
    }
  });
  for (const tab of $$('.tab')) {
    tab.addEventListener('click', () => {
      setTab(tab.dataset.tab);
      if (tab.dataset.tab === 'activity') syncScroll();
    });
  }
}

// ---------------------------------------------------------------- start

// After the connection came back (for example the harness was restarted): the job list and
// the settings may have changed while we were away.
async function resync() {
  try {
    const [config, list] = await Promise.all([api('/api/state'), api('/api/jobs')]);
    state.config = config;
    state.jobs = new Map(list.jobs.map((meta) => [meta.id, meta]));
    renderHistory();
    renderBlenderChip();
    checkServer().then(fillEfforts);
    if (state.jobId && !state.jobs.has(state.jobId)) closeJob();
    else renderHead();
  } catch { /* the next reconnect tries again */ }
}

async function init() {
  ui.viewer = new Viewer($('#canvas'), $('#viewer'));
  configureFeed({ onImage: openLightbox, onSceneClick: (ev) => { const s = state.scenes.find((x) => x.seq === ev.seq); if (s) selectScene(s.key, true); } });
  configureTabs({ onImage: openLightbox });
  initNewJob();
  initViewerTools();
  initJobControls();
  feedPlaceholder('Open a job from the history, or start a new one.');

  try {
    state.config = await api('/api/state');
  } catch (err) {
    toast(err.message, 'bad');
    return;
  }
  renderStyles();
  fillJobOptions();
  renderBlenderChip();
  initSettings(() => { fillJobOptions(); renderBlenderChip(); checkServer().then(fillEfforts); });
  checkServer().then(fillEfforts);

  const list = await api('/api/jobs').catch(() => ({ jobs: [] }));
  for (const meta of list.jobs) state.jobs.set(meta.id, meta);
  renderHistory();

  const wsChip = $('#chip-ws');
  let wasDown = false;
  ui.live = new Live({
    onMessage: onLiveMessage,
    onState: (up) => {
      wsChip.className = `chip ${up ? 'ok' : 'bad'}`;
      wsChip.querySelector('.chip-text').textContent = up ? 'live' : 'reconnecting';
      if (up && wasDown) resync();
      wasDown = !up;
    },
  });

  const wanted = location.hash.slice(1);
  const running = [...state.jobs.values()].find((m) => m.status === 'running');
  const newest = [...state.jobs.values()].sort((a, b) => (b.created || 0) - (a.created || 0))[0];
  const pick = state.jobs.has(wanted) ? wanted : (running || newest)?.id;
  if (pick) openJob(pick);

  clearInterval(statusTimer);
  statusTimer = setInterval(paintStatus, 1000);
  setInterval(renderHistory, 60000);

  // The model server may be started or stopped while this page is open (and Codex signed in or out): look
  // again every 20 seconds while it is away, every two minutes while it answers, and when the page comes back
  // into view.
  let ticks = 0;
  setInterval(() => {
    ticks += 1;
    if (!document.hidden && (!state.llm.ok || ticks % 6 === 0)) checkServer(true);
  }, 20000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) checkServer(true); });
}

init();
