// Settings dialog and the model status chip.

import { $, h, clear, toast } from './dom.js';
import { api } from './api.js';
import { state } from './state.js';

const NUMBERS = ['temperature', 'max_tokens', 'max_steps', 'detail_steps', 'blueprint_rounds', 'context_tokens',
  'codex_context_tokens', 'tile', 'final_render_size', 'mesh_detail', 'texture_size', 'max_textures'];
const CHECKS = ['blueprint', 'detail_pass', 'final_check', 'auto_steps', 'annotate', 'silhouette', 'outline', 'colour_check',
  'image_textures'];
const TEXTS = ['provider', 'base_url', 'reasoning_effort', 'render_engine'];

let removeKey = false;       // "Remove stored key" was pressed in the open dialog
let codexModels = [];        // what Codex offers, as far as this page knows it

const form = () => $('#settings-form');
const field = (name) => form().elements.namedItem(name);

export function hostLabel(url) {
  try {
    return new URL(url.includes('://') ? url : `http://${url}`).host;
  } catch {
    return url;
  }
}

function fillModels(select, models, current) {
  clear(select).append(h('option', { value: '' }, 'first model the server lists'));
  const ids = new Set();
  for (const m of models) {
    if (m.embedding) continue;
    ids.add(m.id);
    const tags = [m.vision ? 'vision' : null, Number.isFinite(m.context) ? `${Math.round(m.context / 1000)}k ctx` : null].filter(Boolean);
    select.append(h('option', { value: m.id }, tags.length ? `${m.id}  (${tags.join(', ')})` : m.id));
  }
  if (current && !ids.has(current)) select.append(h('option', { value: current }, `${current}  (not listed by the server)`));
  select.value = current || '';
}

// The reasoning efforts belong to the model: each has its own list.
function fillCodexEfforts(effort) {
  const select = field('codex_effort');
  const chosen = codexModels.find((m) => m.id === field('codex_model').value) || codexModels.find((m) => m.default);
  const efforts = chosen ? chosen.efforts : [];
  clear(select).append(h('option', { value: '' }, 'as Codex is set'));
  for (const e of efforts) select.append(h('option', { value: e, title: (chosen.effort_notes || {})[e] || '' }, e));
  if (effort && !efforts.includes(effort)) {
    select.append(h('option', { value: effort }, chosen ? `${effort}  (this model does not have it)` : effort));
  }
  select.value = effort || '';
}

function fillCodexModels(model, effort) {
  const select = field('codex_model');
  clear(select).append(h('option', { value: '' }, 'the model Codex is set to'));
  const ids = new Set();
  for (const m of codexModels) {
    ids.add(m.id);
    select.append(h('option', { value: m.id, title: m.description || '' }, m.label && m.label !== m.id ? `${m.label}  (${m.id})` : m.id));
  }
  if (model && !ids.has(model)) {
    select.append(h('option', { value: model }, codexModels.length ? `${model}  (not offered by this Codex)` : model));
  }
  select.value = model || '';
  fillCodexEfforts(effort);
}

// One line about the Codex that answers: its version, the plan and how much of it is used. Never the account.
function codexLine(c) {
  if (!c) return 'Codex';
  const who = c.plan ? `ChatGPT plan ${c.plan}` : (c.sign_in ? `signed in with ${c.sign_in}` : '');
  return [c.version, who, c.usage ? `used: ${c.usage}` : ''].filter(Boolean).join('  ·  ');
}

// Make sure a select can show `value`, adding an entry for it when the list has none.
export function ensureOption(select, value) {
  if (value === undefined || value === null) return;
  const text = String(value);
  if (![...select.options].some((o) => o.value === text)) select.append(h('option', { value: text }, `${text} (custom)`));
  select.value = text;
}

let checkSeq = 0;            // only the newest check may write into the chip
let checksRunning = 0;
let checkedAt = 0;           // when the last check ended

// Ask the harness whether the model answers (Codex, or the model server), and show it in the chip. `quiet` is
// for checks in the background (the server may be started or stopped while this page is open): the chip does
// not flicker, and they are skipped while another check runs or one ended less than ten seconds ago - unless
// `now` says that something just changed (a running job got its answer after waiting for the model).
export async function checkServer(quiet = false, now = false) {
  const chip = $('#chip-llm');
  const text = chip.querySelector('.chip-text');
  const s = state.config?.settings;
  if (!s) return;
  if (quiet && !now && (checksRunning > 0 || Date.now() - checkedAt < 10000)) return;
  const codex = s.provider === 'codex';
  const where = codex ? 'Codex' : hostLabel(s.base_url);
  const mine = ++checkSeq;
  checksRunning += 1;
  if (!quiet) {
    chip.className = 'chip busy';
    text.textContent = `${where} ...`;
  }
  try {
    const res = await api('/api/models');
    if (mine !== checkSeq) return;
    if (codex) {
      codexModels = res.models;
      const info = res.models.find((m) => m.id === s.codex_model) || (s.codex_model ? null : res.models.find((m) => m.default));
      const offered = !s.codex_model || !!info;
      const effortOk = !info || !s.codex_effort || !info.efforts.length || info.efforts.includes(s.codex_effort);
      const label = [s.codex_model || 'Codex', s.codex_effort].filter(Boolean).join(' · ');
      state.llm = { ok: offered && effortOk, label, models: res.models, vision: info ? info.vision : null, provider: 'codex', codex: res.codex };
      chip.className = `chip ${offered && effortOk ? 'ok' : 'bad'}`;
      text.textContent = offered ? label : `${s.codex_model} is not offered`;
      chip.title = (offered
        ? (effortOk ? `${codexLine(res.codex)}.` : `${s.codex_model} has no reasoning effort '${s.codex_effort}'.`)
        : `${res.codex?.version || 'Codex'} does not offer the model '${s.codex_model}' to this account.`) + ' Click for settings.';
      return;
    }
    const usable = res.models.filter((m) => !m.embedding);
    const picked = s.model || (usable.find((m) => m.vision) || usable[0] || {}).id || '';
    const info = usable.find((m) => m.id === picked);
    state.llm = { ok: usable.length > 0, label: picked, models: res.models, vision: info ? info.vision : null, provider: 'openai' };
    chip.className = `chip ${usable.length ? 'ok' : 'bad'}`;
    text.textContent = usable.length ? `${picked} @ ${where}` : `no model @ ${where}`;
    chip.title = usable.length
      ? `Model server reachable.${info && info.vision === false ? ' This model does not advertise image input!' : ''} Click for settings.`
      : 'The server lists no usable model.';
  } catch (err) {
    if (mine !== checkSeq) return;
    state.llm = { ok: false, label: '', models: [], provider: s.provider };
    chip.className = 'chip bad';
    text.textContent = codex ? 'Codex is not available' : `${where} unreachable`;
    chip.title = `${err.message} - checked again every 20 seconds. Click for settings.`;
  } finally {
    checksRunning -= 1;
    checkedAt = Date.now();
  }
}

export function renderBlenderChip() {
  const chip = $('#chip-blender');
  const installs = state.config?.blender?.installs || [];
  const chosen = state.config?.settings?.blender_path;
  const pick = installs.find((i) => i.path === chosen) || installs.find((i) => i.supported);
  chip.className = `chip ${pick ? 'ok' : 'bad'}`;
  chip.querySelector('.chip-text').textContent = pick ? pick.label : 'Blender not found';
  chip.title = pick ? pick.path : 'Install Blender 4.2 or newer, or set HH_BLENDER.';
}

async function testConnection() {
  const out = $('#test-result');
  out.className = 'hint';
  out.textContent = 'Connecting ...';
  try {
    const res = await api('/api/models', { method: 'POST', json: { provider: 'openai', base_url: field('base_url').value.trim(), api_key: field('api_key').value } });
    const usable = res.models.filter((m) => !m.embedding);
    fillModels(field('model'), res.models, field('model').value);
    out.className = `hint ${usable.length ? 'ok' : 'bad'}`;
    const vision = usable.filter((m) => m.vision).length;
    out.textContent = usable.length
      ? `Connected to ${res.base_url}: ${usable.length} model${usable.length > 1 ? 's' : ''}`
        + (vision ? `, ${vision} advertise${vision > 1 ? '' : 's'} image input.` : '. None advertises image input - a vision model is required.')
      : `Connected to ${res.base_url}, but it lists no model.`;
  } catch (err) {
    out.className = 'hint bad';
    out.textContent = err.message;
  }
}

// Start Codex and ask what it offers: its models with their efforts, the plan, and how much of it is used.
async function testCodex() {
  const out = $('#codex-result');
  out.className = 'hint';
  out.textContent = 'Starting Codex ...';
  try {
    const res = await api('/api/models', { method: 'POST', json: { provider: 'codex' } });
    codexModels = res.models;
    fillCodexModels(field('codex_model').value, field('codex_effort').value);
    out.className = `hint ${res.models.length ? 'ok' : 'bad'}`;
    out.textContent = res.models.length
      ? `${codexLine(res.codex)}  ·  ${res.models.length} model${res.models.length > 1 ? 's' : ''}`
      : `${codexLine(res.codex)}, but it offers no model to this account.`;
  } catch (err) {
    out.className = 'hint bad';
    out.textContent = err.message;
  }
}

// Only the fields of the chosen provider are shown.
function syncProvider() {
  const codex = field('provider').value === 'codex';
  $('#codex-fields').hidden = !codex;
  $('#openai-fields').hidden = codex;
  $('#ctx-codex').hidden = !codex;
  $('#ctx-openai').hidden = codex;
  if (codex && !codexModels.length && !$('#codex-result').textContent) testCodex();
}

export function openSettings() {
  const s = state.config.settings;
  for (const name of [...NUMBERS, ...TEXTS]) field(name).value = s[name] ?? '';
  field('step_limit').value = s.step_limit > 0 ? s.step_limit : '';        // empty = no limit
  // a value set by hand in settings.json that the list does not offer (mesh detail 1.5) is shown as what it is
  for (const name of ['mesh_detail', 'texture_size']) ensureOption(field(name), s[name]);
  for (const name of CHECKS) field(name).checked = !!s[name];
  removeKey = false;
  field('api_key').value = '';
  field('api_key').placeholder = s.has_api_key ? 'a key is stored - leave empty to keep it' : 'not needed for most local servers';
  $('#btn-clear-key').hidden = !s.has_api_key;
  field('extra_body').value = s.extra_body && Object.keys(s.extra_body).length ? JSON.stringify(s.extra_body) : '';
  fillModels(field('model'), state.llm.provider === 'openai' ? state.llm.models || [] : [], s.model);
  fillCodexModels(s.codex_model, s.codex_effort);
  const blender = field('blender_path');
  clear(blender).append(h('option', { value: '' }, 'newest installed'));
  for (const inst of state.config.blender.installs) {
    blender.append(h('option', { value: inst.path, disabled: !inst.supported }, `${inst.label}${inst.supported ? '' : ' (too old)'} - ${inst.path}`));
  }
  blender.value = s.blender_path || '';
  blender.disabled = !!state.config.blender.override;
  $('#blender-hint').textContent = state.config.blender.override
    ? 'The Blender executable was fixed on the command line (--blender).'
    : (state.config.blender.installs.length ? 'Blender 4.2 or newer is required.' : 'No Blender installation was found. Install Blender 4.2+ or set HH_BLENDER.');
  $('#test-result').textContent = '';
  const known = state.llm.provider === 'codex' && state.llm.codex;
  $('#codex-result').className = 'hint';
  $('#codex-result').textContent = known ? codexLine(state.llm.codex) : '';
  $('#settings-error').hidden = true;
  $('#settings-dialog').showModal();
  syncProvider();
}

async function save(onSaved) {
  const errBox = $('#settings-error');
  errBox.hidden = true;
  const body = {};
  for (const name of TEXTS) body[name] = field(name).value.trim();
  for (const name of NUMBERS) if (field(name).value !== '') body[name] = Number(field(name).value);
  for (const name of CHECKS) body[name] = field(name).checked;
  body.step_limit = Math.max(0, Number(field('step_limit').value) || 0);      // empty = 0 = no limit
  body.model = field('model').value;
  body.codex_model = field('codex_model').value;
  body.codex_effort = field('codex_effort').value;
  body.blender_path = field('blender_path').value;
  const hadKey = !!state.config.settings.has_api_key;
  const typedKey = field('api_key').value;
  if (typedKey) body.api_key = typedKey;
  else if (removeKey) body.clear_api_key = true;
  const extra = field('extra_body').value.trim();
  try {
    body.extra_body = extra ? JSON.parse(extra) : {};
    if (typeof body.extra_body !== 'object' || Array.isArray(body.extra_body) || body.extra_body === null) throw new Error('not an object');
  } catch {
    errBox.textContent = 'Extra request fields must be a JSON object, for example {"top_k": 40}.';
    errBox.hidden = false;
    return;
  }
  try {
    const res = await api('/api/settings', { method: 'PUT', json: body });
    state.config.settings = res.settings;
    $('#settings-dialog').close();
    if (hadKey && !res.settings.has_api_key && !removeKey) {
      toast('Settings saved. The stored API key was removed because the server address changed.', 'warn');
    } else {
      toast('Settings saved', 'good');
    }
    onSaved();
  } catch (err) {
    errBox.textContent = err.message;
    errBox.hidden = false;
  }
}

// The reasoning efforts the job options can offer: those of the chosen Codex model, or the usual names.
export function effortChoices() {
  const s = state.config?.settings;
  if (s?.provider !== 'codex') return ['off', 'minimal', 'low', 'medium', 'high', 'xhigh'];
  const chosen = codexModels.find((m) => m.id === s.codex_model) || codexModels.find((m) => m.default);
  return chosen ? chosen.efforts : [];
}

export function initSettings(onSaved) {
  $('#btn-settings').addEventListener('click', openSettings);
  $('#chip-llm').addEventListener('click', openSettings);
  $('#btn-test').addEventListener('click', testConnection);
  $('#btn-test-codex').addEventListener('click', testCodex);
  field('provider').addEventListener('change', syncProvider);
  field('codex_model').addEventListener('change', () => fillCodexEfforts(field('codex_effort').value));
  $('#btn-clear-key').addEventListener('click', () => {
    removeKey = true;
    field('api_key').value = '';
    field('api_key').placeholder = 'the stored key is removed when you save';
    $('#btn-clear-key').hidden = true;
  });
  $('#btn-save-settings').addEventListener('click', () => save(onSaved));
}
