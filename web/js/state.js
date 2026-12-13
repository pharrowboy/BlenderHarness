// Shared client state. One job is "open" at a time; its event stream builds everything else.

export const state = {
  config: null,            // GET /api/state
  jobs: new Map(),         // id -> job meta
  jobId: null,             // the open job
  lastSeq: 0,
  awaitingReplay: false,
  scenes: [],              // blockouts, steps and the final model, in order
  selected: null,          // key of the scene shown in the viewer
  follow: true,            // jump to each new scene as it arrives
  blueprint: null,
  codes: new Map(),        // step -> python source
  final: null,             // payload of the `final` event
  reference: null,         // payload of the `reference` event
  stream: null,            // the model reply being streamed
  activity: null,          // {text, since, mode} for the status pill
  tab: 'activity',
  llm: { ok: null, label: '' },
  newJob: { file: null, style: null },
};

export const ui = { viewer: null, live: null };

export function job() {
  return state.jobId ? state.jobs.get(state.jobId) || null : null;
}

export function scene(key = state.selected) {
  return state.scenes.find((s) => s.key === key) || null;
}

export function latestScene() {
  return state.scenes.length ? state.scenes[state.scenes.length - 1] : null;
}

export function styleInfo(key) {
  return (state.config?.styles || []).find((s) => s.key === key) || null;
}

export function isActive(meta) {
  return !!meta && (meta.status === 'running' || meta.status === 'queued');
}

export function resetJobView() {
  state.lastSeq = 0;
  state.scenes = [];
  state.selected = null;
  state.follow = true;
  state.blueprint = null;
  state.codes = new Map();
  state.final = null;
  state.reference = null;
  state.stream = null;
  state.activity = null;
}
