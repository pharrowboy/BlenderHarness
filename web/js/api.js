// REST helpers and the live WebSocket (auto-reconnecting, replay-aware).

const HEADERS = { 'X-HH-Client': 'web' };

export async function api(path, { method = 'GET', json, form } = {}) {
  const init = { method, headers: { ...HEADERS } };
  if (json !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(json);
  } else if (form) {
    init.body = form;
  }
  let resp;
  try {
    resp = await fetch(path, init);
  } catch {
    throw new Error('The harness server is not reachable.');
  }
  let data = null;
  try {
    data = await resp.json();
  } catch { /* empty or non-JSON body */ }
  if (!resp.ok) {
    const err = new Error((data && (data.error || data.detail)) || `Request failed (${resp.status})`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

export function fileUrl(jobId, rel, version) {
  const path = String(rel).split('/').map(encodeURIComponent).join('/');
  return `/api/jobs/${encodeURIComponent(jobId)}/files/${path}${version ? `?v=${encodeURIComponent(version)}` : ''}`;
}

export function downloadUrl(jobId, rel) {
  return `${fileUrl(jobId, rel)}?download=1`;
}

export class Live {
  constructor({ onMessage, onState }) {
    this.onMessage = onMessage;
    this.onState = onState;
    this.socket = null;
    this.job = null;
    this.since = 0;
    this.retry = 0;
    this.timer = null;
    this.pinger = null;
    this.closed = false;
    this.connect();
  }

  connect() {
    if (this.closed) return;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    let socket;
    try {
      socket = new WebSocket(`${proto}://${location.host}/ws`);
    } catch {
      this.schedule();
      return;
    }
    this.socket = socket;
    socket.onopen = () => {
      this.retry = 0;
      this.onState(true);
      if (this.job) this.send({ op: 'watch', job: this.job, since: this.since });
      clearInterval(this.pinger);
      this.pinger = setInterval(() => this.send({ op: 'ping' }), 25000);
    };
    socket.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.op === 'pong') return;
      this.onMessage(msg);
    };
    socket.onclose = () => {
      if (this.socket !== socket) return;
      clearInterval(this.pinger);
      this.onState(false);
      this.schedule();
    };
    socket.onerror = () => { try { socket.close(); } catch { /* ignore */ } };
  }

  schedule() {
    if (this.closed) return;
    clearTimeout(this.timer);
    const delay = Math.min(8000, 400 * 2 ** this.retry++);
    this.timer = setTimeout(() => this.connect(), delay);
  }

  send(obj) {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(obj));
  }

  // Start (or restart) watching a job; `since` = last durable sequence number already applied.
  watch(job, since = 0) {
    this.job = job;
    this.since = since;
    this.send({ op: 'watch', job, since });
  }

  progress(seq) {
    if (seq > this.since) this.since = seq;
  }
}
