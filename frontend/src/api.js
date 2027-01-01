/**
 * AUDAS Frontend API Client
 * Interfaces with the FastAPI backend (default http://localhost:8000).
 * The wire contract is identical to the original frontend, so this new UI
 * plugs into the existing backend without any backend changes.
 */

export const API_BASE = (import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://localhost:8000' : '')).replace(/\/+$/, '');

const request = async (url, options) => {
  const init = { ...options, credentials: 'include' };
  let res;
  if ((init.method || 'GET') === 'GET' && !init.signal) {
    // A stale keep-alive can drop a poll. Never replay a submission.
    const read = () => fetch(url, { ...init, signal: AbortSignal.timeout(30000) });
    res = await read().catch(error => {
      if (error instanceof TypeError || error.name === 'TimeoutError') return read();
      throw error;
    });
  } else {
    res = await fetch(url, init);
  }
  if (res.status === 401 && !url.endsWith('/login') && !url.endsWith('/me')) {
    window.dispatchEvent(new Event('session-expired'));
  }
  return res;
};

export async function account(action, credentials) {
  const res = await request(`${API_BASE}/api/${action}`, action === 'me' ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(credentials),
  });
  if (res.status === 401 && action === 'me') return { required: true };
  if (!res.ok) throw new Error(res.status === 401 ? 'Invalid username or password.' : 'Service unavailable. Try again.');
  return res.json();
}

export async function approveRun(id, accepted) {
  const res = await request(`${API_BASE}/api/pipeline/${id}/approval?accepted=${accepted}`, { method: 'POST' });
  if (!res.ok) throw new Error('Approval expired or unavailable');
}

/* ---------------- Health ---------------- */

export async function checkHealth() {
  const res = await request(`${API_BASE}/api/health`);
  return res.json();
}

/* ---------------- Dataset upload / sample / preview ---------------- */

export function uploadDataset(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append('file', file);

    if (onProgress && xhr.upload) {
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const pct = Math.round((e.loaded / e.total) * 100);
          onProgress({ percent: pct, loaded: e.loaded, total: e.total });
        }
      };
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data = JSON.parse(xhr.responseText);
          resolve(data);
        } catch (err) {
          reject(new Error('Failed to parse upload response'));
        }
      } else {
        let msg = 'File upload failed';
        try {
          const errData = JSON.parse(xhr.responseText);
          if (errData.detail) msg = errData.detail;
        } catch (_) {
          /* keep default message */
        }
        reject(new Error(msg));
      }
    };

    xhr.onerror = () => reject(new Error('Network error during file upload'));
    xhr.ontimeout = () => reject(new Error('File upload timed out'));

    xhr.open('POST', `${API_BASE}/api/upload`);
    xhr.withCredentials = true;
    xhr.send(formData);
  });
}

export async function createSampleDataset() {
  const res = await request(`${API_BASE}/api/sample-data`, { method: 'POST' });
  if (!res.ok) throw new Error('Failed to generate sample data');
  return res.json();
}

export async function previewDataset(path, rows = 6) {
  const res = await request(`${API_BASE}/api/preview?path=${encodeURIComponent(path)}&rows=${rows}`);
  if (!res.ok) throw new Error('Failed to preview dataset');
  return res.json();
}

/* ---------------- Pipeline execution ---------------- */

export async function launchPipeline(payload) {
  const res = await request(`${API_BASE}/api/pipeline/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error((await res.json()).detail || 'Failed to launch pipeline');
  return res.json();
}

export function subscribeToPipelineStream(runId, onMessage, onError, onComplete, onApproval) {
  const eventSource = new EventSource(`${API_BASE}/api/pipeline/${runId}/stream`, { withCredentials: true });

  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === 'approval') onApproval(data.message);
      if (data.type === 'progress') {
        onMessage(data.message);
      } else if (data.type === 'complete') {
        eventSource.close();
        if (onComplete) onComplete(data.message);
      } else if (data.type === 'error') {
        eventSource.close();
        if (onError) onError(data.message);
      }
    } catch (e) {
      console.error('Failed to parse SSE event', e);
    }
  };

  let stopped = false;
  let retries = 0;
  const poll = async () => {
    try {
      const data = await getPipelineResult(runId);
      if (stopped) return;
      retries = 0;
      if (data.status === 'completed') return onComplete();
      if (data.status === 'error') return onError(data.error);
      if (data.status === 'waiting') onApproval(data.checkpoint);
    } catch {
      if (++retries >= 5 && !stopped) return onError('Run unavailable. Refresh to reconnect.');
    }
    if (!stopped) setTimeout(poll, 2000);
  };
  eventSource.onerror = () => {
    eventSource.close();
    if (!stopped) poll();
  };
  return () => { stopped = true; eventSource.close(); };
}

export async function getPipelineResult(runId) {
  const res = await request(`${API_BASE}/api/pipeline/${runId}/result`);
  if (!res.ok) throw new Error('Failed to fetch pipeline result');
  return res.json();
}

export async function getLatestPipelineResult() {
  const res = await request(`${API_BASE}/api/pipeline/latest`);
  if (!res.ok) throw new Error('Failed to fetch latest result');
  return res.json();
}

/* ---------------- Files & artifacts ---------------- */

export async function listPipelineFiles(runId) {
  const res = await request(`${API_BASE}/api/pipeline/${runId}/files`);
  if (!res.ok) throw new Error('Failed to list files');
  return res.json();
}

export function getFileDownloadUrl(runId, filePath, isDownload = true) {
  const query = isDownload ? '?download=true' : '?download=false';
  return `${API_BASE}/api/pipeline/${runId}/files/${filePath}${query}`;
}

export function getZipDownloadUrl(runId) {
  return `${API_BASE}/api/pipeline/${runId}/zip`;
}

export function getModelDownloadUrl(runId, rank) {
  return `${API_BASE}/api/pipeline/${runId}/models/${rank}/download`;
}

export async function listVisualizations(runId) {
  const res = await request(`${API_BASE}/api/pipeline/${runId}/visualizations`);
  if (!res.ok) throw new Error('Failed to fetch visualizations');
  return res.json();
}

/* ---------------- Settings ---------------- */

export async function getSettings() {
  const res = await request(`${API_BASE}/api/settings`);
  if (!res.ok) throw new Error('Failed to load settings');
  const data = await res.json();
  data.settings = JSON.parse(sessionStorage.getItem('aads_preferences') || '{}');
  return data;
}

export async function saveSettings({api_keys, ...preferences}) {
  sessionStorage.setItem('aads_preferences', JSON.stringify(preferences));
}

export async function testConnection(provider, model, apiKey, baseUrl = null) {
  const res = await request(`${API_BASE}/api/test-connection`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ provider, model, api_key: apiKey, base_url: baseUrl }),
  });
  if (!res.ok) throw new Error('Connection test failed');
  return res.json();
}

export async function fetchProviderModels(provider, apiKey, baseUrl = null) {
  const res = await request(`${API_BASE}/api/fetch-models`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ provider, api_key: apiKey, base_url: baseUrl }),
  });
  if (!res.ok) throw new Error('Failed to fetch models');
  return res.json();
}
