import { API_BASE } from './api';
async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`, init);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json() as Promise<T>;
}
export const http = {
  post: <T, B=any>(path: string, body: B) =>
    req<T>(path, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) }),
  get: <T>(path: string) => req<T>(path),
};
