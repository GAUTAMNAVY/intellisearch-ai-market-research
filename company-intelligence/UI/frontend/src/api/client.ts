/**
 * Axios client configured for cookie-based auth.
 *
 *  - `withCredentials: true` causes the browser to send the httpOnly
 *    access_token cookie on every request.
 *  - The non-httpOnly `csrf_token` cookie is readable from JS; we copy its
 *    value into the X-CSRF-Token header on every state-changing request
 *    (double-submit cookie pattern).
 *  - On 401 we clear the local user state via the auth store and bounce
 *    to /login.
 */

import axios from 'axios';
import { useAuthStore } from '@/stores/authStore';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8001';
const CSRF_COOKIE = 'csrf_token';
const CSRF_HEADER = 'X-CSRF-Token';
const STATE_CHANGING = new Set(['post', 'put', 'patch', 'delete']);

function readCookie(name: string): string | null {
  const match = document.cookie.match(
    new RegExp('(?:^|; )' + name.replace(/([.$?*|{}()[\]\\/+^])/g, '\\$1') + '=([^;]*)')
  );
  return match ? decodeURIComponent(match[1]) : null;
}

export const apiClient = axios.create({
  baseURL: `${BASE_URL}/api/v1`,
  headers: { 'Content-Type': 'application/json' },
  timeout: 15000,
  withCredentials: true,    // send cookies on every request
});

apiClient.interceptors.request.use((config) => {
  const method = (config.method || 'get').toLowerCase();
  if (STATE_CHANGING.has(method)) {
    const csrf = readCookie(CSRF_COOKIE);
    if (csrf) {
      config.headers = config.headers ?? {};
      (config.headers as Record<string, string>)[CSRF_HEADER] = csrf;
    }
  }
  return config;
});

apiClient.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      // Session expired or invalid — clear local user state
      useAuthStore.getState().clearLocal();
    }
    return Promise.reject(err);
  }
);
