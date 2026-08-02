import { apiClient } from './client';
import type { User } from '@/types';

export interface AuthResponse {
  user: User;
  csrf_token: string;
}

export const authApi = {
  /**
   * Pre-flight: fetch a CSRF cookie. Browsers ignore the response body —
   * the side effect is the Set-Cookie header. Call this once before login
   * so the form POST has a valid CSRF token to echo.
   */
  primeCsrf: () => apiClient.get('/auth/csrf').then((r) => r.data),

  login: (email: string, password: string) =>
    apiClient.post<AuthResponse>('/auth/login', { email, password }).then((r) => r.data),

  register: (name: string, email: string, password: string) =>
    apiClient
      .post<AuthResponse>('/auth/register', { name, email, password })
      .then((r) => r.data),

  /**
   * Get the current user based on the access_token cookie. Returns 401 if
   * unauthenticated — callers should catch and treat as "logged out".
   */
  me: () => apiClient.get<User>('/auth/me').then((r) => r.data),

  logout: () => apiClient.post('/auth/logout').then((r) => r.data),
};
