/**
 * Auth state — cookie-based.
 *
 *  - The JWT lives in an httpOnly cookie set by the backend on login.
 *  - JS NEVER sees the JWT. We only hold the `user` object client-side for UI.
 *  - On app load we call /auth/me to learn whether a valid cookie exists.
 *  - clearLocal() wipes the in-memory user but doesn't touch the server cookie;
 *    explicit logout() calls /auth/logout so the server clears it.
 */

import { create } from 'zustand';
import type { User } from '@/types';

interface AuthState {
  user: User | null;
  isAuthenticated: boolean;
  // Track whether we've completed the initial cookie check
  initialized: boolean;

  setUser: (user: User) => void;
  clearLocal: () => void;
  setInitialized: () => void;
}

export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  isAuthenticated: false,
  initialized: false,

  setUser: (user) => set({ user, isAuthenticated: true }),
  clearLocal: () => set({ user: null, isAuthenticated: false }),
  setInitialized: () => set({ initialized: true }),
}));
