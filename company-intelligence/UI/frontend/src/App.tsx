import { useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { LandingPage } from '@/pages/LandingPage';
import { LoginPage } from '@/pages/LoginPage';
import { SearchPage } from '@/pages/SearchPage';
import { CompanyDetailPage } from '@/pages/CompanyDetailPage';
import { DashboardPage } from '@/pages/DashboardPage';
import { useAuthStore } from '@/stores/authStore';
import { authApi } from '@/api/auth';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

function AppRoutes() {
  const { setUser, clearLocal, setInitialized } = useAuthStore();

  // Ask the backend if our access_token cookie is still valid. If yes, it
  // returns the user; if not we stay logged out. The JWT itself is never
  // visible to JS — it's enforced via httpOnly cookie.
  useEffect(() => {
    let cancelled = false;
    authApi
      .me()
      .then((user) => { if (!cancelled) setUser(user); })
      .catch(() => { if (!cancelled) clearLocal(); })
      .finally(() => { if (!cancelled) setInitialized(); });
    return () => { cancelled = true; };
  }, [setUser, clearLocal, setInitialized]);

  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/search" element={<SearchPage />} />
      <Route path="/company/:id" element={<CompanyDetailPage />} />
      <Route path="/dashboard" element={<DashboardPage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
