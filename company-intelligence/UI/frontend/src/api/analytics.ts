import { apiClient } from './client';
import type { AnalyticsDashboard } from '@/types';

export const analyticsApi = {
  dashboard: () =>
    apiClient.get<AnalyticsDashboard>('/analytics/dashboard').then((r) => r.data),
};
