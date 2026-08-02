import { apiClient } from './client';
import type { Company, SearchResponse, FacetsResponse, SearchFilters } from '@/types';

export const companiesApi = {
  search: (params: { q?: string; page?: number; page_size?: number; sort_by?: string } & SearchFilters) =>
    apiClient.get<SearchResponse>('/companies/search', { params }).then((r) => r.data),

  facets: (q?: string) =>
    apiClient.get<FacetsResponse>('/companies/facets', { params: { q } }).then((r) => r.data),

  getById: (id: string) =>
    apiClient.get<Company>(`/companies/${id}`).then((r) => r.data),

  getSimilar: (id: string, limit = 4) =>
    apiClient.get<Company[]>(`/companies/${id}/similar`, { params: { limit } }).then((r) => r.data),
};
