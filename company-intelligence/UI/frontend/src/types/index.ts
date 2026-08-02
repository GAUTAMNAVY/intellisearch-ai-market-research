export interface Company {
  id: string;
  name: string;
  description?: string;
  macro_industry?: string;
  sub_industry?: string;
  taxonomy_score?: number;
  niche_keywords: string[];
  employee_range?: string;
  founded_year?: number;
  hq_city?: string;
  hq_country?: string;
  website?: string;
  is_b2b?: boolean;
  data_quality_score: number;
  is_active: boolean;
  indexed_in_es: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface SearchResponse {
  query: string;
  total_hits: number;
  hits: Company[];
  page: number;
  page_size: number;
  duration_ms: number;
  filters_applied: Record<string, unknown>;
}

export interface FacetItem {
  value: string;
  count: number;
}

export interface FacetsResponse {
  macro_industries: FacetItem[];
  hq_countries: FacetItem[];
  employee_ranges: FacetItem[];
  sub_industries: FacetItem[];
}

export interface SearchFilters {
  hq_country?: string;
  macro_industry?: string;
  sub_industry?: string;
  employee_range?: string;
  is_b2b?: boolean;
  founded_year_min?: number;
  founded_year_max?: number;
  min_quality?: number;
}

export interface User {
  id: string;
  email: string;
  name: string;
  role: string;
  created_at: string;
}

/**
 * Auth flows return only a User object (and a CSRF token in api/auth.ts).
 * The JWT is delivered via httpOnly cookie and never visible to JS.
 */
export interface AuthResponse {
  user: User;
  csrf_token: string;
}

export interface OverviewStats {
  total_companies: number;
  total_industries: number;
  total_countries: number;
  avg_quality_score: number;
  b2b_percentage: number;
  companies_with_website: number;
  indexed_in_es: number;
}

export interface IndustryCount {
  industry: string;
  count: number;
  percentage: number;
}

export interface CountryCount {
  country: string;
  country_code?: string;
  count: number;
}

export interface EmployeeRangeCount {
  range: string;
  count: number;
}

export interface QualityBucket {
  bucket: string;
  min_score: number;
  max_score: number;
  count: number;
}

export interface RecentSearch {
  query: string;
  result_count: number;
  response_time_ms?: number;
  created_at: string;
}

export interface PipelinePhase {
  phase: number;
  name: string;
  status: string;
  count: number;
  description: string;
}

export interface AnalyticsDashboard {
  overview: OverviewStats;
  by_macro_industry: IndustryCount[];
  by_sub_industry: IndustryCount[];
  by_country: CountryCount[];
  by_employee_range: EmployeeRangeCount[];
  quality_distribution: QualityBucket[];
  recent_searches: RecentSearch[];
  pipeline_phases: PipelinePhase[];
}
