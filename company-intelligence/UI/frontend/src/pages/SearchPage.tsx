import { useState, useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { SlidersHorizontal, X, Grid, List } from 'lucide-react';
import { Layout } from '@/components/layout/Layout';
import { SearchBar } from '@/components/search/SearchBar';
import { SearchFilters } from '@/components/search/SearchFilters';
import { CompanyCard } from '@/components/search/CompanyCard';
import { ResultsMeta, Pagination } from '@/components/search/ResultsMeta';
import { CompanyCardSkeleton } from '@/components/ui/Skeleton';
import { companiesApi } from '@/api/companies';
import type { SearchFilters as Filters } from '@/types';
import { cn } from '@/lib/utils';

const PAGE_SIZE = 12;

export function SearchPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [query, setQuery] = useState(searchParams.get('q') || '');
  const [draftQuery, setDraftQuery] = useState(searchParams.get('q') || '');
  const [page, setPage] = useState(1);
  const [sortBy, setSortBy] = useState('relevance');
  const [filters, setFilters] = useState<Filters>({});
  const [showFilters, setShowFilters] = useState(true);
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');

  const searchQuery = useQuery({
    queryKey: ['search', query, page, PAGE_SIZE, sortBy, filters],
    queryFn: () =>
      companiesApi.search({ q: query, page, page_size: PAGE_SIZE, sort_by: sortBy, ...filters }),
    staleTime: 30_000,
    placeholderData: (prev) => prev,
  });

  const facetsQuery = useQuery({
    queryKey: ['facets', query],
    queryFn: () => companiesApi.facets(query),
    staleTime: 60_000,
  });

  const handleSearch = useCallback((val: string) => {
    setQuery(val);
    setPage(1);
    setSearchParams(val ? { q: val } : {});
  }, [setSearchParams]);

  const handleFilters = (f: Filters) => {
    setFilters(f);
    setPage(1);
  };

  const data = searchQuery.data;
  const loading = searchQuery.isFetching && !searchQuery.data;

  return (
    <Layout>
      {/* Search bar row */}
      <div className="mb-5">
        <SearchBar
          value={draftQuery}
          onChange={setDraftQuery}
          onSubmit={handleSearch}
          loading={searchQuery.isFetching}
        />
      </div>

      {/* Controls row */}
      <div className="flex items-center justify-between mb-4 gap-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowFilters(!showFilters)}
            className={cn(
              'flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-all',
              showFilters
                ? 'border-brand-300 bg-brand-50 text-brand-700'
                : 'border-gray-200 text-gray-500 hover:text-gray-700 hover:bg-gray-50'
            )}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Filters
            {Object.keys(filters).length > 0 && (
              <span className="rounded-full bg-brand-600 px-1 text-white text-xs leading-none py-0.5">
                {Object.keys(filters).length}
              </span>
            )}
          </button>

          {Object.keys(filters).length > 0 && (
            <button
              onClick={() => setFilters({})}
              className="flex items-center gap-1 text-xs text-gray-400 hover:text-gray-600 transition-colors"
            >
              <X className="h-3 w-3" />
              Clear filters
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <select
            value={sortBy}
            onChange={(e) => { setSortBy(e.target.value); setPage(1); }}
            className="rounded-lg border border-gray-200 bg-white px-2.5 py-1.5 text-xs text-gray-600 outline-none focus:border-brand-400 cursor-pointer"
          >
            <option value="relevance">Sort: Relevance</option>
            <option value="quality">Sort: Quality</option>
            <option value="name">Sort: Name A–Z</option>
            <option value="founded">Sort: Founded</option>
          </select>

          <div className="flex rounded-lg border border-gray-200 overflow-hidden">
            <button
              onClick={() => setViewMode('grid')}
              className={cn('p-1.5', viewMode === 'grid' ? 'bg-brand-50 text-brand-600' : 'text-gray-400 hover:text-gray-600 hover:bg-gray-50')}
            >
              <Grid className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setViewMode('list')}
              className={cn('p-1.5', viewMode === 'list' ? 'bg-brand-50 text-brand-600' : 'text-gray-400 hover:text-gray-600 hover:bg-gray-50')}
            >
              <List className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      <div className="flex gap-5">
        {/* Filters sidebar */}
        {showFilters && (
          <div className="w-56 flex-shrink-0 hidden md:block">
            <SearchFilters
              facets={facetsQuery.data}
              filters={filters}
              onChange={handleFilters}
            />
          </div>
        )}

        {/* Results */}
        <div className="flex-1 min-w-0 space-y-4">
          {data && (
            <ResultsMeta
              total={data.total_hits}
              query={data.query}
              durationMs={data.duration_ms}
              page={page}
              pageSize={PAGE_SIZE}
            />
          )}

          {loading ? (
            <div className={cn('grid gap-4', viewMode === 'grid' ? 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3' : 'grid-cols-1')}>
              {Array.from({ length: 6 }).map((_, i) => <CompanyCardSkeleton key={i} />)}
            </div>
          ) : searchQuery.isError ? (
            <div className="py-20 text-center">
              <p className="text-red-500 text-sm font-medium">Search failed</p>
              <p className="text-xs text-gray-400 mt-1">Could not connect to the backend. Check the server is running.</p>
            </div>
          ) : data?.hits.length === 0 ? (
            <div className="py-20 text-center">
              <p className="text-gray-500 text-sm">No companies found.</p>
              <p className="text-xs text-gray-400 mt-1">Try different keywords or remove some filters.</p>
            </div>
          ) : data ? (
            <div className={cn('grid gap-4', viewMode === 'grid' ? 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3' : 'grid-cols-1')}>
              {data.hits.map((company, i) => (
                <CompanyCard key={company.id} company={company} index={i} />
              ))}
            </div>
          ) : null}

          {data && data.total_hits > PAGE_SIZE && (
            <div className="pt-4">
              <Pagination
                page={page}
                total={data.total_hits}
                pageSize={PAGE_SIZE}
                onChange={(p) => { setPage(p); window.scrollTo({ top: 0, behavior: 'smooth' }); }}
              />
            </div>
          )}
        </div>
      </div>
    </Layout>
  );
}
