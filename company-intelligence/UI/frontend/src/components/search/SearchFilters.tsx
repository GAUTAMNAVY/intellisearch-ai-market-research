import { Filter, X, ChevronDown, ChevronUp } from 'lucide-react';
import { useState } from 'react';
import type { FacetsResponse, SearchFilters as Filters } from '@/types';
import { cn } from '@/lib/utils';

interface SearchFiltersProps {
  facets?: FacetsResponse;
  filters: Filters;
  onChange: (filters: Filters) => void;
}

const EMPLOYEE_RANGES = ['1-10', '10-50', '50-200', '200-500', '500-1000', '1000+'];

function FilterSection({ title, children, defaultOpen = true }: { title: string; children: React.ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="border-b border-gray-100 last:border-0 pb-3 last:pb-0">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between py-2 text-xs font-semibold uppercase tracking-wider text-gray-500 hover:text-gray-700 transition-colors"
      >
        {title}
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
      </button>
      {open && <div className="mt-1.5 space-y-1">{children}</div>}
    </div>
  );
}

function FilterChip({ label, active, onClick }: { label: string; active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        'w-full text-left rounded-lg px-3 py-1.5 text-xs transition-all',
        active
          ? 'bg-brand-50 text-brand-700 border border-brand-200 font-medium'
          : 'text-gray-600 hover:text-gray-900 hover:bg-gray-50 border border-transparent'
      )}
    >
      {label}
    </button>
  );
}

export function SearchFilters({ facets, filters, onChange }: SearchFiltersProps) {
  const activeCount = Object.values(filters).filter(
    (v) => v !== undefined && v !== null && v !== ''
  ).length;

  const set = (key: keyof Filters, value: unknown) => {
    onChange({ ...filters, [key]: value || undefined });
  };

  const clear = () => onChange({});

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-4 space-y-3 shadow-card">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-semibold text-gray-800">
          <Filter className="h-3.5 w-3.5 text-brand-600" />
          Filters
          {activeCount > 0 && (
            <span className="rounded-full bg-brand-600 px-1.5 py-0.5 text-xs text-white leading-none">
              {activeCount}
            </span>
          )}
        </div>
        {activeCount > 0 && (
          <button
            onClick={clear}
            className="flex items-center gap-1 text-xs text-gray-500 hover:text-gray-700 transition-colors"
          >
            <X className="h-3 w-3" />
            Clear
          </button>
        )}
      </div>

      <FilterSection title="Industry">
        {(facets?.macro_industries ?? []).map((f) => (
          <FilterChip
            key={f.value}
            label={`${f.value} (${f.count})`}
            active={filters.macro_industry === f.value}
            onClick={() => set('macro_industry', filters.macro_industry === f.value ? undefined : f.value)}
          />
        ))}
      </FilterSection>

      <FilterSection title="Employee Range" defaultOpen={false}>
        {EMPLOYEE_RANGES.map((r) => {
          const count = facets?.employee_ranges.find((f) => f.value === r)?.count ?? 0;
          return (
            <FilterChip
              key={r}
              label={`${r} employees${count > 0 ? ` (${count})` : ''}`}
              active={filters.employee_range === r}
              onClick={() => set('employee_range', filters.employee_range === r ? undefined : r)}
            />
          );
        })}
      </FilterSection>

      <FilterSection title="Country" defaultOpen={false}>
        {(facets?.hq_countries ?? []).map((f) => (
          <FilterChip
            key={f.value}
            label={`${f.value} (${f.count})`}
            active={filters.hq_country === f.value}
            onClick={() => set('hq_country', filters.hq_country === f.value ? undefined : f.value)}
          />
        ))}
      </FilterSection>

      <FilterSection title="Business Type" defaultOpen={false}>
        <FilterChip
          label="B2B only"
          active={filters.is_b2b === true}
          onClick={() => set('is_b2b', filters.is_b2b === true ? undefined : true)}
        />
        <FilterChip
          label="B2C / Consumer"
          active={filters.is_b2b === false}
          onClick={() => set('is_b2b', filters.is_b2b === false ? undefined : false)}
        />
      </FilterSection>

      <FilterSection title="Data Quality" defaultOpen={false}>
        {[
          { label: 'Excellent (86+)', min: 86 },
          { label: 'Good (71–85)', min: 71 },
          { label: 'Fair (51–70)', min: 51 },
        ].map(({ label, min }) => (
          <FilterChip
            key={min}
            label={label}
            active={filters.min_quality === min}
            onClick={() => set('min_quality', filters.min_quality === min ? undefined : min)}
          />
        ))}
      </FilterSection>
    </div>
  );
}
