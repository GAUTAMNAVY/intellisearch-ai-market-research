import { Clock, Database } from 'lucide-react';

interface ResultsMetaProps {
  total: number;
  query: string;
  durationMs: number;
  page: number;
  pageSize: number;
}

export function ResultsMeta({ total, query, durationMs, page, pageSize }: ResultsMetaProps) {
  const from = (page - 1) * pageSize + 1;
  const to = Math.min(page * pageSize, total);

  return (
    <div className="flex items-center justify-between text-xs text-gray-400">
      <div className="flex items-center gap-1.5">
        <Database className="h-3.5 w-3.5" />
        <span>
          {total === 0
            ? 'No results'
            : `Showing ${from}–${to} of ${total.toLocaleString()} compan${total === 1 ? 'y' : 'ies'}`}
          {query && (
            <span className="text-gray-500">
              {' '}for <span className="text-brand-600 font-medium">"{query}"</span>
            </span>
          )}
        </span>
      </div>
      <div className="flex items-center gap-1 text-gray-400">
        <Clock className="h-3 w-3" />
        {durationMs}ms
      </div>
    </div>
  );
}

interface PaginationProps {
  page: number;
  total: number;
  pageSize: number;
  onChange: (p: number) => void;
}

export function Pagination({ page, total, pageSize, onChange }: PaginationProps) {
  const totalPages = Math.ceil(total / pageSize);
  if (totalPages <= 1) return null;

  const pages: (number | '...')[] = [];
  if (totalPages <= 7) {
    for (let i = 1; i <= totalPages; i++) pages.push(i);
  } else {
    pages.push(1);
    if (page > 3) pages.push('...');
    for (let i = Math.max(2, page - 1); i <= Math.min(totalPages - 1, page + 1); i++) pages.push(i);
    if (page < totalPages - 2) pages.push('...');
    pages.push(totalPages);
  }

  return (
    <div className="flex items-center justify-center gap-1">
      <button
        onClick={() => onChange(page - 1)}
        disabled={page === 1}
        className="px-3 py-1.5 text-xs rounded-lg border border-gray-200 text-gray-600 hover:text-gray-900 hover:border-gray-300 hover:bg-gray-50 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
      >
        Prev
      </button>

      {pages.map((p, i) =>
        p === '...' ? (
          <span key={`dots-${i}`} className="px-2 text-gray-400 text-xs">…</span>
        ) : (
          <button
            key={p}
            onClick={() => onChange(p as number)}
            className={`px-3 py-1.5 text-xs rounded-lg border transition-all ${
              page === p
                ? 'border-brand-400 bg-brand-50 text-brand-700 font-medium'
                : 'border-gray-200 text-gray-600 hover:text-gray-900 hover:border-gray-300 hover:bg-gray-50'
            }`}
          >
            {p}
          </button>
        )
      )}

      <button
        onClick={() => onChange(page + 1)}
        disabled={page === totalPages}
        className="px-3 py-1.5 text-xs rounded-lg border border-gray-200 text-gray-600 hover:text-gray-900 hover:border-gray-300 hover:bg-gray-50 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
      >
        Next
      </button>
    </div>
  );
}
