import { Search, Clock, Database } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import type { RecentSearch } from '@/types';
import { timeAgo } from '@/lib/utils';

interface RecentSearchesProps {
  searches: RecentSearch[];
}

export function RecentSearches({ searches }: RecentSearchesProps) {
  const navigate = useNavigate();

  if (!searches.length) {
    return (
      <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
        <h3 className="mb-3 text-sm font-semibold text-gray-800">Recent Searches</h3>
        <p className="text-xs text-gray-400">No searches yet. Try searching for a company!</p>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
      <h3 className="mb-4 text-sm font-semibold text-gray-800">Recent Searches</h3>
      <div className="space-y-1">
        {searches.map((s, i) => (
          <button
            key={i}
            onClick={() => navigate(`/search?q=${encodeURIComponent(s.query)}`)}
            className="w-full flex items-center gap-3 rounded-lg px-3 py-2 text-left hover:bg-gray-50 transition-colors group"
          >
            <Search className="h-3.5 w-3.5 text-gray-400 group-hover:text-brand-600 flex-shrink-0 transition-colors" />
            <span className="flex-1 text-xs text-gray-600 truncate group-hover:text-gray-900">{s.query}</span>
            <div className="flex items-center gap-2 text-xs text-gray-400 flex-shrink-0">
              <span className="flex items-center gap-1">
                <Database className="h-3 w-3" />
                {s.result_count}
              </span>
              {s.response_time_ms && (
                <span className="flex items-center gap-1">
                  <Clock className="h-3 w-3" />
                  {s.response_time_ms}ms
                </span>
              )}
              <span>{timeAgo(s.created_at)}</span>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
