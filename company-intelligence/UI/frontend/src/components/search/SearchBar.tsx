import { useState, useRef, useEffect, FormEvent } from 'react';
import { Search, X, Loader2 } from 'lucide-react';
import { cn } from '@/lib/utils';

interface SearchBarProps {
  value: string;
  onChange: (val: string) => void;
  onSubmit: (val: string) => void;
  loading?: boolean;
  placeholder?: string;
  autoFocus?: boolean;
  size?: 'default' | 'hero';
}

export function SearchBar({
  value,
  onChange,
  onSubmit,
  loading = false,
  placeholder = 'Search companies, industries, technologies…',
  autoFocus = false,
  size = 'default',
}: SearchBarProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (autoFocus) inputRef.current?.focus();
  }, [autoFocus]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    onSubmit(value);
  };

  return (
    <form onSubmit={handleSubmit} className="w-full">
      <div
        className={cn(
          'group relative flex items-center rounded-xl border bg-white transition-all duration-200 shadow-sm',
          'border-gray-200 focus-within:border-brand-400 focus-within:shadow-md focus-within:ring-1 focus-within:ring-brand-200',
          size === 'hero' && 'rounded-2xl shadow-md'
        )}
      >
        <div className={cn('pl-4', size === 'hero' ? 'pl-5' : '')}>
          {loading ? (
            <Loader2 className={cn('text-brand-500 animate-spin', size === 'hero' ? 'h-5 w-5' : 'h-4 w-4')} />
          ) : (
            <Search className={cn('text-gray-400 group-focus-within:text-brand-500 transition-colors', size === 'hero' ? 'h-5 w-5' : 'h-4 w-4')} />
          )}
        </div>

        <input
          ref={inputRef}
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          className={cn(
            'flex-1 bg-transparent py-3 pl-3 pr-3 text-gray-900 placeholder-gray-400 outline-none text-sm',
            size === 'hero' && 'py-4 text-base'
          )}
        />

        {value && (
          <button
            type="button"
            onClick={() => { onChange(''); onSubmit(''); }}
            className="p-2 text-gray-400 hover:text-gray-600 transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        )}

        <button
          type="submit"
          className={cn(
            'mr-2 rounded-lg bg-brand-600 px-3 py-1.5 text-sm font-medium text-white',
            'hover:bg-brand-700 transition-colors flex-shrink-0',
            size === 'hero' && 'mr-2 px-4 py-2'
          )}
        >
          Search
        </button>
      </div>
    </form>
  );
}
