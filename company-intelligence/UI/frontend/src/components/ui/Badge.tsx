import { ReactNode } from 'react';
import { cn } from '@/lib/utils';

interface BadgeProps {
  children: ReactNode;
  variant?: 'default' | 'brand' | 'cyan' | 'emerald' | 'amber' | 'red' | 'violet';
  size?: 'sm' | 'md';
  className?: string;
}

const variants = {
  default:  'bg-gray-100 text-gray-600 border-gray-200',
  brand:    'bg-blue-50 text-blue-700 border-blue-200',
  cyan:     'bg-cyan-50 text-cyan-700 border-cyan-200',
  emerald:  'bg-emerald-50 text-emerald-700 border-emerald-200',
  amber:    'bg-amber-50 text-amber-700 border-amber-200',
  red:      'bg-red-50 text-red-700 border-red-200',
  violet:   'bg-violet-50 text-violet-700 border-violet-200',
};

const sizes = {
  sm: 'px-2 py-0.5 text-xs',
  md: 'px-2.5 py-1 text-xs',
};

export function Badge({ children, variant = 'default', size = 'sm', className }: BadgeProps) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full border font-medium',
        variants[variant],
        sizes[size],
        className
      )}
    >
      {children}
    </span>
  );
}
