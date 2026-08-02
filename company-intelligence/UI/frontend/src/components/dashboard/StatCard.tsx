import { ReactNode } from 'react';
import { motion } from 'framer-motion';
import { cn } from '@/lib/utils';

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: ReactNode;
  trend?: { value: number; label: string };
  color?: 'brand' | 'cyan' | 'emerald' | 'amber' | 'violet';
  index?: number;
}

const colorMap = {
  brand:   { icon: 'bg-blue-50 text-blue-600' },
  cyan:    { icon: 'bg-cyan-50 text-cyan-600' },
  emerald: { icon: 'bg-emerald-50 text-emerald-600' },
  amber:   { icon: 'bg-amber-50 text-amber-600' },
  violet:  { icon: 'bg-violet-50 text-violet-600' },
};

export function StatCard({ title, value, subtitle, icon, trend, color = 'brand', index = 0 }: StatCardProps) {
  const colors = colorMap[color];

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay: index * 0.06 }}
      className="rounded-xl border border-gray-200 bg-white p-5 shadow-card"
    >
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium text-gray-500 uppercase tracking-wide">{title}</p>
          <p className="mt-1.5 text-2xl font-bold text-gray-900 tabular-nums">{value}</p>
          {subtitle && <p className="mt-0.5 text-xs text-gray-400">{subtitle}</p>}
          {trend && (
            <p className={cn('mt-1.5 text-xs font-medium', trend.value >= 0 ? 'text-emerald-600' : 'text-red-500')}>
              {trend.value >= 0 ? '↑' : '↓'} {Math.abs(trend.value)}% {trend.label}
            </p>
          )}
        </div>
        <div className={cn('rounded-xl p-2.5', colors.icon)}>
          {icon}
        </div>
      </div>
    </motion.div>
  );
}
