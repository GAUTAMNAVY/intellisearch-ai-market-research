import { CheckCircle2, Clock, AlertCircle, Zap } from 'lucide-react';
import type { PipelinePhase } from '@/types';
import { cn } from '@/lib/utils';

const statusConfig = {
  complete: { icon: CheckCircle2, color: 'text-emerald-600', bg: 'bg-emerald-50',  label: 'Complete' },
  active:   { icon: Zap,          color: 'text-brand-600',   bg: 'bg-blue-50',     label: 'Active' },
  partial:  { icon: AlertCircle,  color: 'text-amber-600',   bg: 'bg-amber-50',    label: 'Partial' },
  pending:  { icon: Clock,        color: 'text-gray-400',    bg: 'bg-gray-100',    label: 'Pending' },
};

interface PipelineStatusProps {
  phases: PipelinePhase[];
}

export function PipelineStatus({ phases }: PipelineStatusProps) {
  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
      <h3 className="mb-4 text-sm font-semibold text-gray-800">Pipeline Status</h3>
      <div className="space-y-2">
        {phases.map((phase, i) => {
          const cfg = statusConfig[phase.status as keyof typeof statusConfig] ?? statusConfig.pending;
          const Icon = cfg.icon;
          return (
            <div key={phase.phase} className="flex items-center gap-3">
              <div className="flex flex-col items-center">
                <div className={cn('rounded-full p-1', cfg.bg)}>
                  <Icon className={cn('h-3.5 w-3.5', cfg.color)} />
                </div>
                {i < phases.length - 1 && (
                  <div className="mt-1 w-px h-3 bg-gray-200" />
                )}
              </div>
              <div className="flex-1 min-w-0 pb-2">
                <div className="flex items-center justify-between">
                  <span className={cn('text-xs font-medium', cfg.color)}>
                    Phase {phase.phase}: {phase.name}
                  </span>
                  {phase.count > 0 && (
                    <span className="text-xs text-gray-400 tabular-nums">{phase.count.toLocaleString()}</span>
                  )}
                </div>
                <p className="text-xs text-gray-400 truncate mt-0.5">{phase.description}</p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
