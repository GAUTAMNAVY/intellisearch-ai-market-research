import { cn } from '@/lib/utils';

interface SkeletonProps {
  className?: string;
}

export function Skeleton({ className }: SkeletonProps) {
  return (
    <div
      className={cn(
        'rounded-lg bg-[length:200%_100%] animate-shimmer',
        className
      )}
    />
  );
}

export function CompanyCardSkeleton() {
  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 space-y-3 shadow-card">
      <div className="flex items-start justify-between">
        <Skeleton className="h-5 w-48 bg-gray-100" />
        <Skeleton className="h-6 w-12 rounded-full bg-gray-100" />
      </div>
      <Skeleton className="h-3 w-32 bg-gray-100" />
      <Skeleton className="h-3 w-full bg-gray-100" />
      <Skeleton className="h-3 w-5/6 bg-gray-100" />
      <div className="flex gap-2 pt-1">
        <Skeleton className="h-5 w-20 rounded-full bg-gray-100" />
        <Skeleton className="h-5 w-16 rounded-full bg-gray-100" />
        <Skeleton className="h-5 w-24 rounded-full bg-gray-100" />
      </div>
    </div>
  );
}
