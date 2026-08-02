import { cn } from '@/lib/utils';

interface ResearchwireLogoProps {
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

const sizes = {
  sm: 'text-base',
  md: 'text-lg',
  lg: 'text-2xl',
};

export function ResearchwireLogo({ size = 'md', className }: ResearchwireLogoProps) {
  return (
    <span className={cn('font-bold tracking-tight select-none', sizes[size], className)}>
      <span className="text-brand-700">research</span>
      <span className="text-gray-400 font-normal">wire</span>
    </span>
  );
}
