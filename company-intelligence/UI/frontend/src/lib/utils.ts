import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatNumber(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return n.toString();
}

export function qualityColor(score: number): string {
  if (score >= 86) return 'text-emerald-600';
  if (score >= 71) return 'text-brand-600';
  if (score >= 51) return 'text-amber-600';
  return 'text-red-600';
}

export function qualityBg(score: number): string {
  if (score >= 86) return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  if (score >= 71) return 'bg-blue-50 text-blue-700 border-blue-200';
  if (score >= 51) return 'bg-amber-50 text-amber-700 border-amber-200';
  return 'bg-red-50 text-red-700 border-red-200';
}

export function tierLabel(tier?: number): string {
  if (tier === 1) return 'Rule-Based';
  if (tier === 2) return 'NLP/spaCy';
  if (tier === 3) return 'LLM';
  return 'Unknown';
}

export function tierColor(tier?: number): string {
  if (tier === 1) return 'bg-cyan-50 text-cyan-700 border-cyan-200';
  if (tier === 2) return 'bg-violet-50 text-violet-700 border-violet-200';
  if (tier === 3) return 'bg-rose-50 text-rose-700 border-rose-200';
  return 'bg-gray-100 text-gray-600 border-gray-200';
}

export function truncate(str: string, maxLen: number): string {
  if (!str) return '';
  return str.length > maxLen ? str.slice(0, maxLen) + '…' : str;
}

export function timeAgo(dateStr: string): string {
  const diff = Date.now() - new Date(dateStr).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}
