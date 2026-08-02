import { useParams, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  ArrowLeft, Globe, MapPin, Users, Calendar, ExternalLink,
  Tag, Building2, TrendingUp, Search
} from 'lucide-react';
import { Layout } from '@/components/layout/Layout';
import { Badge } from '@/components/ui/Badge';
import { CompanyCard } from '@/components/search/CompanyCard';
import { Skeleton } from '@/components/ui/Skeleton';
import { companiesApi } from '@/api/companies';
import { cn, qualityBg } from '@/lib/utils';

function InfoRow({ icon, label, value }: { icon: React.ReactNode; label: string; value?: string | number | boolean | null }) {
  if (value === null || value === undefined || value === '') return null;
  return (
    <div className="flex items-start gap-3 py-2 border-b border-gray-100 last:border-0">
      <div className="mt-0.5 text-gray-400 flex-shrink-0">{icon}</div>
      <div className="min-w-0">
        <p className="text-xs text-gray-400 mb-0.5">{label}</p>
        <p className="text-sm text-gray-800 break-words">
          {typeof value === 'boolean' ? (value ? 'Yes' : 'No') : String(value)}
        </p>
      </div>
    </div>
  );
}

export function CompanyDetailPage() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const { data: company, isLoading, isError } = useQuery({
    queryKey: ['company', id],
    queryFn: () => companiesApi.getById(id!),
    enabled: !!id,
  });

  const { data: similar } = useQuery({
    queryKey: ['similar', id],
    queryFn: () => companiesApi.getSimilar(id!),
    enabled: !!id,
  });

  if (isError) {
    return (
      <Layout>
        <div className="py-20 text-center">
          <p className="text-gray-500">Company not found.</p>
          <button onClick={() => navigate('/search')} className="mt-3 text-sm text-brand-600 hover:underline">
            ← Back to search
          </button>
        </div>
      </Layout>
    );
  }

  return (
    <Layout>
      {/* Back */}
      <button
        onClick={() => navigate(-1)}
        className="mb-5 flex items-center gap-1.5 text-sm text-gray-400 hover:text-gray-700 transition-colors group"
      >
        <ArrowLeft className="h-4 w-4 group-hover:-translate-x-0.5 transition-transform" />
        Back to results
      </button>

      {isLoading ? (
        <div className="space-y-4">
          <Skeleton className="h-10 w-80" />
          <Skeleton className="h-4 w-56" />
          <Skeleton className="h-32 w-full" />
        </div>
      ) : company ? (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
          {/* Header */}
          <div className="mb-6 flex items-start justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">{company.name}</h1>
              {company.sub_industry && (
                <p className="mt-1 text-brand-600 text-sm">{company.sub_industry}</p>
              )}
            </div>
            <div className="flex flex-col items-end gap-2 flex-shrink-0">
              <span className={cn('rounded-xl border px-3 py-1 text-sm font-bold tabular-nums', qualityBg(company.data_quality_score))}>
                {company.data_quality_score} / 100
              </span>
              <span className="text-xs text-gray-400">quality score</span>
            </div>
          </div>

          {/* Tags */}
          <div className="flex flex-wrap gap-2 mb-6">
            {company.macro_industry && <Badge variant="brand">{company.macro_industry}</Badge>}
            {company.is_b2b && <Badge variant="cyan">B2B</Badge>}
          </div>

          {/* Main grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {/* Left: Description + Keywords */}
            <div className="lg:col-span-2 space-y-5">
              {/* Description */}
              {company.description && (
                <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
                  <h2 className="text-sm font-semibold text-gray-800 mb-3">About</h2>
                  <p className="text-sm text-gray-500 leading-relaxed">{company.description}</p>
                </div>
              )}

              {/* Keywords */}
              {company.niche_keywords.length > 0 && (
                <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
                  <h2 className="text-sm font-semibold text-gray-800 mb-3 flex items-center gap-2">
                    <Tag className="h-4 w-4 text-cyan-500" />
                    Niche Keywords
                  </h2>
                  <div className="flex flex-wrap gap-2">
                    {company.niche_keywords.map((kw) => (
                      <Badge key={kw} variant="cyan">{kw}</Badge>
                    ))}
                  </div>
                </div>
              )}

              {/* Taxonomy */}
              {company.taxonomy_score !== undefined && company.taxonomy_score !== null && (
                <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
                  <h2 className="text-sm font-semibold text-gray-800 mb-3 flex items-center gap-2">
                    <Search className="h-4 w-4 text-brand-600" />
                    Taxonomy Score
                  </h2>
                  <div className="flex items-center gap-3">
                    <div className="flex-1 h-2 rounded-full bg-gray-100">
                      <div
                        className="h-2 rounded-full bg-gradient-to-r from-brand-500 to-cyan-500"
                        style={{ width: `${Math.min(100, company.taxonomy_score * 100)}%` }}
                      />
                    </div>
                    <span className="text-sm font-mono text-gray-700 tabular-nums">
                      {(company.taxonomy_score * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Right: Info panel */}
            <div className="space-y-5">
              <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
                <h2 className="text-sm font-semibold text-gray-800 mb-3">Company Info</h2>
                <div>
                  <InfoRow icon={<Building2 className="h-4 w-4" />} label="Industry" value={company.macro_industry} />
                  <InfoRow icon={<MapPin className="h-4 w-4" />} label="Headquarters" value={[company.hq_city, company.hq_country].filter(Boolean).join(', ')} />
                  <InfoRow icon={<Users className="h-4 w-4" />} label="Employees" value={company.employee_range} />
                  <InfoRow icon={<Calendar className="h-4 w-4" />} label="Founded" value={company.founded_year} />
                  <InfoRow icon={<TrendingUp className="h-4 w-4" />} label="B2B Company" value={company.is_b2b} />
                </div>

                {company.website && /^https?:\/\//i.test(company.website) && (
                  <a
                    href={company.website}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-4 flex items-center gap-2 rounded-lg border border-brand-200 bg-brand-50 px-3 py-2.5 text-sm text-brand-700 hover:bg-brand-100 transition-colors"
                  >
                    <Globe className="h-4 w-4 flex-shrink-0" />
                    <span className="truncate">{company.website.replace(/^https?:\/\/(www\.)?/, '')}</span>
                    <ExternalLink className="h-3.5 w-3.5 flex-shrink-0 ml-auto" />
                  </a>
                )}
              </div>
            </div>
          </div>

          {/* Similar companies */}
          {similar && similar.length > 0 && (
            <div className="mt-8">
              <h2 className="text-sm font-semibold text-gray-800 mb-4">Similar Companies</h2>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                {similar.map((c, i) => (
                  <CompanyCard key={c.id} company={c} index={i} />
                ))}
              </div>
            </div>
          )}
        </motion.div>
      ) : null}
    </Layout>
  );
}
