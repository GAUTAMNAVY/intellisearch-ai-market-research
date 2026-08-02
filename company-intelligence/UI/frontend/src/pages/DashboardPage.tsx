import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { Building2, Globe, BarChart2, Star, Cpu, TrendingUp, Wifi } from 'lucide-react';
import { Layout } from '@/components/layout/Layout';
import { StatCard } from '@/components/dashboard/StatCard';
import { IndustryChart } from '@/components/dashboard/IndustryChart';
import { CountryChart } from '@/components/dashboard/CountryChart';
import { EmployeeChart } from '@/components/dashboard/EmployeeChart';
import { QualityDistribution } from '@/components/dashboard/QualityDistribution';
import { PipelineStatus } from '@/components/dashboard/PipelineStatus';
import { RecentSearches } from '@/components/dashboard/RecentSearches';
import { Skeleton } from '@/components/ui/Skeleton';
import { analyticsApi } from '@/api/analytics';

function DashboardSkeleton() {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Skeleton key={i} className="h-28 rounded-xl" />
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Skeleton className="h-64 rounded-xl" />
        <Skeleton className="h-64 rounded-xl" />
      </div>
    </div>
  );
}

export function DashboardPage() {
  const { data, isLoading, isError } = useQuery({
    queryKey: ['dashboard'],
    queryFn: analyticsApi.dashboard,
    staleTime: 60_000,
  });

  if (isLoading) return <Layout><DashboardSkeleton /></Layout>;

  if (isError || !data) {
    return (
      <Layout>
        <div className="py-20 text-center">
          <p className="text-gray-500 text-sm">Unable to load dashboard. Make sure the backend is running.</p>
          <p className="text-xs text-gray-400 mt-1">Backend: <code className="text-brand-600">http://localhost:8001</code></p>
        </div>
      </Layout>
    );
  }

  const o = data.overview;

  return (
    <Layout>
      {/* Page header */}
      <div className="mb-6">
        <h1 className="text-xl font-bold text-gray-900 flex items-center gap-2">
          <BarChart2 className="h-5 w-5 text-brand-600" />
          Analytics Dashboard
        </h1>
        <p className="text-sm text-gray-400 mt-0.5">
          Real-time metrics for the ResearchWire Intelligence Platform
        </p>
      </div>

      {/* KPI Stats */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-5">
        <StatCard
          title="Total Companies"
          value={o.total_companies.toLocaleString()}
          icon={<Building2 className="h-5 w-5" />}
          color="brand"
          index={0}
        />
        <StatCard
          title="Industries"
          value={o.total_industries}
          subtitle="macro-industries"
          icon={<BarChart2 className="h-5 w-5" />}
          color="cyan"
          index={1}
        />
        <StatCard
          title="Countries"
          value={o.total_countries}
          subtitle="covered"
          icon={<Globe className="h-5 w-5" />}
          color="emerald"
          index={2}
        />
        <StatCard
          title="Avg Quality"
          value={`${o.avg_quality_score}`}
          subtitle="out of 100"
          icon={<Star className="h-5 w-5" />}
          color="amber"
          index={3}
        />
      </div>

      {/* Secondary stats */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
        <StatCard
          title="B2B Companies"
          value={`${o.b2b_percentage}%`}
          subtitle="of total"
          icon={<TrendingUp className="h-5 w-5" />}
          color="violet"
          index={4}
        />
        <StatCard
          title="Have Website"
          value={o.companies_with_website}
          icon={<Wifi className="h-5 w-5" />}
          color="brand"
          index={5}
        />
        <StatCard
          title="ES Indexed"
          value={o.indexed_in_es}
          subtitle="in Elasticsearch"
          icon={<Cpu className="h-5 w-5" />}
          color="cyan"
          index={6}
        />
      </div>

      {/* Charts row 1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <IndustryChart data={data.by_macro_industry} />
        <CountryChart data={data.by_country} />
      </div>

      {/* Charts row 2 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <EmployeeChart data={data.by_employee_range} />
        <QualityDistribution data={data.quality_distribution} />
      </div>

      {/* Sub-industry table */}
      <div className="rounded-xl border border-gray-200 bg-white p-5 mb-4 shadow-card">
        <h3 className="mb-4 text-sm font-semibold text-gray-800">Top Sub-Industries</h3>
        <div className="space-y-2">
          {data.by_sub_industry.slice(0, 10).map((item, i) => (
            <div key={item.industry} className="flex items-center gap-3">
              <span className="w-5 text-xs text-gray-400 tabular-nums">{i + 1}</span>
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs text-gray-700 truncate">{item.industry}</span>
                  <span className="text-xs text-gray-400 tabular-nums ml-2 flex-shrink-0">
                    {item.count} ({item.percentage}%)
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-gray-100">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${item.percentage}%` }}
                    transition={{ duration: 0.6, delay: i * 0.05 }}
                    className="h-full rounded-full bg-gradient-to-r from-brand-600 to-brand-400"
                    style={{ maxWidth: '100%' }}
                  />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Bottom row: Pipeline + Recent Searches */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <PipelineStatus phases={data.pipeline_phases} />
        <RecentSearches searches={data.recent_searches} />
      </div>
    </Layout>
  );
}
