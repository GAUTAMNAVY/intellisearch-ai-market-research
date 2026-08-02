import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Search, BarChart2, Database, Cpu, Globe, ArrowRight, Zap, Shield, TrendingUp } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { ResearchwireLogo } from '@/components/ui/ResearchwireLogo';

const features = [
  {
    icon: Search,
    title: 'Hybrid Semantic Search',
    desc: 'BM25 keyword + vector similarity search over thousands of companies with sub-100ms response.',
    color: 'brand',
  },
  {
    icon: Cpu,
    title: '3-Tier Extraction',
    desc: 'Rule-based, NLP/spaCy, and LLM (GPT-4o mini) extraction pipeline for maximum data coverage.',
    color: 'cyan',
  },
  {
    icon: BarChart2,
    title: 'Analytics Dashboard',
    desc: 'Live charts for industry distribution, geography, employee ranges, and data quality metrics.',
    color: 'emerald',
  },
  {
    icon: Database,
    title: 'Rich Company Profiles',
    desc: 'Structured data: sub-industries, niche keywords, SIC codes, contacts, and quality scores.',
    color: 'violet',
  },
  {
    icon: Globe,
    title: 'Multi-country Coverage',
    desc: 'Companies spanning India, US, UK, Singapore, and more with geolocation filtering.',
    color: 'amber',
  },
  {
    icon: Shield,
    title: 'Secure by Default',
    desc: 'JWT authentication via httpOnly cookies with CSRF double-submit protection built in.',
    color: 'brand',
  },
];

const colorMap: Record<string, string> = {
  brand:   'bg-blue-50 text-blue-600',
  cyan:    'bg-cyan-50 text-cyan-600',
  emerald: 'bg-emerald-50 text-emerald-600',
  violet:  'bg-violet-50 text-violet-600',
  amber:   'bg-amber-50 text-amber-600',
};

const stats = [
  { value: '80+', label: 'Companies indexed' },
  { value: '15+', label: 'Sub-industries' },
  { value: '3-tier', label: 'Extraction pipeline' },
  { value: '<100ms', label: 'Search latency' },
];

export function LandingPage() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-white">
      {/* Hero */}
      <div className="relative overflow-hidden bg-gradient-to-b from-gray-50 to-white">
        <div className="absolute top-0 left-1/2 -translate-x-1/2 h-96 w-96 rounded-full bg-brand-600/5 blur-3xl pointer-events-none" />

        <div className="relative mx-auto max-w-4xl px-4 pt-20 pb-16 text-center">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <div className="mb-6 flex justify-center">
              <ResearchwireLogo size="lg" />
            </div>

            <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-brand-200 bg-brand-50 px-4 py-1.5 text-xs font-medium text-brand-700">
              <Zap className="h-3 w-3" />
              Company Intelligence Platform
            </div>

            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold text-gray-900 leading-tight mb-6">
              Search &{' '}
              <span className="bg-gradient-to-r from-brand-600 to-cyan-500 bg-clip-text text-transparent">
                Discover
              </span>
              <br />
              Companies Globally
            </h1>

            <p className="mx-auto max-w-2xl text-base sm:text-lg text-gray-500 mb-8 leading-relaxed">
              A production-grade intelligence platform with AI-powered search, 3-tier data extraction,
              rich company profiles, and real-time analytics.
            </p>

            <div className="flex flex-col sm:flex-row items-center justify-center gap-3">
              <Button
                size="lg"
                onClick={() => navigate('/search')}
                className="gap-2 w-full sm:w-auto"
              >
                <Search className="h-4 w-4" />
                Start Searching
                <ArrowRight className="h-4 w-4" />
              </Button>
              <Button
                variant="secondary"
                size="lg"
                onClick={() => navigate('/dashboard')}
                className="gap-2 w-full sm:w-auto"
              >
                <BarChart2 className="h-4 w-4" />
                View Dashboard
              </Button>
            </div>
          </motion.div>

          {/* Quick stats */}
          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="mt-14 grid grid-cols-2 sm:grid-cols-4 gap-4"
          >
            {stats.map((s) => (
              <div key={s.label} className="rounded-xl border border-gray-200 bg-white p-4 shadow-card">
                <div className="text-2xl font-bold text-gray-900 tabular-nums">{s.value}</div>
                <div className="text-xs text-gray-400 mt-0.5">{s.label}</div>
              </div>
            ))}
          </motion.div>
        </div>
      </div>

      {/* Search preview */}
      <motion.div
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.3 }}
        className="mx-auto max-w-2xl px-4 pb-16"
      >
        <div
          onClick={() => navigate('/search')}
          className="flex items-center gap-3 cursor-pointer rounded-2xl border border-gray-200 bg-white px-5 py-4 shadow-card hover:border-brand-300 hover:shadow-card-hover transition-all group"
        >
          <Search className="h-5 w-5 text-gray-400 group-hover:text-brand-600 transition-colors" />
          <span className="flex-1 text-sm text-gray-400">
            Try: "cloud ERP software", "automotive software pune", "B2B SaaS Chennai"…
          </span>
          <span className="rounded-lg border border-gray-200 bg-gray-50 px-2 py-0.5 text-xs text-gray-400">
            ↵
          </span>
        </div>
      </motion.div>

      {/* Features */}
      <div className="mx-auto max-w-6xl px-4 pb-20">
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.5, delay: 0.4 }}
          className="text-center mb-10"
        >
          <h2 className="text-2xl font-bold text-gray-900 mb-2">Everything you need</h2>
          <p className="text-sm text-gray-400">Production-grade stack · FastAPI + React + PostgreSQL · JWT Auth</p>
        </motion.div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {features.map((f, i) => (
            <motion.div
              key={f.title}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3, delay: 0.4 + i * 0.06 }}
              className="rounded-xl border border-gray-200 bg-white p-5 hover:border-gray-300 hover:shadow-card transition-all shadow-sm"
            >
              <div className={`mb-3 inline-flex rounded-lg p-2 ${colorMap[f.color]}`}>
                <f.icon className="h-4 w-4" />
              </div>
              <h3 className="font-semibold text-gray-800 mb-1.5 text-sm">{f.title}</h3>
              <p className="text-xs text-gray-400 leading-relaxed">{f.desc}</p>
            </motion.div>
          ))}
        </div>
      </div>

      {/* CTA */}
      <div className="border-t border-gray-100 bg-gray-50">
        <div className="mx-auto max-w-2xl px-4 py-14 text-center">
          <h2 className="text-xl font-bold text-gray-900 mb-3">Ready to explore?</h2>
          <p className="text-sm text-gray-400 mb-6">
            Demo credentials: <span className="text-brand-600 font-mono">analyst@company-intel.com</span> / <span className="font-mono text-brand-600">analyst123</span>
          </p>
          <div className="flex justify-center gap-3">
            <Button onClick={() => navigate('/login')} className="gap-2">
              Sign In
              <ArrowRight className="h-4 w-4" />
            </Button>
            <Button variant="secondary" onClick={() => navigate('/search')} className="gap-2">
              <Search className="h-4 w-4" />
              Browse without login
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
