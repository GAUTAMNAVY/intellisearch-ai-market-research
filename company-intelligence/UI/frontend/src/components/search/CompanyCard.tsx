import { useNavigate } from 'react-router-dom';
import { MapPin, Users, Calendar, Globe, ExternalLink } from 'lucide-react';
import { motion } from 'framer-motion';
import type { Company } from '@/types';
import { Badge } from '@/components/ui/Badge';
import { cn, qualityBg, truncate } from '@/lib/utils';

interface CompanyCardProps {
  company: Company;
  index?: number;
}

export function CompanyCard({ company, index = 0 }: CompanyCardProps) {
  const navigate = useNavigate();

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2, delay: index * 0.03 }}
      onClick={() => navigate(`/company/${company.id}`)}
      className={cn(
        'group cursor-pointer rounded-xl border border-gray-200 bg-white p-5',
        'transition-all duration-200 hover:border-brand-300 hover:shadow-card-hover shadow-card',
        'hover:-translate-y-0.5'
      )}
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="min-w-0">
          <h3 className="font-semibold text-gray-900 group-hover:text-brand-700 truncate leading-tight text-sm">
            {company.name}
          </h3>
          {company.sub_industry && (
            <p className="text-xs text-brand-600 mt-0.5 truncate">{company.sub_industry}</p>
          )}
        </div>
        <span
          className={cn(
            'flex-shrink-0 rounded-lg px-2 py-0.5 text-xs font-bold border tabular-nums',
            qualityBg(company.data_quality_score)
          )}
        >
          {company.data_quality_score}
        </span>
      </div>

      {/* Description */}
      {company.description && (
        <p className="text-xs text-gray-500 leading-relaxed mb-3">
          {truncate(company.description, 130)}
        </p>
      )}

      {/* Meta row */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-gray-400 mb-3">
        {(company.hq_city || company.hq_country) && (
          <span className="flex items-center gap-1">
            <MapPin className="h-3 w-3 flex-shrink-0" />
            {[company.hq_city, company.hq_country].filter(Boolean).join(', ')}
          </span>
        )}
        {company.employee_range && (
          <span className="flex items-center gap-1">
            <Users className="h-3 w-3 flex-shrink-0" />
            {company.employee_range}
          </span>
        )}
        {company.founded_year && (
          <span className="flex items-center gap-1">
            <Calendar className="h-3 w-3 flex-shrink-0" />
            Est. {company.founded_year}
          </span>
        )}
      </div>

      {/* Tags */}
      <div className="flex flex-wrap gap-1.5">
        {company.macro_industry && (
          <Badge variant="brand">{company.macro_industry}</Badge>
        )}
        {company.is_b2b && (
          <Badge variant="cyan">B2B</Badge>
        )}
        {company.niche_keywords.slice(0, 2).map((kw) => (
          <Badge key={kw} variant="default">{kw}</Badge>
        ))}
      </div>

      {/* Website link */}
      {company.website && (
        <div
          className="mt-3 flex items-center gap-1 text-xs text-gray-400 group-hover:text-brand-600 transition-colors"
          onClick={(e) => {
            e.stopPropagation();
            const url = /^https?:\/\//i.test(company.website ?? '') ? company.website : undefined;
            if (url) window.open(url, '_blank', 'noopener,noreferrer');
          }}
        >
          <Globe className="h-3 w-3" />
          <span className="truncate">{company.website.replace(/^https?:\/\/(www\.)?/, '')}</span>
          <ExternalLink className="h-3 w-3 flex-shrink-0" />
        </div>
      )}
    </motion.div>
  );
}
