import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import type { IndustryCount } from '@/types';

interface IndustryChartProps {
  data: IndustryCount[];
  title?: string;
}

const COLORS = ['#2563eb', '#7c3aed', '#0891b2', '#059669', '#d97706', '#dc2626', '#db2777', '#0d9488'];

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-3 py-2 shadow-lg text-xs">
      <p className="font-semibold text-gray-800">{payload[0].payload.industry}</p>
      <p className="text-brand-600">{payload[0].value} companies ({payload[0].payload.percentage}%)</p>
    </div>
  );
};

export function IndustryChart({ data, title = 'Companies by Industry' }: IndustryChartProps) {
  const truncated = data.slice(0, 8);

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
      <h3 className="mb-4 text-sm font-semibold text-gray-800">{title}</h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={truncated} margin={{ top: 0, right: 0, left: -20, bottom: 40 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={false} />
          <XAxis
            dataKey="industry"
            tick={{ fontSize: 10, fill: '#6b7280' }}
            angle={-35}
            textAnchor="end"
            interval={0}
          />
          <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(37,99,235,0.06)' }} />
          <Bar dataKey="count" radius={[4, 4, 0, 0]}>
            {truncated.map((_, i) => (
              <Cell key={i} fill={COLORS[i % COLORS.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
