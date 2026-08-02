import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import type { CountryCount } from '@/types';

interface CountryChartProps {
  data: CountryCount[];
}

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-3 py-2 shadow-lg text-xs">
      <p className="font-semibold text-gray-800">{payload[0].payload.country}</p>
      <p className="text-cyan-600">{payload[0].value} companies</p>
    </div>
  );
};

export function CountryChart({ data }: CountryChartProps) {
  const top = data.slice(0, 10);

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
      <h3 className="mb-4 text-sm font-semibold text-gray-800">Companies by Country</h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={top} layout="vertical" margin={{ top: 0, right: 20, left: 20, bottom: 0 }}>
          <XAxis type="number" tick={{ fontSize: 10, fill: '#6b7280' }} />
          <YAxis type="category" dataKey="country" tick={{ fontSize: 10, fill: '#374151' }} width={60} />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(8,145,178,0.06)' }} />
          <Bar dataKey="count" radius={[0, 4, 4, 0]} fill="#0891b2" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
