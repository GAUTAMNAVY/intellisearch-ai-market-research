import { PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import type { EmployeeRangeCount } from '@/types';

const COLORS = ['#2563eb', '#7c3aed', '#0891b2', '#059669', '#d97706', '#dc2626'];

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-3 py-2 shadow-lg text-xs">
      <p className="font-semibold text-gray-800">{payload[0].name}</p>
      <p style={{ color: payload[0].payload.fill }}>{payload[0].value} companies</p>
    </div>
  );
};

interface EmployeeChartProps {
  data: EmployeeRangeCount[];
}

export function EmployeeChart({ data }: EmployeeChartProps) {
  const chartData = data.map((d, i) => ({ name: d.range, value: d.count, fill: COLORS[i % COLORS.length] }));
  const total = data.reduce((s, d) => s + d.count, 0);

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-card">
      <h3 className="mb-4 text-sm font-semibold text-gray-800">Employee Range Distribution</h3>
      <div className="flex items-center gap-6">
        <ResponsiveContainer width={160} height={160}>
          <PieChart>
            <Pie
              data={chartData}
              cx="50%"
              cy="50%"
              innerRadius={45}
              outerRadius={72}
              paddingAngle={2}
              dataKey="value"
            >
              {chartData.map((entry, i) => (
                <Cell key={i} fill={entry.fill} />
              ))}
            </Pie>
            <Tooltip content={<CustomTooltip />} />
          </PieChart>
        </ResponsiveContainer>
        <div className="flex-1 space-y-2">
          {chartData.map((d) => (
            <div key={d.name} className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-1.5">
                <div className="h-2 w-2 rounded-full flex-shrink-0" style={{ background: d.fill }} />
                <span className="text-gray-500">{d.name}</span>
              </div>
              <span className="text-gray-700 font-medium tabular-nums">
                {d.value} <span className="text-gray-400">({total > 0 ? Math.round(d.value / total * 100) : 0}%)</span>
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
