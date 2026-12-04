import React, { useEffect, useState } from "react";
import { Activity, CheckCircle2, Database, Layers, Lock } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import MetricCard from "../components/MetricCard";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { useAsyncData } from "../hooks/useAsyncData";
import { formatCurrency, formatNumber } from "../utils/formatters";

export default function DatasetExplorerPage() {
  const [classFilter, setClassFilter] = useState("all");
  const [limit, setLimit] = useState(25);
  const [previewRows, setPreviewRows] = useState([]);
  const [previewError, setPreviewError] = useState(null);

  const { data, loading, error } = useAsyncData(() => api.getDatasetStats(), []);

  useEffect(() => {
    api
      .getDatasetPreview(classFilter, limit)
      .then((res) => {
        setPreviewRows(res.rows || []);
        setPreviewError(null);
      })
      .catch((err) => setPreviewError(err?.message || "Failed to load transaction preview."));
  }, [classFilter, limit]);

  if (loading) {
    return <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-6 text-sm text-[#A1A1AA]">Loading dataset intelligence...</div>;
  }
  if (error) {
    return <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-6 text-sm text-[#F87171]">{error}</div>;
  }

  const sum = data.summary;
  const amt = data.amount_distribution;

  const classDistData = [
    {
      name: "Legitimate (0)",
      count: sum.legit_count,
      logCount: Number(Math.log10(Math.max(1, sum.legit_count)).toFixed(3)),
      pct: `${sum.legit_percentage.toFixed(2)}%`,
      fill: "#60A5FA",
    },
    {
      name: "Fraudulent (1)",
      count: sum.fraud_count,
      logCount: Number(Math.log10(Math.max(1, sum.fraud_count)).toFixed(3)),
      pct: `${sum.fraud_percentage.toFixed(4)}%`,
      fill: "#F87171",
    },
  ];

  const statRows = [
    ["Count", formatNumber(amt.legitimate_stats.count), formatNumber(amt.fraud_stats.count)],
    ["Minimum", formatCurrency(amt.legitimate_stats.min), formatCurrency(amt.fraud_stats.min)],
    ["25th Percentile", formatCurrency(amt.legitimate_stats.q25), formatCurrency(amt.fraud_stats.q25)],
    ["Median", formatCurrency(amt.legitimate_stats.median), formatCurrency(amt.fraud_stats.median)],
    ["Mean", formatCurrency(amt.legitimate_stats.mean), formatCurrency(amt.fraud_stats.mean)],
    ["75th Percentile", formatCurrency(amt.legitimate_stats.q75), formatCurrency(amt.fraud_stats.q75)],
    ["Maximum", formatCurrency(amt.legitimate_stats.max), formatCurrency(amt.fraud_stats.max)],
  ];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="DATASET INTELLIGENCE"
        title="Dataset Explorer"
        subtitle="Inspecting the Kaggle European Cardholders benchmark (284,807 transactions across 30 numerical features and binary fraud labels)."
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        <MetricCard label="Total Records" value={formatNumber(sum.total_rows)} sub="48-hour continuous window" icon={Database} />
        <MetricCard label="Input Features" value={sum.total_columns - 1} sub="+1 binary target (Class)" icon={Layers} valueClassName="text-[#C4B5FD]" />
        <MetricCard label="Missing Values" value={formatNumber(sum.missing_values)} sub="100% schema completeness" icon={CheckCircle2} valueClassName="text-[#4ADE80]" />
        <MetricCard label="Duplicate Rows" value={formatNumber(sum.duplicate_rows)} sub="Retained to preserve dynamics" icon={Activity} valueClassName="text-[#A1A1AA]" />
      </div>

      {/* Class Distribution & Feature Info */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">Class Distribution (Log Scale)</h3>
          <p className="text-xs text-[#71717A] mb-3">
            {sum.fraud_percentage.toFixed(4)}% fraud prevalence ({sum.imbalance_ratio} ratio)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classDistData} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#A1A1AA" fontSize={11} />
                <YAxis
                  domain={[0, 6]}
                  ticks={[1, 2, 3, 4, 5]}
                  tickFormatter={(v) => formatNumber(10 ** v)}
                  stroke="#71717A"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                  formatter={(_val, _name, item) => [`${formatNumber(item.payload.count)} (${item.payload.pct})`, "Transactions"]}
                />
                <Bar dataKey="logCount" name="Transactions (Log₁₀)" radius={[6, 6, 0, 0]} barSize={64}>
                  {classDistData.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F5F5F5]">
            <Lock className="w-4 h-4 text-indigo-300" />
            Feature Architecture & PCA Privacy
          </div>
          <p className="text-xs text-[#A1A1AA] leading-relaxed">
            Original cardholder attributes were transformed via Principal Component Analysis (PCA) for PCI-DSS privacy,
            leaving only <code className="text-[#E4E4E7]">Time</code> and <code className="text-[#E4E4E7]">Amount</code> in raw units.
          </p>
          <div className="space-y-2">
            {data.feature_descriptions.map((f) => (
              <div key={f.name} className="rounded-xl bg-[#19191E] border border-white/[0.06] p-3 text-xs">
                <div className="flex items-center justify-between mb-0.5">
                  <strong className="font-mono text-[#F5F5F5]">{f.name}</strong>
                  <span className="text-[11px] text-[#71717A]">{f.type}</span>
                </div>
                <p className="text-[#A1A1AA]">{f.description}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Amount Distribution & Stats */}
      <div className="grid grid-cols-1 lg:grid-cols-[1.35fr_1fr] gap-5">
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">
            Transaction Amount Density (Log₁₀ Scale)
          </h3>
          <p className="text-xs text-[#71717A] mb-3">
            Comparing normalized spending density across log-transformed Euro amounts.
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={amt.bins} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                <XAxis dataKey="label" stroke="#71717A" fontSize={10} interval={3} />
                <YAxis stroke="#71717A" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Area type="monotone" dataKey="legitimate_density" name="Legitimate" stroke="#60A5FA" fill="#60A5FA" fillOpacity={0.25} />
                <Area type="monotone" dataKey="fraud_density" name="Fraudulent" stroke="#F87171" fill="#F87171" fillOpacity={0.28} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#F5F5F5]">Amount Summary Statistics</h3>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#71717A]">
                <th className="pb-2 font-medium">Statistic</th>
                <th className="pb-2 font-medium text-right text-[#93C5FD]">Legitimate</th>
                <th className="pb-2 font-medium text-right text-[#F87171]">Fraudulent</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {statRows.map(([lbl, legVal, frVal]) => (
                <tr key={lbl}>
                  <td className="py-2 text-[#E4E4E7]">{lbl}</td>
                  <td className="py-2 font-mono text-right text-[#A1A1AA]">{legVal}</td>
                  <td className="py-2 font-mono text-right text-[#F5F5F5]">{frVal}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="rounded-xl bg-[#60A5FA]/10 border border-[#60A5FA]/20 p-3 text-xs text-[#A1A1AA] leading-relaxed">
            Median fraud amount ({formatCurrency(amt.fraud_stats.median)}) is lower than median legitimate spend (
            {formatCurrency(amt.legitimate_stats.median)}), consistent with small card-testing micro-charges.
          </div>
        </div>
      </div>

      {/* Transaction Preview Table */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-[#F5F5F5]">Interactive Transaction Preview</h3>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Number of preview rows"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="px-3 py-1.5 rounded-lg bg-[#111114] border border-white/[0.1] text-xs text-[#F5F5F5]"
            >
              {[10, 25, 50, 100].map((n) => (
                <option key={n} value={n}>
                  {n} rows
                </option>
              ))}
            </select>
            {[
              { id: "all", label: "All" },
              { id: "legitimate", label: "Legitimate (0)" },
              { id: "fraud", label: "Fraudulent (1)" },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setClassFilter(f.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border ${
                  classFilter === f.id
                    ? "bg-indigo-500/15 border-indigo-400/50 text-[#F5F5F5]"
                    : "bg-[#111114] border-white/[0.08] text-[#A1A1AA]"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {previewError && (
          <div role="alert" className="rounded-xl bg-[#F87171]/10 border border-[#F87171]/25 p-3 text-xs text-[#F87171]">
            {previewError}
          </div>
        )}

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] overflow-hidden">
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-xs text-left">
              <thead className="bg-[#19191E] text-[#A1A1AA] sticky top-0">
                <tr>
                  <th className="px-3 py-2.5 font-medium">Row</th>
                  <th className="px-3 py-2.5 font-medium">Time</th>
                  <th className="px-3 py-2.5 font-medium">Amount</th>
                  <th className="px-3 py-2.5 font-medium">V1</th>
                  <th className="px-3 py-2.5 font-medium">V4</th>
                  <th className="px-3 py-2.5 font-medium">V14</th>
                  <th className="px-3 py-2.5 font-medium">V17</th>
                  <th className="px-3 py-2.5 font-medium">Class</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {previewRows.map((row) => (
                  <tr key={row.row_index} className="hover:bg-white/[0.02]">
                    <td className="px-3 py-2 font-mono text-[#71717A]">#{row.row_index}</td>
                    <td className="px-3 py-2 font-mono text-[#A1A1AA]">{row.Time}</td>
                    <td className="px-3 py-2 font-mono text-[#F5F5F5]">{formatCurrency(row.Amount)}</td>
                    <td className="px-3 py-2 font-mono text-[#A1A1AA]">{row.V1.toFixed(3)}</td>
                    <td className="px-3 py-2 font-mono text-[#A1A1AA]">{row.V4.toFixed(3)}</td>
                    <td className="px-3 py-2 font-mono text-[#A1A1AA]">{row.V14.toFixed(3)}</td>
                    <td className="px-3 py-2 font-mono text-[#A1A1AA]">{row.V17.toFixed(3)}</td>
                    <td className="px-3 py-2">
                      <StatusPill variant={row.Class === 1 ? "fraud" : "legit"}>
                        {row.Class === 1 ? "Fraud (1)" : "Legit (0)"}
                      </StatusPill>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
