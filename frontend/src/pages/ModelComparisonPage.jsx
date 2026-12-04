import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ConfusionMatrixGrid from "../components/ConfusionMatrixGrid";
import MetricCard from "../components/MetricCard";
import PageHeader from "../components/PageHeader";
import { api } from "../services/api";
import { useAsyncData } from "../hooks/useAsyncData";
import { formatNumber, formatPercent } from "../utils/formatters";

export default function ModelComparisonPage() {
  const { data, loading, error } = useAsyncData(() => api.getModelMetrics(), []);

  if (loading) {
    return <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-6 text-sm text-[#A1A1AA]">Loading held-out model metrics...</div>;
  }
  if (error) {
    return <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-6 text-sm text-[#F87171]">{error}</div>;
  }

  const bal = data.models.balanced_lr;
  const base = data.models.baseline_lr;

  const barData = [
    { metric: "Precision", Standard: Number((base.precision * 100).toFixed(2)), Balanced: Number((bal.precision * 100).toFixed(2)) },
    { metric: "Recall", Standard: Number((base.recall * 100).toFixed(2)), Balanced: Number((bal.recall * 100).toFixed(2)) },
    { metric: "F1-Score", Standard: Number((base.f1_score * 100).toFixed(2)), Balanced: Number((bal.f1_score * 100).toFixed(2)) },
    { metric: "PR-AUC", Standard: Number((base.pr_auc * 100).toFixed(2)), Balanced: Number((bal.pr_auc * 100).toFixed(2)) },
    { metric: "ROC-AUC", Standard: Number((base.roc_auc * 100).toFixed(2)), Balanced: Number((bal.roc_auc * 100).toFixed(2)) },
  ];

  const comparisonRows = [
    ["Accuracy", formatPercent(base.accuracy), formatPercent(bal.accuracy)],
    ["Recall (Fraud Catch Rate)", formatPercent(base.recall), formatPercent(bal.recall)],
    ["Precision", formatPercent(base.precision), formatPercent(bal.precision)],
    ["F1-Score", base.f1_score.toFixed(4), bal.f1_score.toFixed(4)],
    ["PR-AUC (Average Precision)", base.pr_auc.toFixed(4), bal.pr_auc.toFixed(4)],
    ["ROC-AUC", base.roc_auc.toFixed(4), bal.roc_auc.toFixed(4)],
    ["True Positives (Caught Frauds)", formatNumber(base.tp), formatNumber(bal.tp)],
    ["False Negatives (Missed Frauds)", formatNumber(base.fn), formatNumber(bal.fn)],
    ["False Positives (False Alarms)", formatNumber(base.fp), formatNumber(bal.fp)],
  ];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="EMPIRICAL BENCHMARK"
        title="Model Comparison"
        subtitle={`Side-by-side held-out evaluation on N = ${formatNumber(data.test_set_size)} unseen transactions (${data.actual_frauds} fraud cases, threshold = 0.50).`}
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
        <MetricCard
          label="Balanced Recall"
          value={formatPercent(bal.recall)}
          sub={`+${((bal.recall - base.recall) * 100).toFixed(2)}% vs. ${formatPercent(base.recall)}`}
          valueClassName="text-[#C4B5FD]"
        />
        <MetricCard
          label="Missed Frauds (FN)"
          value={`${bal.fn} / ${data.actual_frauds}`}
          sub={`Down from ${base.fn} (-${(((base.fn - bal.fn) / base.fn) * 100).toFixed(1)}%)`}
          valueClassName="text-[#4ADE80]"
        />
        <MetricCard
          label="Balanced Precision"
          value={formatPercent(bal.precision)}
          sub={`Standard: ${formatPercent(base.precision)}`}
          valueClassName="text-[#93C5FD]"
        />
        <MetricCard
          label="PR-AUC"
          value={bal.pr_auc.toFixed(4)}
          sub={`Standard: ${base.pr_auc.toFixed(4)}`}
          valueClassName="text-[#67E8F9]"
        />
        <MetricCard
          label="ROC-AUC"
          value={bal.roc_auc.toFixed(4)}
          sub={`Standard: ${base.roc_auc.toFixed(4)}`}
          valueClassName="text-indigo-300"
        />
      </div>

      {/* Metrics Table & Grouped Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-3">Held-Out Test Metrics</h3>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#71717A]">
                <th className="pb-2 font-medium">Metric</th>
                <th className="pb-2 font-medium text-right text-[#93C5FD]">Standard LR</th>
                <th className="pb-2 font-medium text-right text-[#C4B5FD]">Balanced LR</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {comparisonRows.map(([name, stdVal, balVal]) => (
                <tr key={name}>
                  <td className="py-2.5 text-[#E4E4E7]">{name}</td>
                  <td className="py-2.5 font-mono text-right text-[#A1A1AA]">{stdVal}</td>
                  <td className="py-2.5 font-mono text-right font-semibold text-[#F5F5F5]">{balVal}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-3">Metrics Comparison (%)</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                <XAxis dataKey="metric" stroke="#A1A1AA" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#71717A" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#19191E",
                    borderColor: "rgba(255,255,255,0.12)",
                    borderRadius: "10px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="Standard" name="Standard LR" fill="#60A5FA" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Balanced" name="Balanced LR" fill="#A78BFA" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confusion Matrices */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ConfusionMatrixGrid
          title="Standard Logistic Regression (Baseline)"
          subtitle={`Recall ${formatPercent(base.recall)} · Precision ${formatPercent(base.precision)}`}
          tn={base.tn}
          fp={base.fp}
          fn={base.fn}
          tp={base.tp}
          accent="blue"
        />
        <ConfusionMatrixGrid
          title="Balanced Logistic Regression (class_weight='balanced')"
          subtitle={`Recall ${formatPercent(bal.recall)} · Precision ${formatPercent(bal.precision)}`}
          tn={bal.tn}
          fp={bal.fp}
          fn={bal.fn}
          tp={bal.tp}
          accent="lavender"
        />
      </div>

      {/* PR & ROC Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">Precision–Recall Curve</h3>
          <p className="text-xs text-[#71717A] mb-3">
            Standard PR-AUC: {base.pr_auc.toFixed(4)} · Balanced PR-AUC: {bal.pr_auc.toFixed(4)}
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.curves.pr_curve} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                <XAxis dataKey="recall" stroke="#71717A" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#71717A" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line type="monotone" dataKey="standard_precision" name="Standard LR" stroke="#60A5FA" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="balanced_precision" name="Balanced LR" stroke="#A78BFA" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">ROC Curve</h3>
          <p className="text-xs text-[#71717A] mb-3">
            Standard ROC-AUC: {base.roc_auc.toFixed(4)} · Balanced ROC-AUC: {bal.roc_auc.toFixed(4)}
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.curves.roc_curve} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                <XAxis dataKey="fpr" stroke="#71717A" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#71717A" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line type="monotone" dataKey="standard_tpr" name="Standard LR" stroke="#60A5FA" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="balanced_tpr" name="Balanced LR" stroke="#A78BFA" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="random_tpr" name="Random" stroke="#52525B" dot={false} strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Trade-Off & Accuracy Paradox Explanation */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-2">Class Weighting Mechanism</h3>
          <p className="text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
            With <code className="text-[#E4E4E7]">class_weight='balanced'</code>, sample weights scale inversely to
            class frequencies (w₀ ≈ 0.50 for Legitimate, w₁ ≈ 289.14 for Fraud)—penalizing missed fraud roughly 577×
            more heavily than false alarms during training.
          </p>
        </div>
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-2">Precision–Recall Financial Trade-Off</h3>
          <p className="text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
            Balanced LR elevates fraud recall to {formatPercent(bal.recall)} while increasing false positives from{" "}
            {formatNumber(base.fp)} to {formatNumber(bal.fp)}. In payment risk operations, false positives trigger
            low-cost 2FA checks, whereas false negatives result in direct fraud chargebacks.
          </p>
        </div>
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
          <h3 className="text-sm font-semibold text-[#F5F5F5] mb-2">Why Accuracy Alone Misleads</h3>
          <p className="text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
            Because fraud is only 0.17% of transactions, predicting Legitimate everywhere yields 99.83% accuracy with
            0% fraud recall. Standard LR reaches {formatPercent(base.accuracy)} accuracy yet misses {base.fn} of{" "}
            {data.actual_frauds} frauds—making Recall and PR-AUC essential.
          </p>
        </div>
      </div>
    </div>
  );
}
