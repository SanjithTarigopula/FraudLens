import React, { useState } from "react";
import {
  Activity,
  ArrowRight,
  Crosshair,
  Database,
  Scale,
  Search,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  TriangleAlert,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import MetricCard from "../components/MetricCard";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { useAsyncData } from "../hooks/useAsyncData";
import { formatCurrency, formatNumber, formatPercent } from "../utils/formatters";

export default function OverviewPage({ onNavigate, onQuickAnalyzePrompt, onQuickSelectRow }) {
  const [query, setQuery] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [promptError, setPromptError] = useState(null);

  const { data: overviewData, loading, error } = useAsyncData(async () => {
    const [datasetStats, modelMetrics, historySummary] = await Promise.all([
      api.getDatasetStats(),
      api.getModelMetrics(),
      api.getHistorySummary(),
    ]);
    return { datasetStats, modelMetrics, historySummary };
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setPromptError(null);
    setSubmitting(true);
    try {
      await onQuickAnalyzePrompt(query.trim() || "row 541");
    } catch (err) {
      setPromptError(err?.message || "Unable to parse query.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleQuickPill = async (rowIndex) => {
    setPromptError(null);
    setSubmitting(true);
    try {
      await onQuickSelectRow(rowIndex);
    } catch (err) {
      setPromptError(err?.message || "Unable to load sample transaction.");
    } finally {
      setSubmitting(false);
    }
  };

  const summary = overviewData?.datasetStats?.summary;
  const models = overviewData?.modelMetrics?.models;
  const bal = models?.balanced_lr;
  const base = models?.baseline_lr;
  const hist = overviewData?.historySummary;

  const trendData = (hist?.trend_records || []).map((r, idx) => {
    const slice = hist.trend_records.slice(0, idx + 1);
    const cumFrauds = slice.filter((x) => x.predicted_class === 1).length;
    return {
      step: `#${idx + 1}`,
      fraudProb: Number((r.fraud_probability * 100).toFixed(2)),
      cumRate: Number(((cumFrauds / slice.length) * 100).toFixed(2)),
      id: r.analysis_id,
    };
  });

  return (
    <div className="space-y-10">
      {/* Hero Section */}
      <section className="text-center max-w-3xl mx-auto pt-4 pb-2">
        <div className="text-[11px] font-semibold tracking-[0.15em] uppercase text-[#71717A] mb-4">
          IMBALANCE-AWARE CREDIT CARD FRAUD INTELLIGENCE
        </div>
        <h1 className="text-4xl sm:text-6xl font-bold tracking-[-0.035em] leading-[1.05] text-[#F5F5F5] mb-5">
          Detect fraud with <span className="gradient-word">clarity</span> and precision.
        </h1>
        <p className="text-base sm:text-[17px] text-[#A1A1AA] max-w-xl mx-auto leading-relaxed mb-7">
          Interactive fraud investigation powered by dual Logistic Regression pipelines, threshold simulation,
          batch CSV scoring, and exact log-odds explainability.
        </p>

        {/* Quick Search / Analyze Bar */}
        <form onSubmit={handleSubmit} className="max-w-2xl mx-auto">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-[#71717A] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                aria-label="Quick transaction analysis query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Enter row index (e.g. 541, 623, 0) or Amount=5000..."
                className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#111114] border border-white/[0.1] text-sm text-[#F5F5F5] placeholder-[#71717A] focus:outline-none focus:border-indigo-400"
              />
            </div>
            <button
              type="submit"
              disabled={submitting}
              className="px-5 py-2.5 rounded-xl bg-[#F5F5F5] hover:bg-white text-[#09090B] text-sm font-semibold transition-colors shrink-0 disabled:opacity-60"
            >
              {submitting ? "Analyzing..." : "Analyze Transaction"}
            </button>
          </div>
          {promptError && <p className="text-xs text-[#F87171] mt-2">{promptError}</p>}
        </form>

        {/* Scenario Pills */}
        <div className="flex flex-wrap items-center justify-center gap-2 mt-4">
          {[
            { label: "Fraud #541 (€0.00)", row: 541 },
            { label: "Fraud #623 (€529.00)", row: 623 },
            { label: "Legitimate #0 (€149.62)", row: 0 },
          ].map((pill) => (
            <button
              key={pill.row}
              type="button"
              disabled={submitting}
              onClick={() => handleQuickPill(pill.row)}
              className="px-3.5 py-1.5 rounded-full bg-[#111114] hover:bg-[#19191E] border border-white/[0.08] hover:border-white/[0.16] text-xs font-medium text-[#A1A1AA] hover:text-[#F5F5F5] transition-colors disabled:opacity-60"
            >
              {pill.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => onNavigate("models")}
            className="inline-flex items-center gap-1 px-3.5 py-1.5 rounded-full bg-[#111114] hover:bg-[#19191E] border border-white/[0.08] hover:border-white/[0.16] text-xs font-medium text-[#C4B5FD] transition-colors"
          >
            Compare Models <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </section>

      {loading && (
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-6 text-sm text-[#A1A1AA]">
          Loading live telemetry, model metrics, and dataset statistics...
        </div>
      )}

      {error && (
        <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5 text-sm text-[#F87171]">
          Backend connection error: {error}
        </div>
      )}

      {overviewData && (
        <>
          {/* Section A: Held-Out Test-Set Benchmark Card (Hero Showcase) */}
          {bal && base && (
            <section className="rounded-2xl bg-gradient-to-b from-[#19191E]/85 to-[#111114] border border-white/[0.08] p-6 sm:p-7">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <span className="text-xs font-semibold tracking-wider uppercase text-[#C4B5FD]">
                  Held-Out Test-Set Benchmark (Static Evaluation)
                </span>
                <span className="font-mono text-xs text-[#71717A]">
                  N = {formatNumber(overviewData.modelMetrics.test_set_size)} ·{" "}
                  {overviewData.modelMetrics.actual_frauds} Actual Frauds · Threshold 0.50
                </span>
              </div>

              <div className="flex flex-col md:flex-row md:items-baseline gap-5 mb-6">
                <div>
                  <div className="font-mono tabular-nums text-4xl sm:text-5xl font-bold tracking-tight text-[#F5F5F5]">
                    {formatPercent(bal.recall, 1)}
                  </div>
                  <div className="text-sm font-medium text-[#C4B5FD] mt-1">
                    Balanced LR Recall (+{((bal.recall - base.recall) * 100).toFixed(1)}% vs. Baseline)
                  </div>
                </div>
                <p className="text-sm text-[#A1A1AA] max-w-xl leading-relaxed">
                  Cost-sensitive weighting (<code className="text-[#E4E4E7]">class_weight='balanced'</code>) detects{" "}
                  <strong className="text-[#F5F5F5]">
                    {bal.tp} of {overviewData.modelMetrics.actual_frauds}
                  </strong>{" "}
                  unseen fraud cases, reducing missed frauds from{" "}
                  <strong className="text-[#F87171]">{base.fn}</strong> down to{" "}
                  <strong className="text-[#4ADE80]">{bal.fn}</strong>.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                <div className="rounded-xl bg-[#19191E] border border-violet-400/25 p-4">
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-sm font-semibold text-[#F5F5F5]">Balanced Logistic Regression</span>
                    <span className="font-mono text-sm font-bold text-[#C4B5FD]">{formatPercent(bal.recall)}</span>
                  </div>
                  <div className="text-xs text-[#A1A1AA] mb-3">
                    ROC-AUC {bal.roc_auc.toFixed(4)} · PR-AUC {bal.pr_auc.toFixed(4)} · Precision{" "}
                    {formatPercent(bal.precision)}
                  </div>
                  <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-indigo-400 to-violet-300"
                      style={{ width: `${bal.recall * 100}%` }}
                    />
                  </div>
                </div>

                <div className="rounded-xl bg-[#19191E] border border-blue-400/20 p-4">
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-sm font-semibold text-[#F5F5F5]">Standard Logistic Regression</span>
                    <span className="font-mono text-sm font-bold text-[#93C5FD]">{formatPercent(base.recall)}</span>
                  </div>
                  <div className="text-xs text-[#A1A1AA] mb-3">
                    ROC-AUC {base.roc_auc.toFixed(4)} · PR-AUC {base.pr_auc.toFixed(4)} · Precision{" "}
                    {formatPercent(base.precision)}
                  </div>
                  <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-blue-400 to-cyan-300"
                      style={{ width: `${base.recall * 100}%` }}
                    />
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Section B: Live Application Analysis Activity */}
          <section className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-lg font-semibold tracking-tight text-[#F5F5F5]">
                  Live Application Analysis Activity
                </h2>
                <p className="text-xs text-[#A1A1AA]">
                  Persisted single-transaction runs stored in SQLite (distinct from static dataset & test-set benchmarks).
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate("history")}
                className="text-xs font-medium text-indigo-300 hover:text-indigo-200 inline-flex items-center gap-1"
              >
                Open Full History <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
              <MetricCard
                label="Transactions Analyzed"
                value={formatNumber(hist?.total_analyzed ?? 0)}
                sub="Recorded live analyses"
                icon={Activity}
              />
              <MetricCard
                label="Flagged Potentially Fraudulent"
                value={formatNumber(hist?.fraud_count ?? 0)}
                sub={`${(hist?.fraud_rate_pct ?? 0).toFixed(1)}% of live runs`}
                icon={ShieldAlert}
                valueClassName="text-[#F87171]"
              />
              <MetricCard
                label="Classified Legitimate"
                value={formatNumber(hist?.legit_count ?? 0)}
                sub="Cleared below active threshold"
                icon={ShieldCheck}
                valueClassName="text-[#4ADE80]"
              />
              <MetricCard
                label="Mean Fraud Probability"
                value={hist?.total_analyzed > 0 ? `${(hist.avg_fraud_prob * 100).toFixed(1)}%` : "—"}
                sub="Across persisted sessions"
                icon={TrendingUp}
                valueClassName="text-[#67E8F9]"
              />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {/* Recent Analyses */}
              <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
                <h3 className="text-sm font-semibold text-[#F5F5F5] mb-3">Recent Analyses</h3>
                {hist?.recent_records?.length ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[#71717A]">
                          <th className="pb-2 font-medium">Source</th>
                          <th className="pb-2 font-medium">Amount</th>
                          <th className="pb-2 font-medium">Model</th>
                          <th className="pb-2 font-medium">Result</th>
                          <th className="pb-2 font-medium text-right">Prob</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {hist.recent_records.map((rec) => (
                          <tr key={rec.analysis_id} className="hover:bg-white/[0.02]">
                            <td className="py-2.5 text-[#F5F5F5] font-medium">{rec.source_label}</td>
                            <td className="py-2.5 font-mono text-[#A1A1AA]">{formatCurrency(rec.transaction_amount)}</td>
                            <td className="py-2.5 text-[#A1A1AA]">
                              {rec.model_key === "balanced_lr" ? "Balanced" : "Standard"}
                            </td>
                            <td className="py-2.5">
                              <StatusPill variant={rec.predicted_class === 1 ? "fraud" : "legit"}>
                                {rec.prediction_label}
                              </StatusPill>
                            </td>
                            <td className="py-2.5 font-mono text-right text-[#F5F5F5]">
                              {(rec.fraud_probability * 100).toFixed(1)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-4 text-xs text-[#A1A1AA] leading-relaxed">
                    No live analyses persisted yet. Analyze any transaction using the search bar above or in{" "}
                    <button
                      type="button"
                      onClick={() => onNavigate("analyzer")}
                      className="text-indigo-300 underline"
                    >
                      Transaction Analyzer
                    </button>
                    .
                  </div>
                )}
              </div>

              {/* Fraud Detection Trend */}
              <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
                <h3 className="text-sm font-semibold text-[#F5F5F5] mb-3">Live Fraud Detection Trend</h3>
                {trendData.length >= 2 ? (
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={trendData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                        <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                        <XAxis dataKey="step" stroke="#71717A" fontSize={11} />
                        <YAxis domain={[0, 100]} stroke="#71717A" fontSize={11} unit="%" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#19191E",
                            borderColor: "rgba(255,255,255,0.12)",
                            borderRadius: "10px",
                            fontSize: "12px",
                          }}
                        />
                        <Line
                          type="monotone"
                          dataKey="fraudProb"
                          name="Fraud Probability (%)"
                          stroke="#C4B5FD"
                          strokeWidth={2}
                          dot={{ r: 3 }}
                        />
                        <Line
                          type="monotone"
                          dataKey="cumRate"
                          name="Cumulative Flagged Rate (%)"
                          stroke="#67E8F9"
                          strokeWidth={2}
                          strokeDasharray="4 4"
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-4 text-xs text-[#A1A1AA] leading-relaxed">
                    At least <strong>2 persisted analyses</strong> are required to render fraud detection trends. Run a few
                    inspections in Transaction Analyzer to activate this chart.
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* Section C: Reference Dataset Statistics */}
          {summary && (
            <section className="space-y-4">
              <div>
                <h2 className="text-lg font-semibold tracking-tight text-[#F5F5F5]">Reference Dataset Statistics</h2>
                <p className="text-xs text-[#A1A1AA]">
                  European Cardholders dataset (2013) prior to 80/20 stratified train/test partitioning.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
                <MetricCard
                  label="Total Dataset Rows"
                  value={formatNumber(summary.total_rows)}
                  sub="48-hour transaction log"
                  icon={Database}
                />
                <MetricCard
                  label="Legitimate Records"
                  value={formatNumber(summary.legit_count)}
                  sub={`${summary.legit_percentage.toFixed(2)}% of total`}
                  icon={ShieldCheck}
                  valueClassName="text-[#4ADE80]"
                />
                <MetricCard
                  label="Fraudulent Records"
                  value={formatNumber(summary.fraud_count)}
                  sub={`${summary.fraud_percentage.toFixed(4)}% prevalence`}
                  icon={ShieldAlert}
                  valueClassName="text-[#F87171]"
                />
                <MetricCard
                  label="Imbalance Ratio"
                  value={summary.imbalance_ratio}
                  sub="1 fraud per ~578 legitimate"
                  icon={Scale}
                  valueClassName="text-[#C4B5FD]"
                />
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
                  <div className="flex items-center gap-2 text-sm font-semibold text-[#F5F5F5] mb-2">
                    <Crosshair className="w-4 h-4 text-indigo-400" />
                    The Extreme Class Imbalance Problem
                  </div>
                  <p className="text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
                    Only 17 out of every 10,000 transactions are fraudulent. Unweighted models optimize overall error
                    rate, pulling the decision boundary away from rare fraud events. Applying{" "}
                    <code className="text-[#E4E4E7]">class_weight='balanced'</code> weights minority fraud errors
                    roughly 577× more heavily without modifying test data.
                  </p>
                </div>

                <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
                  <div className="flex items-center gap-2 text-sm font-semibold text-[#F5F5F5] mb-2">
                    <TriangleAlert className="w-4 h-4 text-[#F87171]" />
                    Why Accuracy Fails: The Accuracy Paradox
                  </div>
                  <p className="text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
                    A naive classifier predicting Legitimate (Class 0) for every transaction scores 99.83% accuracy
                    while catching 0 of {summary.fraud_count} frauds. FraudLens evaluates models using Recall, PR-AUC,
                    ROC-AUC, and interactive threshold optimization.
                  </p>
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
