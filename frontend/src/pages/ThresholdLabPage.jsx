import React, { useEffect, useRef, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ConfusionMatrixGrid from "../components/ConfusionMatrixGrid";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { formatNumber, formatPercent } from "../utils/formatters";

export default function ThresholdLabPage() {
  const [threshold, setThreshold] = useState(0.5);
  const [data, setData] = useState(null);
  const [prCurveData, setPrCurveData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const reqSeqRef = useRef(0);

  useEffect(() => {
    api
      .getModelMetrics()
      .then((res) => {
        const pts = (res?.curves?.pr_curve || []).map((p) => ({
          recallPct: Number((p.recall * 100).toFixed(2)),
          stdPrecisionPct: Number((p.standard_precision * 100).toFixed(2)),
          balPrecisionPct: Number((p.balanced_precision * 100).toFixed(2)),
        }));
        setPrCurveData(pts);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const seq = ++reqSeqRef.current;
    const timer = setTimeout(() => {
      setLoading(true);
      api
        .evaluateThreshold(threshold)
        .then((res) => {
          if (seq !== reqSeqRef.current) return;
          setData(res);
          setError(null);
        })
        .catch((err) => {
          if (seq !== reqSeqRef.current) return;
          setError(err?.message || "Failed to evaluate threshold.");
        })
        .finally(() => {
          if (seq === reqSeqRef.current) setLoading(false);
        });
    }, 90);
    return () => clearTimeout(timer);
  }, [threshold]);

  const bal = data?.balanced_lr;
  const std = data?.standard_lr;

  const sweepChartData = (data?.sweep || []).map((row) => ({
    threshold: Number(row.threshold.toFixed(2)),
    balRecall: Number((row.bal_recall * 100).toFixed(2)),
    balPrecision: Number((row.bal_precision * 100).toFixed(2)),
    stdRecall: Number((row.base_recall * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-7">
      <PageHeader
        eyebrow="DECISION THRESHOLD OPTIMIZATION"
        title="Threshold Lab"
        subtitle="Simulate classification probability cutoffs dynamically on precomputed held-out test probabilities (N = 56,962) without retraining."
      />

      {/* Interactive Slider Card */}
      <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <label htmlFor="threshold-lab-slider" className="text-sm font-semibold text-[#F5F5F5] block">
              Classification Probability Threshold
            </label>
            <div className="text-xs text-[#A1A1AA]">
              Transactions with predicted fraud probability ≥ threshold are flagged as Fraud (Class 1).
            </div>
          </div>
          <div className="font-mono text-2xl font-bold text-[#C4B5FD]">{threshold.toFixed(2)}</div>
        </div>

        <input
          id="threshold-lab-slider"
          type="range"
          min="0.05"
          max="0.95"
          step="0.01"
          value={threshold}
          onChange={(e) => setThreshold(Number(e.target.value))}
          className="w-full accent-indigo-400 cursor-pointer"
        />

        <div className="flex flex-wrap gap-2">
          {[0.1, 0.25, 0.5, 0.75, 0.9].map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => setThreshold(preset)}
              className={`px-3 py-1 rounded-full text-xs font-mono border transition-colors ${
                Math.abs(threshold - preset) < 0.005
                  ? "bg-indigo-500/20 border-indigo-400/50 text-[#F5F5F5]"
                  : "bg-[#19191E] border-white/[0.08] text-[#A1A1AA] hover:text-[#F5F5F5]"
              }`}
            >
              {preset.toFixed(2)}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5 text-sm text-[#F87171]">
          {error}
        </div>
      )}

      {data && bal && std && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {[
              { title: "Balanced Logistic Regression", metrics: bal, pill: "accent", accentCls: "text-[#C4B5FD]" },
              { title: "Standard Logistic Regression", metrics: std, pill: "info", accentCls: "text-[#93C5FD]" },
            ].map(({ title, metrics, pill, accentCls }) => (
              <div key={title} className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#F5F5F5]">{title}</h3>
                  <StatusPill variant={pill} className="font-mono">
                    Threshold {data.threshold.toFixed(2)}
                  </StatusPill>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-3">
                    <div className="text-[11px] text-[#A1A1AA]">Recall</div>
                    <div className={`font-mono text-xl font-bold ${accentCls}`}>{formatPercent(metrics.recall)}</div>
                  </div>
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-3">
                    <div className="text-[11px] text-[#A1A1AA]">Precision</div>
                    <div className="font-mono text-xl font-bold text-[#F5F5F5]">{formatPercent(metrics.precision)}</div>
                  </div>
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-3">
                    <div className="text-[11px] text-[#A1A1AA]">F1-Score</div>
                    <div className="font-mono text-xl font-bold text-[#F5F5F5]">{metrics.f1_score.toFixed(4)}</div>
                  </div>
                </div>

                <div className="grid grid-cols-4 gap-2 pt-2 border-t border-white/[0.06] text-xs">
                  <div>
                    <span className="text-[#71717A]">TP: </span>
                    <strong className="font-mono text-[#4ADE80]">{formatNumber(metrics.tp)}</strong>
                  </div>
                  <div>
                    <span className="text-[#71717A]">FN: </span>
                    <strong className="font-mono text-[#F87171]">{formatNumber(metrics.fn)}</strong>
                  </div>
                  <div>
                    <span className="text-[#71717A]">FP: </span>
                    <strong className="font-mono text-[#F5F5F5]">{formatNumber(metrics.fp)}</strong>
                  </div>
                  <div>
                    <span className="text-[#71717A]">TN: </span>
                    <strong className="font-mono text-[#A1A1AA]">{formatNumber(metrics.tn)}</strong>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
              <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">Metrics Across Thresholds</h3>
              <p className="text-xs text-[#71717A] mb-3">
                Active cutoff ({threshold.toFixed(2)}){loading ? " · Updating..." : ""}.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={sweepChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                    <XAxis dataKey="threshold" stroke="#71717A" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#71717A" fontSize={11} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine x={Number((Math.round(threshold * 40) / 40).toFixed(2))} stroke="#F87171" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="balRecall" name="Balanced Recall (%)" stroke="#C4B5FD" dot={false} strokeWidth={2} />
                    <Line type="monotone" dataKey="balPrecision" name="Balanced Precision (%)" stroke="#67E8F9" dot={false} strokeWidth={2} strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="stdRecall" name="Standard Recall (%)" stroke="#60A5FA" dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
              <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">Precision vs. Recall Curve (Live Operating Points)</h3>
              <p className="text-xs text-[#71717A] mb-3">
                Dots indicate each model's Precision & Recall at threshold {data.threshold.toFixed(2)}.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={prCurveData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                    <XAxis dataKey="recallPct" type="number" domain={[0, 100]} stroke="#71717A" fontSize={11} unit="%" />
                    <YAxis domain={[0, 100]} stroke="#71717A" fontSize={11} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line type="monotone" dataKey="stdPrecisionPct" name="Standard LR Precision (%)" stroke="#60A5FA" dot={false} strokeWidth={2} />
                    <Line type="monotone" dataKey="balPrecisionPct" name="Balanced LR Precision (%)" stroke="#A78BFA" dot={false} strokeWidth={2} />
                    <ReferenceDot
                      x={Number((std.recall * 100).toFixed(2))}
                      y={Number((std.precision * 100).toFixed(2))}
                      r={6}
                      fill="#93C5FD"
                      stroke="#09090B"
                      strokeWidth={2}
                    />
                    <ReferenceDot
                      x={Number((bal.recall * 100).toFixed(2))}
                      y={Number((bal.precision * 100).toFixed(2))}
                      r={6}
                      fill="#C4B5FD"
                      stroke="#09090B"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <ConfusionMatrixGrid
              title={`Standard LR @ ${data.threshold.toFixed(2)}`}
              subtitle={`Recall ${formatPercent(std.recall)} · Precision ${formatPercent(std.precision)}`}
              tn={std.tn}
              fp={std.fp}
              fn={std.fn}
              tp={std.tp}
              accent="blue"
            />
            <ConfusionMatrixGrid
              title={`Balanced LR @ ${data.threshold.toFixed(2)}`}
              subtitle={`Recall ${formatPercent(bal.recall)} · Precision ${formatPercent(bal.precision)}`}
              tn={bal.tn}
              fp={bal.fp}
              fn={bal.fn}
              tp={bal.tp}
              accent="lavender"
            />
          </div>

          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
            <strong className="text-[#F5F5F5]">Operational Guidance:</strong> Lowering the threshold captures more
            borderline fraud (higher Recall, fewer False Negatives) while sending more legitimate transactions to step-up
            verification (more False Positives). Raising the threshold increases alert Precision at the expense of Recall.
          </div>
        </>
      )}
    </div>
  );
}
