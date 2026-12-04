import React, { useCallback, useEffect, useState } from "react";
import { Search, Trash2 } from "lucide-react";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { formatCurrency } from "../utils/formatters";

export default function AnalysisHistoryPage() {
  const [search, setSearch] = useState("");
  const [predictionFilter, setPredictionFilter] = useState("All");
  const [records, setRecords] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getHistory({ search, prediction: predictionFilter, limit: 200 });
      const list = res.records || [];
      setRecords(list);
      setSelectedId((prev) => {
        if (list.length === 0) return null;
        if (prev && list.some((r) => r.analysis_id === prev)) return prev;
        return list[0].analysis_id;
      });
      setError(null);
    } catch (err) {
      setError(err?.message || "Failed to load history.");
    } finally {
      setLoading(false);
    }
  }, [search, predictionFilter]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    api.getHistoryDetail(selectedId).then(setDetail).catch(() => setDetail(null));
  }, [selectedId]);

  const handleConfirmClear = async () => {
    try {
      await api.clearHistory();
      setConfirmClear(false);
      setSelectedId(null);
      setDetail(null);
      await loadHistory();
    } catch (err) {
      setError(err?.message || "Failed to clear history.");
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="SQLITE AUDIT TRAIL"
        title="Analysis History"
        subtitle="Search, filter, inspect individual prediction metadata, or clear persisted transaction analyses."
        rightSlot={
          confirmClear ? (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleConfirmClear}
                className="px-3.5 py-2 rounded-xl bg-[#F87171] hover:bg-[#ef4444] text-[#09090B] text-xs font-semibold"
              >
                Confirm Clear
              </button>
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="px-3.5 py-2 rounded-xl bg-[#111114] border border-white/[0.1] text-xs text-[#A1A1AA] hover:text-[#F5F5F5]"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmClear(true)}
              disabled={!records.length}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#111114] hover:bg-[#19191E] border border-white/[0.1] text-xs font-medium text-[#F87171] disabled:opacity-40"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear History
            </button>
          )
        }
      />

      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-[#71717A] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            aria-label="Search analysis history"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by analysis ID, source, model, or amount..."
            className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#111114] border border-white/[0.1] text-sm text-[#F5F5F5] placeholder-[#71717A] focus:outline-none focus:border-indigo-400"
          />
        </div>
        <div className="flex gap-1.5" role="group" aria-label="Filter history by prediction">
          {["All", "Fraud", "Legitimate"].map((flt) => (
            <button
              key={flt}
              type="button"
              onClick={() => setPredictionFilter(flt)}
              className={`px-3.5 py-2 rounded-xl text-xs font-medium border transition-colors ${
                predictionFilter === flt
                  ? "bg-indigo-500/15 border-indigo-400/50 text-[#F5F5F5]"
                  : "bg-[#111114] border-white/[0.08] text-[#A1A1AA] hover:text-[#F5F5F5]"
              }`}
            >
              {flt}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5 text-sm text-[#F87171]">
          {error}
        </div>
      )}

      {!loading && records.length === 0 ? (
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-6 text-sm text-[#A1A1AA]">
          No analysis records match your filter. Run a transaction analysis and click{" "}
          <strong className="text-[#F5F5F5]">Save Analysis to History</strong> to record results here.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-[1.35fr_1fr] gap-5">
          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] overflow-hidden">
            <div className="overflow-x-auto max-h-[460px]">
              <table className="w-full text-xs text-left">
                <thead className="bg-[#19191E] text-[#A1A1AA] sticky top-0">
                  <tr>
                    <th className="px-4 py-3 font-medium">ID</th>
                    <th className="px-4 py-3 font-medium">Source</th>
                    <th className="px-4 py-3 font-medium">Amount</th>
                    <th className="px-4 py-3 font-medium">Prediction</th>
                    <th className="px-4 py-3 font-medium text-right">Prob</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {records.map((rec) => {
                    const isSelected = rec.analysis_id === selectedId;
                    return (
                      <tr
                        key={rec.analysis_id}
                        tabIndex={0}
                        aria-selected={isSelected}
                        onClick={() => setSelectedId(rec.analysis_id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setSelectedId(rec.analysis_id);
                          }
                        }}
                        className={`cursor-pointer transition-colors focus:outline-none focus:bg-indigo-500/15 ${
                          isSelected ? "bg-indigo-500/10" : "hover:bg-white/[0.02]"
                        }`}
                      >
                        <td className="px-4 py-2.5 font-mono text-[#E4E4E7]">{rec.analysis_id}</td>
                        <td className="px-4 py-2.5 text-[#A1A1AA]">{rec.source_label}</td>
                        <td className="px-4 py-2.5 font-mono text-[#F5F5F5]">
                          {formatCurrency(rec.transaction_amount)}
                        </td>
                        <td className="px-4 py-2.5">
                          <StatusPill variant={rec.predicted_class === 1 ? "fraud" : "legit"}>
                            {rec.prediction_label}
                          </StatusPill>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-right text-[#F5F5F5]">
                          {(rec.fraud_probability * 100).toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
            {detail ? (
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-2 pb-3 border-b border-white/[0.08]">
                  <div>
                    <div className="font-mono text-sm font-bold text-[#F5F5F5]">{detail.analysis_id}</div>
                    <div className="text-[11px] text-[#71717A]">{detail.timestamp}</div>
                  </div>
                  <StatusPill variant={detail.predicted_class === 1 ? "fraud" : "legit"}>
                    {detail.prediction_label} (Class {detail.predicted_class})
                  </StatusPill>
                </div>

                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-xl bg-[#19191E] p-3">
                    <div className="text-[#71717A]">Amount</div>
                    <div className="font-mono font-semibold text-[#F5F5F5] mt-0.5">
                      {formatCurrency(detail.transaction_amount)}
                    </div>
                  </div>
                  <div className="rounded-xl bg-[#19191E] p-3">
                    <div className="text-[#71717A]">Fraud Probability</div>
                    <div className="font-mono font-semibold text-[#F5F5F5] mt-0.5">
                      {(detail.fraud_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-xl bg-[#19191E] p-3">
                    <div className="text-[#71717A]">Primary Model</div>
                    <div className="font-medium text-[#F5F5F5] mt-0.5">{detail.model_used}</div>
                  </div>
                  <div className="rounded-xl bg-[#19191E] p-3">
                    <div className="text-[#71717A]">Threshold</div>
                    <div className="font-mono font-semibold text-[#F5F5F5] mt-0.5">
                      {Number(detail.threshold).toFixed(2)}
                    </div>
                  </div>
                </div>

                {detail.alt_model_label && (
                  <div className="rounded-xl bg-[#19191E] border border-white/[0.06] p-3 text-xs text-[#A1A1AA]">
                    Comparison ({detail.alt_model_label}):{" "}
                    <strong className="text-[#F5F5F5]">{detail.alt_prediction_label}</strong> (
                    {(detail.alt_fraud_probability * 100).toFixed(2)}%)
                  </div>
                )}

                <div>
                  <div className="text-xs font-semibold text-[#F5F5F5] mb-2">Recorded Top Contributors</div>
                  {detail.top_factors?.length ? (
                    <div className="space-y-1.5">
                      {detail.top_factors.map((f) => (
                        <div
                          key={f.feature}
                          className="flex items-center justify-between text-xs rounded-lg bg-[#19191E] px-3 py-1.5"
                        >
                          <span className="font-mono text-[#E4E4E7]">{f.feature}</span>
                          <span className={`font-mono ${f.contribution >= 0 ? "text-[#F87171]" : "text-[#4ADE80]"}`}>
                            {f.contribution >= 0 ? "+" : ""}
                            {Number(f.contribution).toFixed(3)}
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs text-[#71717A]">No factor details stored.</p>
                  )}
                </div>
              </div>
            ) : (
              <div className="text-xs text-[#71717A]">Select an analysis row to inspect details.</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
