import React, { useState } from "react";
import { Download, FileSpreadsheet, ShieldAlert, ShieldCheck, Upload } from "lucide-react";
import MetricCard from "../components/MetricCard";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { formatCurrency, formatNumber } from "../utils/formatters";

export default function BatchScannerPage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [threshold, setThreshold] = useState(0.5);
  const [batchData, setBatchData] = useState(null);
  const [filterMode, setFilterMode] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const runBatchScan = async (fileObj, thr) => {
    if (!fileObj) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictBatchCsv(fileObj, thr);
      setBatchData(res);
    } catch (err) {
      setBatchData(null);
      setError(err?.message || "Failed to process CSV.");
    } finally {
      setLoading(false);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setSelectedFile(file);
    runBatchScan(file, threshold);
  };

  const rows = batchData?.results || [];
  const filteredRows = rows.filter((r) => {
    if (filterMode === "bal_fraud") return r.Balanced_Class === 1;
    if (filterMode === "bal_legit") return r.Balanced_Class === 0;
    if (filterMode === "std_fraud") return r.Standard_Class === 1;
    if (filterMode === "disagree") return r.Models_Agree === "No";
    return true;
  });

  const escapeCsvCell = (val) => {
    const str = val === null || val === undefined ? "" : String(val);
    return /[",\n\r]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
  };

  const handleDownloadCsv = () => {
    if (!filteredRows.length) return;
    const headers = Object.keys(filteredRows[0]);
    const csvLines = [
      headers.map(escapeCsvCell).join(","),
      ...filteredRows.map((row) => headers.map((h) => escapeCsvCell(row[h])).join(",")),
    ];
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fraudlens_batch_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const sum = batchData?.summary;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="BATCH FRAUD SCORING PIPELINE"
        title="Batch Transaction Scanner"
        subtitle="Upload a CSV file containing multiple transactions to validate schema integrity, score with both trained Logistic Regression pipelines, and export results."
        rightSlot={
          <a
            href={api.sampleBatchCsvUrl}
            download="fraudlens_sample_batch.csv"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#111114] hover:bg-[#19191E] border border-white/[0.1] text-xs font-medium text-[#F5F5F5]"
          >
            <Download className="w-3.5 h-3.5" />
            Download 50-Row Sample CSV
          </a>
        }
      />

      {/* Upload + Threshold Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-[2fr_1fr] gap-4">
        <label className="rounded-2xl bg-[#111114] border border-dashed border-white/[0.18] hover:border-indigo-400/50 focus-within:ring-2 focus-within:ring-indigo-400/60 transition-colors p-6 flex flex-col items-center justify-center text-center cursor-pointer">
          <Upload className="w-6 h-6 text-indigo-300 mb-2" />
          <span className="text-sm font-medium text-[#F5F5F5]">
            {selectedFile ? selectedFile.name : "Click to upload transaction CSV"}
          </span>
          <span className="text-xs text-[#71717A] mt-1">
            Requires Time, V1–V28, and Amount columns (max 10 MB; optional Class column is isolated automatically).
          </span>
          <input type="file" accept=".csv" onChange={handleFileChange} className="sr-only" />
        </label>

        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <label htmlFor="batch-threshold-slider" className="text-[#A1A1AA]">
                Batch Decision Threshold
              </label>
              <span className="font-mono font-semibold text-[#C4B5FD]">{threshold.toFixed(2)}</span>
            </div>
            <input
              id="batch-threshold-slider"
              type="range"
              min="0.05"
              max="0.95"
              step="0.01"
              value={threshold}
              onChange={(e) => {
                const nextThr = Number(e.target.value);
                setThreshold(nextThr);
                if (selectedFile) runBatchScan(selectedFile, nextThr);
              }}
              className="w-full accent-indigo-400 cursor-pointer"
            />
            <p className="text-[11px] text-[#71717A] mt-2">
              Adjusting the threshold re-scores the uploaded batch immediately using both pipelines.
            </p>
          </div>
          {selectedFile && (
            <button
              type="button"
              onClick={() => runBatchScan(selectedFile, threshold)}
              disabled={loading}
              className="mt-3 px-4 py-2 rounded-xl bg-[#F5F5F5] hover:bg-white text-[#09090B] text-xs font-semibold"
            >
              {loading ? "Scoring Batch..." : "Re-Score Batch"}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5">
          <div className="text-sm font-semibold text-[#F87171] mb-1">CSV Validation Error</div>
          <p className="text-xs text-[#F5F5F5]/85">{error}</p>
        </div>
      )}

      {!sum && !error && !loading && (
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 text-xs sm:text-sm text-[#A1A1AA] leading-relaxed">
          Upload a compatible CSV file or download the <strong className="text-[#F5F5F5]">50-Row Sample CSV</strong>{" "}
          above to score multiple transactions through both Logistic Regression pipelines simultaneously.
        </div>
      )}

      {sum && (
        <>
          {sum.skipped_rows_count > 0 && (
            <div className="rounded-xl bg-amber-400/10 border border-amber-400/25 px-4 py-3 text-xs text-amber-200">
              Skipped {sum.skipped_rows_count} invalid row(s) with missing, non-numeric, or negative Time/Amount values.
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            <MetricCard
              label="Total Valid Transactions"
              value={formatNumber(sum.valid_transactions)}
              sub={`Uploaded: ${formatNumber(sum.total_uploaded_rows)} rows`}
              icon={FileSpreadsheet}
            />
            <MetricCard
              label="Balanced LR: Fraud"
              value={formatNumber(sum.balanced_fraud_count)}
              sub={`${sum.balanced_fraud_pct.toFixed(2)}% detection rate`}
              icon={ShieldAlert}
              valueClassName="text-[#F87171]"
            />
            <MetricCard
              label="Balanced LR: Legitimate"
              value={formatNumber(sum.balanced_legit_count)}
              sub={`${(100 - sum.balanced_fraud_pct).toFixed(2)}% cleared`}
              icon={ShieldCheck}
              valueClassName="text-[#4ADE80]"
            />
            <MetricCard
              label="Standard LR: Fraud"
              value={formatNumber(sum.standard_fraud_count)}
              sub={`${sum.standard_fraud_pct.toFixed(2)}% detection rate`}
              icon={ShieldAlert}
              valueClassName="text-[#93C5FD]"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "all", label: `All (${rows.length})` },
                { id: "bal_fraud", label: `Balanced: Fraud (${sum.balanced_fraud_count})` },
                { id: "bal_legit", label: `Balanced: Legit (${sum.balanced_legit_count})` },
                { id: "std_fraud", label: `Standard: Fraud (${sum.standard_fraud_count})` },
                { id: "disagree", label: "Model Disagreements" },
              ].map((flt) => (
                <button
                  key={flt.id}
                  type="button"
                  onClick={() => setFilterMode(flt.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                    filterMode === flt.id
                      ? "bg-indigo-500/15 border-indigo-400/45 text-[#F5F5F5]"
                      : "bg-[#111114] border-white/[0.08] text-[#A1A1AA] hover:text-[#F5F5F5]"
                  }`}
                >
                  {flt.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleDownloadCsv}
              disabled={!filteredRows.length}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#F5F5F5] hover:bg-white text-[#09090B] text-xs font-semibold disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              Export Filtered CSV ({filteredRows.length})
            </button>
          </div>

          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] overflow-hidden">
            <div className="overflow-x-auto max-h-[420px]">
              <table className="w-full text-xs text-left">
                <thead className="bg-[#19191E] text-[#A1A1AA] sticky top-0">
                  <tr>
                    <th className="px-4 py-3 font-medium">Row</th>
                    <th className="px-4 py-3 font-medium">Amount</th>
                    <th className="px-4 py-3 font-medium">Balanced Prediction</th>
                    <th className="px-4 py-3 font-medium">Balanced Prob</th>
                    <th className="px-4 py-3 font-medium">Standard Prediction</th>
                    <th className="px-4 py-3 font-medium">Standard Prob</th>
                    <th className="px-4 py-3 font-medium">Agreement</th>
                    {sum.class_column_isolated && <th className="px-4 py-3 font-medium">Ground Truth</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {filteredRows.map((row) => (
                    <tr key={row.Row_Index} className="hover:bg-white/[0.02]">
                      <td className="px-4 py-2.5 font-mono text-[#A1A1AA]">#{row.Row_Index}</td>
                      <td className="px-4 py-2.5 font-mono text-[#F5F5F5]">{formatCurrency(row.Amount)}</td>
                      <td className="px-4 py-2.5">
                        <StatusPill variant={row.Balanced_Class === 1 ? "fraud" : "legit"}>
                          {row.Balanced_Prediction}
                        </StatusPill>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[#E4E4E7]">
                        {(row.Balanced_Fraud_Prob * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5">
                        <StatusPill variant={row.Standard_Class === 1 ? "fraud" : "legit"}>
                          {row.Standard_Prediction}
                        </StatusPill>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[#E4E4E7]">
                        {(row.Standard_Fraud_Prob * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5 text-[#A1A1AA]">{row.Models_Agree}</td>
                      {sum.class_column_isolated && (
                        <td className="px-4 py-2.5 text-[#A1A1AA]">{row.Isolated_Ground_Truth}</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
