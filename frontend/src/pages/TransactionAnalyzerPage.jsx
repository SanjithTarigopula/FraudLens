import React, { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Save,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import FeatureContributionList from "../components/FeatureContributionList";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { formatCurrency, TRANSACTION_FEATURES } from "../utils/formatters";

const PCA_FEATURES = TRANSACTION_FEATURES.filter((f) => f !== "Time" && f !== "Amount");

export default function TransactionAnalyzerPage({
  activeTx,
  setActiveTx,
  onOpenExplainability,
}) {
  const [presets, setPresets] = useState([]);
  const [rowInput, setRowInput] = useState(activeTx?.rowIndex ?? 541);
  const [promptText, setPromptText] = useState("");
  const [editorOpen, setEditorOpen] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [saveNotice, setSaveNotice] = useState(null);

  const reqSeqRef = useRef(0);
  const skipNextEffectRef = useRef(false);

  useEffect(() => {
    api.getDatasetPresets().then((res) => setPresets(res.presets || [])).catch(() => {});
  }, []);

  const runEvaluation = async (txState, saveToHistory = false) => {
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setError(null);
    if (!saveToHistory) setSaveNotice(null);
    try {
      const payload = {
        features: txState.features,
        model_key: txState.modelKey,
        threshold: txState.threshold,
        row_index: txState.rowIndex,
        source_label: txState.sourceLabel,
        save_to_history: saveToHistory,
      };
      const res = await api.predictCompare(payload);
      if (seq !== reqSeqRef.current) return;
      setResult(res);
      if (res.analysis_id) {
        setSaveNotice(`Saved to history as ${res.analysis_id}`);
      }
    } catch (err) {
      if (seq !== reqSeqRef.current) return;
      setResult(null);
      setError(err?.message || "Invalid transaction input.");
    } finally {
      if (seq === reqSeqRef.current) setLoading(false);
    }
  };

  useEffect(() => {
    if (skipNextEffectRef.current) {
      skipNextEffectRef.current = false;
      return;
    }
    const timer = setTimeout(() => {
      runEvaluation(activeTx, false);
    }, activeTx.sourceLabel === "Custom Manual Input" ? 220 : 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTx.modelKey, activeTx.threshold, activeTx.version]);

  const handleLoadRow = async (idx, save = false) => {
    const num = Number(idx);
    if (Number.isNaN(num) || num < 0 || !Number.isInteger(num)) {
      setError("Please enter a valid non-negative integer row index.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const sample = await api.getSampleTransaction(num);
      const next = {
        ...activeTx,
        features: sample.features,
        rowIndex: sample.row_index,
        sourceLabel: `Dataset Row #${sample.row_index.toLocaleString("en-US")}`,
        promptSummary: `Analyze dataset row #${sample.row_index.toLocaleString("en-US")}`,
        version: activeTx.version + 1,
      };
      setRowInput(sample.row_index);
      if (save) {
        skipNextEffectRef.current = true;
        setActiveTx(next);
        await runEvaluation(next, true);
      } else {
        setActiveTx(next);
      }
    } catch (err) {
      setError(err?.message || "Unable to load dataset row.");
      setLoading(false);
    }
  };

  const handlePromptSubmit = async (e) => {
    e.preventDefault();
    if (!promptText.trim()) return;
    setError(null);
    setLoading(true);
    try {
      const parsed = await api.parsePrompt({
        prompt: promptText,
        current_features: activeTx.features,
        model_key: activeTx.modelKey,
      });
      const next = {
        ...activeTx,
        features: parsed.features,
        rowIndex: parsed.row_index,
        sourceLabel: parsed.source_label,
        modelKey: parsed.model_key,
        promptSummary: promptText.trim(),
        version: activeTx.version + 1,
      };
      setPromptText("");
      if (parsed.row_index !== null && parsed.row_index !== undefined) {
        setRowInput(parsed.row_index);
      }
      skipNextEffectRef.current = true;
      setActiveTx(next);
      await runEvaluation(next, true);
    } catch (err) {
      setError(err?.message || "Unable to parse prompt.");
      setLoading(false);
    }
  };

  const handleFeatureChange = (col, val) => {
    const next = {
      ...activeTx,
      features: { ...activeTx.features, [col]: val },
      rowIndex: null,
      sourceLabel: "Custom Manual Input",
      promptSummary: "Analyze custom transaction features",
      version: activeTx.version + 1,
    };
    setActiveTx(next);
  };

  const handleZeroAll = () => {
    const zeros = Object.fromEntries(TRANSACTION_FEATURES.map((f) => [f, 0]));
    setActiveTx({
      ...activeTx,
      features: zeros,
      rowIndex: null,
      sourceLabel: "Zero-Initialized Vector",
      promptSummary: "Analyze zero-initialized transaction vector",
      version: activeTx.version + 1,
    });
  };

  const primary = result?.primary_prediction;
  const balPred = result?.models?.balanced_lr;
  const basePred = result?.models?.baseline_lr;
  const isFraud = primary?.predicted_class === 1;

  return (
    <div className="max-w-4xl mx-auto space-y-5">
      <PageHeader
        eyebrow="INTERACTIVE RISK ANALYST"
        title="Transaction Analyzer"
        subtitle="Inspect dataset samples or enter custom features to compare both Logistic Regression models, tune decision threshold, and review local explanations."
      />

      {/* Model & Threshold Controls */}
      <div className="grid grid-cols-1 md:grid-cols-[1.6fr_1fr] gap-4 items-center rounded-2xl bg-[#111114] border border-white/[0.08] p-4">
        <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Primary classification model">
          {[
            { key: "balanced_lr", label: "Balanced LR", sub: "class_weight='balanced'" },
            { key: "baseline_lr", label: "Standard LR", sub: "Unweighted baseline" },
          ].map((m) => {
            const active = activeTx.modelKey === m.key;
            return (
              <button
                key={m.key}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setActiveTx({ ...activeTx, modelKey: m.key })}
                className={`flex-1 min-w-[170px] px-3.5 py-2.5 rounded-xl border text-left transition-colors ${
                  active
                    ? "bg-indigo-500/15 border-indigo-400/50 text-[#F5F5F5]"
                    : "bg-[#19191E] border-white/[0.08] text-[#A1A1AA] hover:border-white/[0.16]"
                }`}
              >
                <div className="text-xs font-semibold text-[#F5F5F5]">{m.label}</div>
                <div className="text-[11px] text-[#A1A1AA]">{m.sub}</div>
              </button>
            );
          })}
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1.5">
            <label htmlFor="tx-threshold-slider" className="text-[#A1A1AA]">
              Classification Threshold
            </label>
            <span className="font-mono font-semibold text-[#C4B5FD]">{activeTx.threshold.toFixed(2)}</span>
          </div>
          <input
            id="tx-threshold-slider"
            type="range"
            min="0.05"
            max="0.95"
            step="0.01"
            value={activeTx.threshold}
            onChange={(e) => setActiveTx({ ...activeTx, threshold: Number(e.target.value) })}
            className="w-full accent-indigo-400 cursor-pointer"
          />
        </div>
      </div>

      {/* Quick Scenario Chips */}
      <div className="flex flex-wrap items-center gap-2">
        {presets.slice(0, 4).map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => handleLoadRow(p.row_index, true)}
            className="px-3 py-1.5 rounded-full bg-[#111114] hover:bg-[#19191E] border border-white/[0.08] text-xs text-[#A1A1AA] hover:text-[#F5F5F5] transition-colors"
          >
            {p.label} (€{p.amount.toFixed(2)})
          </button>
        ))}
        <button
          type="button"
          onClick={handleZeroAll}
          className="px-3 py-1.5 rounded-full bg-[#111114] hover:bg-[#19191E] border border-white/[0.08] text-xs text-[#71717A] hover:text-[#F5F5F5] transition-colors"
        >
          Zero Features
        </button>
      </div>

      {/* Conversational Prompt Bar */}
      <form onSubmit={handlePromptSubmit} className="flex flex-col sm:flex-row gap-2.5">
        <input
          type="text"
          aria-label="Transaction analysis prompt"
          value={promptText}
          onChange={(e) => setPromptText(e.target.value)}
          placeholder="Try: 'row 623', 'row 541 with standard model', or 'Amount=2500 Time=406 V14=-6.5'"
          className="flex-1 px-4 py-2.5 rounded-xl bg-[#111114] border border-white/[0.1] text-sm text-[#F5F5F5] placeholder-[#71717A] focus:outline-none focus:border-indigo-400"
        />
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-[#F5F5F5] hover:bg-white text-[#09090B] text-sm font-semibold transition-colors shrink-0 disabled:opacity-60"
        >
          <Send className="w-3.5 h-3.5" />
          {loading ? "Analyzing..." : "Analyze"}
        </button>
      </form>

      {/* Collapsible 30-Feature Editor */}
      <div className="rounded-2xl bg-[#111114] border border-white/[0.08] overflow-hidden">
        <button
          type="button"
          aria-expanded={editorOpen}
          onClick={() => setEditorOpen((v) => !v)}
          className="w-full px-5 py-3.5 flex items-center justify-between text-sm font-medium text-[#F5F5F5] hover:bg-white/[0.02]"
        >
          <span>Transaction Parameters & Feature Editor (Row Lookup, Time, Amount, V1–V28)</span>
          {editorOpen ? <ChevronUp className="w-4 h-4 text-[#A1A1AA]" /> : <ChevronDown className="w-4 h-4 text-[#A1A1AA]" />}
        </button>

        {editorOpen && (
          <div className="px-5 pb-5 pt-3 border-t border-white/[0.08] space-y-4">
            <div className="flex flex-wrap items-end gap-3">
              <div>
                <label htmlFor="row-index-input" className="block text-xs text-[#A1A1AA] mb-1">
                  Dataset Row Index (0 – 284,806)
                </label>
                <input
                  id="row-index-input"
                  type="number"
                  min={0}
                  max={284806}
                  value={rowInput}
                  onChange={(e) => setRowInput(e.target.value)}
                  className="w-44 px-3 py-2 rounded-lg bg-[#19191E] border border-white/[0.1] text-sm font-mono text-[#F5F5F5]"
                />
              </div>
              <button
                type="button"
                onClick={() => handleLoadRow(rowInput, false)}
                className="px-4 py-2 rounded-lg bg-[#19191E] hover:bg-[#23232A] border border-white/[0.1] text-xs font-medium text-[#F5F5F5]"
              >
                Load Row
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {["Time", "Amount"].map((feat) => (
                <div key={feat}>
                  <label htmlFor={`feat-${feat}`} className="block text-xs font-medium text-[#A1A1AA] mb-1">
                    {feat === "Time" ? "Time (seconds elapsed)" : "Amount (EUR)"}
                  </label>
                  <input
                    id={`feat-${feat}`}
                    type="text"
                    value={activeTx.features[feat] ?? ""}
                    onChange={(e) => handleFeatureChange(feat, e.target.value)}
                    className="w-full px-3 py-2 rounded-lg bg-[#19191E] border border-white/[0.1] text-sm font-mono text-[#F5F5F5] focus:outline-none focus:border-indigo-400"
                  />
                </div>
              ))}
            </div>

            <div>
              <div className="text-[11px] font-medium text-[#71717A] mb-2">PCA Components (V1 – V28)</div>
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
                {PCA_FEATURES.map((feat) => (
                  <div key={feat}>
                    <label htmlFor={`feat-${feat}`} className="block text-[11px] font-mono text-[#A1A1AA] mb-1">
                      {feat}
                    </label>
                    <input
                      id={`feat-${feat}`}
                      type="text"
                      value={activeTx.features[feat] ?? ""}
                      onChange={(e) => handleFeatureChange(feat, e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#19191E] border border-white/[0.08] text-xs font-mono text-[#F5F5F5] focus:outline-none focus:border-indigo-400"
                    />
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* User Bubble */}
      <div className="flex justify-end">
        <div className="rounded-2xl rounded-br-sm bg-[#19191E] border border-white/[0.08] px-4 py-2.5 text-sm text-[#F5F5F5] max-w-[85%]">
          {activeTx.promptSummary} ·{" "}
          <span className="font-mono text-xs text-[#A1A1AA]">
            {activeTx.sourceLabel} · {formatCurrency(activeTx.features.Amount)} · Thr {activeTx.threshold.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div role="alert" className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5">
          <div className="text-sm font-semibold text-[#F87171] mb-1">Input Validation Error</div>
          <p className="text-xs text-[#F5F5F5]/80">{error}</p>
        </div>
      )}

      {/* Structured Analysis Report */}
      {result && primary && (
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 sm:p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-white/[0.08]">
            <div className="flex items-center gap-2.5">
              <span className="w-7 h-7 rounded-lg bg-gradient-to-br from-indigo-500/25 to-cyan-400/20 border border-white/[0.12] flex items-center justify-center">
                <Sparkles className="w-4 h-4 text-[#C4B5FD]" />
              </span>
              <span className="text-sm font-semibold text-[#F5F5F5]">FraudLens Analysis Report</span>
              <StatusPill variant="accent">{primary.model_label}</StatusPill>
            </div>
            <StatusPill variant={isFraud ? "fraud" : "legit"}>
              {isFraud ? <ShieldAlert className="w-3.5 h-3.5" /> : <ShieldCheck className="w-3.5 h-3.5" />}
              {primary.prediction_label} (Class {primary.predicted_class})
            </StatusPill>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            <div className="rounded-xl bg-[#19191E] border border-white/[0.08] p-4">
              <div className="text-xs text-[#A1A1AA] mb-1">Estimated Fraud Probability</div>
              <div className={`font-mono text-3xl font-bold ${isFraud ? "text-[#F87171]" : "text-[#4ADE80]"}`}>
                {(primary.fraud_probability * 100).toFixed(2)}%
              </div>
              <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden my-2.5">
                <div
                  className={`h-full rounded-full ${isFraud ? "bg-[#F87171]" : "bg-[#4ADE80]"}`}
                  style={{ width: `${Math.min(100, Math.max(0, primary.fraud_probability * 100))}%` }}
                />
              </div>
              <div className="text-xs text-[#71717A] font-mono">
                Decision cutoff: {result.threshold.toFixed(2)} · Logit z:{" "}
                {result.explanation.logit >= 0 ? "+" : ""}
                {result.explanation.logit.toFixed(2)}
              </div>
            </div>

            <div className="rounded-xl bg-[#19191E] border border-white/[0.08] p-4">
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="text-xs text-[#A1A1AA]">Ground-Truth Audit</span>
                {result.audit.ground_truth !== null ? (
                  <StatusPill variant={result.audit.ground_truth === 1 ? "fraud" : "legit"}>
                    Actual: {result.audit.ground_truth_label} ({result.audit.ground_truth})
                  </StatusPill>
                ) : (
                  <StatusPill variant="neutral">Custom Input</StatusPill>
                )}
              </div>
              <div className="text-sm font-semibold text-[#F5F5F5] mb-1">{result.audit.source_label}</div>
              <p className="text-xs text-[#A1A1AA] leading-relaxed">
                {result.audit.ground_truth === null
                  ? "Features were entered or modified manually. Only the 30 validated features entered the pipelines."
                  : result.audit.ground_truth === primary.predicted_class
                  ? `Model prediction matches the isolated ground truth (${primary.predicted_class === 1 ? "True Positive" : "True Negative"}).`
                  : `Model prediction differs from isolated ground truth (${primary.predicted_class === 1 ? "False Positive" : "False Negative"}).`}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {[balPred, basePred].map(
              (m) =>
                m && (
                  <div
                    key={m.model_key}
                    className={`rounded-xl p-4 border ${
                      m.model_key === activeTx.modelKey
                        ? "bg-[#19191E] border-indigo-400/35"
                        : "bg-[#19191E]/70 border-white/[0.08]"
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="text-xs text-[#A1A1AA]">{m.model_label}</span>
                      <StatusPill variant={m.predicted_class === 1 ? "fraud" : "legit"}>
                        {m.prediction_label}
                      </StatusPill>
                    </div>
                    <div className="font-mono text-lg font-semibold text-[#F5F5F5]">
                      {(m.fraud_probability * 100).toFixed(2)}% fraud probability
                    </div>
                  </div>
                )
            )}
          </div>

          <FeatureContributionList
            contributors={result.explanation.top_contributors.slice(0, 6)}
            intercept={result.explanation.intercept}
            logit={result.explanation.logit}
            causationNote={result.explanation.causation_note}
          />

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => runEvaluation(activeTx, true)}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#F5F5F5] hover:bg-white text-[#09090B] text-xs font-semibold"
              >
                <Save className="w-3.5 h-3.5" />
                Save Analysis to History
              </button>
              {saveNotice && <span className="text-xs text-[#4ADE80] font-mono">{saveNotice}</span>}
            </div>

            <button
              type="button"
              onClick={onOpenExplainability}
              className="text-xs font-medium text-indigo-300 hover:text-indigo-200"
            >
              Open Full Explainability Studio →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
