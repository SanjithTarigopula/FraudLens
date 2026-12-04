import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import FeatureContributionList from "../components/FeatureContributionList";
import PageHeader from "../components/PageHeader";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";

export default function ExplainabilityPage({ activeTx, setActiveTx }) {
  const [presets, setPresets] = useState([]);
  const [explainData, setExplainData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.getDatasetPresets().then((res) => setPresets(res.presets || [])).catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .explainTransaction({
        features: activeTx.features,
        model_key: activeTx.modelKey,
        top_k: 10,
      })
      .then((res) => {
        if (active) {
          setExplainData(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) setError(err?.message || "Failed to compute explanations.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeTx.features, activeTx.modelKey]);

  const loadPreset = async (rowIdx) => {
    try {
      const sample = await api.getSampleTransaction(rowIdx);
      setActiveTx({
        ...activeTx,
        features: sample.features,
        rowIndex: sample.row_index,
        sourceLabel: `Dataset Row #${sample.row_index}`,
        promptSummary: `Explain dataset row #${sample.row_index}`,
        version: activeTx.version + 1,
      });
    } catch (err) {
      setError(err?.message || "Failed to load preset row.");
    }
  };

  const localChartData = (explainData?.top_contributors || []).map((c) => ({
    feature: c.feature,
    contribution: Number(c.contribution.toFixed(4)),
  }));

  const globalChartData = (explainData?.global_coefficients || []).slice(0, 14).map((c) => ({
    feature: c.Feature,
    weight: Number(c.Coefficient.toFixed(4)),
  }));

  return (
    <div className="space-y-7">
      <PageHeader
        eyebrow="MODEL TRANSPARENCY & ATTRIBUTION"
        title="Explainability"
        subtitle="Inspect exact additive log-odds feature contributions for the active transaction alongside global standardized Logistic Regression weights."
      />

      {/* Controls: Model Toggle + Quick Sample Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-[#111114] border border-white/[0.08] p-4">
        <div className="flex gap-2">
          {[
            { key: "balanced_lr", label: "Balanced LR" },
            { key: "baseline_lr", label: "Standard LR" },
          ].map((m) => (
            <button
              key={m.key}
              type="button"
              onClick={() => setActiveTx({ ...activeTx, modelKey: m.key })}
              className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition-colors ${
                activeTx.modelKey === m.key
                  ? "bg-indigo-500/15 border-indigo-400/50 text-[#F5F5F5]"
                  : "bg-[#19191E] border-white/[0.08] text-[#A1A1AA]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-[#71717A]">Active: {activeTx.sourceLabel}</span>
          {presets.slice(0, 4).map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => loadPreset(p.row_index)}
              className="px-3 py-1 rounded-full bg-[#19191E] hover:bg-[#23232A] border border-white/[0.08] text-xs text-[#A1A1AA] hover:text-[#F5F5F5]"
            >
              Row #{p.row_index}
            </button>
          ))}
        </div>
      </div>

      {loading && (
        <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-6 text-sm text-[#A1A1AA]">
          Computing log-odds attributions...
        </div>
      )}

      {error && (
        <div role="alert" className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/25 p-5 flex flex-wrap items-center justify-between gap-3">
          <div className="text-sm text-[#F87171]">{error}</div>
          <button
            type="button"
            onClick={() => loadPreset(541)}
            className="px-3.5 py-1.5 rounded-lg bg-[#19191E] hover:bg-[#23232A] border border-white/[0.1] text-xs font-medium text-[#F5F5F5]"
          >
            Reset to Verified Row #541
          </button>
        </div>
      )}

      {explainData && (
        <>
          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="text-xs text-[#A1A1AA] mb-1">{explainData.model_label} · {activeTx.sourceLabel}</div>
              <div className="flex items-center gap-3">
                <StatusPill variant={explainData.predicted_class === 1 ? "fraud" : "legit"}>
                  {explainData.prediction_label} (Class {explainData.predicted_class})
                </StatusPill>
                <span className="font-mono text-sm text-[#F5F5F5]">
                  Fraud Probability: {(explainData.fraud_probability * 100).toFixed(2)}%
                </span>
              </div>
            </div>
            <div className="text-xs text-[#A1A1AA] max-w-md leading-relaxed">
              {explainData.causation_note}
            </div>
          </div>

          {/* Local Feature Contributions Chart + List */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
              <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">Local Transaction Contributions (Top 10)</h3>
              <p className="text-xs text-[#71717A] mb-3">
                Positive values increase fraud probability; negative values support legitimate behavior.
              </p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={localChartData} layout="vertical" margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
                    <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                    <XAxis type="number" stroke="#71717A" fontSize={11} />
                    <YAxis dataKey="feature" type="category" stroke="#A1A1AA" fontSize={11} width={48} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                    />
                    <Bar dataKey="contribution" name="Log-Odds Contribution" radius={[0, 4, 4, 0]}>
                      {localChartData.map((entry) => (
                        <Cell key={entry.feature} fill={entry.contribution >= 0 ? "#F87171" : "#4ADE80"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <FeatureContributionList
              contributors={explainData.top_contributors.slice(0, 8)}
              intercept={explainData.intercept}
              logit={explainData.logit}
              causationNote={explainData.causation_note}
            />
          </div>

          {/* Global Model Coefficients */}
          <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
            <h3 className="text-sm font-semibold text-[#F5F5F5] mb-1">
              Global Standardized Model Coefficients ({explainData.model_label})
            </h3>
            <p className="text-xs text-[#71717A] mb-3">
              Top 14 learned weights across all 30 standardized features (per 1 standard deviation change).
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={globalChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                  <XAxis dataKey="feature" stroke="#A1A1AA" fontSize={11} />
                  <YAxis stroke="#71717A" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#19191E", borderColor: "rgba(255,255,255,0.12)", borderRadius: "10px", fontSize: "12px" }}
                  />
                  <Bar dataKey="weight" name="Standardized Weight" radius={[4, 4, 0, 0]}>
                    {globalChartData.map((entry) => (
                      <Cell key={entry.feature} fill={entry.weight >= 0 ? "#C4B5FD" : "#60A5FA"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
