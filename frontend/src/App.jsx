import React, { useEffect, useState } from "react";
import AppShell from "./layouts/AppShell";
import OverviewPage from "./pages/OverviewPage";
import TransactionAnalyzerPage from "./pages/TransactionAnalyzerPage";
import BatchScannerPage from "./pages/BatchScannerPage";
import ModelComparisonPage from "./pages/ModelComparisonPage";
import ThresholdLabPage from "./pages/ThresholdLabPage";
import ExplainabilityPage from "./pages/ExplainabilityPage";
import AnalysisHistoryPage from "./pages/AnalysisHistoryPage";
import DatasetExplorerPage from "./pages/DatasetExplorerPage";
import { api } from "./services/api";
import { TRANSACTION_FEATURES } from "./utils/formatters";

const INITIAL_ZEROS = Object.fromEntries(TRANSACTION_FEATURES.map((f) => [f, 0]));

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [health, setHealth] = useState(null);
  const [activeTx, setActiveTx] = useState({
    features: INITIAL_ZEROS,
    modelKey: "balanced_lr",
    threshold: 0.5,
    rowIndex: 541,
    sourceLabel: "Dataset Row #541",
    promptSummary: "Analyze verified fraud case #541",
    version: 0,
  });

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth({ status: "offline" }));
    api
      .getSampleTransaction(541)
      .then((sample) => {
        setActiveTx((prev) => ({
          ...prev,
          features: sample.features,
          rowIndex: sample.row_index,
          sourceLabel: `Dataset Row #${sample.row_index}`,
          version: prev.version + 1,
        }));
      })
      .catch(() => {});
  }, []);

  const handleQuickAnalyzePrompt = async (promptText) => {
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
      promptSummary: promptText,
      version: activeTx.version + 1,
    };
    await api.predictCompare({
      features: next.features,
      model_key: next.modelKey,
      threshold: next.threshold,
      row_index: next.rowIndex,
      source_label: next.sourceLabel,
      save_to_history: true,
    });
    setActiveTx(next);
    setActivePage("analyzer");
  };

  const handleQuickSelectRow = async (rowIndex) => {
    const sample = await api.getSampleTransaction(rowIndex);
    const next = {
      ...activeTx,
      features: sample.features,
      rowIndex: sample.row_index,
      sourceLabel: `Dataset Row #${sample.row_index}`,
      promptSummary: `Analyze dataset row #${sample.row_index}`,
      version: activeTx.version + 1,
    };
    await api.predictCompare({
      features: next.features,
      model_key: next.modelKey,
      threshold: next.threshold,
      row_index: next.rowIndex,
      source_label: next.sourceLabel,
      save_to_history: true,
    });
    setActiveTx(next);
    setActivePage("analyzer");
  };

  return (
    <AppShell activePage={activePage} onNavigate={setActivePage} health={health}>
      {activePage === "overview" && (
        <OverviewPage
          onNavigate={setActivePage}
          onQuickAnalyzePrompt={handleQuickAnalyzePrompt}
          onQuickSelectRow={handleQuickSelectRow}
        />
      )}
      {activePage === "analyzer" && (
        <TransactionAnalyzerPage
          activeTx={activeTx}
          setActiveTx={setActiveTx}
          onOpenExplainability={() => setActivePage("explain")}
        />
      )}
      {activePage === "batch" && <BatchScannerPage />}
      {activePage === "models" && <ModelComparisonPage />}
      {activePage === "threshold" && <ThresholdLabPage />}
      {activePage === "explain" && <ExplainabilityPage activeTx={activeTx} setActiveTx={setActiveTx} />}
      {activePage === "history" && <AnalysisHistoryPage />}
      {activePage === "explorer" && <DatasetExplorerPage />}
    </AppShell>
  );
}
