import React, { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import AppShell, { NAV_ITEMS } from "./layouts/AppShell";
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
const ID_TO_PATH = Object.fromEntries(NAV_ITEMS.map((item) => [item.id, item.path]));
const PATH_TO_ID = Object.fromEntries(NAV_ITEMS.map((item) => [item.path, item.id]));

function FraudLensRoutes() {
  const location = useLocation();
  const navigate = useNavigate();

  const normalizedPath =
    location.pathname.length > 1 && location.pathname.endsWith("/")
      ? location.pathname.slice(0, -1)
      : location.pathname;
  const activePage = PATH_TO_ID[normalizedPath] || "overview";

  const handleNavigate = (pageId) => {
    const targetPath = ID_TO_PATH[pageId] || "/";
    navigate(targetPath);
  };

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
    navigate("/analyzer");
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
    navigate("/analyzer");
  };

  return (
    <AppShell activePage={activePage} onNavigate={handleNavigate} health={health}>
      <Routes>
        <Route
          path="/"
          element={
            <OverviewPage
              onNavigate={handleNavigate}
              onQuickAnalyzePrompt={handleQuickAnalyzePrompt}
              onQuickSelectRow={handleQuickSelectRow}
            />
          }
        />
        <Route
          path="/analyzer"
          element={
            <TransactionAnalyzerPage
              activeTx={activeTx}
              setActiveTx={setActiveTx}
              onOpenExplainability={() => navigate("/explain")}
            />
          }
        />
        <Route path="/batch" element={<BatchScannerPage />} />
        <Route path="/models" element={<ModelComparisonPage />} />
        <Route path="/threshold" element={<ThresholdLabPage />} />
        <Route
          path="/explain"
          element={<ExplainabilityPage activeTx={activeTx} setActiveTx={setActiveTx} />}
        />
        <Route path="/history" element={<AnalysisHistoryPage />} />
        <Route path="/explorer" element={<DatasetExplorerPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <FraudLensRoutes />
    </BrowserRouter>
  );
}
