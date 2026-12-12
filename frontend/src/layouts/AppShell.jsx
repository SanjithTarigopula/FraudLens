import React, { useState } from "react";
import { Menu, ShieldCheck, X } from "lucide-react";

export const NAV_ITEMS = [
  { id: "overview", path: "/", label: "Overview" },
  { id: "analyzer", path: "/analyzer", label: "Transaction Analyzer" },
  { id: "batch", path: "/batch", label: "Batch Scanner" },
  { id: "models", path: "/models", label: "Model Comparison" },
  { id: "threshold", path: "/threshold", label: "Threshold Lab" },
  { id: "explain", path: "/explain", label: "Explainability" },
  { id: "history", path: "/history", label: "Analysis History" },
  { id: "explorer", path: "/explorer", label: "Dataset Explorer" },
];

export default function AppShell({ activePage, onNavigate, health, children }) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (id) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#09090B] ambient-bg text-[#F5F5F5] flex flex-col">
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#09090B]/85 backdrop-blur-md">
        <div className="max-w-[1320px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => handleNav("overview")}
            className="flex items-center gap-2.5 text-left group shrink-0"
          >
            <span className="w-7 h-7 rounded-lg bg-gradient-to-br from-blue-400/20 to-violet-400/20 border border-white/[0.12] flex items-center justify-center">
              <ShieldCheck className="w-4 h-4 text-indigo-300" />
            </span>
            <span className="font-semibold tracking-tight text-[15px] text-[#F5F5F5]">FraudLens</span>
          </button>

          <nav aria-label="Primary navigation" className="hidden xl:flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => handleNav(item.id)}
                  className={`px-2.5 py-1.5 rounded-lg text-[13px] font-medium transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/70 ${
                    isActive
                      ? "bg-white/[0.09] text-[#F5F5F5] border border-white/[0.12]"
                      : "text-[#A1A1AA] hover:text-[#F5F5F5] hover:bg-white/[0.04] border border-transparent"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2.5 shrink-0">
            <div className="hidden sm:flex items-center gap-1.5 text-[11px] text-[#A1A1AA] bg-[#111114] border border-white/[0.08] rounded-full px-2.5 py-1">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  health?.status === "ok" ? "bg-[#4ADE80]" : "bg-[#F87171]"
                }`}
              />
              <span>{health?.status === "ok" ? "API Ready" : "Connecting"}</span>
            </div>

            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              aria-expanded={mobileOpen}
              className="xl:hidden p-2 rounded-lg border border-white/[0.08] bg-[#111114] text-[#A1A1AA] hover:text-[#F5F5F5] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/70"
              aria-label="Toggle navigation"
            >
              {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div className="xl:hidden border-t border-white/[0.08] bg-[#111114] px-4 py-3 grid grid-cols-2 sm:grid-cols-4 gap-1.5">
            {NAV_ITEMS.map((item) => {
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  className={`px-3 py-2 rounded-lg text-xs font-medium text-left transition-colors ${
                    isActive
                      ? "bg-white/[0.09] text-[#F5F5F5] border border-white/[0.12]"
                      : "text-[#A1A1AA] hover:text-[#F5F5F5] hover:bg-white/[0.04]"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        )}
      </header>

      <main className="flex-1 w-full max-w-[1200px] mx-auto px-4 sm:px-6 py-7 sm:py-9">
        {children}
      </main>

      <footer className="border-t border-white/[0.06] bg-[#09090B] py-5 px-4 sm:px-6">
        <div className="max-w-[1200px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#71717A]">
          <span>FraudLens — Imbalance-Aware Credit Card Fraud Detection</span>
          <span>
            Academic demonstration using the 2013 European Cardholders dataset; not a production banking fraud system.
          </span>
        </div>
      </footer>
    </div>
  );
}
