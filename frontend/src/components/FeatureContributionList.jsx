import React from "react";

export default function FeatureContributionList({ contributors = [], intercept, logit, causationNote }) {
  if (!contributors.length) return null;
  const maxAbs = Math.max(...contributors.map((c) => Math.abs(c.contribution)), 1e-6);

  return (
    <div className="rounded-xl bg-[#19191E] border border-white/[0.08] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <span className="text-xs font-semibold text-[#F5F5F5]">
          Top Feature Contributions (Exact Additive Log-Odds)
        </span>
        {intercept !== undefined && logit !== undefined && (
          <span className="font-mono text-[11px] text-[#71717A]">
            Intercept: {intercept >= 0 ? "+" : ""}
            {intercept.toFixed(2)} · Logit z: {logit >= 0 ? "+" : ""}
            {logit.toFixed(2)}
          </span>
        )}
      </div>

      <div className="divide-y divide-white/[0.05]">
        {contributors.map((item) => {
          const isFraud = item.contribution >= 0;
          const pct = Math.max(6, Math.min(100, (Math.abs(item.contribution) / maxAbs) * 100));
          return (
            <div key={item.feature} className="grid grid-cols-[72px_1fr_76px] items-center gap-3 py-2 text-xs">
              <span className="font-mono font-semibold text-[#F5F5F5]">{item.feature}</span>
              <div>
                <div className="flex items-center justify-between text-[11px] text-[#A1A1AA] mb-1">
                  <span>
                    Value:{" "}
                    <span className="font-mono text-[#E4E4E7]">
                      {Math.abs(item.raw_value) >= 1000
                        ? item.raw_value.toLocaleString("en-US", { maximumFractionDigits: 1 })
                        : item.raw_value.toFixed(2)}
                    </span>{" "}
                    (z = {item.scaled_value >= 0 ? "+" : ""}
                    {item.scaled_value.toFixed(2)})
                  </span>
                  <span className={isFraud ? "text-[#F87171]" : "text-[#4ADE80]"}>
                    {isFraud ? "Pushes toward Fraud" : "Pushes toward Legit"}
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-white/[0.06] overflow-hidden">
                  <div
                    className={`h-full rounded-full ${isFraud ? "bg-[#F87171]" : "bg-[#4ADE80]"}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
              <span className={`font-mono font-semibold text-right ${isFraud ? "text-[#F87171]" : "text-[#4ADE80]"}`}>
                {item.contribution >= 0 ? "+" : ""}
                {item.contribution.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>

      {causationNote && (
        <p className="mt-3 pt-2.5 border-t border-white/[0.06] text-[11px] text-[#71717A] leading-relaxed">
          {causationNote}
        </p>
      )}
    </div>
  );
}
