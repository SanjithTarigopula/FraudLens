import React from "react";
import { formatNumber } from "../utils/formatters";

export default function ConfusionMatrixGrid({ title, subtitle, tn, fp, fn, tp, accent = "lavender" }) {
  const accentText = accent === "blue" ? "text-[#93C5FD]" : "text-[#C4B5FD]";

  return (
    <div className="rounded-2xl bg-[#111114] border border-white/[0.08] p-5">
      <div className="flex items-center justify-between gap-2 mb-4">
        <div>
          <h3 className={`text-sm font-semibold ${accentText}`}>{title}</h3>
          {subtitle && <p className="text-xs text-[#71717A] mt-0.5">{subtitle}</p>}
        </div>
      </div>

      <div className="grid grid-cols-[auto_1fr_1fr] gap-2.5 items-center text-center">
        <div />
        <div className="text-[11px] font-medium text-[#A1A1AA] pb-1">Pred: Legitimate (0)</div>
        <div className="text-[11px] font-medium text-[#A1A1AA] pb-1">Pred: Fraud (1)</div>

        <div className="text-[11px] font-medium text-[#A1A1AA] pr-2 text-right">Actual: Legit (0)</div>
        <div className="rounded-xl bg-[#19191E] border border-white/[0.08] p-3.5">
          <div className="text-[11px] text-[#71717A] mb-1">True Negative (TN)</div>
          <div className="font-mono tabular-nums text-lg font-bold text-[#F5F5F5]">{formatNumber(tn)}</div>
        </div>
        <div className="rounded-xl bg-[#60A5FA]/[0.07] border border-[#60A5FA]/20 p-3.5">
          <div className="text-[11px] text-[#93C5FD] mb-1">False Positive (FP)</div>
          <div className="font-mono tabular-nums text-lg font-bold text-[#93C5FD]">{formatNumber(fp)}</div>
        </div>

        <div className="text-[11px] font-medium text-[#A1A1AA] pr-2 text-right">Actual: Fraud (1)</div>
        <div className="rounded-xl bg-[#F87171]/[0.09] border border-[#F87171]/25 p-3.5">
          <div className="text-[11px] text-[#F87171] mb-1">False Negative (FN)</div>
          <div className="font-mono tabular-nums text-lg font-bold text-[#F87171]">{formatNumber(fn)}</div>
        </div>
        <div className="rounded-xl bg-[#4ADE80]/[0.09] border border-[#4ADE80]/25 p-3.5">
          <div className="text-[11px] text-[#4ADE80] mb-1">True Positive (TP)</div>
          <div className="font-mono tabular-nums text-lg font-bold text-[#4ADE80]">{formatNumber(tp)}</div>
        </div>
      </div>
    </div>
  );
}
