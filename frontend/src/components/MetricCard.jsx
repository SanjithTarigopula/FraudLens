import React from "react";

export default function MetricCard({ label, value, sub, icon: Icon, valueClassName = "text-[#F5F5F5]" }) {
  return (
    <div className="rounded-2xl bg-[#111114] border border-white/[0.08] hover:border-white/[0.16] transition-colors p-4 sm:p-5 flex flex-col justify-between">
      <div className="flex items-center justify-between gap-2 mb-2">
        <span className="text-xs font-medium text-[#A1A1AA]">{label}</span>
        {Icon && <Icon className="w-4 h-4 text-[#A1A1AA]" strokeWidth={1.8} />}
      </div>
      <div className={`font-mono tabular-nums text-2xl font-bold tracking-tight ${valueClassName}`}>
        {value}
      </div>
      {sub && <div className="mt-1.5 text-xs text-[#71717A]">{sub}</div>}
    </div>
  );
}
