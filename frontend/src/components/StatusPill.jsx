import React from "react";

const VARIANT_CLASSES = {
  fraud: "text-[#F87171] bg-[#F87171]/10 border-[#F87171]/25",
  legit: "text-[#4ADE80] bg-[#4ADE80]/10 border-[#4ADE80]/25",
  accent: "text-[#C4B5FD] bg-[#818CF8]/15 border-[#818CF8]/30",
  info: "text-[#93C5FD] bg-[#60A5FA]/10 border-[#60A5FA]/25",
  neutral: "text-[#A1A1AA] bg-[#19191E] border-white/[0.08]",
};

export default function StatusPill({ variant = "neutral", children, className = "" }) {
  const cls = VARIANT_CLASSES[variant] || VARIANT_CLASSES.neutral;
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold border ${cls} ${className}`}
    >
      {children}
    </span>
  );
}
