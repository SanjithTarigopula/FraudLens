import React from "react";

export default function PageHeader({ eyebrow, title, subtitle, rightSlot }) {
  return (
    <div className="flex flex-col gap-4 border-b border-white/[0.08] pb-5 mb-7 md:flex-row md:items-end md:justify-between">
      <div>
        {eyebrow && (
          <div className="text-[11px] font-semibold tracking-[0.14em] uppercase text-indigo-400 mb-1.5">
            {eyebrow}
          </div>
        )}
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#F5F5F5]">{title}</h1>
        {subtitle && <p className="mt-1.5 text-sm text-[#A1A1AA] max-w-2xl leading-relaxed">{subtitle}</p>}
      </div>
      {rightSlot && <div className="shrink-0">{rightSlot}</div>}
    </div>
  );
}
