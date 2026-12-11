import React from "react";
import { Box, CheckCircle2, Download, Eye, RefreshCw } from "lucide-react";

export default function GalleryView({ models, onSelectModel, onRefresh }) {
  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-[#1E1D1B]">Model Gallery</h2>
          <p className="text-xs text-[#5C5852]">
            Generated reconstructions and pre-seeded studio demos stored in /outputs
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold bg-[#EFECE6] border border-[#DFDBD2] text-[#1E1D1B] hover:border-[#1E1D1B]"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {models.map((m) => (
          <div
            key={m.job_id}
            className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-4 flex flex-col justify-between gap-3 shadow-sm"
          >
            <div>
              <div
                className="h-44 rounded-xl border border-[#DFDBD2] flex items-center justify-center overflow-hidden mb-3"
                style={{
                  backgroundImage:
                    "linear-gradient(45deg, #E8E4DA 25%, transparent 25%), linear-gradient(-45deg, #E8E4DA 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #E8E4DA 75%), linear-gradient(-45deg, transparent 75%, #E8E4DA 75%)",
                  backgroundSize: "16px 16px",
                  backgroundPosition: "0 0, 0 8px, 8px -8px, -8px 0px",
                }}
              >
                {m.clean_image_url ? (
                  <img
                    src={m.clean_image_url}
                    alt={m.job_id}
                    className="w-full h-full object-contain p-2"
                  />
                ) : (
                  <Box className="w-10 h-10 text-[#C85A32]" />
                )}
              </div>

              <div className="flex items-center justify-between gap-2">
                <div className="text-sm font-bold text-[#1E1D1B] truncate">
                  {m.job_id}
                </div>
                {m.is_watertight && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[#4A7C59]/15 text-[#4A7C59]">
                    <CheckCircle2 className="w-3 h-3" />
                    Watertight
                  </span>
                )}
              </div>

              <div className="text-[11px] text-[#5C5852] mt-1">
                Mode: <strong className="uppercase">{m.input_mode}</strong> •{" "}
                {m.dimensions_mm?.z} mm tall • ₹{m.estimated_cost_inr}
              </div>
            </div>

            <div className="flex items-center gap-2 pt-2 border-t border-[#DFDBD2]">
              <button
                type="button"
                onClick={() => onSelectModel(m)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 rounded-xl text-xs font-semibold bg-[#1E1D1B] text-[#F7F5F0] hover:bg-[#33312E]"
              >
                <Eye className="w-3.5 h-3.5" />
                Open in Studio
              </button>
              <a
                href={m.stl_url}
                download={`${m.job_id}.stl`}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-xl text-xs font-semibold bg-[#C85A32] text-white hover:bg-[#b24d28]"
              >
                <Download className="w-3.5 h-3.5" />
                STL
              </a>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
