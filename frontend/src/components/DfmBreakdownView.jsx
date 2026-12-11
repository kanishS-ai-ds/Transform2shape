import React from "react";
import { CheckCircle2, Download, Flame, IndianRupee, Layers, ShieldCheck } from "lucide-react";

export default function DfmBreakdownView({ activeModel }) {
  if (!activeModel) {
    return (
      <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-8 text-center text-sm text-[#5C5852]">
        No active 3D model selected. Generate or load a model from the Gallery first.
      </div>
    );
  }

  const dims = activeModel.dimensions_mm || { x: 0, y: 0, z: 0 };
  const fitsPlate = dims.x <= 220 && dims.y <= 220 && dims.z <= 250;
  const materialCost = Number(
    (activeModel.pla_weight_grams * activeModel.filament_rate_inr).toFixed(2)
  );
  const supportNeeded = activeModel.overhang_percentage > 15;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
      {/* Geometry & Topology Check */}
      <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-5 flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#1E1D1B] flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-[#4A7C59]" />
            Mesh Integrity &amp; Build Plate
          </h3>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[#4A7C59]/15 text-[#4A7C59]">
            {activeModel.is_watertight ? "Manifold Solid" : "Open Mesh"}
          </span>
        </div>

        <div className="space-y-2.5 text-xs">
          <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
            <span className="text-[#5C5852]">Base Alignment (z_min)</span>
            <span className="font-mono font-semibold text-[#1E1D1B]">0.00 mm (Flat)</span>
          </div>
          <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
            <span className="text-[#5C5852]">Standard 220×220×250mm Fit</span>
            <span
              className={`font-semibold ${
                fitsPlate ? "text-[#4A7C59]" : "text-[#C85A32]"
              }`}
            >
              {fitsPlate ? "Fits Build Volume" : "Exceeds 220mm Plate"}
            </span>
          </div>
          <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
            <span className="text-[#5C5852]">Dimensions (X × Y × Z)</span>
            <span className="font-mono font-semibold text-[#1E1D1B]">
              {dims.x} × {dims.y} × {dims.z} mm
            </span>
          </div>
          <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
            <span className="text-[#5C5852]">Mesh Complexity</span>
            <span className="font-mono font-semibold text-[#1E1D1B]">
              {activeModel.vertex_count?.toLocaleString()} verts /{" "}
              {activeModel.face_count?.toLocaleString()} tris
            </span>
          </div>
        </div>
      </div>

      {/* Overhang & Support Risk */}
      <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-5 flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#1E1D1B] flex items-center gap-2">
            <Flame className="w-4 h-4 text-[#C85A32]" />
            Overhang &amp; Support Analysis
          </h3>
          <span
            className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
              supportNeeded
                ? "bg-[#C85A32]/15 text-[#C85A32]"
                : "bg-[#4A7C59]/15 text-[#4A7C59]"
            }`}
          >
            {activeModel.overhang_percentage}% Steep Faces
          </span>
        </div>

        <div className="p-3.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
          <div className="flex justify-between text-xs mb-1.5">
            <span className="text-[#5C5852]">Faces angled &gt;45° to build plate</span>
            <span className="font-mono font-bold text-[#1E1D1B]">
              {activeModel.overhang_percentage}%
            </span>
          </div>
          <div className="w-full h-2.5 rounded-full bg-[#DFDBD2] overflow-hidden">
            <div
              className="h-full rounded-full transition-all"
              style={{
                width: `${Math.min(100, activeModel.overhang_percentage * 2)}%`,
                backgroundColor: supportNeeded ? "#C85A32" : "#4A7C59",
              }}
            />
          </div>
        </div>

        <div className="p-3.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2] text-xs text-[#5C5852] leading-relaxed">
          <div className="font-semibold text-[#1E1D1B] mb-1 flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#4A7C59]" />
            Slicer Recommendation
          </div>
          {supportNeeded
            ? "Enable tree supports touching buildplate (45° threshold) in Cura / PrusaSlicer / Bambu Studio."
            : "Low overhang risk. Can be printed cleanly without external supports at 0.20mm layer height."}
        </div>

        <div className="flex items-center gap-2 text-xs text-[#5C5852]">
          <Layers className="w-4 h-4 text-[#C85A32]" />
          <span>Assumed profile: PLA (1.24 g/cm³), 20% gyroid infill, 0.2mm layers</span>
        </div>
      </div>

      {/* Cost Breakdown (INR) */}
      <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-5 flex flex-col justify-between gap-4">
        <div className="flex flex-col gap-3">
          <h3 className="text-sm font-bold text-[#1E1D1B] flex items-center gap-2">
            <IndianRupee className="w-4 h-4 text-[#C85A32]" />
            Manufacturing Cost Breakdown
          </h3>

          <div className="space-y-2 text-xs">
            <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
              <span className="text-[#5C5852]">Solid Volume</span>
              <span className="font-mono font-semibold text-[#1E1D1B]">
                {activeModel.volume_cm3} cm³
              </span>
            </div>
            <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
              <span className="text-[#5C5852]">Estimated PLA Filament</span>
              <span className="font-mono font-semibold text-[#1E1D1B]">
                {activeModel.pla_weight_grams} g
              </span>
            </div>
            <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
              <span className="text-[#5C5852]">
                Filament Rate (₹{activeModel.filament_rate_inr}/g)
              </span>
              <span className="font-mono font-semibold text-[#1E1D1B]">
                ₹{materialCost}
              </span>
            </div>
            <div className="flex justify-between p-2.5 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
              <span className="text-[#5C5852]">Estimated Print Duration</span>
              <span className="font-mono font-semibold text-[#1E1D1B]">
                {activeModel.estimated_print_time_mins} mins
              </span>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-[#1E1D1B] text-[#F7F5F0] flex items-center justify-between">
            <span className="text-xs font-semibold">Total Estimated Filament Cost</span>
            <span className="text-lg font-mono font-bold text-[#F3B093]">
              ₹{activeModel.estimated_cost_inr}
            </span>
          </div>
        </div>

        <a
          href={activeModel.stl_url}
          download={`${activeModel.job_id}.stl`}
          className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-xl text-xs font-bold bg-[#C85A32] text-white hover:bg-[#b24d28]"
        >
          <Download className="w-4 h-4" />
          Download Print-Ready .STL
        </a>
      </div>
    </div>
  );
}
