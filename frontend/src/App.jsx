import React, { useEffect, useState } from "react";
import axios from "axios";
import { AlertCircle, Box, Calculator, Cuboid, Images, X } from "lucide-react";
import ControlPanel from "./components/ControlPanel";
import DfmBreakdownView from "./components/DfmBreakdownView";
import GalleryView from "./components/GalleryView";
import Viewport3D from "./components/Viewport3D";

export default function App() {
  const [activeTab, setActiveTab] = useState("studio"); // studio | dfm | gallery
  const [gallery, setGallery] = useState([]);
  const [activeModel, setActiveModel] = useState(null);
  const [modelVersion, setModelVersion] = useState(1);
  const [loading, setLoading] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const [liveDetection, setLiveDetection] = useState(null);
  const [rescaling, setRescaling] = useState(false);
  const [pipelineStep, setPipelineStep] = useState(null);
  const [error, setError] = useState("");
  const [backendOk, setBackendOk] = useState(true);
  const [healthInfo, setHealthInfo] = useState(null);

  const loadGallery = async () => {
    try {
      const [galRes, hRes] = await Promise.all([
        axios.get("/api/gallery"),
        axios.get("/api/health").catch(() => ({ data: null })),
      ]);
      const list = galRes.data.models || [];
      setGallery(list);
      if (hRes.data) setHealthInfo(hRes.data);
      setBackendOk(true);
      if (!activeModel && list.length > 0) {
        setActiveModel(list[0]);
      }
    } catch {
      setBackendOk(false);
    }
  };

  useEffect(() => {
    loadGallery();
  }, []);

  const handleDetect = async ({ file, inputMode, autoRemoveBg = true }) => {
    setDetecting(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("input_mode", inputMode);
      form.append("auto_remove_bg", String(autoRemoveBg));
      const { data } = await axios.post("/api/detect", form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setLiveDetection(data);
      return data;
    } catch (err) {
      setError(err.response?.data?.detail || err.message || "Pre-processing & detection failed");
      return null;
    } finally {
      setDetecting(false);
    }
  };

  const handleGenerate = async ({
    file,
    multiFiles = {},
    captureMode = "single",
    inputMode,
    autoRemoveBg = true,
    shapeProfile = "auto",
    referenceDimensionMm,
    referenceAxis = "z",
    filamentRateInr,
  }) => {
    setLoading(true);
    setError("");
    const clientJobId = `job_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    setPipelineStep({ step: 1, stage_label: "1. Removing Background & Centering", done: false });

    const pollTimer = setInterval(async () => {
      try {
        const res = await axios.get(`/api/jobs/${encodeURIComponent(clientJobId)}`);
        if (res.data?.step) {
          setPipelineStep(res.data);
        }
      } catch {
        // Ignore transient poll errors while request starts
      }
    }, 450);

    try {
      const form = new FormData();
      const frontFile = captureMode === "multi" ? multiFiles.front || file : file;
      form.append("file", frontFile);
      if (captureMode === "multi") {
        if (multiFiles.side) form.append("side_file", multiFiles.side);
        if (multiFiles.back) form.append("back_file", multiFiles.back);
        if (multiFiles.top) form.append("top_file", multiFiles.top);
      }
      form.append("input_mode", inputMode);
      form.append("auto_remove_bg", String(autoRemoveBg));
      form.append("shape_profile", shapeProfile);
      form.append("target_height_mm", String(referenceDimensionMm));
      form.append("reference_axis", referenceAxis);
      form.append("filament_rate_inr", String(filamentRateInr));
      form.append("client_job_id", clientJobId);

      const { data } = await axios.post("/api/generate", form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setPipelineStep({ step: 4, stage_label: "4. Ready", done: true });
      setActiveModel(data);
      setLiveDetection(null);
      setGallery((prev) => [data, ...prev.filter((m) => m.job_id !== data.job_id)]);
      setModelVersion((v) => v + 1);
      setBackendOk(true);
    } catch (err) {
      setPipelineStep(null);
      const apiErr =
        err.response?.data?.detail ||
        (typeof err.response?.data === "string" ? err.response.data : "") ||
        err.message ||
        "3D API generation failed";
      setError(`3D Pipeline Error: ${apiErr}`);
    } finally {
      clearInterval(pollTimer);
      setLoading(false);
    }
  };

  const handleScaleAndExport = async ({
    jobId,
    referenceDimensionMm,
    referenceAxis = "z",
    filamentRateInr,
  }) => {
    setRescaling(true);
    setError("");
    try {
      const { data } = await axios.post("/api/scale-and-export", {
        job_id: jobId,
        reference_dimension_mm: referenceDimensionMm,
        reference_axis: referenceAxis,
        filament_rate_inr: filamentRateInr,
      });
      setActiveModel(data);
      setGallery((prev) => prev.map((m) => (m.job_id === jobId ? data : m)));
      setModelVersion((v) => v + 1);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || "Scale & export failed");
    } finally {
      setRescaling(false);
    }
  };

  const tabs = [
    { id: "studio", label: "3D Studio", icon: Cuboid },
    { id: "dfm", label: "DFM & Cost Breakdown", icon: Calculator },
    { id: "gallery", label: "Model Gallery", icon: Images },
  ];

  const p = healthInfo?.providers;
  const hasAnyProvider =
    p && (p.tripo_configured || p.meshy_configured || p.fal_configured || p.worker_configured);

  return (
    <div className="min-h-screen flex flex-col bg-[#F7F5F0] text-[#1E1D1B]">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 bg-[#F7F5F0]/95 backdrop-blur border-b border-[#DFDBD2] px-6 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-[#C85A32] text-white flex items-center justify-center shadow-sm">
            <Box className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-[#1E1D1B]">
              Transform2Shape
            </h1>
            <p className="text-[11px] text-[#5C5852]">
              Single &amp; Multi-View AI Image-to-3D • DFM Printability Studio
            </p>
          </div>
        </div>

        {/* Workspace Tabs */}
        <nav className="flex items-center gap-1.5 p-1 rounded-xl bg-[#EFECE6] border border-[#DFDBD2]">
          {tabs.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  active
                    ? "bg-[#1E1D1B] text-[#F7F5F0] shadow-sm"
                    : "text-[#5C5852] hover:text-[#1E1D1B]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            );
          })}
        </nav>

        {/* Backend & 3D API Provider Status */}
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-[11px] font-semibold border ${
              backendOk
                ? "bg-[#4A7C59]/15 text-[#4A7C59] border-[#4A7C59]/30"
                : "bg-[#C85A32]/15 text-[#C85A32] border-[#C85A32]/30"
            }`}
            title={
              !backendOk
                ? "Start FastAPI backend on port 8000"
                : hasAnyProvider
                ? "External 3D AI API configured in backend/.env"
                : "Using built-in local 3D reconstruction engine (external API keys optional in backend/.env)"
            }
          >
            <span
              className={`w-2 h-2 rounded-full ${
                backendOk ? "bg-[#4A7C59]" : "bg-[#C85A32]"
              }`}
            />
            {!backendOk
              ? "Backend Offline"
              : hasAnyProvider
              ? "3D API Connected"
              : "Local 3D Engine Ready"}
          </span>
        </div>
      </header>

      {/* Prominent Error Banner / Toast (Never Masked) */}
      {error && (
        <div
          role="alert"
          className="mx-6 mt-4 px-4 py-3 rounded-xl bg-[#B93822] text-white shadow-md flex items-start justify-between gap-3"
        >
          <div className="flex items-start gap-2.5 text-xs font-medium leading-relaxed">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span className="break-words">{error}</span>
          </div>
          <button
            type="button"
            onClick={() => setError("")}
            className="p-1 rounded-lg hover:bg-white/15 shrink-0"
            aria-label="Dismiss error"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 p-5 max-w-[1600px] w-full mx-auto">
        {activeTab === "studio" && (
          <div className="grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-5 h-full">
            <ControlPanel
              activeModel={activeModel}
              liveDetection={liveDetection}
              detecting={detecting}
              loading={loading}
              rescaling={rescaling}
              pipelineStep={pipelineStep}
              onDetect={handleDetect}
              onGenerate={handleGenerate}
              onScaleAndExport={handleScaleAndExport}
            />
            <Viewport3D
              activeModel={activeModel}
              modelVersion={modelVersion}
              loading={loading}
              pipelineStep={pipelineStep}
            />
          </div>
        )}

        {activeTab === "dfm" && <DfmBreakdownView activeModel={activeModel} />}

        {activeTab === "gallery" && (
          <GalleryView
            models={gallery}
            onRefresh={loadGallery}
            onSelectModel={(m) => {
              setActiveModel(m);
              setModelVersion((v) => v + 1);
              setActiveTab("studio");
            }}
          />
        )}
      </main>
    </div>
  );
}
