import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  ImagePlus,
  Layers,
  PenTool,
  RefreshCw,
  Ruler,
  ScanSearch,
  Scissors,
  Sparkles,
  Upload,
  Wand2,
  X,
} from "lucide-react";

const PIPELINE_STEPS = [
  { id: 1, label: "1. Removing Background & Centering" },
  { id: 2, label: "2. Reconstructing 3D Geometry" },
  { id: 3, label: "3. Repairing Mesh & Normals" },
  { id: 4, label: "4. Ready" },
];

const VIEW_SLOTS = [
  { key: "front", label: "Front", hint: "Primary (Required)" },
  { key: "side", label: "Side", hint: "Profile / Depth" },
  { key: "back", label: "Back", hint: "Rear Texture" },
  { key: "top", label: "Top", hint: "Plan Contour" },
];

function createSampleFile(kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 420;
  canvas.height = 420;
  const ctx = canvas.getContext("2d");

  if (kind === "sketch") {
    ctx.fillStyle = "#FBF9F5";
    ctx.fillRect(0, 0, 420, 420);
    ctx.strokeStyle = "#1E1D1B";
    ctx.lineWidth = 8;
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(165, 70);
    ctx.lineTo(255, 70);
    ctx.lineTo(240, 140);
    ctx.bezierCurveTo(300, 195, 315, 290, 275, 360);
    ctx.lineTo(145, 360);
    ctx.bezierCurveTo(105, 290, 120, 195, 180, 140);
    ctx.closePath();
    ctx.stroke();
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(155, 225);
    ctx.quadraticCurveTo(210, 240, 265, 225);
    ctx.stroke();
  } else {
    ctx.fillStyle = "#F5F3EE";
    ctx.fillRect(0, 0, 420, 420);
    ctx.strokeStyle = "#A94422";
    ctx.lineWidth = 26;
    ctx.beginPath();
    ctx.arc(295, 220, 56, -Math.PI * 0.44, Math.PI * 0.44);
    ctx.stroke();

    const grad = ctx.createLinearGradient(110, 110, 285, 110);
    grad.addColorStop(0, "#9E4020");
    grad.addColorStop(0.35, "#D96B43");
    grad.addColorStop(1, "#A84523");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(115, 115, 180, 215, [16, 16, 30, 30]);
    ctx.fill();

    ctx.fillStyle = "#EBC3B2";
    ctx.beginPath();
    ctx.ellipse(205, 118, 88, 16, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      resolve(new File([blob], `sample_${kind}.png`, { type: "image/png" }));
    }, "image/png");
  });
}

export default function ControlPanel({
  activeModel,
  liveDetection,
  detecting,
  loading,
  rescaling,
  pipelineStep,
  onDetect,
  onGenerate,
  onScaleAndExport,
}) {
  const [captureMode, setCaptureMode] = useState("single"); // single | multi
  const [inputMode, setInputMode] = useState("photo"); // photo | sketch
  const [autoRemoveBg, setAutoRemoveBg] = useState(true); // default ON for cluttered photos, OFF for studio shots
  const [shapeProfile, setShapeProfile] = useState("auto");
  const [inspectOpen, setInspectOpen] = useState(false);

  // Single image state
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  // Multi-view (2-4 angles) state
  const [multiFiles, setMultiFiles] = useState({ front: null, side: null, back: null, top: null });
  const [multiPreviews, setMultiPreviews] = useState({ front: null, side: null, back: null, top: null });

  // Real-world reference dimension scaling
  const [referenceAxis, setReferenceAxis] = useState("z"); // z | x | y | max
  const [unit, setUnit] = useState("mm"); // mm | cm
  const [referenceVal, setReferenceVal] = useState(110);
  const [filamentRateInr, setFilamentRateInr] = useState(1.8);
  const [dragActive, setDragActive] = useState(false);

  const fileRef = useRef(null);
  const slotRefs = {
    front: useRef(null),
    side: useRef(null),
    back: useRef(null),
    top: useRef(null),
  };

  const referenceDimMm = unit === "cm" ? Number(referenceVal) * 10 : Number(referenceVal);

  const setDimFromMm = (mmVal) => {
    const rounded = unit === "cm" ? Number((mmVal / 10).toFixed(1)) : Math.round(mmVal);
    setReferenceVal(rounded);
  };

  const handleUnitToggle = (nextUnit) => {
    if (nextUnit === unit) return;
    if (nextUnit === "cm") {
      setReferenceVal(Number((Number(referenceVal) / 10).toFixed(1)));
    } else {
      setReferenceVal(Math.round(Number(referenceVal) * 10));
    }
    setUnit(nextUnit);
  };

  const handleFilePick = async (file, modeOverride, bgOverride) => {
    if (!file) return;
    const activeMode = modeOverride || inputMode;
    const useBg = typeof bgOverride === "boolean" ? bgOverride : autoRemoveBg;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    if (onDetect) {
      const detRes = await onDetect({ file, inputMode: activeMode, autoRemoveBg: useBg });
      if (detRes?.detection?.suggested_height_mm) {
        setDimFromMm(detRes.detection.suggested_height_mm);
      }
    }
  };

  const handleToggleAutoBg = async (nextVal) => {
    setAutoRemoveBg(nextVal);
    const activeFile = captureMode === "single" ? selectedFile : multiFiles.front;
    if (activeFile && onDetect) {
      await onDetect({ file: activeFile, inputMode, autoRemoveBg: nextVal });
    }
  };

  const handleMultiSlotPick = async (slotKey, file) => {
    if (!file) return;
    setMultiFiles((prev) => ({ ...prev, [slotKey]: file }));
    setMultiPreviews((prev) => ({ ...prev, [slotKey]: URL.createObjectURL(file) }));
    if (slotKey === "front" && onDetect) {
      const detRes = await onDetect({ file, inputMode, autoRemoveBg });
      if (detRes?.detection?.suggested_height_mm) {
        setDimFromMm(detRes.detection.suggested_height_mm);
      }
    }
  };

  const clearMultiSlot = (slotKey, e) => {
    e.stopPropagation();
    setMultiFiles((prev) => ({ ...prev, [slotKey]: null }));
    setMultiPreviews((prev) => ({ ...prev, [slotKey]: null }));
  };

  const multiCount = Object.values(multiFiles).filter(Boolean).length;
  const canSubmit =
    captureMode === "single"
      ? Boolean(selectedFile)
      : Boolean(multiFiles.front) && multiCount >= 2;

  const handleSample = async (modeKind) => {
    const file = await createSampleFile(modeKind);
    setCaptureMode("single");
    setInputMode(modeKind);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    onGenerate({
      file,
      captureMode: "single",
      inputMode: modeKind,
      autoRemoveBg,
      shapeProfile,
      referenceDimensionMm: referenceDimMm,
      referenceAxis,
      filamentRateInr,
    });
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!canSubmit) return;
    onGenerate({
      file: selectedFile,
      multiFiles,
      captureMode,
      inputMode,
      autoRemoveBg,
      shapeProfile,
      referenceDimensionMm: referenceDimMm,
      referenceAxis,
      filamentRateInr,
    });
  };

  const dims = activeModel?.dimensions_mm;
  const detection = liveDetection?.detection || activeModel?.detection;
  const detectedImgUrl = liveDetection?.detected_image_url || activeModel?.detected_image_url;
  const preprocImgUrl =
    liveDetection?.preprocessed_image_url ||
    activeModel?.preprocessed_image_url ||
    liveDetection?.clean_image_url ||
    activeModel?.clean_image_url;

  return (
    <div className="flex flex-col gap-4">
      {/* Input Mode + Upload Card */}
      <form
        onSubmit={handleSubmit}
        className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-4 flex flex-col gap-3.5 shadow-sm"
      >
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-[#5C5852]">
            1. Source Input
          </span>
          <div className="flex gap-1.5">
            <button
              type="button"
              onClick={() => handleSample("photo")}
              disabled={loading}
              className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-[#F7F5F0] border border-[#DFDBD2] text-[#5C5852] hover:text-[#1E1D1B]"
            >
              Demo Photo
            </button>
            <button
              type="button"
              onClick={() => handleSample("sketch")}
              disabled={loading}
              className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-[#F7F5F0] border border-[#DFDBD2] text-[#5C5852] hover:text-[#1E1D1B]"
            >
              Demo Sketch
            </button>
          </div>
        </div>

        {/* Single Image vs Multi-View (2-4 Angles) Toggle */}
        <div className="grid grid-cols-2 gap-1.5 p-1 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
          <button
            type="button"
            onClick={() => setCaptureMode("single")}
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all ${
              captureMode === "single"
                ? "bg-[#C85A32] text-white shadow-sm"
                : "text-[#5C5852] hover:text-[#1E1D1B]"
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            Single Image
          </button>
          <button
            type="button"
            onClick={() => setCaptureMode("multi")}
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all ${
              captureMode === "multi"
                ? "bg-[#C85A32] text-white shadow-sm"
                : "text-[#5C5852] hover:text-[#1E1D1B]"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Multi-View (2–4 Angles)
          </button>
        </div>

        {/* Photo vs Hand-Drawn Sketch Toggle */}
        <div className="grid grid-cols-2 gap-1.5 p-1 rounded-xl bg-[#F7F5F0] border border-[#DFDBD2]">
          <button
            type="button"
            onClick={() => setInputMode("photo")}
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all ${
              inputMode === "photo"
                ? "bg-[#1E1D1B] text-[#F7F5F0] shadow-sm"
                : "text-[#5C5852] hover:text-[#1E1D1B]"
            }`}
          >
            <Sparkles className="w-3 h-3" />
            Product Photo
          </button>
          <button
            type="button"
            onClick={() => setInputMode("sketch")}
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all ${
              inputMode === "sketch"
                ? "bg-[#1E1D1B] text-[#F7F5F0] shadow-sm"
                : "text-[#5C5852] hover:text-[#1E1D1B]"
            }`}
          >
            <PenTool className="w-3 h-3" />
            Hand-Drawn Sketch
          </button>
        </div>

        {/* Auto-Remove Background Toggle */}
        {inputMode === "photo" && (
          <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl px-3 py-2 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-[11px] font-semibold text-[#1E1D1B] flex items-center gap-1.5">
                <Scissors className="w-3.5 h-3.5 text-[#C85A32]" />
                Auto-Remove Background
              </div>
              <div className="text-[10px] text-[#5C5852] leading-tight mt-0.5">
                {autoRemoveBg
                  ? "ON (cluttered photos -> pure white #FFFFFF pad)"
                  : "OFF (clean studio shot -> keeps thin handles intact)"}
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={autoRemoveBg}
              onClick={() => handleToggleAutoBg(!autoRemoveBg)}
              className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors ${
                autoRemoveBg ? "bg-[#4A7C59]" : "bg-[#CFCAC0]"
              }`}
            >
              <span
                className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow transition-transform ${
                  autoRemoveBg ? "translate-x-4" : "translate-x-0"
                }`}
              />
            </button>
          </div>
        )}

        {/* Single Upload Zone OR Multi-View 4-Angle Grid */}
        {captureMode === "single" ? (
          <div
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              handleFilePick(e.dataTransfer.files?.[0]);
            }}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-4 text-center transition-all ${
              dragActive
                ? "border-[#C85A32] bg-[#C85A32]/10"
                : "border-[#DFDBD2] bg-[#F7F5F0] hover:border-[#C85A32]/60"
            }`}
          >
            <ImagePlus className="w-6 h-6 text-[#C85A32] mx-auto mb-1.5" />
            <div className="text-xs font-semibold text-[#1E1D1B]">
              {inputMode === "sketch"
                ? "Drop pencil/ink sketch (PNG/JPG)"
                : "Drop product photograph (PNG/JPG)"}
            </div>
            <div className="text-[11px] text-[#5C5852] mt-0.5">
              1024×1024 pure white #FFFFFF square pad • 80% framing
            </div>
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(e) => handleFilePick(e.target.files?.[0])}
            />
          </div>
        ) : (
          <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5 flex flex-col gap-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-[#1E1D1B]">Upload 2–4 Angles for Higher Accuracy</span>
              <span className="px-2 py-0.5 rounded-full bg-[#EFECE6] border border-[#DFDBD2] font-mono text-[10px] text-[#5C5852]">
                {multiCount}/4 views
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {VIEW_SLOTS.map(({ key, label, hint }) => {
                const thumb = multiPreviews[key];
                return (
                  <div
                    key={key}
                    onClick={() => slotRefs[key].current?.click()}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      handleMultiSlotPick(key, e.dataTransfer.files?.[0]);
                    }}
                    className={`relative cursor-pointer rounded-xl border border-dashed p-2 flex flex-col items-center justify-center h-24 transition-all overflow-hidden ${
                      thumb
                        ? "border-[#4A7C59]/60 bg-white"
                        : "border-[#DFDBD2] bg-[#EFECE6]/60 hover:border-[#C85A32]/60"
                    }`}
                  >
                    {thumb ? (
                      <>
                        <img src={thumb} alt={label} className="w-full h-full object-contain" />
                        <span className="absolute bottom-1 left-1 px-1.5 py-0.5 rounded bg-[#1E1D1B]/80 text-[#F7F5F0] text-[9px] font-semibold">
                          {label}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => clearMultiSlot(key, e)}
                          className="absolute top-1 right-1 p-0.5 rounded-full bg-[#1E1D1B]/75 text-white hover:bg-[#C85A32]"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </>
                    ) : (
                      <>
                        <Upload className="w-4 h-4 text-[#C85A32] mb-1" />
                        <div className="text-[11px] font-bold text-[#1E1D1B]">{label}</div>
                        <div className="text-[9px] text-[#5C5852] text-center">{hint}</div>
                      </>
                    )}
                    <input
                      ref={slotRefs[key]}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      hidden
                      onChange={(e) => handleMultiSlotPick(key, e.target.files?.[0])}
                    />
                  </div>
                );
              })}
            </div>
            {multiFiles.front && multiCount < 2 && (
              <div className="text-[10px] text-[#C85A32] font-medium">
                Add at least 1 more angle (Side, Back, or Top) to run Multi-View reconstruction.
              </div>
            )}
          </div>
        )}

        {/* 4-Step Pipeline Progress Stepper */}
        {(loading || pipelineStep) && (
          <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5 flex flex-col gap-1.5">
            <div className="text-[10px] font-bold uppercase tracking-wider text-[#5C5852]">
              Reconstruction Pipeline
            </div>
            <div className="space-y-1">
              {PIPELINE_STEPS.map((st) => {
                const curStep = pipelineStep?.step || 1;
                const isDone = pipelineStep?.done ? true : curStep > st.id;
                const isActive = !pipelineStep?.done && curStep === st.id;
                return (
                  <div
                    key={st.id}
                    className={`flex items-center justify-between px-2 py-1 rounded-lg text-[11px] transition-all ${
                      isDone
                        ? "bg-[#4A7C59]/12 text-[#4A7C59] font-semibold"
                        : isActive
                        ? "bg-[#C85A32]/12 text-[#C85A32] font-semibold"
                        : "text-[#5C5852]/70"
                    }`}
                  >
                    <span>{st.label}</span>
                    {isDone ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#4A7C59]" />
                    ) : isActive ? (
                      <RefreshCw className="w-3 h-3 animate-spin text-[#C85A32]" />
                    ) : (
                      <span className="w-1.5 h-1.5 rounded-full bg-[#DFDBD2]" />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* View Pre-Processed Input & AI Detection Preview */}
        {(previewUrl || multiPreviews.front || detectedImgUrl || preprocImgUrl) && (
          <div className="grid grid-cols-2 gap-2">
            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2">
              <div className="text-[10px] font-semibold text-[#5C5852] uppercase mb-1 truncate">
                {detecting ? "Detecting..." : "1. Detection"}
              </div>
              <div className="h-24 rounded-lg bg-white border border-[#DFDBD2] flex items-center justify-center overflow-hidden">
                {detectedImgUrl ? (
                  <img
                    src={detectedImgUrl}
                    alt="Detected object"
                    className="w-full h-full object-contain"
                  />
                ) : previewUrl || multiPreviews.front ? (
                  <img
                    src={previewUrl || multiPreviews.front}
                    alt="Uploaded input"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <span className="text-[10px] text-[#5C5852]">Pending</span>
                )}
              </div>
            </div>

            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2">
              <div className="flex items-center justify-between gap-1 mb-1">
                <span className="text-[10px] font-semibold text-[#5C5852] uppercase truncate">
                  2. Pre-Processed Input
                </span>
                {preprocImgUrl && (
                  <button
                    type="button"
                    onClick={() => setInspectOpen(true)}
                    className="inline-flex items-center gap-0.5 text-[10px] font-bold text-[#C85A32] hover:underline shrink-0"
                  >
                    <Eye className="w-3 h-3" />
                    View
                  </button>
                )}
              </div>
              <div
                onClick={() => preprocImgUrl && setInspectOpen(true)}
                className="h-24 rounded-lg bg-white border border-[#DFDBD2] flex items-center justify-center overflow-hidden cursor-pointer"
                title="Exact 1024x1024 #FFFFFF input sent to 3D API"
              >
                {preprocImgUrl ? (
                  <img
                    src={preprocImgUrl}
                    alt="Pre-processed API input"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <span className="text-[10px] text-[#5C5852]">Pending</span>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Automatic Object Detection Summary */}
        {detection && (
          <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-[#5C5852]">
                <ScanSearch className="w-3.5 h-3.5 text-[#C85A32]" />
                Auto Object Detection
              </span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[#4A7C59]/15 text-[#4A7C59]">
                {Math.round((detection.confidence || 0.85) * 100)}% conf
              </span>
            </div>

            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-bold text-[#1E1D1B]">{detection.label}</div>
                <div className="text-[10px] text-[#5C5852]">
                  {detection.source || "AI Detector"}
                </div>
              </div>
              {detection.palette?.length > 0 && (
                <div className="flex items-center gap-1">
                  {detection.palette.map((hex) => (
                    <span
                      key={hex}
                      title={hex}
                      className="w-4 h-4 rounded border border-[#DFDBD2]"
                      style={{ backgroundColor: hex }}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Real-World Dimensions Scaling */}
        <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-3 flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1E1D1B]">
              <Ruler className="w-3.5 h-3.5 text-[#C85A32]" />
              Real-World Dimensions
            </span>
            <div className="inline-flex rounded-lg border border-[#DFDBD2] overflow-hidden bg-white">
              <button
                type="button"
                onClick={() => handleUnitToggle("mm")}
                className={`px-2 py-0.5 text-[10px] font-bold ${
                  unit === "mm" ? "bg-[#1E1D1B] text-[#F7F5F0]" : "text-[#5C5852]"
                }`}
              >
                mm
              </button>
              <button
                type="button"
                onClick={() => handleUnitToggle("cm")}
                className={`px-2 py-0.5 text-[10px] font-bold ${
                  unit === "cm" ? "bg-[#1E1D1B] text-[#F7F5F0]" : "text-[#5C5852]"
                }`}
              >
                cm
              </button>
            </div>
          </div>

          <div className="grid grid-cols-[1fr_92px] gap-2">
            <select
              value={referenceAxis}
              onChange={(e) => setReferenceAxis(e.target.value)}
              className="px-2 py-1.5 text-xs font-medium bg-white border border-[#DFDBD2] rounded-lg text-[#1E1D1B]"
            >
              <option value="z">Height (Z-axis)</option>
              <option value="x">Length / Width (X)</option>
              <option value="y">Depth (Y-axis)</option>
              <option value="max">Max Bounding Span</option>
            </select>
            <input
              type="number"
              min={unit === "cm" ? 1 : 10}
              max={unit === "cm" ? 50 : 500}
              step={unit === "cm" ? 0.5 : 1}
              value={referenceVal}
              onChange={(e) => setReferenceVal(e.target.value)}
              className="px-2 py-1.5 text-right font-mono text-xs font-semibold bg-white border border-[#DFDBD2] rounded-lg text-[#1E1D1B]"
            />
          </div>

          <div className="flex items-center justify-between gap-2 pt-1 border-t border-[#DFDBD2]">
            <label className="text-[11px] text-[#5C5852]">Filament Rate (₹/g)</label>
            <input
              type="number"
              step="0.1"
              min="0.5"
              value={filamentRateInr}
              onChange={(e) => setFilamentRateInr(Number(e.target.value))}
              className="w-20 px-2 py-1 text-right font-mono text-xs bg-white border border-[#DFDBD2] rounded-lg text-[#1E1D1B]"
            />
          </div>

          {activeModel && onScaleAndExport && (
            <button
              type="button"
              disabled={rescaling || loading}
              onClick={() =>
                onScaleAndExport({
                  jobId: activeModel.job_id,
                  referenceDimensionMm: referenceDimMm,
                  referenceAxis,
                  filamentRateInr,
                })
              }
              className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-semibold bg-[#EFECE6] border border-[#DFDBD2] text-[#1E1D1B] hover:border-[#1E1D1B] disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${rescaling ? "animate-spin" : ""}`} />
              {rescaling ? "Scaling & Re-Exporting..." : "Apply Dimension Scale & Export"}
            </button>
          )}
        </div>

        <button
          type="submit"
          disabled={!canSubmit || loading}
          className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-sm font-bold bg-[#C85A32] text-white hover:bg-[#b24d28] disabled:opacity-45 shadow-sm transition-all"
        >
          <Wand2 className="w-4 h-4" />
          {loading
            ? "Generating 3D Model..."
            : captureMode === "multi"
            ? `Reconstruct from ${multiCount} Angles`
            : "Generate 3D Model"}
        </button>
      </form>

      {/* Real-World Dimensions & 3D Print Readiness Card */}
      <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl p-4 flex flex-col gap-3 shadow-sm">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-bold uppercase tracking-wider text-[#5C5852]">
            2. Real-World Dimensions &amp; DFM
          </span>
          {activeModel ? (
            activeModel.is_watertight ? (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#4A7C59]/15 text-[#4A7C59] border border-[#4A7C59]/30">
                <CheckCircle2 className="w-3 h-3" />
                Watertight / 3D-Print Ready
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#C85A32]/15 text-[#C85A32] border border-[#C85A32]/30">
                <AlertTriangle className="w-3 h-3" />
                Open Mesh (Needs Repair)
              </span>
            )
          ) : (
            <span className="text-[11px] text-[#5C5852]">Awaiting model</span>
          )}
        </div>

        {activeModel ? (
          <div className="grid grid-cols-2 gap-2">
            <div className="col-span-2 bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5 flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase text-[#5C5852]">Bounding Box (L × W × H)</div>
                <div className="text-xs font-mono font-bold text-[#1E1D1B] mt-0.5">
                  {dims ? `${dims.x} × ${dims.y} × ${dims.z} mm` : "—"}
                </div>
              </div>
              {dims && (
                <div className="text-[10px] font-mono text-[#5C5852] text-right">
                  {(dims.x / 10).toFixed(1)} × {(dims.y / 10).toFixed(1)} × {(dims.z / 10).toFixed(1)} cm
                </div>
              )}
            </div>
            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5">
              <div className="text-[10px] uppercase text-[#5C5852]">Volume</div>
              <div className="text-xs font-mono font-semibold text-[#1E1D1B] mt-0.5">
                {activeModel.volume_cm3} cm³
              </div>
            </div>
            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5">
              <div className="text-[10px] uppercase text-[#5C5852]">Surface Area</div>
              <div className="text-xs font-mono font-semibold text-[#1E1D1B] mt-0.5">
                {activeModel.surface_area_cm2} cm²
              </div>
            </div>
            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5">
              <div className="text-[10px] uppercase text-[#5C5852]">Overhang (&gt;45°)</div>
              <div
                className={`text-xs font-mono font-semibold mt-0.5 ${
                  activeModel.overhang_percentage > 18 ? "text-[#C85A32]" : "text-[#4A7C59]"
                }`}
              >
                {activeModel.overhang_percentage}%
              </div>
            </div>
            <div className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-xl p-2.5">
              <div className="text-[10px] uppercase text-[#5C5852]">PLA &amp; Cost</div>
              <div className="text-xs font-mono font-bold text-[#C85A32] mt-0.5">
                {activeModel.pla_weight_grams}g • ₹{activeModel.estimated_cost_inr}
              </div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-[#5C5852] py-2">
            Upload a single photo or 2–4 multi-view photos to inspect dimensions &amp; printability.
          </div>
        )}
      </div>

      {/* Lightbox Modal for Pre-Processed Input Verification */}
      {inspectOpen && preprocImgUrl && (
        <div
          className="fixed inset-0 z-50 bg-[#1E1D1B]/60 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setInspectOpen(false)}
        >
          <div
            className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-2xl max-w-lg w-full p-5 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="text-sm font-bold text-[#1E1D1B]">Pre-Processed Input Sent to 3D API</h3>
                <p className="text-[11px] text-[#5C5852]">
                  1024×1024 pure white (#FFFFFF) canvas (saved as last_preprocessed.png)
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspectOpen(false)}
                className="p-1.5 rounded-lg bg-[#EFECE6] border border-[#DFDBD2] text-[#5C5852] hover:text-[#1E1D1B]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="bg-white border border-[#DFDBD2] rounded-xl p-3 flex justify-center">
              <img
                src={preprocImgUrl}
                alt="1024x1024 Pre-processed input"
                className="max-h-[420px] w-auto object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
