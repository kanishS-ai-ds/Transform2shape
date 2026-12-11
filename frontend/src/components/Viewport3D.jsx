import React, { Component, Suspense, useEffect, useMemo, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Environment,
  Grid,
  OrbitControls,
  useGLTF,
} from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import {
  Box,
  CheckCircle2,
  Download,
  Flame,
  Grid3X3,
  Layers,
  QrCode,
  RotateCw,
  Ruler,
  Sparkles,
  X,
} from "lucide-react";
import { QRCodeSVG } from "qrcode.react";

function PmremStudioFallback() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    pmrem.compileEquirectangularShader();
    const roomScene = new RoomEnvironment();
    const target = pmrem.fromScene(roomScene, 0.04);
    const prev = scene.environment;
    scene.environment = target.texture;
    return () => {
      scene.environment = prev;
      target.dispose();
      roomScene.dispose();
      pmrem.dispose();
    };
  }, [gl, scene]);
  return null;
}

class EnvErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    if (this.state.hasError) {
      return <PmremStudioFallback />;
    }
    return this.props.children;
  }
}

function buildOverhangMaterial() {
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {},
    vertexShader: `
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;
      void main() {
        float ny = normalize(vWorldNormal).y;
        bool isOverhang = (ny < -0.7071) && (vLocalPos.y > 0.02);
        vec3 baseSafe = vec3(0.84, 0.82, 0.78);
        vec3 sageSafe = vec3(0.29, 0.49, 0.35);
        vec3 hotWarn = vec3(0.85, 0.25, 0.16);
        float light = clamp(dot(normalize(vWorldNormal), normalize(vec3(0.5, 0.8, 0.6))) * 0.55 + 0.45, 0.25, 1.0);
        vec3 col = isOverhang ? hotWarn : mix(baseSafe, sageSafe, clamp(ny, 0.0, 1.0) * 0.35);
        gl_FragColor = vec4(col * light, 1.0);
      }
    `,
  });
}

function ModelMesh({ url, viewMode, showBounds }) {
  const gltf = useGLTF(url);

  const { normalizedGroup, boxSize, boxCenterY } = useMemo(() => {
    const root = gltf.scene.clone(true);
    const clayMat = new THREE.MeshStandardMaterial({
      color: "#DDD7CC",
      roughness: 0.72,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: "#C85A32",
      wireframe: true,
    });
    const overhangMat = buildOverhangMaterial();

    // Preserve original GLB materials unless Clay / Wireframe / Overhang mode is selected
    root.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (obj.geometry && !obj.geometry.attributes?.normal) {
        obj.geometry.computeVertexNormals();
      }
      if (!obj.userData.origMaterial) {
        const origMat = obj.material;
        const cloned = Array.isArray(origMat)
          ? origMat.map((m) => m.clone())
          : origMat.clone();
        const mats = Array.isArray(cloned) ? cloned : [cloned];
        mats.forEach((m) => {
          if (m.map) {
            m.map.colorSpace = THREE.SRGBColorSpace;
            m.map.needsUpdate = true;
          }
          if (m.emissiveMap) {
            m.emissiveMap.colorSpace = THREE.SRGBColorSpace;
            m.emissiveMap.needsUpdate = true;
          }
          m.needsUpdate = true;
        });
        obj.userData.origMaterial = cloned;
      }

      if (viewMode === "textured") {
        obj.material = obj.userData.origMaterial;
      } else if (viewMode === "clay") {
        obj.material = clayMat;
      } else if (viewMode === "wireframe") {
        obj.material = wireMat;
      } else if (viewMode === "overhang") {
        obj.material = overhangMat;
      }
    });

    // Normalize bounding box cleanly: sit on y = 0 with max dimension = 1.5 units centered X/Z
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
    const normScale = 1.5 / maxDim;

    root.scale.multiplyScalar(normScale);
    root.position.set(
      -center.x * normScale,
      -box.min.y * normScale,
      -center.z * normScale
    );
    root.updateMatrixWorld(true);

    const scaledSize = size.clone().multiplyScalar(normScale);
    return {
      normalizedGroup: root,
      boxSize: scaledSize,
      boxCenterY: scaledSize.y * 0.5,
    };
  }, [gltf.scene, viewMode]);

  return (
    <group>
      <primitive object={normalizedGroup} />
      {showBounds && boxSize.length() > 0 && (
        <mesh position={[0, boxCenterY, 0]}>
          <boxGeometry args={[boxSize.x, boxSize.y, boxSize.z]} />
          <meshBasicMaterial color="#C85A32" wireframe transparent opacity={0.42} />
        </mesh>
      )}
    </group>
  );
}

function PlaceholderSculpture() {
  return (
    <mesh position={[0, 0.75, 0]} castShadow>
      <icosahedronGeometry args={[0.62, 1]} />
      <meshStandardMaterial color="#C85A32" wireframe opacity={0.45} transparent />
    </mesh>
  );
}

export default function Viewport3D({ activeModel, modelVersion, loading, pipelineStep }) {
  const [viewMode, setViewMode] = useState("textured"); // textured | clay | wireframe | overhang
  const [autoRotate, setAutoRotate] = useState(true);
  const [showDims, setShowDims] = useState(true);
  const [qrOpen, setQrOpen] = useState(false);

  const glbSrc = activeModel?.glb_url ? `${activeModel.glb_url}?v=${modelVersion}` : null;

  useEffect(() => {
    if (glbSrc) {
      useGLTF.clear(glbSrc);
    }
  }, [glbSrc]);

  const fullGlbUrl = activeModel?.glb_url
    ? `${window.location.origin}${activeModel.glb_url}`
    : "";

  const viewModes = [
    { id: "textured", label: "Shaded / PBR", icon: Sparkles },
    { id: "clay", label: "Clay Inspect", icon: Layers },
    { id: "wireframe", label: "Wireframe", icon: Grid3X3 },
    { id: "overhang", label: "Overhang Risk", icon: Flame },
  ];

  const dims = activeModel?.dimensions_mm;

  return (
    <div className="relative flex flex-col h-full min-h-[560px] bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl overflow-hidden shadow-sm">
      {/* Top Inspection Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-[#F7F5F0]/95 border-b border-[#DFDBD2] z-10">
        <div className="flex flex-wrap items-center gap-1.5">
          {viewModes.map(({ id, label, icon: Icon }) => {
            const active = viewMode === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setViewMode(id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  active
                    ? "bg-[#1E1D1B] text-[#F7F5F0] shadow-sm"
                    : "bg-[#EFECE6] text-[#5C5852] hover:text-[#1E1D1B] border border-[#DFDBD2]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowDims((s) => !s)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
              showDims
                ? "bg-[#C85A32]/15 text-[#C85A32] border-[#C85A32]/30"
                : "bg-[#EFECE6] text-[#5C5852] border-[#DFDBD2]"
            }`}
          >
            <Ruler className="w-3.5 h-3.5" />
            Dimensions
          </button>

          <button
            type="button"
            onClick={() => setAutoRotate((r) => !r)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
              autoRotate
                ? "bg-[#4A7C59]/15 text-[#4A7C59] border-[#4A7C59]/30"
                : "bg-[#EFECE6] text-[#5C5852] border-[#DFDBD2]"
            }`}
          >
            <RotateCw className="w-3.5 h-3.5" />
            {autoRotate ? "Auto-Rotate On" : "Auto-Rotate Off"}
          </button>
        </div>
      </div>

      {/* Three.js Studio Viewport */}
      <div className="relative flex-1 bg-gradient-to-b from-[#F7F5F0] to-[#E6E2D8]">
        <Canvas
          shadows
          gl={{
            antialias: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.1,
            outputColorSpace: THREE.SRGBColorSpace,
          }}
          camera={{ position: [2.25, 1.75, 2.55], fov: 38, near: 0.05, far: 100 }}
        >
          <color attach="background" args={["#ECE8DF"]} />

          {/* Studio HDRI Environment + Key / Rim Lighting */}
          <ambientLight intensity={0.45} />
          <directionalLight
            position={[3.5, 5.5, 4.0]}
            intensity={1.5}
            color="#FFFDF9"
            castShadow
            shadow-bias={-0.0005}
          />
          <directionalLight position={[-3.2, 2.5, 2.2]} intensity={0.75} color="#FFF3E4" />
          <directionalLight position={[0, 3.0, -4.5]} intensity={1.15} color="#E6EEF7" />

          <EnvErrorBoundary>
            <Suspense fallback={<PmremStudioFallback />}>
              <Environment preset="studio" />
            </Suspense>
          </EnvErrorBoundary>

          <Suspense fallback={null}>
            {glbSrc ? (
              <ModelMesh key={glbSrc} url={glbSrc} viewMode={viewMode} showBounds={showDims} />
            ) : (
              <PlaceholderSculpture />
            )}
          </Suspense>

          <ContactShadows
            position={[0, 0.002, 0]}
            opacity={0.44}
            scale={4.5}
            blur={2.1}
            far={2.5}
            color="#3D3830"
          />

          <Grid
            args={[4.4, 4.4]}
            cellSize={0.2}
            cellThickness={0.6}
            cellColor="#CFCAC0"
            sectionSize={1.0}
            sectionThickness={1.1}
            sectionColor="#B2ACA0"
            fadeDistance={9}
            position={[0, -0.002, 0]}
          />

          <OrbitControls
            makeDefault
            target={[0, 0.65, 0]}
            autoRotate={autoRotate}
            autoRotateSpeed={1.35}
            minDistance={0.9}
            maxDistance={8.5}
            maxPolarAngle={Math.PI * 0.49}
          />
        </Canvas>

        {/* Live 4-Step Loading Overlay */}
        {loading && (
          <div className="absolute inset-0 bg-[#F7F5F0]/80 backdrop-blur-sm flex items-center justify-center z-20">
            <div className="bg-[#EFECE6] border border-[#DFDBD2] rounded-2xl px-7 py-6 shadow-lg text-center max-w-sm w-full mx-4">
              <RotateCw className="w-7 h-7 text-[#C85A32] animate-spin mx-auto mb-3" />
              <div className="text-sm font-bold text-[#1E1D1B]">
                {pipelineStep?.stage_label || "1. Removing Background & Centering"}
              </div>
              <p className="text-xs text-[#5C5852] mt-1">
                Preprocessing input, reconstructing 3D geometry, preserving textures &amp; repairing STL.
              </p>
            </div>
          </div>
        )}

        {/* Top-left Geometry & Print-Ready Overlay Pill */}
        {activeModel && (
          <div className="absolute top-3 left-3 bg-[#F7F5F0]/92 backdrop-blur border border-[#DFDBD2] rounded-xl px-3 py-1.5 text-[11px] font-mono text-[#5C5852] flex flex-wrap items-center gap-2.5 shadow-sm">
            <span>
              <strong className="text-[#1E1D1B]">
                {activeModel.vertex_count?.toLocaleString()}
              </strong>{" "}
              verts
            </span>
            <span>•</span>
            <span>
              <strong className="text-[#1E1D1B]">
                {activeModel.face_count?.toLocaleString()}
              </strong>{" "}
              faces
            </span>
            {activeModel.view_count > 1 && (
              <>
                <span>•</span>
                <span className="text-[#C85A32] font-bold">
                  {activeModel.view_count}-View Fusion
                </span>
              </>
            )}
          </div>
        )}

        {/* Top-right Real-World Dimension HUD Overlay */}
        {activeModel && showDims && dims && (
          <div className="absolute top-3 right-3 bg-[#F7F5F0]/92 backdrop-blur border border-[#DFDBD2] rounded-xl px-3 py-2 text-[11px] shadow-sm flex flex-col gap-1">
            <div className="flex items-center justify-between gap-3">
              <span className="font-bold text-[#1E1D1B] flex items-center gap-1">
                <Ruler className="w-3.5 h-3.5 text-[#C85A32]" />
                {dims.x} × {dims.y} × {dims.z} mm
              </span>
              {activeModel.is_watertight && (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-[#4A7C59]/15 text-[#4A7C59] text-[10px] font-semibold">
                  <CheckCircle2 className="w-3 h-3" />
                  Print Ready
                </span>
              )}
            </div>
            <div className="text-[10px] font-mono text-[#5C5852]">
              Vol: {activeModel.volume_cm3} cm³ • Area: {activeModel.surface_area_cm2} cm²
            </div>
          </div>
        )}
      </div>

      {/* Bottom Export & AR Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-[#F7F5F0] border-t border-[#DFDBD2]">
        <div className="flex items-center gap-2 text-xs text-[#5C5852]">
          <Box className="w-4 h-4 text-[#C85A32]" />
          <span>
            {activeModel
              ? `${activeModel.engine_used} • Z-height ${activeModel.dimensions_mm?.z} mm`
              : "Upload single or multi-view images to generate exportable 3D models"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={activeModel?.stl_url || "#"}
            download={activeModel ? `${activeModel.job_id}.stl` : undefined}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold transition-all ${
              activeModel
                ? "bg-[#C85A32] text-white hover:bg-[#b24d28] shadow-sm"
                : "bg-[#DFDBD2] text-[#5C5852] pointer-events-none"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            .STL (3D-Printable)
          </a>

          <a
            href={activeModel?.glb_url || "#"}
            download={activeModel ? `${activeModel.job_id}.glb` : undefined}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border transition-all ${
              activeModel
                ? "bg-[#EFECE6] text-[#1E1D1B] border-[#DFDBD2] hover:border-[#1E1D1B]"
                : "bg-[#EFECE6] text-[#5C5852] border-[#DFDBD2] opacity-50 pointer-events-none"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            .GLB (Textured)
          </a>

          <a
            href={activeModel?.raw_glb_url || "#"}
            download={activeModel?.raw_glb_url ? `${activeModel.job_id}_raw_api.glb` : undefined}
            title="Download untouched raw GLB directly from the external 3D AI API"
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border transition-all ${
              activeModel?.raw_glb_url
                ? "bg-[#EFECE6] text-[#1E1D1B] border-[#DFDBD2] hover:border-[#1E1D1B]"
                : "bg-[#EFECE6] text-[#5C5852] border-[#DFDBD2] opacity-40 pointer-events-none"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            Download Raw API .GLB
          </a>

          <a
            href={activeModel?.obj_url || "#"}
            download={activeModel ? `${activeModel.job_id}.obj` : undefined}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border transition-all ${
              activeModel
                ? "bg-[#EFECE6] text-[#1E1D1B] border-[#DFDBD2] hover:border-[#1E1D1B]"
                : "bg-[#EFECE6] text-[#5C5852] border-[#DFDBD2] opacity-50 pointer-events-none"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            .OBJ
          </a>

          <button
            type="button"
            disabled={!activeModel}
            onClick={() => setQrOpen(true)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-[#1E1D1B] text-[#F7F5F0] hover:bg-[#33312E] disabled:opacity-40 transition-all"
          >
            <QrCode className="w-3.5 h-3.5" />
            View in AR (QR)
          </button>
        </div>
      </div>

      {/* AR QR Modal */}
      {qrOpen && activeModel && (
        <div
          className="fixed inset-0 z-50 bg-[#1E1D1B]/50 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setQrOpen(false)}
        >
          <div
            className="bg-[#F7F5F0] border border-[#DFDBD2] rounded-2xl max-w-sm w-full p-6 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-base font-bold text-[#1E1D1B]">View 3D Model in AR</h3>
                <p className="text-xs text-[#5C5852]">
                  Scan with your mobile camera to open the GLB asset
                </p>
              </div>
              <button
                type="button"
                onClick={() => setQrOpen(false)}
                className="p-1.5 rounded-lg bg-[#EFECE6] border border-[#DFDBD2] text-[#5C5852] hover:text-[#1E1D1B]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="bg-white border border-[#DFDBD2] rounded-xl p-5 flex justify-center">
              <QRCodeSVG
                value={fullGlbUrl}
                size={190}
                bgColor="#FFFFFF"
                fgColor="#1E1D1B"
                level="M"
              />
            </div>

            <div className="mt-4 p-2.5 rounded-lg bg-[#EFECE6] border border-[#DFDBD2] text-[11px] font-mono text-[#5C5852] break-all">
              {fullGlbUrl}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
