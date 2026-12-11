"""Transform2Shape FastAPI Backend — Image & Sketch-to-3D Reconstruction and DFM Studio."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import struct
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel
from scipy import ndimage

from object_detector import detect_object, start_background_warmup
import object_detector
from reconstruction_providers import (
    get_provider_status,
    run_external_3d_reconstruction,
)
from reconstructor_3d import reconstruct_clean_3d

logger = logging.getLogger("transform2shape.api")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import trimesh  # type: ignore
except ImportError:
    trimesh = None

try:
    from rembg import new_session as rembg_new_session, remove as rembg_remove  # type: ignore
except Exception:
    rembg_new_session = None
    rembg_remove = None

_REMBG_SESSION = None


def _warmup_rembg_session() -> None:
    """Warm lightweight u2netp (~4.7 MB) rembg ONNX session in background so uploads stay instant."""
    global _REMBG_SESSION
    if rembg_new_session is None or _REMBG_SESSION is not None:
        return
    try:
        _REMBG_SESSION = rembg_new_session("u2netp")
    except Exception:
        _REMBG_SESSION = None

OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class RescaleRequest(BaseModel):
    target_height_mm: float = 100.0
    filament_rate_inr: float = 1.8


class ScaleAndExportRequest(BaseModel):
    job_id: str
    reference_dimension_mm: float = 100.0
    reference_axis: str = "z"  # z (height) | x (width) | y (depth) | max
    filament_rate_inr: float = 1.8


# Live job progress store for 4-step frontend indicator
_JOB_PROGRESS: Dict[str, Dict[str, Any]] = {}


def _set_job_progress(job_id: str, step: int, stage_label: str, done: bool = False) -> None:
    _JOB_PROGRESS[job_id] = {
        "job_id": job_id,
        "step": step,
        "total_steps": 4,
        "stage_label": stage_label,
        "done": done,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Image Preprocessing (Sketch Cleanup + Background Removal + 512x512 Center Crop)
# ---------------------------------------------------------------------------

def _preprocess_sketch(img_bgr: np.ndarray) -> np.ndarray:
    """Clean hand-drawn sketches with adaptive thresholding, line thickening, and contrast normalization."""
    if cv2 is not None:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_inv = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 8
        )
        kernel = np.ones((3, 3), np.uint8)
        thick = cv2.dilate(binary_inv, kernel, iterations=1)
        thick = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Fill outer enclosed sketch contours while preserving true interior holes (mug handles, gear bores)
        contours, hierarchy = cv2.findContours(thick, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(thick)
        min_area = (img_bgr.shape[0] * img_bgr.shape[1]) * 0.004
        if hierarchy is not None:
            hier = hierarchy[0]
            for idx, c in enumerate(contours):
                if cv2.contourArea(c) < min_area:
                    continue
                if hier[idx][3] == -1:  # outer contour
                    cv2.drawContours(filled_mask, [c], -1, 255, thickness=cv2.FILLED)
            for idx, c in enumerate(contours):
                if hier[idx][3] != -1 and cv2.contourArea(c) >= min_area:  # interior cutout hole
                    cv2.drawContours(filled_mask, [c], -1, 0, thickness=cv2.FILLED)
        if np.sum(filled_mask > 0) < min_area:
            filled_mask = ndimage.binary_fill_holes(thick > 0).astype(np.uint8) * 255

        # Composite crisp charcoal sketch strokes inside filled warm-stone body
        rgb = np.full((img_bgr.shape[0], img_bgr.shape[1], 3), 245, dtype=np.uint8)
        body = filled_mask > 0
        rgb[body] = np.array([224, 214, 198], dtype=np.uint8)
        ink = (thick > 0) & body
        rgb[ink] = np.array([45, 42, 39], dtype=np.uint8)
        rgba = np.dstack([rgb, filled_mask])
        return rgba

    # Pure-NumPy fallback if OpenCV is unavailable
    gray = np.mean(img_bgr, axis=2).astype(np.float32)
    thresh = np.percentile(gray, 35)
    ink = gray < thresh
    ink = ndimage.binary_dilation(ink, iterations=1)
    filled = ndimage.binary_fill_holes(ink)
    rgb = np.full((img_bgr.shape[0], img_bgr.shape[1], 3), 232, dtype=np.uint8)
    rgb[ink] = np.array([45, 42, 39], dtype=np.uint8)
    return np.dstack([rgb, (filled * 255).astype(np.uint8)])


def _remove_background_fallback(pil_img: Image.Image) -> Image.Image:
    """Clean border-aware foreground segmentation with Sobel edge barrier and smooth edge matting."""
    rgba = pil_img.convert("RGBA")
    arr = np.asarray(rgba).copy()
    alpha = arr[:, :, 3]
    if np.min(alpha) < 20 and np.mean(alpha < 20) > 0.08:
        return rgba

    rgb = arr[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]
    border = np.concatenate(
        [
            rgb[:5, :, :].reshape(-1, 3),
            rgb[-5:, :, :].reshape(-1, 3),
            rgb[:, :5, :].reshape(-1, 3),
            rgb[:, -5:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    bg_std = np.maximum(np.std(border, axis=0), 6.0)

    # Color + luminance + saturation separation from studio background (strips soft drop-shadows too!)
    dist = np.linalg.norm((rgb - bg_med) / (bg_std * 1.45), axis=2)
    raw_dist = np.linalg.norm(rgb - bg_med, axis=2)
    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    sat = (max_c - min_c) / np.maximum(max_c, 1.0)
    lum = np.mean(rgb, axis=2) / 255.0
    bg_is_bright = float(np.mean(bg_med)) > 210.0

    # Sobel gradient detects crisp object boundaries even when highlights match background
    gray = lum
    edges = np.hypot(ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0))
    edge_wall = edges > np.percentile(edges, 85)

    # Neutral bright studio shadow halo removal when border is white/light-gray
    edges_strict = edges > np.percentile(edges, 92)
    shadow_halo = (lum > 0.84) & (sat < 0.12) & (~edges_strict) if bg_is_bright else False
    bg_seed = ((dist < 1.45) & (raw_dist < 44.0) & (~edges_strict)) | shadow_halo
    bg_seed[0, :] = True
    bg_seed[-1, :] = True
    bg_seed[:, 0] = True
    bg_seed[:, -1] = True

    bg_lbl, n_bg = ndimage.label(bg_seed)
    border_lbls = set(np.unique(bg_lbl[0, :])) | set(np.unique(bg_lbl[-1, :])) | set(np.unique(bg_lbl[:, 0])) | set(np.unique(bg_lbl[:, -1]))
    border_lbls.discard(0)
    is_bg = np.isin(bg_lbl, list(border_lbls))

    # Also punch out true interior background holes (ring finger holes, mug handle loops, chair gaps)
    total_px = float(h * w)
    for hid in range(1, n_bg + 1):
        if hid in border_lbls:
            continue
        comp = bg_lbl == hid
        comp_area = int(np.sum(comp))
        if comp_area >= max(45, int(total_px * 0.0035)):
            comp_dist = float(np.mean(raw_dist[comp]))
            comp_lum = float(np.mean(lum[comp]))
            comp_sat = float(np.mean(sat[comp]))
            if comp_dist < 42.0 or (bg_is_bright and comp_lum > 0.85 and comp_sat < 0.11):
                is_bg |= comp

    mask = ~is_bg

    if cv2 is not None and 0.03 < np.mean(mask) < 0.94:
        try:
            gc_mask = np.where(mask, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
            gc_mask[is_bg] = cv2.GC_BGD
            gc_mask[:3, :] = cv2.GC_BGD
            gc_mask[-3:, :] = cv2.GC_BGD
            gc_mask[:, :3] = cv2.GC_BGD
            gc_mask[:, -3:] = cv2.GC_BGD
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            cv2.grabCut(arr[:, :, :3], gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            fg = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
            if 0.03 < np.mean(fg) < 0.95:
                mask = fg & (~is_bg)
        except Exception:
            pass

    mask = ndimage.binary_closing(mask, iterations=2)
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 0:
        sizes = ndimage.sum(mask, labeled, range(1, n_comp + 1))
        mask = labeled == (int(np.argmax(sizes)) + 1)

    if np.mean(mask) < 0.02:
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (((xx - w * 0.5) / (w * 0.35)) ** 2 + ((yy - h * 0.5) / (h * 0.38)) ** 2) <= 1.0

    # Peel residual white/gray studio drop-shadow halo pixels from outer silhouette inward
    if bg_is_bright:
        bright_neutral = (lum > 0.83) & (sat < 0.11)
        for _ in range(10):
            eroded = ndimage.binary_erosion(mask)
            boundary = mask & (~eroded)
            to_peel = boundary & bright_neutral
            if not np.any(to_peel) or np.mean(mask & (~to_peel)) < 0.02:
                break
            mask = mask & (~to_peel)

    # Shave outer 1-2px shadow fringe and apply smooth anti-aliased edge feathering
    erode_iters = 2 if bg_is_bright else 1
    mask_clean = ndimage.binary_erosion(mask, iterations=erode_iters)
    if np.mean(mask_clean) > 0.015:
        mask = mask_clean
    soft_alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=0.65)
    soft_alpha = np.where(soft_alpha > 0.25, np.clip((soft_alpha - 0.25) / 0.65, 0.0, 1.0), 0.0)

    # Decontaminate edge pixels against background bleed
    eroded_core = ndimage.binary_erosion(mask, iterations=2)
    edge_band = mask & (~eroded_core)
    if np.any(edge_band) and np.any(eroded_core):
        # Pull edge pixel color slightly away from bg_med
        corr = rgb + (rgb - bg_med) * 0.25
        arr[edge_band, :3] = np.clip(corr[edge_band], 0, 255).astype(np.uint8)

    arr[:, :, 3] = (soft_alpha * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def _enhance_clean_rgba(canvas: Image.Image) -> Image.Image:
    """Apply subtle OpenCV CLAHE contrast normalization & detail sharpening on foreground."""
    from PIL import ImageEnhance, ImageFilter

    rgba = canvas.convert("RGBA")
    arr = np.asarray(rgba).copy()
    alpha = arr[:, :, 3]
    fg_mask = alpha > 24

    if cv2 is not None and np.any(fg_mask):
        rgb_u8 = arr[:, :, :3]
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_ch)
        # Blend 55% original + 45% CLAHE strictly inside foreground so shadows lift gently
        l_out = np.where(fg_mask, np.clip(0.55 * l_ch + 0.45 * l_clahe, 0, 255).astype(np.uint8), l_ch)
        rgb_norm = cv2.cvtColor(cv2.merge([l_out, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        out = Image.fromarray(rgb_norm, mode="RGB").filter(
            ImageFilter.UnsharpMask(radius=1.1, percent=65, threshold=3)
        )
        res = out.convert("RGBA")
        res.putalpha(rgba.split()[3])
        return res

    alpha_pil = rgba.split()[3]
    rgb = rgba.convert("RGB")
    rgb = ImageEnhance.Contrast(rgb).enhance(1.08)
    rgb = ImageEnhance.Color(rgb).enhance(1.08)
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=75, threshold=3))
    out = rgb.convert("RGBA")
    out.putalpha(alpha_pil)
    return out


def preprocess_and_save(
    image_bytes: bytes,
    input_mode: str,
    clean_path: Path,
    hires_path: Optional[Path] = None,
    auto_remove_bg: bool = True,
    preprocessed_white_path: Optional[Path] = None,
    save_last_preprocessed: bool = False,
) -> Tuple[Image.Image, Image.Image]:
    """Optional background removal + OpenCV crop, 80% square 1024x1024 centering onto pure white (#FFFFFF)."""
    pil_raw = Image.open(io.BytesIO(image_bytes))
    pil_raw.load()

    if max(pil_raw.size) > 1600:
        pil_raw.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

    if input_mode == "sketch":
        rgb_np = np.asarray(pil_raw.convert("RGB"))
        bgr_np = rgb_np[:, :, ::-1].copy()
        sketch_rgba = _preprocess_sketch(bgr_np)
        cutout = Image.fromarray(sketch_rgba, mode="RGBA")
        tight_crop = True
    elif not auto_remove_bg:
        # Clean studio shot mode: bypass rembg so thin handles/edges are never clipped
        cutout = pil_raw.convert("RGBA")
        tight_crop = False
    else:
        rgba_in = pil_raw.convert("RGBA")
        alpha_in = np.asarray(rgba_in)[:, :, 3]
        if np.min(alpha_in) < 20 and np.mean(alpha_in < 20) > 0.08:
            cutout = rgba_in
        elif rembg_remove is not None and _REMBG_SESSION is not None:
            try:
                out_bytes = rembg_remove(image_bytes, session=_REMBG_SESSION)
                cutout = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
                c_arr = np.asarray(cutout).copy()
                c_arr[:, :, 3] = np.where(c_arr[:, :, 3] > 60, c_arr[:, :, 3], 0)
                cutout = Image.fromarray(c_arr, mode="RGBA")
            except Exception as exc:
                logger.warning("rembg failed (%s); falling back to OpenCV segmentation", exc)
                cutout = _remove_background_fallback(rgba_in)
        else:
            cutout = _remove_background_fallback(rgba_in)
        tight_crop = True

    if tight_crop:
        rgba_arr = np.asarray(cutout)
        alpha = rgba_arr[:, :, 3]
        if cv2 is not None:
            x, y, w, h = cv2.boundingRect((alpha > 20).astype(np.uint8))
            if w < 8 or h < 8:
                x, y, w, h = 0, 0, rgba_arr.shape[1], rgba_arr.shape[0]
        else:
            ys, xs = np.where(alpha > 20)
            if len(xs) == 0:
                x, y, w, h = 0, 0, rgba_arr.shape[1], rgba_arr.shape[0]
            else:
                x, y = int(xs.min()), int(ys.min())
                w, h = int(xs.max() - x + 1), int(ys.max() - y + 1)
        cropped = cutout.crop((x, y, x + w, y + h))
        ratio = 0.80  # 80% foreground ratio on 1024x1024 square canvas
    else:
        cropped = cutout
        w, h = cropped.size
        ratio = 0.88 if max(w, h) != min(w, h) else 0.94

    hi_inner = int(round(1024 * ratio))
    hi_scale = hi_inner / max(1, max(w, h))
    hw, hh = max(1, int(round(w * hi_scale))), max(1, int(round(h * hi_scale)))
    hi_resized = cropped.resize((hw, hh), Image.Resampling.LANCZOS)
    px, py = (1024 - hw) // 2, (1024 - hh) // 2

    # 1. RGBA canvas for detector & CLAHE foreground enhancement
    hires_rgba = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    hires_rgba.paste(hi_resized, (px, py), hi_resized)
    if tight_crop:
        hires_rgba = _enhance_clean_rgba(hires_rgba)
    if hires_path is not None:
        hires_rgba.save(hires_path, format="PNG")

    # 2. Pure white (#FFFFFF) composited 1024x1024 square PNG sent to the 3D API
    white_bg = Image.new("RGB", (1024, 1024), (255, 255, 255))
    white_bg.paste(hires_rgba, (0, 0), hires_rgba)
    if preprocessed_white_path is not None:
        white_bg.save(preprocessed_white_path, format="PNG")
    if save_last_preprocessed:
        last_path = OUTPUTS_DIR / "last_preprocessed.png"
        white_bg.save(last_path, format="PNG")
        logger.info(
            "Pipeline Stage 1 -> Saved %s (%dx%d #FFFFFF bg, auto_remove_bg=%s, %d bytes)",
            last_path.name,
            white_bg.width,
            white_bg.height,
            auto_remove_bg,
            last_path.stat().st_size,
        )

    # 3. 512x512 thumbnail for detector & UI preview
    canvas_rgba = hires_rgba.resize((512, 512), Image.Resampling.LANCZOS)
    canvas_rgba.save(clean_path, format="PNG")
    return canvas_rgba, hires_rgba


# ---------------------------------------------------------------------------
# 3D Reconstruction (Hosted / GPU Worker Services + Built-In Fallback)
# ---------------------------------------------------------------------------


def _build_fallback_mesh_from_clean_png(clean_img: Image.Image, grid_res: int = 112) -> "trimesh.Trimesh":
    """Generate a smooth, watertight, textured 3D volumetric mesh from the 512x512 alpha cutout."""
    arr = np.asarray(clean_img.convert("RGBA"))
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3] > 32

    ys, xs = np.where(alpha)
    y0, y1 = max(0, int(ys.min()) - 2), min(511, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 2), min(511, int(xs.max()) + 2)

    crop_m = alpha[y0 : y1 + 1, x0 : x1 + 1]
    crop_rgb = rgb[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop_m.shape
    scale = grid_res / max(ch, cw)
    gh, gw = max(24, int(round(ch * scale))), max(24, int(round(cw * scale)))

    m_grid = np.asarray(
        Image.fromarray((crop_m * 255).astype(np.uint8)).resize((gw, gh), Image.Resampling.NEAREST)
    ) > 127
    # Ensure thick 2x2-clean silhouette so there are zero diagonal pinch vertices
    m_grid = ndimage.binary_closing(m_grid, iterations=1)
    m_grid = ndimage.binary_opening(m_grid, structure=np.ones((2, 2), dtype=bool))
    m_grid = ndimage.binary_fill_holes(m_grid)
    m_grid[0, :] = False
    m_grid[-1, :] = False
    m_grid[:, 0] = False
    m_grid[:, -1] = False

    rgb_grid = np.asarray(
        Image.fromarray(crop_rgb).resize((gw, gh), Image.Resampling.BILINEAR)
    ).astype(np.uint8)

    # Symmetry check -> blend rotational cylindrical volume for symmetric shapes (vases, mugs, bottles)
    symmetry = float(np.mean(m_grid == np.fliplr(m_grid)))
    edt = ndimage.distance_transform_edt(m_grid.astype(np.float32))
    edt_norm = edt / max(float(edt.max()), 1.0)
    vol_depth = np.power(np.clip(edt_norm, 0.0, 1.0), 0.56)

    cyl_depth = np.zeros_like(vol_depth)
    if symmetry > 0.78:
        for r in range(gh):
            cols = np.where(m_grid[r])[0]
            if len(cols) >= 4:
                xa, xb = cols[0], cols[-1]
                cx = 0.5 * (xa + xb)
                rad = max(1.0, 0.5 * (xb - xa))
                u = np.clip((np.arange(xa, xb + 1) - cx) / rad, -1.0, 1.0)
                cyl_depth[r, xa : xb + 1] = np.sqrt(np.maximum(0.0, 1.0 - u * u)) * (rad / max(gw * 0.45, 1.0))
        cyl_depth /= max(float(cyl_depth.max()), 1e-5)

    sym_w = float(np.clip((symmetry - 0.74) * 2.2, 0.0, 0.65))
    depth = (1.0 - sym_w) * vol_depth + sym_w * cyl_depth

    # Subtle shading relief from luminance
    lum = (0.299 * rgb_grid[:, :, 0] + 0.587 * rgb_grid[:, :, 1] + 0.114 * rgb_grid[:, :, 2]) / 255.0
    detail = ndimage.gaussian_filter(lum, sigma=0.9) - ndimage.gaussian_filter(lum, sigma=2.5)
    depth = np.where(m_grid, np.maximum(0.05, depth + detail * edt_norm * 0.35), 0.0)
    depth = ndimage.gaussian_filter(depth, sigma=1.2) * m_grid.astype(np.float32)
    depth /= max(float(depth.max()), 1e-5)

    # Smooth silhouette taper while keeping a clean non-zero rim thickness (0.018) so front & back never collapse
    taper = np.clip(ndimage.distance_transform_edt(m_grid.astype(np.float32)) / 2.5, 0.0, 1.0)
    depth = 0.035 + depth * 0.965 * np.sqrt(taper)

    # Activate quads where all 4 corners are inside the cleaned silhouette
    quad_active = m_grid[:-1, :-1] & m_grid[:-1, 1:] & m_grid[1:, :-1] & m_grid[1:, 1:]

    # Remove diagonal checkerboard pinch vertices
    for _ in range(3):
        pinch_tl_br = quad_active[:-1, :-1] & quad_active[1:, 1:] & (~quad_active[:-1, 1:]) & (~quad_active[1:, :-1])
        pinch_tr_bl = quad_active[:-1, 1:] & quad_active[1:, :-1] & (~quad_active[:-1, :-1]) & (~quad_active[1:, 1:])
        if not np.any(pinch_tl_br) and not np.any(pinch_tr_bl):
            break
        quad_active[:-1, 1:] |= pinch_tl_br
        quad_active[:-1, :-1] |= pinch_tr_bl

    used = np.zeros((gh, gw), dtype=bool)
    used[:-1, :-1] |= quad_active
    used[:-1, 1:] |= quad_active
    used[1:, :-1] |= quad_active
    used[1:, 1:] |= quad_active

    # Construct directly in Z-up printer coordinates: X=width, Y=depth(thickness), Z=height
    norm_div = float(max(gh, gw))
    yy, xx = np.mgrid[0:gh, 0:gw]
    x_pos = (xx - (gw - 1) * 0.5) / norm_div
    z_pos = ((gh - 1) - yy) / norm_div  # upright Z
    y_front = -depth * 0.36
    y_back = depth * 0.34

    vf_idx = np.full((gh, gw), -1, dtype=np.int32)
    vb_idx = np.full((gh, gw), -1, dtype=np.int32)
    verts: List[List[float]] = []
    cols: List[List[int]] = []

    for r in range(gh):
        for c in range(gw):
            if not used[r, c]:
                continue
            rgba_pt = [int(rgb_grid[r, c, 0]), int(rgb_grid[r, c, 1]), int(rgb_grid[r, c, 2]), 255]
            fi = len(verts)
            verts.append([float(x_pos[r, c]), float(y_front[r, c]), float(z_pos[r, c])])
            cols.append(rgba_pt)
            vf_idx[r, c] = fi

            bi = len(verts)
            verts.append([float(x_pos[r, c]), float(y_back[r, c]), float(z_pos[r, c])])
            cols.append(rgba_pt)
            vb_idx[r, c] = bi

    faces: List[List[int]] = []
    front_faces: List[List[int]] = []
    for r in range(gh - 1):
        for c in range(gw - 1):
            if not quad_active[r, c]:
                continue
            f00, f10, f11, f01 = int(vf_idx[r, c]), int(vf_idx[r + 1, c]), int(vf_idx[r + 1, c + 1]), int(vf_idx[r, c + 1])
            front_faces.append([f00, f01, f11])
            front_faces.append([f00, f11, f10])
            faces.append([f00, f01, f11])
            faces.append([f00, f11, f10])

            b00, b10, b11, b01 = int(vb_idx[r, c]), int(vb_idx[r + 1, c]), int(vb_idx[r + 1, c + 1]), int(vb_idx[r, c + 1])
            faces.append([b00, b11, b01])
            faces.append([b00, b10, b11])

    # Stitch outer rim wall along every directed boundary edge of the front sheet
    ff_arr = np.asarray(front_faces, dtype=np.int32)
    directed_edges = np.vstack([ff_arr[:, [0, 1]], ff_arr[:, [1, 2]], ff_arr[:, [2, 0]]])
    edge_set = set(map(tuple, directed_edges.tolist()))
    # Map front vertex index -> back vertex index (vb = vf + 1)
    for u, v in directed_edges.tolist():
        if (v, u) not in edge_set:
            bu, bv = u + 1, v + 1
            faces.append([u, bv, v])
            faces.append([u, bu, bv])

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    c_arr = np.asarray(cols, dtype=np.uint8)

    mesh = trimesh.Trimesh(vertices=v_arr, faces=f_arr, vertex_colors=c_arr, process=True)
    trimesh.smoothing.filter_laplacian(mesh, lamb=0.35, iterations=2)
    return mesh


# ---------------------------------------------------------------------------
# DFM Repair, Scaling, Metrics & Multi-Format Export
# ---------------------------------------------------------------------------

def _repair_and_clean_mesh(mesh: "trimesh.Trimesh") -> "trimesh.Trimesh":
    """Split disconnected specks (keep primary mesh), merge duplicates, fill holes, fix normals."""
    saved_visual = mesh.visual
    saved_vcols = mesh.metadata.get("vertex_colors")

    # 1. Split disconnected components and discard floating noise specks, keeping primary mesh
    try:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            mesh = max(components, key=lambda c: (len(c.faces), float(c.bounding_box.volume)))
            saved_visual = mesh.visual
            saved_vcols = mesh.metadata.get("vertex_colors")
    except Exception:
        pass

    # 2. Remove degenerate & duplicate faces safely
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
    except Exception:
        pass

    # 3. Merge duplicate vertices while preserving UV seam integrity when textured
    is_textured = isinstance(saved_visual, trimesh.visual.TextureVisuals)
    try:
        if is_textured:
            mesh.merge_vertices(merge_tex=False, merge_norm=True)
        else:
            mesh.merge_vertices()
    except Exception:
        pass

    # 4. Fill holes, fix inverted winding, fix normals, and preserve visuals
    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_inversion(mesh)
    trimesh.repair.fix_normals(mesh)

    if len(mesh.vertices) == getattr(saved_visual, "uv", np.empty((0, 2))).shape[0]:
        mesh.visual = saved_visual
    if saved_vcols is not None and len(saved_vcols) == len(mesh.vertices):
        mesh.metadata["vertex_colors"] = saved_vcols
    return mesh


def _normalize_glb_preserving_textures(raw_glb_path: Path, out_glb_path: Path) -> int:
    """Normalize GLB bounding-box scale to unit size (max_extent=1.0) at (0,0,0) WITHOUT touching UVs or PBR textures."""
    scene = trimesh.load(str(raw_glb_path), force="scene")
    bounds = scene.bounds
    if bounds is None:
        raw_bytes = raw_glb_path.read_bytes()
        out_glb_path.write_bytes(raw_bytes)
        return len(raw_bytes)

    center = 0.5 * (bounds[0] + bounds[1])
    max_ext = max(float(np.max(scene.extents)), 1e-5)
    scale = 1.0 / max_ext

    data = raw_glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        scene.apply_translation(-center)
        scene.apply_scale(scale)
        scene.export(str(out_glb_path), file_type="glb")
        return out_glb_path.stat().st_size

    magic, version, _total_len = struct.unpack_from("<III", data, 0)
    chunks: List[Tuple[int, bytes]] = []
    pos = 12
    while pos + 8 <= len(data):
        c_len, c_type = struct.unpack_from("<II", data, pos)
        c_body = data[pos + 8 : pos + 8 + c_len]
        chunks.append((c_type, c_body))
        pos += 8 + c_len

    if not chunks or chunks[0][0] != 0x4E4F534A:
        out_glb_path.write_bytes(data)
        return len(data)

    gltf = json.loads(chunks[0][1].rstrip(b"\x00 ").decode("utf-8"))
    nodes = gltf.setdefault("nodes", [])
    scenes = gltf.setdefault("scenes", [{"nodes": []}])
    s_idx = int(gltf.get("scene", 0))
    if 0 <= s_idx < len(scenes):
        old_roots = list(scenes[s_idx].get("nodes", []))
        norm_node_idx = len(nodes)
        nodes.append(
            {
                "name": "Transform2Shape_UnitRoot",
                "translation": [
                    float(-center[0] * scale),
                    float(-center[1] * scale),
                    float(-center[2] * scale),
                ],
                "scale": [float(scale), float(scale), float(scale)],
                "children": old_roots,
            }
        )
        scenes[s_idx]["nodes"] = [norm_node_idx]

    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(json_raw) % 4)) % 4
    json_padded = json_raw + (b" " * pad_len)

    out_parts: List[bytes] = []
    rebuilt_chunks = [(0x4E4F534A, json_padded)] + chunks[1:]
    total_size = 12
    for c_type, c_body in rebuilt_chunks:
        c_pad = (4 - (len(c_body) % 4)) % 4
        body_aligned = c_body + ((b" " if c_type == 0x4E4F534A else b"\x00") * c_pad)
        out_parts.append(struct.pack("<II", len(body_aligned), c_type))
        out_parts.append(body_aligned)
        total_size += 8 + len(body_aligned)

    header = struct.pack("<III", magic, version, total_size)
    out_bytes = header + b"".join(out_parts)
    out_glb_path.write_bytes(out_bytes)
    return len(out_bytes)


def process_api_glb_dfm_and_export(
    raw_api_glb_path: Path,
    job_id: str,
    target_height_mm: float,
    filament_rate_inr: float,
    input_mode: str,
    engine_used: str,
    detection: Optional[Dict[str, Any]] = None,
    reference_axis: str = "z",
    view_count: int = 1,
    view_urls: Optional[Dict[str, str]] = None,
    raw_glb_bytes_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Preserve untouched API textures in GLB (unit normalized at origin) while repairing STL/OBJ copies via trimesh."""
    glb_path = OUTPUTS_DIR / f"{job_id}.glb"
    stl_path = OUTPUTS_DIR / f"{job_id}.stl"
    obj_path = OUTPUTS_DIR / f"{job_id}.obj"

    # 1. Preserve UV coordinates & PBR textures directly from API's GLB (centered & unit scaled max_extent=1.0)
    final_glb_size = _normalize_glb_preserving_textures(raw_api_glb_path, glb_path)
    raw_size = raw_glb_bytes_len if raw_glb_bytes_len is not None else raw_api_glb_path.stat().st_size
    logger.info(
        "Pipeline Stage 3 -> GLB preserved & normalized: raw=%d bytes, final=%d bytes",
        raw_size,
        final_glb_size,
    )

    # 2. Load STL copy for topological repair, Y-up -> Z-up printer orientation, scaling, and DFM metrics
    loaded = trimesh.load(str(raw_api_glb_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)

    # Convert standard glTF Y-up (x, y, z) -> 3D printer Z-up (x, -z, y) on the STL/OBJ copy
    stl_mesh = loaded.copy()
    v = stl_mesh.vertices.copy()
    stl_mesh.vertices = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
    stl_mesh = _repair_and_clean_mesh(stl_mesh)

    # Align z_min=0 on build plate and center X/Y at origin
    bounds = stl_mesh.bounds
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cy = 0.5 * (bounds[0][1] + bounds[1][1])
    z_min = bounds[0][2]
    stl_mesh.apply_translation([-cx, -cy, -z_min])

    axis_norm = (reference_axis or "z").lower().strip()
    ext = stl_mesh.extents
    if axis_norm == "x":
        cur_ref = float(ext[0])
    elif axis_norm == "y":
        cur_ref = float(ext[1])
    elif axis_norm == "max":
        cur_ref = float(np.max(ext))
    else:
        axis_norm = "z"
        cur_ref = float(ext[2])
    cur_ref = max(cur_ref, 1e-4)
    stl_mesh.apply_scale(float(target_height_mm) / cur_ref)
    stl_mesh.apply_translation([0.0, 0.0, -float(stl_mesh.bounds[0][2])])

    dims = stl_mesh.extents
    is_watertight = bool(stl_mesh.is_watertight)
    print_ready = bool(is_watertight and dims[0] <= 220.0 and dims[1] <= 220.0 and dims[2] <= 250.0)
    vol_mm3 = abs(float(stl_mesh.volume)) if is_watertight else abs(float(stl_mesh.convex_hull.volume) * 0.72)
    volume_cm3 = round(vol_mm3 / 1000.0, 2)
    area_cm2 = round(float(stl_mesh.area) / 100.0, 2)

    face_normals = stl_mesh.face_normals
    centroids_z = stl_mesh.triangles_center[:, 2]
    overhang_mask = (face_normals[:, 2] < -0.7071) & (centroids_z > 0.5)
    overhang_percentage = round(float(np.mean(overhang_mask) * 100.0), 2) if len(face_normals) > 0 else 0.0

    pla_weight_grams = round(volume_cm3 * 1.24 * 0.20, 2)
    estimated_print_time_mins = int(max(8, round(volume_cm3 * 0.9 + area_cm2 * 0.16)))
    estimated_cost_inr = round(pla_weight_grams * float(filament_rate_inr), 2)

    stl_mesh.export(str(stl_path), file_type="stl")
    stl_mesh.export(str(obj_path), file_type="obj")

    meta = {
        "job_id": job_id,
        "input_mode": input_mode,
        "shape_profile": "api_textured",
        "engine_used": engine_used,
        "view_count": int(view_count),
        "view_urls": view_urls or {"front": f"/outputs/{job_id}_clean.png"},
        "reference_axis": axis_norm,
        "reference_dimension_mm": round(float(target_height_mm), 2),
        "target_height_mm": round(float(dims[2]), 2),
        "filament_rate_inr": round(float(filament_rate_inr), 2),
        "is_watertight": is_watertight,
        "print_ready": print_ready,
        "dimensions_mm": {
            "x": round(float(dims[0]), 2),
            "y": round(float(dims[1]), 2),
            "z": round(float(dims[2]), 2),
        },
        "volume_cm3": volume_cm3,
        "surface_area_cm2": area_cm2,
        "overhang_percentage": overhang_percentage,
        "pla_weight_grams": pla_weight_grams,
        "estimated_print_time_mins": estimated_print_time_mins,
        "estimated_cost_inr": estimated_cost_inr,
        "vertex_count": int(len(stl_mesh.vertices)),
        "face_count": int(len(stl_mesh.faces)),
        "raw_glb_bytes": int(raw_size),
        "final_glb_bytes": int(final_glb_size),
        "clean_image_url": f"/outputs/{job_id}_clean.png",
        "preprocessed_image_url": f"/outputs/{job_id}_preprocessed.png",
        "last_preprocessed_url": "/outputs/last_preprocessed.png",
        "detected_image_url": f"/outputs/{job_id}_detected.png",
        "detection": detection,
        "raw_glb_url": f"/outputs/{raw_api_glb_path.name}",
        "glb_url": f"/outputs/{job_id}.glb",
        "stl_url": f"/outputs/{job_id}.stl",
        "obj_url": f"/outputs/{job_id}.obj",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    (OUTPUTS_DIR / f"{job_id}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _export_glb_yup(mesh_zup: "trimesh.Trimesh", glb_path: Path) -> None:
    """Export Y-up GLB preserving UV TextureVisuals and smooth precomputed normals."""
    mesh_yup = mesh_zup.copy()
    v = mesh_yup.vertices.copy()
    mesh_yup.vertices = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    trimesh.repair.fix_normals(mesh_yup)
    # Pre-cache smooth vertex normals so trimesh embeds NORMAL buffer into GLB without flat-shading facets
    _ = mesh_yup.vertex_normals
    mesh_yup.export(str(glb_path), file_type="glb", include_normals=True)


def process_dfm_and_export(
    mesh: "trimesh.Trimesh",
    job_id: str,
    target_height_mm: float,
    filament_rate_inr: float,
    input_mode: str,
    engine_used: str,
    shape_profile: str = "auto",
    detection: Optional[Dict[str, Any]] = None,
    reference_axis: str = "z",
    view_count: int = 1,
    view_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Repair mesh, align z_min=0, scale chosen axis to reference mm, compute DFM metrics, export GLB/STL/OBJ."""
    raw_zup_path = OUTPUTS_DIR / f"{job_id}_raw.glb"

    mesh = _repair_and_clean_mesh(mesh)
    saved_vcols = mesh.metadata.get("vertex_colors")

    # Align base flat on build plate (z_min = 0) and center X/Y at origin
    bounds = mesh.bounds
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cy = 0.5 * (bounds[0][1] + bounds[1][1])
    z_min = bounds[0][2]
    mesh.apply_translation([-cx, -cy, -z_min])

    # Uniformly scale so selected reference axis matches target dimension (mm)
    axis_norm = (reference_axis or "z").lower().strip()
    ext = mesh.extents
    if axis_norm == "x":
        cur_ref = float(ext[0])
    elif axis_norm == "y":
        cur_ref = float(ext[1])
    elif axis_norm == "max":
        cur_ref = float(np.max(ext))
    else:
        axis_norm = "z"
        cur_ref = float(ext[2])
    cur_ref = max(cur_ref, 1e-4)
    scale_factor = float(target_height_mm) / cur_ref
    mesh.apply_scale(scale_factor)

    # Re-zero z_min strictly to 0 after scaling
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0][2])])
    mesh.export(str(raw_zup_path), file_type="glb")

    # DFM Engineering Metrics
    dims = mesh.extents  # [x, y, z] in mm
    is_watertight = bool(mesh.is_watertight)
    print_ready = bool(is_watertight and dims[0] <= 220.0 and dims[1] <= 220.0 and dims[2] <= 250.0)
    vol_mm3 = abs(float(mesh.volume)) if is_watertight else abs(float(mesh.convex_hull.volume) * 0.72)
    volume_cm3 = round(vol_mm3 / 1000.0, 2)
    area_cm2 = round(float(mesh.area) / 100.0, 2)

    # Overhang percentage: faces angled > 45 deg downward relative to build plate (normal.z < -cos(45))
    face_normals = mesh.face_normals
    centroids_z = mesh.triangles_center[:, 2]
    overhang_mask = (face_normals[:, 2] < -0.7071) & (centroids_z > 0.5)
    overhang_percentage = round(float(np.mean(overhang_mask) * 100.0), 2) if len(face_normals) > 0 else 0.0

    # Exact requested PLA weight formula: volume_cm3 * 1.24 * 0.20 (20% infill + shell factor)
    pla_weight_grams = round(volume_cm3 * 1.24 * 0.20, 2)
    estimated_print_time_mins = int(max(8, round(volume_cm3 * 0.9 + area_cm2 * 0.16)))
    estimated_cost_inr = round(pla_weight_grams * float(filament_rate_inr), 2)

    # Export GLB (Y-up with UV texture for Three.js), STL (Z-up for 3D printers), OBJ (Z-up for CAD)
    glb_path = OUTPUTS_DIR / f"{job_id}.glb"
    stl_path = OUTPUTS_DIR / f"{job_id}.stl"
    obj_path = OUTPUTS_DIR / f"{job_id}.obj"

    _export_glb_yup(mesh, glb_path)
    mesh.export(str(stl_path), file_type="stl")

    # For OBJ, restore vertex colors if present for CAD compatibility
    obj_mesh = mesh.copy()
    if saved_vcols is not None and len(saved_vcols) == len(obj_mesh.vertices):
        obj_mesh.visual = trimesh.visual.ColorVisuals(mesh=obj_mesh, vertex_colors=saved_vcols)
    obj_mesh.export(str(obj_path), file_type="obj")

    meta = {
        "job_id": job_id,
        "input_mode": input_mode,
        "shape_profile": shape_profile,
        "engine_used": engine_used,
        "view_count": int(view_count),
        "view_urls": view_urls or {"front": f"/outputs/{job_id}_clean.png"},
        "reference_axis": axis_norm,
        "reference_dimension_mm": round(float(target_height_mm), 2),
        "target_height_mm": round(float(dims[2]), 2),
        "filament_rate_inr": round(float(filament_rate_inr), 2),
        "is_watertight": is_watertight,
        "print_ready": print_ready,
        "dimensions_mm": {
            "x": round(float(dims[0]), 2),
            "y": round(float(dims[1]), 2),
            "z": round(float(dims[2]), 2),
        },
        "volume_cm3": volume_cm3,
        "surface_area_cm2": area_cm2,
        "overhang_percentage": overhang_percentage,
        "pla_weight_grams": pla_weight_grams,
        "estimated_print_time_mins": estimated_print_time_mins,
        "estimated_cost_inr": estimated_cost_inr,
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "clean_image_url": f"/outputs/{job_id}_clean.png",
        "preprocessed_image_url": (
            f"/outputs/{job_id}_preprocessed.png"
            if (OUTPUTS_DIR / f"{job_id}_preprocessed.png").exists()
            else f"/outputs/{job_id}_clean.png"
        ),
        "last_preprocessed_url": (
            "/outputs/last_preprocessed.png"
            if (OUTPUTS_DIR / "last_preprocessed.png").exists()
            else None
        ),
        "detected_image_url": f"/outputs/{job_id}_detected.png",
        "depth_image_url": f"/outputs/{job_id}_depth.png",
        "detection": detection,
        "glb_url": f"/outputs/{job_id}.glb",
        "stl_url": f"/outputs/{job_id}.stl",
        "obj_url": f"/outputs/{job_id}.obj",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    (OUTPUTS_DIR / f"{job_id}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Pre-seeded Demo Models on Startup
# ---------------------------------------------------------------------------

def _seed_demo_models() -> None:
    """Create 2 pre-seeded demo models in /outputs if none exist yet."""
    existing = list(OUTPUTS_DIR.glob("*_meta.json"))
    if existing or trimesh is None:
        return

    # Demo 1: Ceramic Mug with open handle loop (demonstrates 360° hollow lathe + handle!)
    img1 = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(img1)
    d1.arc((270, 165, 425, 345), start=-85, end=85, fill=(176, 74, 40, 255), width=32)
    d1.rounded_rectangle((110, 110, 335, 398), radius=24, fill=(200, 90, 50, 255))
    d1.rectangle((112, 235, 333, 270), fill=(235, 224, 210, 255))
    d1.ellipse((118, 104, 327, 134), fill=(232, 168, 140, 255))
    clean1 = OUTPUTS_DIR / "demo_terracotta_mug_clean.png"
    img1.save(clean1)
    det1 = detect_object(
        img1,
        filename_hint="terracotta_mug.png",
        input_mode="photo",
        detected_out_path=OUTPUTS_DIR / "demo_terracotta_mug_detected.png",
        ensure_neural=False,
    )
    m1, eng1 = reconstruct_clean_3d(
        img1,
        input_mode="photo",
        shape_profile="lathe",
        detection=det1,
        depth_out_path=OUTPUTS_DIR / "demo_terracotta_mug_depth.png",
    )
    process_dfm_and_export(
        m1,
        job_id="demo_terracotta_mug",
        target_height_mm=98.0,
        filament_rate_inr=1.8,
        input_mode="photo",
        engine_used=eng1,
        shape_profile="lathe",
        detection=det1,
    )

    # Demo 2: Architectural Fluted Sage Vase (360° hollow lathe)
    img2 = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(img2)
    vase_poly = [
        (195, 68), (317, 68), (288, 145), (362, 265),
        (325, 438), (187, 438), (150, 265), (224, 145),
    ]
    d2.polygon(vase_poly, fill=(74, 124, 89, 255))
    d2.rectangle((155, 250, 357, 276), fill=(112, 162, 126, 255))
    clean2 = OUTPUTS_DIR / "demo_sage_vase_clean.png"
    img2.save(clean2)
    det2 = detect_object(
        img2,
        filename_hint="sage_vase.png",
        input_mode="sketch",
        detected_out_path=OUTPUTS_DIR / "demo_sage_vase_detected.png",
        ensure_neural=False,
    )
    m2, eng2 = reconstruct_clean_3d(
        img2,
        input_mode="sketch",
        shape_profile="lathe",
        detection=det2,
        depth_out_path=OUTPUTS_DIR / "demo_sage_vase_depth.png",
    )
    process_dfm_and_export(
        m2,
        job_id="demo_sage_vase",
        target_height_mm=145.0,
        filament_rate_inr=1.8,
        input_mode="sketch",
        engine_used=eng2,
        shape_profile="lathe",
        detection=det2,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _seed_demo_models()
    start_background_warmup()
    import threading
    threading.Thread(target=_warmup_rembg_session, daemon=True).start()
    yield


app = FastAPI(
    title="Transform2Shape API",
    description="AI Image & Sketch-to-3D Reconstruction and 3D Printability (DFM) Studio",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/api/health")
def health():
    p_stat = get_provider_status()
    return {
        "status": "ok",
        "cv2_available": cv2 is not None,
        "rembg_available": rembg_remove is not None,
        "trimesh_available": trimesh is not None,
        "neural_detector_ready": object_detector._NEURAL_READY,
        "triposr_configured": p_stat["worker_configured"],
        "providers": p_stat,
    }


@app.get("/api/jobs/{job_id}")
def get_job_progress(job_id: str):
    """Return live 4-step pipeline progress for UI stepper."""
    if job_id in _JOB_PROGRESS:
        return _JOB_PROGRESS[job_id]
    meta_path = OUTPUTS_DIR / f"{job_id}_meta.json"
    if meta_path.exists():
        return {"job_id": job_id, "step": 4, "total_steps": 4, "stage_label": "4. Ready", "done": True}
    return {"job_id": job_id, "step": 1, "total_steps": 4, "stage_label": "1. Removing Background & Centering", "done": False}


def _ensure_foreground_cutout(img: Image.Image) -> Image.Image:
    """Segment foreground when an image has an opaque (>88% solid) background."""
    rgba = img.convert("RGBA")
    if float(np.mean(np.asarray(rgba)[:, :, 3] > 32)) > 0.88:
        return _remove_background_fallback(rgba)
    return rgba


@app.post("/api/detect")
async def detect_uploaded_object(
    file: UploadFile = File(...),
    input_mode: str = Form("photo"),
    auto_remove_bg: bool = Form(True),
):
    """Run instant automatic object detection, bounding box localization, and save last_preprocessed.png."""
    mode = "sketch" if input_mode.lower().strip() == "sketch" else "photo"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    detect_id = f"det_{uuid.uuid4().hex[:8]}"
    clean_path = OUTPUTS_DIR / f"{detect_id}_clean.png"
    preproc_path = OUTPUTS_DIR / f"{detect_id}_preprocessed.png"
    detected_path = OUTPUTS_DIR / f"{detect_id}_detected.png"

    try:
        raw_pil = Image.open(io.BytesIO(raw_bytes))
        raw_pil.load()
        clean_img, _ = preprocess_and_save(
            raw_bytes,
            mode,
            clean_path,
            auto_remove_bg=auto_remove_bg,
            preprocessed_white_path=preproc_path,
            save_last_preprocessed=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image preprocessing failed: {exc}")

    detect_clean_img = _ensure_foreground_cutout(clean_img)
    detection = detect_object(
        detect_clean_img,
        filename_hint=file.filename or "",
        input_mode=mode,
        raw_preview_img=raw_pil,
        detected_out_path=detected_path,
    )
    return {
        "detect_id": detect_id,
        "auto_remove_bg": auto_remove_bg,
        "detection": detection,
        "clean_image_url": f"/outputs/{detect_id}_clean.png",
        "preprocessed_image_url": f"/outputs/{detect_id}_preprocessed.png",
        "last_preprocessed_url": "/outputs/last_preprocessed.png",
        "detected_image_url": f"/outputs/{detect_id}_detected.png",
    }


@app.post("/api/generate")
async def generate_3d_model(
    file: UploadFile = File(...),
    side_file: Optional[UploadFile] = File(None),
    back_file: Optional[UploadFile] = File(None),
    top_file: Optional[UploadFile] = File(None),
    input_mode: str = Form("photo"),
    auto_remove_bg: bool = Form(True),
    target_height_mm: float = Form(100.0),
    reference_axis: str = Form("z"),
    filament_rate_inr: float = Form(1.8),
    shape_profile: str = Form("auto"),
    client_job_id: Optional[str] = Form(None),
):
    if trimesh is None:
        raise HTTPException(status_code=500, detail="trimesh is not installed in backend environment.")

    load_dotenv(BASE_DIR / ".env", override=True)
    mode = "sketch" if input_mode.lower().strip() == "sketch" else "photo"
    height_clamped = max(10.0, min(500.0, float(target_height_mm)))
    rate_clamped = max(0.1, float(filament_rate_inr))

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    safe_cid = "".join(ch for ch in (client_job_id or "") if ch.isalnum() or ch in ("-", "_"))[:20]
    job_id = safe_cid if len(safe_cid) >= 6 else uuid.uuid4().hex[:10]

    _set_job_progress(job_id, 1, "1. Removing Background & Centering", done=False)

    clean_path = OUTPUTS_DIR / f"{job_id}_clean.png"
    hires_path = OUTPUTS_DIR / f"{job_id}_hires.png"
    preproc_path = OUTPUTS_DIR / f"{job_id}_preprocessed.png"
    detected_path = OUTPUTS_DIR / f"{job_id}_detected.png"
    raw_api_glb_path = OUTPUTS_DIR / f"{job_id}_raw_api.glb"

    try:
        raw_pil = Image.open(io.BytesIO(raw_bytes))
        raw_pil.load()
        clean_img, hires_img = preprocess_and_save(
            raw_bytes,
            mode,
            clean_path,
            hires_path=hires_path,
            auto_remove_bg=auto_remove_bg,
            preprocessed_white_path=preproc_path,
            save_last_preprocessed=True,
        )
    except Exception as exc:
        _JOB_PROGRESS.pop(job_id, None)
        raise HTTPException(status_code=400, detail=f"Image preprocessing failed: {exc}")

    # Preprocess optional multi-view angles (Side, Back, Top) onto solid #FFFFFF 1024x1024 squares
    view_api_paths: List[Path] = [preproc_path]
    view_urls: Dict[str, str] = {"front": f"/outputs/{job_id}_preprocessed.png"}
    extra_views: Dict[str, Image.Image] = {}

    for angle_name, up_file in [("side", side_file), ("back", back_file), ("top", top_file)]:
        if up_file is None:
            continue
        ang_bytes = await up_file.read()
        if not ang_bytes:
            continue
        try:
            a_clean = OUTPUTS_DIR / f"{job_id}_{angle_name}_clean.png"
            a_preproc = OUTPUTS_DIR / f"{job_id}_{angle_name}_preprocessed.png"
            a_clean_img, a_hires_img = preprocess_and_save(
                ang_bytes,
                mode,
                a_clean,
                auto_remove_bg=auto_remove_bg,
                preprocessed_white_path=a_preproc,
                save_last_preprocessed=False,
            )
            view_api_paths.append(a_preproc)
            view_urls[angle_name] = f"/outputs/{job_id}_{angle_name}_preprocessed.png"
            extra_views[angle_name] = a_hires_img
        except Exception as exc:
            logger.warning("Optional %s view preprocessing skipped: %s", angle_name, exc)

    # Ensure local detection/reconstruction always receives a foreground-segmented RGBA cutout
    # even when Auto-Remove Background was toggled OFF for a clean studio photo.
    local_hires_img = _ensure_foreground_cutout(hires_img)
    local_clean_img = local_hires_img.resize((512, 512), Image.Resampling.LANCZOS)
    for k_ang, v_img in list(extra_views.items()):
        extra_views[k_ang] = _ensure_foreground_cutout(v_img)

    detection = detect_object(
        local_clean_img,
        filename_hint=file.filename or "",
        input_mode=mode,
        raw_preview_img=raw_pil,
        detected_out_path=detected_path,
    )

    _set_job_progress(job_id, 2, "2. Reconstructing 3D Geometry", done=False)

    provider_status = get_provider_status()
    has_external_provider = (
        provider_status["tripo_configured"]
        or provider_status["meshy_configured"]
        or provider_status["fal_configured"]
        or provider_status["worker_configured"]
    )
    use_local_engine = (not has_external_provider) or (provider_status["default_provider"] == "local")

    if not use_local_engine:
        try:
            raw_path, engine_used, raw_bytes_len = run_external_3d_reconstruction(
                view_api_paths,
                raw_api_glb_path,
            )
        except Exception as exc:
            err_msg = str(exc)
            logger.error("Pipeline Stage 2 FAILED (job_id=%s): %s", job_id, err_msg)
            _JOB_PROGRESS.pop(job_id, None)
            raise HTTPException(status_code=500, detail=err_msg)

        _set_job_progress(job_id, 3, "3. Repairing Mesh & Normals", done=False)

        try:
            meta = process_api_glb_dfm_and_export(
                raw_api_glb_path=raw_path,
                job_id=job_id,
                target_height_mm=height_clamped,
                filament_rate_inr=rate_clamped,
                input_mode=mode,
                engine_used=engine_used,
                detection=detection,
                reference_axis=reference_axis,
                view_count=len(view_api_paths),
                view_urls=view_urls,
                raw_glb_bytes_len=raw_bytes_len,
            )
        except Exception as exc:
            err_msg = f"Post-processing & DFM export failed: {exc}"
            logger.error("Pipeline Stage 3 FAILED (job_id=%s): %s", job_id, err_msg)
            _JOB_PROGRESS.pop(job_id, None)
            raise HTTPException(status_code=500, detail=err_msg)
    else:
        depth_path = OUTPUTS_DIR / f"{job_id}_depth.png"
        try:
            mesh, engine_used = reconstruct_clean_3d(
                local_clean_img,
                input_mode=mode,
                shape_profile=shape_profile,
                detection=detection,
                depth_out_path=depth_path,
                hires_img=local_hires_img,
                extra_views=extra_views or None,
            )
        except Exception as exc:
            err_msg = f"Local 3D reconstruction failed: {exc}"
            logger.error("Pipeline Stage 2 FAILED (job_id=%s): %s", job_id, err_msg)
            _JOB_PROGRESS.pop(job_id, None)
            raise HTTPException(status_code=500, detail=err_msg)

        _set_job_progress(job_id, 3, "3. Repairing Mesh & Normals", done=False)

        try:
            meta = process_dfm_and_export(
                mesh=mesh,
                job_id=job_id,
                target_height_mm=height_clamped,
                filament_rate_inr=rate_clamped,
                input_mode=mode,
                engine_used=engine_used,
                shape_profile=str(detection.get("recommended_profile", shape_profile)) if shape_profile == "auto" else shape_profile,
                detection=detection,
                reference_axis=reference_axis,
                view_count=len(view_api_paths),
                view_urls=view_urls,
            )
        except Exception as exc:
            err_msg = f"Post-processing & DFM export failed: {exc}"
            logger.error("Pipeline Stage 3 FAILED (job_id=%s): %s", job_id, err_msg)
            _JOB_PROGRESS.pop(job_id, None)
            raise HTTPException(status_code=500, detail=err_msg)

    _set_job_progress(job_id, 4, "4. Ready", done=True)
    return meta


def _rescale_and_export_job(
    job_id: str,
    reference_dimension_mm: float,
    reference_axis: str = "z",
    filament_rate_inr: float = 1.8,
) -> Dict[str, Any]:
    if trimesh is None:
        raise HTTPException(status_code=500, detail="trimesh not installed.")
    meta_path = OUTPUTS_DIR / f"{job_id}_meta.json"
    raw_api_glb = OUTPUTS_DIR / f"{job_id}_raw_api.glb"
    raw_glb_legacy = OUTPUTS_DIR / f"{job_id}_raw.glb"

    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Model job not found.")

    old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dim_clamped = max(10.0, min(500.0, float(reference_dimension_mm)))
    rate_clamped = max(0.1, float(filament_rate_inr))

    if raw_api_glb.exists():
        return process_api_glb_dfm_and_export(
            raw_api_glb_path=raw_api_glb,
            job_id=job_id,
            target_height_mm=dim_clamped,
            filament_rate_inr=rate_clamped,
            input_mode=old_meta.get("input_mode", "photo"),
            engine_used=old_meta.get("engine_used", "External 3D AI"),
            detection=old_meta.get("detection"),
            reference_axis=reference_axis,
            view_count=old_meta.get("view_count", 1),
            view_urls=old_meta.get("view_urls"),
            raw_glb_bytes_len=old_meta.get("raw_glb_bytes"),
        )

    if not raw_glb_legacy.exists():
        raise HTTPException(status_code=404, detail="Raw GLB source file not found.")

    loaded = trimesh.load(str(raw_glb_legacy), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)

    return process_dfm_and_export(
        mesh=loaded,
        job_id=job_id,
        target_height_mm=dim_clamped,
        filament_rate_inr=rate_clamped,
        input_mode=old_meta.get("input_mode", "photo"),
        engine_used=old_meta.get("engine_used", "Showcase Studio Asset"),
        shape_profile=old_meta.get("shape_profile", "auto"),
        detection=old_meta.get("detection"),
        reference_axis=reference_axis,
        view_count=old_meta.get("view_count", 1),
        view_urls=old_meta.get("view_urls"),
    )


@app.post("/api/scale-and-export")
def scale_and_export(req: ScaleAndExportRequest):
    """Scale repaired mesh along a chosen real-world axis (mm), recompute DFM metrics, and re-export GLB/OBJ/STL."""
    return _rescale_and_export_job(
        job_id=req.job_id,
        reference_dimension_mm=req.reference_dimension_mm,
        reference_axis=req.reference_axis,
        filament_rate_inr=req.filament_rate_inr,
    )


@app.post("/api/rescale/{job_id}")
def rescale_model(job_id: str, req: RescaleRequest):
    return _rescale_and_export_job(
        job_id=job_id,
        reference_dimension_mm=req.target_height_mm,
        reference_axis="z",
        filament_rate_inr=req.filament_rate_inr,
    )


@app.get("/api/gallery")
def get_gallery():
    _seed_demo_models()
    items = []
    for meta_file in OUTPUTS_DIR.glob("*_meta.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            items.append(data)
        except Exception:
            continue
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return {"models": items}
