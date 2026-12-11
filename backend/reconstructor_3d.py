"""Detection-Guided 3D Reconstruction Engine with Perspective Lathe, Poisson SfS, Depth Preview & UV Textures."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image
from scipy import fft, ndimage

from object_detector import predict_neural_depth


def _build_tangent_normal_map(rgb_arr: np.ndarray, strength: float = 2.6) -> Image.Image:
    """Synthesize a crisp tangent-space PBR normal map from multi-scale luminance gradients."""
    lum = (
        0.299 * rgb_arr[:, :, 0].astype(np.float32)
        + 0.587 * rgb_arr[:, :, 1].astype(np.float32)
        + 0.114 * rgb_arr[:, :, 2].astype(np.float32)
    ) / 255.0
    # Fine + medium micro-detail gradients
    dx = ndimage.sobel(lum, axis=1) * 0.25 + ndimage.sobel(ndimage.gaussian_filter(lum, 1.2), axis=1) * 0.15
    dy = ndimage.sobel(lum, axis=0) * 0.25 + ndimage.sobel(ndimage.gaussian_filter(lum, 1.2), axis=0) * 0.15
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= norm
    ny /= norm
    nz /= norm
    n_rgb = np.stack(
        [
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(n_rgb, mode="RGB")


def _apply_pbr_textures(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    rgb_clean: np.ndarray,
    roughness: float = 0.36,
    metallic: float = 0.08,
    normal_strength: float = 2.4,
) -> None:
    """Attach sharp baseColorTexture + synthesized normalTexture PBRMaterial to mesh."""
    albedo_pil = Image.fromarray(rgb_clean, mode="RGB")
    normal_pil = _build_tangent_normal_map(rgb_clean, strength=normal_strength)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=albedo_pil,
        normalTexture=normal_pil,
        roughnessFactor=roughness,
        metallicFactor=metallic,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uvs, dtype=np.float32), material=mat)


def _bilateral_1d(arr: np.ndarray, sigma_s: float = 2.4, sigma_r: float = 0.008) -> np.ndarray:
    """Edge-preserving 1D bilateral filter: smooths pixel noise while keeping sharp cap/collar steps."""
    n = len(arr)
    rad = int(math.ceil(sigma_s * 2.5))
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(n):
        j0, j1 = max(0, i - rad), min(n, i + rad + 1)
        idx = np.arange(j0, j1)
        w_s = np.exp(-0.5 * ((idx - i) / sigma_s) ** 2)
        w_r = np.exp(-0.5 * ((arr[j0:j1] - arr[i]) / sigma_r) ** 2)
        w = w_s * w_r
        out[i] = float(np.sum(w * arr[j0:j1]) / max(float(np.sum(w)), 1e-8))
    return out


def _dilate_rgb_beyond_mask(rgb: np.ndarray, mask: np.ndarray, pixels: int = 10) -> np.ndarray:
    """Extend foreground colors outward into transparent pixels to prevent UV seam fringes."""
    out = rgb.copy()
    cur_mask = mask.copy()
    for _ in range(pixels):
        dilated = ndimage.binary_dilation(cur_mask)
        ring = dilated & (~cur_mask)
        if not np.any(ring):
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(cur_mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_m = np.roll(cur_mask, shift=(dy, dx), axis=(0, 1))
            shifted_c = np.roll(out, shift=(dy, dx), axis=(0, 1))
            acc += shifted_c * shifted_m[:, :, None]
            cnt += shifted_m
        valid_ring = ring & (cnt > 0)
        out[valid_ring] = np.clip(acc[valid_ring] / cnt[valid_ring, None], 0, 255).astype(np.uint8)
        cur_mask = dilated
    return out


def _clean_mask_preserving_real_holes(alpha_mask: np.ndarray) -> np.ndarray:
    """Keep largest foreground component and preserve meaningful holes (handles, bores)."""
    m = ndimage.binary_closing(alpha_mask, iterations=1)
    labeled, n_comp = ndimage.label(m)
    if n_comp > 0:
        sizes = ndimage.sum(m, labeled, range(1, n_comp + 1))
        m = labeled == (int(np.argmax(sizes)) + 1)

    fg_area = max(1, int(np.sum(m)))
    inv = ~m
    hole_lbl, n_holes = ndimage.label(inv)
    if n_holes > 0:
        border_labels = (
            set(np.unique(hole_lbl[0, :]))
            | set(np.unique(hole_lbl[-1, :]))
            | set(np.unique(hole_lbl[:, 0]))
            | set(np.unique(hole_lbl[:, -1]))
        )
        for hid in range(1, n_holes + 1):
            if hid in border_labels:
                continue
            hole_area = int(np.sum(hole_lbl == hid))
            if hole_area < max(20, int(fg_area * 0.012)):
                m[hole_lbl == hid] = True

    m = ndimage.binary_opening(m, structure=np.ones((2, 2), dtype=bool))
    m[0, :] = False
    m[-1, :] = False
    m[:, 0] = False
    m[:, -1] = False
    return m


def _save_depth_preview(depth: np.ndarray, out_path: Optional[Path]) -> None:
    """Save a crisp warm-stone / terracotta depth map preview PNG."""
    if out_path is None:
        return
    d = np.clip(depth, 0.0, 1.0)
    # Warm Alabaster background -> Charcoal -> Terracotta -> Cream height ramp
    r = np.where(d > 0.001, 45 + d * 195, 239)
    g = np.where(d > 0.001, 42 + np.sin(d * math.pi * 0.75) * 110 + d * 55, 236)
    b = np.where(d > 0.001, 40 + d * 125, 230)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").resize((512, 512), Image.Resampling.BILINEAR).save(out_path)


def _frankot_chellappa_depth(lum: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Solve 2D Poisson equation in Fourier space to recover surface relief from shading gradients."""
    h, w = lum.shape
    lum_s = ndimage.gaussian_filter(lum.astype(np.float32), sigma=1.1)
    gx = ndimage.sobel(lum_s, axis=1) / 8.0
    gy = ndimage.sobel(lum_s, axis=0) / 8.0
    gx *= mask
    gy *= mask

    wx = fft.fftfreq(w) * 2.0 * math.pi
    wy = fft.fftfreq(h) * 2.0 * math.pi
    kx, ky = np.meshgrid(wx, wy)
    denom = kx * kx + ky * ky
    denom[0, 0] = 1.0

    Gx = fft.fft2(gx)
    Gy = fft.fft2(gy)
    Z_hat = (-1j * kx * Gx - 1j * ky * Gy) / denom
    Z_hat[0, 0] = 0.0
    z = np.real(fft.ifft2(Z_hat)).astype(np.float32) * mask
    if np.any(mask):
        z_fg = z[mask]
        z_min, z_max = float(np.percentile(z_fg, 5)), float(np.percentile(z_fg, 95))
        z = np.clip((z - z_min) / (z_max - z_min), 0.0, 1.0) if z_max - z_min > 1e-6 else np.zeros_like(z)
    return z * mask


def _detect_vessel_and_handle(mask: np.ndarray) -> Tuple[bool, float, Optional[Tuple[int, int, int, int]]]:
    """Detect if object is a 360° symmetric vessel or a mug with a side handle."""
    ys, xs = np.where(mask)
    if len(ys) < 50:
        return False, 0.0, None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)
    aspect = w / h

    inv = ~mask[y0 : y1 + 1, x0 : x1 + 1]
    hl, nh = ndimage.label(inv)
    border = set(np.unique(hl[0, :])) | set(np.unique(hl[-1, :])) | set(np.unique(hl[:, 0])) | set(np.unique(hl[:, -1]))
    off_center_hole = None
    for hid in range(1, nh + 1):
        if hid in border:
            continue
        hys, hxs = np.where(hl == hid)
        if len(hys) < 25:
            continue
        hcx = float(hxs.mean()) / w
        if hcx > 0.60 or hcx < 0.40:
            off_center_hole = (int(hxs.min()) + x0, int(hys.min()) + y0, int(hxs.max()) + x0, int(hys.max()) + y0)
            break

    crop = mask[y0 : y1 + 1, x0 : x1 + 1]
    sym = float(np.mean(crop == np.fliplr(crop)))
    if sym >= 0.80 and 0.28 <= aspect <= 1.80:
        return True, sym, None
    if off_center_hole is not None and 0.65 <= aspect <= 1.55:
        return True, max(sym, 0.85), off_center_hole
    return False, sym, None


def _build_lathe_vessel_mesh(
    clean_img: Image.Image,
    mask: np.ndarray,
    handle_hole: Optional[Tuple[int, int, int, int]],
    detection: Optional[Dict[str, Any]] = None,
    segments: int = 72,
    depth_out_path: Optional[Path] = None,
) -> trimesh.Trimesh:
    """Reconstruct a perspective-corrected 360° hollow-walled vessel (bowl/mug/vase/bottle) with UV texture."""
    arr = np.asarray(clean_img.convert("RGBA"))
    rgb_clean = _dilate_rgb_beyond_mask(arr[:, :, :3], mask, pixels=14)
    h_img, w_img = mask.shape

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    body_x0, body_x1 = x0, x1
    handle_side = None
    if handle_hole is not None:
        hx0, hy0, hx1, hy1 = handle_hole
        if 0.5 * (hx0 + hx1) > 0.5 * (x0 + x1):
            handle_side = "right"
            body_x1 = min(x1, hx0 + int((hx1 - hx0) * 0.15))
        else:
            handle_side = "left"
            body_x0 = max(x0, hx1 - int((hx1 - hx0) * 0.15))

    body_mask = mask.copy()
    if handle_side == "right":
        body_mask[:, body_x1 + 2 :] = False
    elif handle_side == "left":
        body_mask[:, : body_x0 - 2] = False

    # Perspective open-rim correction (crucial for bowls/cups photographed slightly from above!)
    det = detection or {}
    has_open_ellipse = bool(det.get("has_open_top_ellipse", False))
    rim_eq_y = int(det.get("rim_equator_y", y0))
    front_rim_y = int(det.get("front_rim_y", y0))

    # Even if detection flag wasn't set, check if widest upper chord is well below y0 (perspective oval)
    top_search_end = y0 + max(4, int((y1 - y0) * 0.45))
    upper_widths = [int(np.sum(body_mask[r])) for r in range(y0, top_search_end)]
    if upper_widths:
        local_max_r = y0 + int(np.argmax(upper_widths))
        if upper_widths[0] < upper_widths[local_max_r - y0] * 0.72 and (local_max_r - y0) > 12:
            has_open_ellipse = True
            rim_eq_y = local_max_r
            if front_rim_y <= rim_eq_y:
                front_rim_y = min(y1 - 20, rim_eq_y + int((rim_eq_y - y0) * 0.85))

    # Outer wall runs from base (y1) up to true rim equator (rim_eq_y) when perspective ellipse is present!
    wall_top_y = rim_eq_y if has_open_ellipse else y0
    wall_top_y = min(wall_top_y, y1 - 24)

    n_rows = 52
    sample_ys = np.linspace(y1, wall_top_y, n_rows)
    radii = []
    for sy in sample_ys:
        ry = int(round(sy))
        cols = np.where(body_mask[ry])[0]
        rad = (0.5 * float(cols[-1] - cols[0]) / max(h_img, w_img)) if len(cols) >= 4 else 0.08
        radii.append(max(0.04, rad))

    radii = ndimage.gaussian_filter1d(np.asarray(radii, dtype=np.float32), sigma=1.6)
    # Enforce clean bowl/cup rim flare so outer wall doesn't pinch inward right at top
    if has_open_ellipse:
        radii = np.maximum.accumulate(radii)

    # True physical 3D height ratio (compensate slightly for foreshortened perspective ellipse)
    bh_px = float(y1 - wall_top_y)
    z_height = bh_px / max(h_img, w_img)
    z_vals = np.linspace(0.0, z_height, n_rows)

    # Save cylindrical depth preview so UI reflects the 3D surface
    cyl_preview = np.zeros((h_img, w_img), dtype=np.float32)
    for r in range(y0, y1 + 1):
        cols = np.where(body_mask[r])[0]
        if len(cols) >= 4:
            xa, xb = cols[0], cols[-1]
            cx = 0.5 * (xa + xb)
            rad = max(1.0, 0.5 * (xb - xa))
            u = np.clip((np.arange(xa, xb + 1) - cx) / rad, -1.0, 1.0)
            cyl_preview[r, xa : xb + 1] = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    _save_depth_preview(cyl_preview, depth_out_path)

    det_label = (det.get("category") or det.get("label") or "")
    is_closed_top = "Bottle" in det_label and not has_open_ellipse
    is_hollow = (not is_closed_top) and (float(radii[-1]) >= 0.085 or has_open_ellipse)
    wall_t = max(0.016, float(np.median(radii)) * 0.095)

    # Outer UV rows come strictly from clean exterior wall (avoiding bottom drop-shadow & rim line!)
    ext_y_top = min(y1 - 18, max(wall_top_y + 10, front_rim_y + 10)) if has_open_ellipse else (y0 + 10)
    ext_y_bot = max(ext_y_top + 8, y1 - 14)
    int_y_top = min(ext_y_top - 8, y0 + 18)
    int_y_bot = max(int_y_top + 6, ext_y_top - 14)

    profile_rz = [(0.0, z_vals[0])]
    profile_uv_y = [float(ext_y_bot) / h_img]
    for i in range(n_rows):
        t = i / max(1, n_rows - 1)
        uvy = (ext_y_bot * (1.0 - t) + ext_y_top * t) / h_img
        profile_rz.append((float(radii[i]), float(z_vals[i])))
        profile_uv_y.append(uvy)

    if is_hollow:
        top_r = float(radii[-1])
        inner_top_r = max(0.025, top_r - wall_t)
        # Smooth rounded lip
        profile_rz.append((0.5 * (top_r + inner_top_r), float(z_vals[-1]) + wall_t * 0.22))
        profile_uv_y.append(float(ext_y_top) / h_img)

        floor_z = z_vals[0] + min(wall_t * 1.3, z_height * 0.14)
        inner_indices = list(range(n_rows - 1, 4, -2))
        for k_idx, i in enumerate(inner_indices):
            tk = k_idx / max(1, len(inner_indices) - 1)
            ir = max(0.022, float(radii[i]) - wall_t)
            iz = max(floor_z, float(z_vals[i]))
            # Sample inner cavity colors from visible inside ellipse!
            uvy_in = (int_y_top * (1.0 - tk) + int_y_bot * tk) / h_img if has_open_ellipse else (ext_y_top * (1.0 - tk) + ext_y_bot * tk) / h_img
            profile_rz.append((ir, iz))
            profile_uv_y.append(uvy_in)
        profile_rz.append((0.0, floor_z))
        profile_uv_y.append(float(int_y_bot if has_open_ellipse else ext_y_bot) / h_img)
    else:
        profile_rz.append((0.0, float(z_vals[-1])))
        profile_uv_y.append(float(ext_y_top) / h_img)

    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Sample strictly inside interior of body width (avoiding outer silhouette shadow/halo)
    u_min = (body_x0 + max(14, int((body_x1 - body_x0) * 0.18))) / w_img
    u_max = (body_x1 - max(14, int((body_x1 - body_x0) * 0.18))) / w_img
    u_mid = 0.5 * (u_min + u_max)
    u_half = max(0.02, 0.5 * (u_max - u_min))

    verts, uvs, vcols, faces = [], [], [], []
    rings = [
        (r, z, uvy)
        for (r, z, uvy) in zip([p[0] for p in profile_rz], [p[1] for p in profile_rz], profile_uv_y)
        if r > 1e-5
    ]

    for r, z, uvy in rings:
        v_coord = 1.0 - float(np.clip(uvy, 0.02, 0.98))
        py_px = int(np.clip(uvy * (h_img - 1), 0, h_img - 1))
        for s in range(segments):
            verts.append([r * cos_a[s], r * sin_a[s], z])
            u_coord = float(np.clip(u_mid + cos_a[s] * u_half, 0.02, 0.98))
            uvs.append([u_coord, v_coord])
            px_px = int(np.clip(u_coord * (w_img - 1), 0, w_img - 1))
            c = rgb_clean[py_px, px_px]
            vcols.append([int(c[0]), int(c[1]), int(c[2]), 255])

    n_rings = len(rings)
    for r_i in range(n_rings - 1):
        for s in range(segments):
            sn = (s + 1) % segments
            a, b = r_i * segments + s, r_i * segments + sn
            c, d = (r_i + 1) * segments + sn, (r_i + 1) * segments + s
            faces.append([a, c, b])
            faces.append([a, d, c])

    b_idx = len(verts)
    verts.append([0.0, 0.0, float(profile_rz[0][1])])
    uvs.append([u_mid, 1.0 - float(profile_uv_y[0])])
    vcols.append(vcols[0])
    for s in range(segments):
        faces.append([b_idx, s, (s + 1) % segments])

    t_idx = len(verts)
    verts.append([0.0, 0.0, float(profile_rz[-1][1])])
    uvs.append([u_mid, 1.0 - float(profile_uv_y[-1])])
    vcols.append(vcols[-1])
    top_base = (n_rings - 1) * segments
    for s in range(segments):
        faces.append([t_idx, top_base + (s + 1) % segments, top_base + s])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        process=False,
    )

    if handle_hole is not None:
        hx0, hy0, hx1, hy1 = handle_hole
        sign = 1.0 if handle_side == "right" else -1.0
        body_r_mid = float(np.median(radii))
        arc_cy_z = max(z_height * 0.22, min(z_height * 0.78, float(y1 - 0.5 * (hy0 + hy1)) / max(h_img, w_img)))
        arc_rx = max(0.08, float(abs((hx1 - hx0) * 0.95)) / max(h_img, w_img))
        arc_rz = max(0.09, float((hy1 - hy0) * 0.62) / max(h_img, w_img))
        tube_r = max(0.022, body_r_mid * 0.14)

        h_samp_x = int(np.clip(hx1 + 4 if sign > 0 else hx0 - 4, 0, w_img - 1))
        h_samp_y = int(np.clip(0.5 * (hy0 + hy1), 0, h_img - 1))
        h_col = rgb_clean[h_samp_y, h_samp_x]
        h_uv = [float(h_samp_x) / w_img, 1.0 - float(h_samp_y) / h_img]

        u_steps, v_steps = 26, 16
        us = np.linspace(-math.pi * 0.48, math.pi * 0.48, u_steps)
        vs = np.linspace(0, 2 * math.pi, v_steps, endpoint=False)
        h_verts, h_uvs, h_cols, h_faces = [], [], [], []
        attach_x = sign * (body_r_mid * 0.88)

        for u in us:
            px = attach_x + sign * arc_rx * math.cos(u)
            pz = arc_cy_z + arc_rz * math.sin(u)
            nx, nz = sign * math.cos(u), math.sin(u)
            for v in vs:
                h_verts.append([px + tube_r * math.cos(v) * nx, tube_r * math.sin(v), pz + tube_r * math.cos(v) * nz])
                h_uvs.append(h_uv)
                h_cols.append([int(h_col[0]), int(h_col[1]), int(h_col[2]), 255])

        for i in range(u_steps - 1):
            for j in range(v_steps):
                jn = (j + 1) % v_steps
                a, b = i * v_steps + j, i * v_steps + jn
                c, d = (i + 1) * v_steps + jn, (i + 1) * v_steps + j
                h_faces.append([a, b, c])
                h_faces.append([a, c, d])

        c0 = len(h_verts)
        h_verts.append([attach_x + sign * arc_rx * math.cos(us[0]), 0.0, arc_cy_z + arc_rz * math.sin(us[0])])
        h_uvs.append(h_uv)
        h_cols.append([int(h_col[0]), int(h_col[1]), int(h_col[2]), 255])
        for j in range(v_steps):
            h_faces.append([c0, (j + 1) % v_steps, j])

        c1 = len(h_verts)
        h_verts.append([attach_x + sign * arc_rx * math.cos(us[-1]), 0.0, arc_cy_z + arc_rz * math.sin(us[-1])])
        h_uvs.append(h_uv)
        h_cols.append([int(h_col[0]), int(h_col[1]), int(h_col[2]), 255])
        base = (u_steps - 1) * v_steps
        for j in range(v_steps):
            h_faces.append([c1, base + j, base + (j + 1) % v_steps])

        h_mesh = trimesh.Trimesh(vertices=np.asarray(h_verts, dtype=np.float32), faces=np.asarray(h_faces, dtype=np.int32), process=False)
        mesh = trimesh.Trimesh(
            vertices=np.vstack([mesh.vertices, h_mesh.vertices]),
            faces=np.vstack([mesh.faces, h_mesh.faces + len(mesh.vertices)]),
            process=False,
        )
        uvs.extend(h_uvs)
        vcols.extend(h_cols)

    _apply_pbr_textures(mesh, np.asarray(uvs, dtype=np.float32), rgb_clean, roughness=0.30, metallic=0.06, normal_strength=2.0)
    mesh.metadata["vertex_colors"] = np.asarray(vcols, dtype=np.uint8)
    return mesh


def _build_tubular_oriented_mesh(
    clean_img: Image.Image,
    mask: np.ndarray,
    segments: int = 72,
    depth_out_path: Optional[Path] = None,
) -> trimesh.Trimesh:
    """PCA-align an elongated/cylindrical object and build a high-detail 360° cylinder + 3D clip protrusion."""
    ys, xs = np.where(mask)
    if len(ys) < 30:
        return _build_volumetric_mesh(clean_img, mask, style="organic", depth_out_path=depth_out_path)

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    mean_xy = pts.mean(axis=0)
    cov = np.cov((pts - mean_xy).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    if major[1] > 0:
        major = -major
    angle_deg = math.degrees(math.atan2(major[0], -major[1]))

    rot_rgba = clean_img.convert("RGBA").rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    rot_arr = np.asarray(rot_rgba)
    rot_mask = _clean_mask_preserving_real_holes(rot_arr[:, :, 3] > 40)
    ry, rx = np.where(rot_mask)
    if len(ry) < 30:
        return _build_volumetric_mesh(clean_img, mask, style="organic", depth_out_path=depth_out_path)

    if (int(ry.max()) - int(ry.min())) < (int(rx.max()) - int(rx.min())):
        rot_rgba = rot_rgba.rotate(90, expand=True)
        rot_arr = np.asarray(rot_rgba)
        rot_mask = _clean_mask_preserving_real_holes(rot_arr[:, :, 3] > 40)
        ry, rx = np.where(rot_mask)

    # Strip any residual bright white halo pixels from the rotated mask before measuring radius/color
    rot_rgb_raw = rot_arr[:, :, :3].astype(np.float32)
    r_lum = np.mean(rot_rgb_raw, axis=2) / 255.0
    r_sat = (np.max(rot_rgb_raw, axis=2) - np.min(rot_rgb_raw, axis=2)) / np.maximum(np.max(rot_rgb_raw, axis=2), 1.0)
    bright_neutral = (r_lum > 0.84) & (r_sat < 0.11)
    for _ in range(8):
        b_edge = rot_mask & (~ndimage.binary_erosion(rot_mask))
        peel = b_edge & bright_neutral
        if not np.any(peel) or np.sum(rot_mask & (~peel)) < 60:
            break
        rot_mask = rot_mask & (~peel)

    ry, rx = np.where(rot_mask)
    y0, y1 = int(ry.min()), int(ry.max())
    x0, x1 = int(rx.min()), int(rx.max())
    # Minimal 1px erosion keeps all cap, collar, and clip crispness while trimming edge fringe
    core_mask = ndimage.binary_erosion(rot_mask, iterations=1)
    if np.sum(core_mask) < 30:
        core_mask = rot_mask
    rot_rgb = _dilate_rgb_beyond_mask(rot_arr[:, :, :3], core_mask, pixels=14)
    rh, rw = rot_mask.shape

    n_rows = 160
    sample_ys = np.linspace(y1, y0, n_rows)
    rot_alpha_f = rot_arr[:, :, 3].astype(np.float32) / 255.0
    left_edges = np.zeros(n_rows, dtype=np.float32)
    right_edges = np.zeros(n_rows, dtype=np.float32)
    sub_widths = np.zeros(n_rows, dtype=np.float32)
    for i, sy in enumerate(sample_ys):
        r_idx = int(round(sy))
        cols = np.where(rot_mask[r_idx])[0]
        if len(cols) >= 2:
            left_edges[i] = float(cols[0])
            right_edges[i] = float(cols[-1])
            sub_widths[i] = float(np.sum(rot_alpha_f[r_idx, cols[0] : cols[-1] + 1]))
        else:
            left_edges[i] = 0.5 * (x0 + x1) - 3.0
            right_edges[i] = 0.5 * (x0 + x1) + 3.0
            sub_widths[i] = 6.0

    # Find true barrel centerline using median X of mid-body (robust against pocket clip asymmetry!)
    mid_slice = slice(int(n_rows * 0.20), int(n_rows * 0.65))
    body_cx = float(np.median(0.5 * (left_edges[mid_slice] + right_edges[mid_slice])))
    left_r = np.maximum(1.5, body_cx - left_edges) / max(rh, rw)
    right_r = np.maximum(1.5, right_edges - body_cx) / max(rh, rw)
    sym_sub_r = (0.5 * sub_widths) / max(rh, rw)

    # Bilateral 1D filtering smooths pixel jitter while preserving crisp cap shoulder & nib step!
    raw_barrel_r = np.minimum(np.minimum(left_r, right_r), sym_sub_r * 1.05)
    barrel_r = _bilateral_1d(ndimage.median_filter(raw_barrel_r, size=3), sigma_s=2.8, sigma_r=0.004)

    # Detect continuous pocket clip protrusion strictly in upper cap half (i >= 55% height)
    cap_start = int(n_rows * 0.55)
    clip_bump_left = np.zeros(n_rows, dtype=np.float32)
    clip_bump_right = np.zeros(n_rows, dtype=np.float32)
    clip_bump_left[cap_start:] = ndimage.median_filter(np.maximum(0.0, left_r[cap_start:] - barrel_r[cap_start:] * 1.14), size=5)
    clip_bump_right[cap_start:] = ndimage.median_filter(np.maximum(0.0, right_r[cap_start:] - barrel_r[cap_start:] * 1.14), size=5)
    z_height = float(y1 - y0) / max(rh, rw)
    z_vals = np.linspace(0.0, z_height, n_rows)

    edt_orig = ndimage.distance_transform_edt(mask.astype(np.float32))
    _save_depth_preview(edt_orig / max(float(edt_orig.max()), 1.0), depth_out_path)

    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts, uvs, vcols, faces = [], [], [], []
    for i in range(n_rows):
        r_base = float(barrel_r[i])
        z = float(z_vals[i])
        ry_px = int(np.clip(round(sample_ys[i]), 0, rh - 1))

        # Sample strictly inside clean colored barrel core (0.58 width centered on body_cx) to avoid any shadow stripe
        b_px = r_base * max(rh, rw)
        u_left = (body_cx - b_px * 0.62) / rw
        u_right = (body_cx + b_px * 0.45) / rw
        u_mid = 0.5 * (u_left + u_right)
        u_half = max(0.002, 0.5 * (u_right - u_left))
        v_coord = 1.0 - float(np.clip(sample_ys[i] / rh, 0.01, 0.99))

        for s in range(segments):
            verts.append([r_base * cos_a[s], r_base * sin_a[s], z])
            u_coord = float(np.clip(u_mid + cos_a[s] * u_half, 0.01, 0.99))
            uvs.append([u_coord, v_coord])
            px_px = int(np.clip(u_coord * (rw - 1), 0, rw - 1))
            c = rot_rgb[ry_px, px_px]
            vcols.append([int(c[0]), int(c[1]), int(c[2]), 255])

    for ri in range(n_rows - 1):
        for s in range(segments):
            sn = (s + 1) % segments
            a, b = ri * segments + s, ri * segments + sn
            c, d = (ri + 1) * segments + sn, (ri + 1) * segments + s
            faces.append([a, c, b])
            faces.append([a, d, c])

    b_idx = len(verts)
    verts.append([0.0, 0.0, float(z_vals[0])])
    uvs.append([body_cx / rw, 1.0 - float(sample_ys[0] / rh)])
    vcols.append(vcols[0])
    for s in range(segments):
        faces.append([b_idx, s, (s + 1) % segments])

    t_idx = len(verts)
    verts.append([0.0, 0.0, float(z_vals[-1])])
    uvs.append([body_cx / rw, 1.0 - float(sample_ys[-1] / rh)])
    vcols.append(vcols[-1])
    top_base = (n_rows - 1) * segments
    for s in range(segments):
        faces.append([t_idx, top_base + (s + 1) % segments, top_base + s])

    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float32), faces=np.asarray(faces, dtype=np.int32), process=False)

    # Attach crisp 3D pocket clip bar using the largest contiguous upper-cap protrusion run
    for side_sign, bump_arr, edge_arr in [
        (-1.0, clip_bump_left, left_edges),
        (1.0, clip_bump_right, right_edges),
    ]:
        lbl_runs, n_runs = ndimage.label(bump_arr > 0.0025)
        if n_runs == 0:
            continue
        run_sizes = ndimage.sum(bump_arr > 0.0025, lbl_runs, range(1, n_runs + 1))
        best_run = int(np.argmax(run_sizes)) + 1
        active_idx = np.where(lbl_runs == best_run)[0]
        if len(active_idx) >= max(5, int(n_rows * 0.05)) and len(active_idx) <= int(n_rows * 0.45):
            i0, i1 = int(active_idx[0]), int(active_idx[-1])
            z_clip0, z_clip1 = float(z_vals[i0]), float(z_vals[i1])
            clip_len = max(0.02, z_clip1 - z_clip0)
            r_cap = float(np.max(barrel_r[i0 : i1 + 1]))
            clip_reach = max(0.004, float(np.percentile(bump_arr[active_idx], 80)))
            clip_t = max(0.005, r_cap * 0.22)
            clip_w = max(0.006, r_cap * 0.28)
            clip_cx = side_sign * (r_cap + clip_reach * 0.55)

            bar = trimesh.creation.box(extents=[clip_t, clip_w, clip_len])
            bar.apply_translation([clip_cx, 0.0, 0.5 * (z_clip0 + z_clip1)])
            bridge = trimesh.creation.box(extents=[clip_reach + r_cap * 0.35, clip_w, max(0.008, clip_len * 0.16)])
            bridge.apply_translation([side_sign * (r_cap * 0.8 + clip_reach * 0.30), 0.0, z_clip1 - clip_len * 0.08])
            clip_mesh = trimesh.util.concatenate([bar, bridge])

            mid_i = active_idx[len(active_idx) // 2]
            px_clip = int(np.clip(round(edge_arr[mid_i] + (-2 if side_sign > 0 else 2)), 0, rw - 1))
            py_clip = int(np.clip(round(sample_ys[mid_i]), 0, rh - 1))
            c_uv = [float(np.clip(px_clip / rw, 0.01, 0.99)), 1.0 - float(np.clip(py_clip / rh, 0.01, 0.99))]
            c_col = rot_rgb[py_clip, px_clip]
            n_clip_v = len(clip_mesh.vertices)
            uvs.extend([c_uv] * n_clip_v)
            vcols.extend([[int(c_col[0]), int(c_col[1]), int(c_col[2]), 255]] * n_clip_v)
            mesh = trimesh.util.concatenate([mesh, clip_mesh])

    _apply_pbr_textures(mesh, np.asarray(uvs, dtype=np.float32), rot_rgb, roughness=0.28, metallic=0.25, normal_strength=2.8)
    mesh.metadata["vertex_colors"] = np.asarray(vcols, dtype=np.uint8)
    return mesh


def _compute_multiview_constraints(
    extra_views: Optional[Dict[str, Image.Image]],
    mask_grid: np.ndarray,
    crop_w: int,
    crop_h: int,
) -> Dict[str, Any]:
    """Derive 3D thickness envelopes & rear-view depth/albedo from Side, Back, and Top angles."""
    out: Dict[str, Any] = {
        "has_side": False,
        "has_back": False,
        "has_top": False,
        "side_half_profile": None,
        "top_col_profile": None,
        "back_rgb_crop": None,
        "back_depth_grid": None,
    }
    if not extra_views:
        return out

    gh, gw = mask_grid.shape

    side_img = extra_views.get("side")
    if side_img is not None:
        s_arr = np.asarray(side_img.convert("RGBA"))
        s_mask = s_arr[:, :, 3] > 32
        sys, sxs = np.where(s_mask)
        if len(sys) > 30:
            sy0, sy1 = int(sys.min()), int(sys.max())
            sx0, sx1 = int(sxs.min()), int(sxs.max())
            s_crop = s_mask[sy0 : sy1 + 1, sx0 : sx1 + 1]
            s_h = max(1, s_crop.shape[0])
            s_res = np.asarray(
                Image.fromarray((s_crop * 255).astype(np.uint8)).resize((max(16, s_crop.shape[1]), gh), Image.Resampling.NEAREST)
            ) > 127
            row_w = np.sum(s_res, axis=1).astype(np.float32) / float(s_h)
            row_w = ndimage.gaussian_filter1d(row_w, sigma=1.4)
            # Normalize side thickness relative to height vs front aspect
            front_aspect = float(crop_w) / max(1.0, float(crop_h))
            out["has_side"] = True
            out["side_half_profile"] = np.clip(row_w * 0.52, 0.04, 0.48)
            out["side_front_aspect"] = front_aspect

    top_img = extra_views.get("top")
    if top_img is not None:
        t_arr = np.asarray(top_img.convert("RGBA"))
        t_mask = t_arr[:, :, 3] > 32
        tys, txs = np.where(t_mask)
        if len(tys) > 30:
            ty0, ty1 = int(tys.min()), int(tys.max())
            tx0, tx1 = int(txs.min()), int(txs.max())
            t_crop = t_mask[ty0 : ty1 + 1, tx0 : tx1 + 1]
            t_res = np.asarray(
                Image.fromarray((t_crop * 255).astype(np.uint8)).resize((gw, max(16, t_crop.shape[0])), Image.Resampling.NEAREST)
            ) > 127
            col_d = np.sum(t_res, axis=0).astype(np.float32)
            max_cd = max(float(col_d.max()), 1.0)
            col_norm = ndimage.gaussian_filter1d(col_d / max_cd, sigma=1.5)
            out["has_top"] = True
            out["top_col_profile"] = np.clip(col_norm, 0.18, 1.0)

    back_img = extra_views.get("back")
    if back_img is not None:
        b_arr = np.asarray(back_img.convert("RGBA"))
        b_mask = b_arr[:, :, 3] > 32
        bys, bxs = np.where(b_mask)
        if len(bys) > 30:
            by0, by1 = int(bys.min()), int(bys.max())
            bx0, bx1 = int(bxs.min()), int(bxs.max())
            b_crop_m = np.fliplr(b_mask[by0 : by1 + 1, bx0 : bx1 + 1])
            b_crop_rgb = np.fliplr(b_arr[by0 : by1 + 1, bx0 : bx1 + 1, :3])
            b_rgb_clean = _dilate_rgb_beyond_mask(b_crop_rgb, b_crop_m, pixels=10)
            b_rgb_grid = np.asarray(
                Image.fromarray(b_rgb_clean).resize((gw, gh), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            b_lum = (0.299 * b_rgb_grid[:, :, 0] + 0.587 * b_rgb_grid[:, :, 1] + 0.114 * b_rgb_grid[:, :, 2]) / 255.0
            b_sfs = _frankot_chellappa_depth(b_lum, mask_grid)
            b_neural = predict_neural_depth(Image.fromarray(b_rgb_clean))
            if b_neural is not None:
                bn = np.asarray(Image.fromarray(b_neural).resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32)
                fg_b = bn[mask_grid]
                bn_min, bn_max = float(np.percentile(fg_b, 5)), float(np.percentile(fg_b, 95))
                bn_norm = np.clip((bn - bn_min) / max(1e-5, bn_max - bn_min), 0.0, 1.0)
                b_depth = 0.65 * bn_norm + 0.35 * b_sfs
            else:
                b_depth = b_sfs
            out["has_back"] = True
            out["back_rgb_crop"] = np.asarray(
                Image.fromarray(b_rgb_clean).resize((1024, 1024), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
            out["back_depth_grid"] = np.clip(b_depth, 0.0, 1.0) * mask_grid

    return out


def _build_volumetric_mesh(
    clean_img: Image.Image,
    mask: np.ndarray,
    style: str = "organic",
    detection: Optional[Dict[str, Any]] = None,
    grid_res: int = 188,
    depth_out_path: Optional[Path] = None,
    extra_views: Optional[Dict[str, Image.Image]] = None,
) -> trimesh.Trimesh:
    """Build detection-guided organic (Poisson SfS + anatomical base) or CAD-beveled 3D solid."""
    arr = np.asarray(clean_img.convert("RGBA"))
    rgb_clean = _dilate_rgb_beyond_mask(arr[:, :, :3], mask, pixels=12)
    h_img, w_img = mask.shape

    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - 2), min(h_img - 1, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 2), min(w_img - 1, int(xs.max()) + 2)

    crop_m = mask[y0 : y1 + 1, x0 : x1 + 1]
    crop_rgb = rgb_clean[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop_m.shape
    scale = grid_res / max(ch, cw)
    gh, gw = max(32, int(round(ch * scale))), max(32, int(round(cw * scale)))

    m_grid = np.asarray(
        Image.fromarray((crop_m * 255).astype(np.uint8)).resize((gw, gh), Image.Resampling.NEAREST)
    ) > 127
    m_grid = _clean_mask_preserving_real_holes(m_grid)

    rgb_grid = np.asarray(Image.fromarray(crop_rgb).resize((gw, gh), Image.Resampling.BILINEAR)).astype(np.uint8)
    lum = (0.299 * rgb_grid[:, :, 0] + 0.587 * rgb_grid[:, :, 1] + 0.114 * rgb_grid[:, :, 2]) / 255.0

    edt = ndimage.distance_transform_edt(m_grid.astype(np.float32))
    max_edt = max(float(edt.max()), 1.0)
    edt_norm = edt / max_edt
    det_label = (detection or {}).get("category") or (detection or {}).get("label", "")
    norm_div_grid = float(max(gh, gw))
    # True medial-axis half-thickness prevents thin objects from inflating into fat balloons!
    true_half_thick = min(0.38, max(0.055, (max_edt / norm_div_grid) * 1.18))

    if style == "cad" or "Gadget" in det_label:
        bevel = np.clip(edt / max(3.5, max_edt * 0.14), 0.0, 1.0)
        line_groove = np.clip(0.5 - lum, 0.0, 0.5) * 0.18
        depth = np.where(m_grid, np.maximum(0.06, bevel * (0.92 - line_groove)), 0.0)
        depth = ndimage.gaussian_filter(depth, sigma=0.7) * m_grid
        half_thick = min(true_half_thick, 0.16 if "Gadget" in det_label else 0.24)
    elif style == "ring" or "Ring" in det_label or "Jewelry" in det_label:
        # Rounded metallic band + raised beveled gem crown relief
        band = np.sqrt(np.clip(1.0 - (1.0 - edt_norm) ** 2, 0.0, 1.0))
        sfs = _frankot_chellappa_depth(lum, m_grid)
        bright_gems = np.clip((lum - 0.65) / 0.35, 0.0, 1.0) * edt_norm
        depth = np.where(m_grid, 0.72 * band + 0.16 * sfs * edt_norm + 0.22 * bright_gems, 0.0)
        depth = ndimage.gaussian_filter(depth, sigma=0.4) * m_grid
        depth /= max(float(depth.max()), 1e-5)
        taper = np.clip(edt / 1.8, 0.0, 1.0)
        depth = 0.04 + 0.96 * depth * np.sqrt(taper)
        half_thick = min(0.22, max(0.08, (max_edt / norm_div_grid) * 1.12))
    else:
        # Smooth only the coarse ellipsoid base so high-frequency neural depth & SfS relief remain sharp!
        ellipsoid = ndimage.gaussian_filter(
            np.sqrt(np.clip(1.0 - (1.0 - edt_norm) ** 2, 0.0, 1.0)), sigma=1.2
        ) * m_grid
        sfs = _frankot_chellappa_depth(lum, m_grid)

        neural_raw = predict_neural_depth(Image.fromarray(crop_rgb))
        if neural_raw is not None:
            neural_resized = np.asarray(
                Image.fromarray(neural_raw).resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32
            )
            fg_vals = neural_resized[m_grid]
            n_min, n_max = float(np.percentile(fg_vals, 5)), float(np.percentile(fg_vals, 95))
            if n_max - n_min > 1e-5:
                neural_norm = np.clip((neural_resized - n_min) / (n_max - n_min), 0.0, 1.0) * m_grid
                depth = np.where(m_grid, 0.44 * ellipsoid + 0.38 * neural_norm * np.sqrt(edt_norm) + 0.18 * sfs * np.sqrt(edt_norm), 0.0)
            else:
                depth = np.where(m_grid, 0.65 * ellipsoid + 0.35 * sfs * np.sqrt(edt_norm), 0.0)
        else:
            depth = np.where(m_grid, 0.65 * ellipsoid + 0.35 * sfs * np.sqrt(edt_norm), 0.0)

        if "Sneaker" in det_label or "Footwear" in det_label:
            sole_band = np.linspace(0.0, 1.0, gh)[:, None]
            sole_boost = np.where(sole_band > 0.78, 0.72, 0.0) * m_grid
            depth = np.maximum(depth, sole_boost)
            half_thick = max(true_half_thick, 0.34)
        else:
            half_thick = true_half_thick

        depth = ndimage.gaussian_filter(depth, sigma=0.45) * m_grid
        depth /= max(float(depth.max()), 1e-5)
        taper = np.clip(edt / 2.0, 0.0, 1.0)
        depth = 0.02 + 0.98 * depth * np.sqrt(taper)

    mv = _compute_multiview_constraints(extra_views, m_grid, cw, ch)
    if mv["has_side"] and mv["side_half_profile"] is not None:
        side_env = mv["side_half_profile"][:, None] / max(0.05, float(mv["side_half_profile"].max()))
        depth = np.where(m_grid, depth * (0.55 + 0.45 * side_env), 0.0)
        half_thick = float(np.clip(np.percentile(mv["side_half_profile"], 92), 0.08, 0.46))

    if mv["has_top"] and mv["top_col_profile"] is not None:
        top_env = mv["top_col_profile"][None, :]
        depth = np.where(m_grid, depth * (0.48 + 0.52 * top_env), 0.0)

    depth_back = depth.copy()
    if mv["has_back"] and mv["back_depth_grid"] is not None:
        depth_back = np.where(m_grid, 0.55 * depth + 0.45 * mv["back_depth_grid"] * np.sqrt(taper if "taper" in locals() else edt_norm), 0.0)
        depth_back /= max(float(depth_back.max()), 1e-5)

    _save_depth_preview(depth, depth_out_path)

    quad_active = m_grid[:-1, :-1] & m_grid[:-1, 1:] & m_grid[1:, :-1] & m_grid[1:, 1:]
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

    norm_div = float(max(gh, gw))
    yy, xx = np.mgrid[0:gh, 0:gw]
    x_pos = (xx - (gw - 1) * 0.5) / norm_div
    z_pos = ((gh - 1) - yy) / norm_div
    y_front = -depth * half_thick
    y_back = depth_back * (0.14 if (style == "cad" and not mv["has_side"]) else half_thick * 0.96)

    has_back_tex = mv["has_back"] and mv["back_rgb_crop"] is not None
    if has_back_tex:
        front_1k = np.asarray(Image.fromarray(rgb_clean).resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.uint8)
        atlas_rgb = np.hstack([front_1k, mv["back_rgb_crop"]])
        u_grid_f = 0.5 * ((x0 + (xx / max(1, gw - 1)) * cw) / w_img)
        v_grid_f = 1.0 - (y0 + (yy / max(1, gh - 1)) * ch) / h_img
        u_grid_b = 0.5 + 0.5 * (xx / max(1, gw - 1))
        v_grid_b = 1.0 - (yy / max(1, gh - 1))
    else:
        atlas_rgb = rgb_clean
        u_grid_f = (x0 + (xx / max(1, gw - 1)) * cw) / w_img
        v_grid_f = 1.0 - (y0 + (yy / max(1, gh - 1)) * ch) / h_img
        u_grid_b = u_grid_f
        v_grid_b = v_grid_f

    vf_idx = np.full((gh, gw), -1, dtype=np.int32)
    vb_idx = np.full((gh, gw), -1, dtype=np.int32)
    verts, uvs, vcols = [], [], []

    for r in range(gh):
        for c in range(gw):
            if not used[r, c]:
                continue
            uv_f = [
                float(np.clip(u_grid_f[r, c], 0.005, 0.495 if has_back_tex else 0.995)),
                float(np.clip(v_grid_f[r, c], 0.005, 0.995)),
            ]
            uv_b = [
                float(np.clip(u_grid_b[r, c], 0.505 if has_back_tex else 0.005, 0.995)),
                float(np.clip(v_grid_b[r, c], 0.005, 0.995)),
            ]
            rgba_pt = [int(rgb_grid[r, c, 0]), int(rgb_grid[r, c, 1]), int(rgb_grid[r, c, 2]), 255]

            fi = len(verts)
            verts.append([float(x_pos[r, c]), float(y_front[r, c]), float(z_pos[r, c])])
            uvs.append(uv_f)
            vcols.append(rgba_pt)
            vf_idx[r, c] = fi

            bi = len(verts)
            verts.append([float(x_pos[r, c]), float(y_back[r, c]), float(z_pos[r, c])])
            uvs.append(uv_b)
            vcols.append(rgba_pt)
            vb_idx[r, c] = bi

    faces, front_faces = [], []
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

    ff_arr = np.asarray(front_faces, dtype=np.int32)
    directed_edges = np.vstack([ff_arr[:, [0, 1]], ff_arr[:, [1, 2]], ff_arr[:, [2, 0]]])
    edge_set = set(map(tuple, directed_edges.tolist()))
    for u, v in directed_edges.tolist():
        if (v, u) not in edge_set:
            faces.append([u, v + 1, v])
            faces.append([u, u + 1, v + 1])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        process=False,
    )
    if style != "cad":
        trimesh.smoothing.filter_taubin(mesh, lamb=0.38, nu=-0.39, iterations=2)
    else:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.22, nu=-0.23, iterations=1)

    is_metallic = style in ("cad", "ring") or "Ring" in det_label or "Jewelry" in det_label or "Gear" in det_label
    _apply_pbr_textures(
        mesh,
        np.asarray(uvs, dtype=np.float32),
        atlas_rgb,
        roughness=0.22 if is_metallic else 0.36,
        metallic=0.58 if is_metallic else 0.10,
        normal_strength=3.0 if is_metallic else 2.6,
    )
    mesh.metadata["vertex_colors"] = np.asarray(vcols, dtype=np.uint8)
    return mesh


def reconstruct_clean_3d(
    clean_img: Image.Image,
    input_mode: str = "photo",
    shape_profile: str = "auto",
    detection: Optional[Dict[str, Any]] = None,
    depth_out_path: Optional[Path] = None,
    hires_img: Optional[Image.Image] = None,
    extra_views: Optional[Dict[str, Image.Image]] = None,
) -> Tuple[trimesh.Trimesh, str]:
    """Detection-guided 3D reconstruction using 1024px textures, multi-view hull envelopes, and neural depth."""
    tex_src = hires_img if hires_img is not None else clean_img
    arr = np.asarray(tex_src.convert("RGBA"))
    mask = _clean_mask_preserving_real_holes(arr[:, :, 3] > 32)
    mv_count = 1 + (len(extra_views) if extra_views else 0)
    mv_suffix = f" [{mv_count}-View Fusion]" if mv_count > 1 else ""

    profile = (shape_profile or "auto").lower().strip()
    if profile == "auto" and detection is not None:
        profile = str(detection.get("recommended_profile", "auto"))

    if profile == "ring":
        mesh = _build_volumetric_mesh(
            tex_src,
            mask,
            style="ring",
            detection=detection,
            grid_res=224,
            depth_out_path=depth_out_path,
            extra_views=extra_views,
        )
        det_lbl = (detection or {}).get("label", "Jewelry Ring")
        return mesh, f"Detection-Guided Hollow Jewelry Ring ({det_lbl}){mv_suffix}"

    if profile == "tubular":
        mesh = _build_tubular_oriented_mesh(
            tex_src,
            mask,
            segments=80,
            depth_out_path=depth_out_path,
        )
        det_lbl = (detection or {}).get("label", "Tubular Object")
        return mesh, f"Detection-Guided PCA 360° Cylinder ({det_lbl}){mv_suffix}"

    if profile == "lathe" and not (extra_views and extra_views.get("top")):
        _, _, handle_hole = _detect_vessel_and_handle(mask)
        det_scaled = dict(detection) if detection else None
        if det_scaled is not None and tex_src.size[0] != clean_img.size[0]:
            ratio = tex_src.size[0] / max(1, clean_img.size[0])
            det_scaled["rim_equator_y"] = int(round(det_scaled.get("rim_equator_y", 0) * ratio))
            det_scaled["front_rim_y"] = int(round(det_scaled.get("front_rim_y", 0) * ratio))
        mesh = _build_lathe_vessel_mesh(
            tex_src,
            mask,
            handle_hole,
            detection=det_scaled,
            segments=80,
            depth_out_path=depth_out_path,
        )
        det_lbl = (detection or {}).get("label", "Vessel")
        label = f"Detection-Guided 360° Lathe ({det_lbl}){mv_suffix}"
        return mesh, label

    if profile == "cad":
        mesh = _build_volumetric_mesh(
            tex_src,
            mask,
            style="cad",
            detection=detection,
            grid_res=216,
            depth_out_path=depth_out_path,
            extra_views=extra_views,
        )
        return mesh, f"Detection-Guided CAD Bevel Engine{mv_suffix}"

    if profile == "auto" and not extra_views:
        is_vessel, _, handle_hole = _detect_vessel_and_handle(mask)
        if is_vessel:
            mesh = _build_lathe_vessel_mesh(
                tex_src, mask, handle_hole, detection=detection, segments=80, depth_out_path=depth_out_path
            )
            return mesh, "360° Hollow Lathe Engine"

    mesh = _build_volumetric_mesh(
        tex_src,
        mask,
        style="organic",
        detection=detection,
        grid_res=216,
        depth_out_path=depth_out_path,
        extra_views=extra_views,
    )
    det_lbl = (detection or {}).get("label", "Object")
    return mesh, f"Detection-Guided {'Multi-View Hull ' if mv_count > 1 else 'Poisson 3D '}({det_lbl})"
