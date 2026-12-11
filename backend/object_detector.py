"""Hybrid Neural + Geometric Object Detection (YOLOS-Tiny + MobileNetV2 + Silhouette Geometry)."""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


OBJECT_SPECS: Dict[str, Dict[str, Any]] = {
    "Coffee Mug / Cup": {"profile": "lathe", "default_height_mm": 100.0},
    "Bottle / Flask": {"profile": "lathe", "default_height_mm": 210.0},
    "Vase / Planter": {"profile": "lathe", "default_height_mm": 165.0},
    "Table Lamp / Fixture": {"profile": "lathe", "default_height_mm": 220.0},
    "Bowl / Vessel": {"profile": "lathe", "default_height_mm": 85.0},
    "Mechanical Gear / Ring": {"profile": "cad", "default_height_mm": 90.0},
    "Jewelry / Ring": {"profile": "ring", "default_height_mm": 35.0},
    "CAD Bracket / Emblem": {"profile": "cad", "default_height_mm": 80.0},
    "Sneaker / Footwear": {"profile": "organic", "default_height_mm": 115.0},
    "Toy / Figurine": {"profile": "organic", "default_height_mm": 135.0},
    "Handheld Gadget": {"profile": "cad", "default_height_mm": 145.0},
    "Furniture / Chair": {"profile": "organic", "default_height_mm": 180.0},
    "Tubular / Elongated Object": {"profile": "tubular", "default_height_mm": 145.0},
    "3D Physical Object": {"profile": "organic", "default_height_mm": 110.0},
}

# Singleton lazy/background cache for local HuggingFace neural models
_MODEL_LOCK = threading.Lock()
_NEURAL_READY = False
_NEURAL_LOADING = False
_YOLOS_PROC = None
_YOLOS_MODEL = None
_MNET_PROC = None
_MNET_MODEL = None
_DEPTH_PROC = None
_DEPTH_MODEL = None
_TORCH = None


def warmup_neural_models() -> bool:
    """Load cached YOLOS-Tiny, MobileNetV2 & Depth-Anything-V2-Small into memory (offline)."""
    global _NEURAL_READY, _NEURAL_LOADING, _YOLOS_PROC, _YOLOS_MODEL, _MNET_PROC, _MNET_MODEL, _DEPTH_PROC, _DEPTH_MODEL, _TORCH
    if _NEURAL_READY:
        return True
    with _MODEL_LOCK:
        if _NEURAL_READY:
            return True
        _NEURAL_LOADING = True
        try:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            import torch
            from transformers import (
                AutoImageProcessor,
                AutoModelForDepthEstimation,
                AutoModelForImageClassification,
                AutoModelForObjectDetection,
            )

            _TORCH = torch
            _YOLOS_PROC = AutoImageProcessor.from_pretrained("hustvl/yolos-tiny", local_files_only=True)
            _YOLOS_MODEL = AutoModelForObjectDetection.from_pretrained(
                "hustvl/yolos-tiny", local_files_only=True
            ).eval()
            _MNET_PROC = AutoImageProcessor.from_pretrained(
                "google/mobilenet_v2_1.0_224", local_files_only=True
            )
            _MNET_MODEL = AutoModelForImageClassification.from_pretrained(
                "google/mobilenet_v2_1.0_224", local_files_only=True
            ).eval()
            try:
                _DEPTH_PROC = AutoImageProcessor.from_pretrained(
                    "depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True
                )
                _DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(
                    "depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True
                ).eval()
            except Exception:
                _DEPTH_PROC = None
                _DEPTH_MODEL = None
            _NEURAL_READY = True
            return True
        except Exception:
            return False
        finally:
            _NEURAL_LOADING = False


def predict_neural_depth(rgb_img: Image.Image) -> Optional[np.ndarray]:
    """Run Depth-Anything-V2-Small monocular depth estimation, returning normalized [0, 1] float32 (H, W)."""
    if not _NEURAL_READY or _DEPTH_MODEL is None or _DEPTH_PROC is None:
        return None
    torch = _TORCH
    w, h = rgb_img.size
    with torch.no_grad():
        inputs = _DEPTH_PROC(images=rgb_img, return_tensors="pt")
        out = _DEPTH_MODEL(**inputs)
        pred = out.predicted_depth
        interp = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze()
        arr = interp.cpu().numpy().astype(np.float32)
    return arr


def start_background_warmup() -> None:
    """Start non-blocking background thread to warm up neural vision models at API startup."""
    if _NEURAL_READY or _NEURAL_LOADING:
        return
    t = threading.Thread(target=warmup_neural_models, daemon=True)
    t.start()


def _map_neural_label_to_3d_spec(raw_label: str) -> Tuple[str, str, float]:
    """Map any ImageNet / COCO label to (display_category, recommended_3d_profile, default_height_mm)."""
    l = raw_label.lower()
    if any(k in l for k in ["ballpoint", "fountain pen", "quill", "pencil", "marker", "paintbrush", "toothbrush", "screwdriver", "flashlight", "torch", "microphone", "lipstick", "syringe", "candle", "baton", "wand", "whistle"]):
        return "Tubular / Elongated Object", "tubular", 145.0
    if any(k in l for k in ["bowl", "mortar", "basin", "soup", "mixing"]):
        return "Bowl / Vessel", "lathe", 85.0
    if any(k in l for k in ["mug", "cup", "coffee", "espresso", "goblet", "teapot", "pitcher"]):
        return "Coffee Mug / Cup", "lathe", 100.0
    if any(k in l for k in ["bottle", "flask", "jug", "carafe", "thermos", "wine", "beer", "pop bottle", "water bottle"]):
        return "Bottle / Flask", "lathe", 210.0
    if any(k in l for k in ["vase", "pot", "planter", "urn", "flowerpot"]):
        return "Vase / Planter", "lathe", 165.0
    if any(k in l for k in ["lamp", "lantern", "lampshade", "spotlight", "candle"]):
        return "Table Lamp / Fixture", "lathe", 220.0
    if any(k in l for k in ["shoe", "sneaker", "running shoe", "boot", "sandal", "loafer", "clog"]):
        return "Sneaker / Footwear", "organic", 115.0
    if any(k in l for k in ["phone", "cellular", "ipod", "remote", "mouse", "laptop", "keyboard", "monitor", "camera", "watch", "clock"]):
        return "Handheld Gadget", "cad", 140.0
    if any(k in l for k in ["ring", "bracelet", "necklace", "earring", "jewel", "crown", "tiara", "brooch"]):
        return "Jewelry / Ring", "ring", 35.0
    if any(k in l for k in ["gear", "cog", "wheel", "disk", "padlock", "wrench", "screw", "bolt"]):
        return "Mechanical Gear / Ring", "cad", 90.0
    if any(k in l for k in ["chair", "stool", "couch", "bench", "table", "desk"]):
        return "Furniture / Chair", "organic", 180.0
    if any(k in l for k in ["bear", "teddy", "toy", "dog", "cat", "bird", "duck", "figurine", "statue", "robot", "car", "truck", "airplane", "bicycle", "guitar", "backpack", "headphone", "headset"]):
        return "Toy / Figurine", "organic", 135.0
    return "3D Physical Object", "organic", 110.0


def _run_neural_vision(rgb_img: Image.Image) -> Dict[str, Any]:
    """Run YOLOS-Tiny detection + MobileNetV2 top-5 classification."""
    if not _NEURAL_READY:
        return {}
    torch = _TORCH
    w_img, h_img = rgb_img.size
    yolos_boxes: List[Dict[str, Any]] = []
    mnet_top: List[Dict[str, Any]] = []

    with torch.no_grad():
        inp1 = _YOLOS_PROC(images=rgb_img, return_tensors="pt")
        out1 = _YOLOS_MODEL(**inp1)
        res1 = _YOLOS_PROC.post_process_object_detection(
            out1, threshold=0.35, target_sizes=torch.tensor([[h_img, w_img]])
        )[0]
        for s, l, b in zip(res1["scores"], res1["labels"], res1["boxes"]):
            yolos_boxes.append(
                {
                    "label": _YOLOS_MODEL.config.id2label[int(l)].title(),
                    "confidence": round(float(s), 3),
                    "bbox": [max(0, int(round(float(x)))) for x in b],
                }
            )
        yolos_boxes.sort(key=lambda x: x["confidence"], reverse=True)

        inp2 = _MNET_PROC(images=rgb_img, return_tensors="pt")
        probs = torch.softmax(_MNET_MODEL(**inp2).logits[0], dim=-1)
        top5 = torch.topk(probs, 5)
        for v, idx in zip(top5.values, top5.indices):
            raw_lbl = _MNET_MODEL.config.id2label[int(idx)].split(",")[0].strip().title()
            mnet_top.append({"label": raw_lbl, "confidence": round(float(v), 3)})

    return {"yolos": yolos_boxes, "mobilenet": mnet_top}


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(x, 0, 255)) for x in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def _extract_palette(rgb: np.ndarray, mask: np.ndarray, k: int = 4) -> List[str]:
    fg = rgb[mask]
    if len(fg) == 0:
        return ["#C85A32", "#4A7C59"]
    step = max(1, len(fg) // 1000)
    pts = fg[::step].astype(np.float32)

    rng = np.random.default_rng(7)
    idx = rng.choice(len(pts), size=min(k, len(pts)), replace=False)
    centers = pts[idx].copy()
    labels = np.zeros(len(pts), dtype=np.int32)
    for _ in range(7):
        dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(len(centers)):
            members = pts[labels == ci]
            if len(members) > 0:
                centers[ci] = members.mean(axis=0)

    counts = np.bincount(labels, minlength=len(centers))
    order = np.argsort(-counts)
    return [_rgb_to_hex(centers[i]) for i in order]


def _draw_detection_overlay(
    rgb: np.ndarray,
    bbox: List[int],
    label: str,
    confidence: float,
    centroid: Tuple[int, int],
    out_path: Path,
    extra_boxes: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Save annotated object detection preview with corner brackets, confidence badge, and centroid."""
    img = Image.fromarray(rgb).convert("RGBA")
    draw = ImageDraw.Draw(img)

    # Draw secondary neural boxes if multiple objects were spotted
    if extra_boxes:
        for eb in extra_boxes[1:4]:
            bx0, by0, bx1, by1 = eb["bbox"]
            draw.rectangle([bx0, by0, bx1, by1], outline=(74, 124, 89, 170), width=2)

    x0, y0, x1, y1 = bbox
    draw.rectangle([x0, y0, x1, y1], outline=(200, 90, 50, 175), width=2)

    corner = max(14, min(28, int((x1 - x0) * 0.16)))
    col = (200, 90, 50, 255)
    for (cx, cy, dx, dy) in [
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ]:
        draw.line([(cx, cy), (cx + dx * corner, cy)], fill=col, width=4)
        draw.line([(cx, cy), (cx, cy + dy * corner)], fill=col, width=4)

    mx, my = centroid
    draw.line([(mx - 7, my), (mx + 7, my)], fill=(74, 124, 89, 230), width=2)
    draw.line([(mx, my - 7), (mx, my + 7)], fill=(74, 124, 89, 230), width=2)

    tag = f"{label} | {int(round(confidence * 100))}%"
    ty = max(6, y0 - 24)
    tx = max(6, x0)
    pill_w = min(img.width - tx - 6, max(128, len(tag) * 7 + 18))
    draw.rounded_rectangle([tx, ty, tx + pill_w, ty + 20], radius=6, fill=(30, 29, 27, 230))
    draw.text((tx + 8, ty + 4), tag, fill=(247, 245, 240, 255))

    img.convert("RGB").save(out_path, format="PNG")


def detect_object(
    clean_img: Image.Image,
    filename_hint: str = "",
    input_mode: str = "photo",
    raw_preview_img: Optional[Image.Image] = None,
    detected_out_path: Optional[Path] = None,
    ensure_neural: bool = True,
) -> Dict[str, Any]:
    """Run hybrid YOLOS-Tiny + MobileNetV2 + Geometric object detection and 3D profile routing."""
    if ensure_neural and input_mode != "sketch" and not _NEURAL_READY and not _NEURAL_LOADING:
        warmup_neural_models()

    arr = np.asarray(clean_img.convert("RGBA"))
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    mask = alpha > 32
    h_img, w_img = mask.shape

    ys, xs = np.where(mask)
    if len(ys) < 10:
        bbox = [40, 40, w_img - 40, h_img - 40]
        centroid = (w_img // 2, h_img // 2)
        crop_mask = mask
    else:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        bbox = [x0, y0, x1, y1]
        centroid = (int(xs.mean()), int(ys.mean()))
        crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1]

    bh, bw = max(1, crop_mask.shape[0]), max(1, crop_mask.shape[1])
    aspect = float(bw) / float(bh)
    fill_ratio = float(np.mean(crop_mask))
    symmetry = float(np.mean(crop_mask == np.fliplr(crop_mask)))

    top_w = float(np.mean(np.any(crop_mask[: max(1, bh // 5), :], axis=0)))
    bot_w = float(np.mean(np.any(crop_mask[-max(1, bh // 5) :, :], axis=0)))

    inv = ~crop_mask
    hl, nh = ndimage.label(inv)
    border = set(np.unique(hl[0, :])) | set(np.unique(hl[-1, :])) | set(np.unique(hl[:, 0])) | set(np.unique(hl[:, -1]))
    interior_holes = []
    for hid in range(1, nh + 1):
        if hid in border:
            continue
        hys, hxs = np.where(hl == hid)
        if len(hys) >= 25:
            interior_holes.append((float(hxs.mean()) / bw, float(hys.mean()) / bh, len(hys)))

    has_offcenter_hole = any(hcx > 0.60 or hcx < 0.40 for (hcx, _, _) in interior_holes)
    has_center_hole = any(0.38 <= hcx <= 0.62 and 0.35 <= hcy <= 0.65 for (hcx, hcy, _) in interior_holes)

    row_widths = np.array([int(np.sum(crop_mask[r])) for r in range(bh)], dtype=np.float32)
    top_half_max_row = int(np.argmax(row_widths[: max(2, int(bh * 0.52))]))
    widest_ratio_top = float(row_widths[top_half_max_row]) / max(1.0, float(row_widths[0]))
    gray_crop = (
        0.299 * rgb[y0 : y1 + 1, x0 : x1 + 1, 0]
        + 0.587 * rgb[y0 : y1 + 1, x0 : x1 + 1, 1]
        + 0.114 * rgb[y0 : y1 + 1, x0 : x1 + 1, 2]
    ) / 255.0 if len(ys) >= 10 else np.zeros((bh, bw))
    gy_crop = np.abs(ndimage.sobel(gray_crop, axis=0)) * crop_mask
    mid_band_y0 = max(2, top_half_max_row)
    mid_band_y1 = min(bh - 2, int(bh * 0.68))
    center_slice = gy_crop[mid_band_y0:mid_band_y1, int(bw * 0.28) : max(int(bw * 0.28) + 1, int(bw * 0.72))]
    rim_edge_strength = float(np.max(np.mean(center_slice, axis=1))) if center_slice.size > 0 else 0.0
    front_rim_rel = mid_band_y0 + (int(np.argmax(np.mean(center_slice, axis=1))) if center_slice.size > 0 else 0)
    has_open_top_ellipse = widest_ratio_top > 1.35 and rim_edge_strength > 0.08

    perim = float(np.sum(mask ^ ndimage.binary_erosion(mask)))
    area = max(1.0, float(np.sum(mask)))
    circularity = float(4.0 * math.pi * area / max(1.0, perim * perim))

    # 1. Geometric fallback classification
    detected_label = "3D Physical Object"
    category = "3D Physical Object"
    confidence = 0.82
    source = "Vision Geometry Classifier"
    candidates: List[Dict[str, Any]] = []
    yolos_boxes: List[Dict[str, Any]] = []

    if has_offcenter_hole and 0.65 <= aspect <= 1.45:
        category, confidence = "Coffee Mug / Cup", 0.89
    elif has_center_hole and 0.68 <= aspect <= 1.45:
        # Warm metallic/gold or asymmetric halo crown -> Jewelry / Ring; uniform symmetric toothed disc -> Gear
        is_warm_or_asymmetric = (symmetry < 0.84) or (np.mean(rgb[mask, 0]) > np.mean(rgb[mask, 2]) * 1.15 if np.any(mask) else False)
        if is_warm_or_asymmetric or fill_ratio < 0.56:
            category, confidence = "Jewelry / Ring", 0.90
        else:
            category, confidence = "Mechanical Gear / Ring", 0.88
    elif symmetry >= 0.84 and aspect < 0.62 and top_w < bot_w * 0.75:
        category, confidence = "Bottle / Flask", 0.88
    elif symmetry >= 0.83 and 0.50 <= aspect <= 1.05 and top_w >= 0.38:
        category, confidence = "Vase / Planter", 0.87
    elif symmetry >= 0.82 and aspect >= 1.12 and (top_w > bot_w * 1.10 or has_open_top_ellipse):
        category, confidence = "Bowl / Vessel", 0.88
    elif symmetry >= 0.82 and aspect < 0.90 and top_w > bot_w * 1.20:
        category, confidence = "Table Lamp / Fixture", 0.85
    elif aspect > 1.32 and symmetry < 0.80:
        category, confidence = "Sneaker / Footwear", 0.85
    elif input_mode == "sketch" and (has_center_hole or fill_ratio > 0.68):
        category, confidence = "CAD Bracket / Emblem", 0.85
    elif circularity > 0.62 and symmetry > 0.86:
        category, confidence = "Bowl / Vessel", 0.84
    else:
        category, confidence = ("Toy / Figurine" if aspect < 1.1 else "3D Physical Object"), 0.81
    detected_label = category

    # 2. Run local Neural Vision (YOLOS-Tiny + MobileNetV2) on composited studio view
    studio_clean = Image.new("RGBA", (w_img, h_img), (247, 245, 240, 255))
    studio_clean.alpha_composite(clean_img.convert("RGBA"))
    neural = _run_neural_vision(studio_clean.convert("RGB")) if input_mode != "sketch" else {}

    mnet_top = neural.get("mobilenet", [])
    yolos_boxes = neural.get("yolos", [])

    if mnet_top or yolos_boxes:
        best_mnet = mnet_top[0] if mnet_top else None
        best_yolos = yolos_boxes[0] if yolos_boxes else None

        # Only override strong structural hole geometry (rings, mug handles, gears) if neural label is consistent or very confident
        neural_min_thresh = 0.55 if (has_center_hole or has_offcenter_hole) else 0.35
        hole_compatible = ("ring", "bracelet", "necklace", "jewel", "donut", "doughnut", "gear", "wheel", "tire", "clock", "cup", "mug", "scissors", "padlock")
        if best_mnet and best_mnet["confidence"] >= neural_min_thresh and (not has_center_hole or any(k in best_mnet["label"].lower() for k in hole_compatible)):
            detected_label = best_mnet["label"]
            confidence = best_mnet["confidence"]
            category, _, _ = _map_neural_label_to_3d_spec(detected_label)
            source = "YOLOS-Tiny + MobileNetV2" if best_yolos else "MobileNetV2 Vision"
        elif best_yolos and best_yolos["confidence"] >= 0.50 and (not has_center_hole or any(k in best_yolos["label"].lower() for k in hole_compatible)):
            detected_label = best_yolos["label"]
            confidence = best_yolos["confidence"]
            category, _, _ = _map_neural_label_to_3d_spec(detected_label)
            source = "YOLOS-Tiny Detector"

        # If YOLOS found a tight bounding box covering significant object area, refine bbox
        if best_yolos:
            bx0, by0, bx1, by1 = best_yolos["bbox"]
            if (bx1 - bx0) > 30 and (by1 - by0) > 30:
                bbox = [
                    min(bbox[0], bx0) if abs(bbox[0] - bx0) < 28 else bbox[0],
                    min(bbox[1], by0) if abs(bbox[1] - by0) < 28 else bbox[1],
                    max(bbox[2], bx1) if abs(bbox[2] - bx1) < 28 else bbox[2],
                    max(bbox[3], by1) if abs(bbox[3] - by1) < 28 else bbox[3],
                ]
        candidates = mnet_top[:3]

    # Filename hint only used if neural confidence is low or sketch mode
    hint = (filename_hint or "").lower()
    if source == "Vision Geometry Classifier" and hint:
        hint_rules = [
            (["mug", "cup", "coffee"], "Coffee Mug / Cup"),
            (["bottle", "flask", "thermos"], "Bottle / Flask"),
            (["vase", "planter", "pot"], "Vase / Planter"),
            (["lamp", "lantern"], "Table Lamp / Fixture"),
            (["bowl", "dish"], "Bowl / Vessel"),
            (["gear", "cog", "ring"], "Mechanical Gear / Ring"),
            (["shoe", "sneaker", "boot"], "Sneaker / Footwear"),
        ]
        for keys, cat in hint_rules:
            if any(k in hint for k in keys):
                category = cat
                detected_label = cat
                confidence = max(confidence, 0.90)
                break

    spec = OBJECT_SPECS.get(category, {"profile": "organic", "default_height_mm": 110.0})
    palette = _extract_palette(rgb, mask, k=4)

    if detected_out_path is not None:
        _draw_detection_overlay(
            np.asarray(studio_clean.convert("RGB")),
            bbox=bbox,
            label=detected_label,
            confidence=confidence,
            centroid=centroid,
            out_path=detected_out_path,
            extra_boxes=yolos_boxes,
        )

    return {
        "label": detected_label,
        "category": category,
        "confidence": round(confidence, 3),
        "source": source,
        "candidates": candidates,
        "bounding_box": bbox,
        "centroid": list(centroid),
        "aspect_ratio": round(aspect, 3),
        "symmetry_score": round(symmetry, 3),
        "fill_ratio": round(fill_ratio, 3),
        "interior_holes": len(interior_holes),
        "has_open_top_ellipse": bool(has_open_top_ellipse),
        "rim_equator_y": int((bbox[1] if len(ys) >= 10 else 0) + top_half_max_row),
        "front_rim_y": int((bbox[1] if len(ys) >= 10 else 0) + front_rim_rel),
        "palette": palette,
        "recommended_profile": spec["profile"],
        "suggested_height_mm": spec["default_height_mm"],
    }
