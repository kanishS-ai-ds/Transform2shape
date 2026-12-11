"""Modular Hosted & Worker 3D Reconstruction Services (Tripo3D, Meshy, fal.ai Hunyuan3D-2 / TRELLIS, Colab Worker).

Strictly surfaces explicit HTTP/API errors with detailed stage logging:
- API provider called
- Task ID
- Polling status transitions
- Downloaded raw .glb byte size
Never swallows errors or returns silent procedural placeholders.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

logger = logging.getLogger("transform2shape.providers")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


def _img_bytes_to_data_uri(raw_bytes: bytes, ext: str = "png") -> str:
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime = "image/jpeg" if ext.lower() in ("jpg", "jpeg") else "image/png"
    return f"data:{mime};base64,{b64}"


def _timeout_sec() -> float:
    try:
        return max(30.0, float(os.getenv("RECONSTRUCT_API_TIMEOUT_SEC", "180")))
    except ValueError:
        return 180.0


def _extract_http_error(resp: httpx.Response) -> str:
    try:
        j = resp.json()
        if isinstance(j, dict):
            for k in ("message", "error", "detail", "msg"):
                if j.get(k):
                    return f"HTTP {resp.status_code}: {j[k]}"
        return f"HTTP {resp.status_code}: {resp.text[:400]}"
    except Exception:
        return f"HTTP {resp.status_code}: {resp.text[:400]}"


def reconstruct_via_tripo3d(
    image_paths: List[Path],
    raw_glb_path: Path,
) -> Tuple[Path, str, int]:
    """Call Tripo3D OpenAPI v2 for single-image or multi-view-to-3D GLB reconstruction."""
    api_key = os.getenv("TRIPO_API_KEY", "").strip()
    base = "https://api.tripo3d.ai/v2/openapi"
    headers = {"Authorization": f"Bearer {api_key}"}
    deadline = time.monotonic() + _timeout_sec()
    is_multi = len(image_paths) > 1
    provider_name = f"Tripo3D v2.5 {'Multi-View' if is_multi else 'Single-View'}"
    logger.info("Pipeline Stage 2 -> Calling provider: %s (%d input image(s))", provider_name, len(image_paths))

    with httpx.Client(timeout=60.0) as client:
        tokens: List[str] = []
        for idx, p in enumerate(image_paths[:4]):
            ext = p.suffix.lstrip(".").lower() or "png"
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
            with open(p, "rb") as fp:
                up = client.post(
                    f"{base}/upload",
                    headers=headers,
                    files={"file": (p.name, fp, mime)},
                )
            if up.status_code >= 400:
                raise RuntimeError(f"Tripo3D upload[{idx}] failed ({_extract_http_error(up)})")
            up_json = up.json()
            tok = (up_json.get("data") or {}).get("image_token")
            if not tok:
                raise RuntimeError(f"Tripo3D upload[{idx}] returned no image_token: {up_json}")
            tokens.append(tok)

        if is_multi:
            payload: Dict[str, Any] = {
                "type": "multiview_to_model",
                "model_version": "v2.5-20250123",
                "files": [{"type": "png", "file_token": t} for t in tokens[:4]],
            }
        else:
            payload = {
                "type": "image_to_model",
                "model_version": "v2.5-20250123",
                "file": {"type": "png", "file_token": tokens[0]},
            }

        create_resp = client.post(
            f"{base}/task",
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
        )
        if create_resp.status_code >= 400:
            raise RuntimeError(f"Tripo3D task creation failed ({_extract_http_error(create_resp)})")
        c_json = create_resp.json()
        task_id = (c_json.get("data") or {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"Tripo3D returned no task_id: {c_json}")
        logger.info("[%s] Created task_id=%s", provider_name, task_id)

        last_status = ""
        while time.monotonic() < deadline:
            poll = client.get(f"{base}/task/{task_id}", headers=headers)
            if poll.status_code >= 400:
                raise RuntimeError(f"Tripo3D poll failed for task {task_id} ({_extract_http_error(poll)})")
            data = poll.json().get("data") or {}
            status = str(data.get("status", "")).lower()
            if status != last_status:
                logger.info("[%s] task_id=%s status=%s progress=%s", provider_name, task_id, status, data.get("progress"))
                last_status = status

            if status == "success":
                out = data.get("output") or {}
                model_url = out.get("pbr_model") or out.get("model") or out.get("base_model")
                if not model_url:
                    raise RuntimeError(f"Tripo3D task {task_id} succeeded without model URL: {data}")
                dl = client.get(model_url, follow_redirects=True)
                if dl.status_code >= 400 or len(dl.content) < 128:
                    raise RuntimeError(f"Tripo3D GLB download failed (HTTP {dl.status_code}, {len(dl.content)} bytes)")
                raw_glb_path.write_bytes(dl.content)
                logger.info("[%s] Downloaded raw .glb: %d bytes -> %s", provider_name, len(dl.content), raw_glb_path.name)
                return raw_glb_path, f"Tripo3D v2.5 ({len(tokens)} view{'s' if len(tokens) > 1 else ''})", len(dl.content)

            if status in ("failed", "cancelled", "banned", "expired"):
                raise RuntimeError(f"Tripo3D task {task_id} ended with status='{status}': {data}")
            time.sleep(2.5)

        raise TimeoutError(f"Tripo3D task {task_id} timed out after {_timeout_sec():.0f}s")


def reconstruct_via_meshy(
    image_paths: List[Path],
    raw_glb_path: Path,
) -> Tuple[Path, str, int]:
    """Call Meshy AI OpenAPI v1 for single-image or multi-image-to-3D GLB reconstruction."""
    api_key = os.getenv("MESHY_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    deadline = time.monotonic() + _timeout_sec()
    is_multi = len(image_paths) > 1
    endpoint = (
        "https://api.meshy.ai/openapi/v1/multi-image-to-3d"
        if is_multi
        else "https://api.meshy.ai/openapi/v1/image-to-3d"
    )
    provider_name = f"Meshy AI ({len(image_paths)} angle{'s' if is_multi else ''})"
    logger.info("Pipeline Stage 2 -> Calling provider: %s (%s)", provider_name, endpoint)

    uris = [_img_bytes_to_data_uri(p.read_bytes(), p.suffix.lstrip(".")) for p in image_paths[:4]]
    body: Dict[str, Any] = (
        {"image_urls": uris, "enable_pbr": True, "should_remesh": True}
        if is_multi
        else {"image_url": uris[0], "enable_pbr": True, "should_remesh": True}
    )
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(endpoint, headers=headers, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"Meshy task creation failed ({_extract_http_error(resp)})")
        r_json = resp.json()
        task_id = r_json.get("result")
        if not task_id:
            raise RuntimeError(f"Meshy task creation returned no result task_id: {r_json}")
        logger.info("[%s] Created task_id=%s", provider_name, task_id)

        last_status = ""
        while time.monotonic() < deadline:
            poll = client.get(f"{endpoint}/{task_id}", headers={"Authorization": f"Bearer {api_key}"})
            if poll.status_code >= 400:
                raise RuntimeError(f"Meshy poll failed for task {task_id} ({_extract_http_error(poll)})")
            data = poll.json()
            status = str(data.get("status", "")).upper()
            if status != last_status:
                logger.info("[%s] task_id=%s status=%s progress=%s", provider_name, task_id, status, data.get("progress"))
                last_status = status

            if status == "SUCCEEDED":
                glb_url = (data.get("model_urls") or {}).get("glb")
                if not glb_url:
                    raise RuntimeError(f"Meshy task {task_id} succeeded without GLB URL: {data}")
                dl = client.get(glb_url, follow_redirects=True)
                if dl.status_code >= 400 or len(dl.content) < 128:
                    raise RuntimeError(f"Meshy GLB download failed (HTTP {dl.status_code}, {len(dl.content)} bytes)")
                raw_glb_path.write_bytes(dl.content)
                logger.info("[%s] Downloaded raw .glb: %d bytes -> %s", provider_name, len(dl.content), raw_glb_path.name)
                return raw_glb_path, provider_name, len(dl.content)

            if status in ("FAILED", "EXPIRED"):
                err_msg = (data.get("task_error") or {}).get("message") or str(data)
                raise RuntimeError(f"Meshy task {task_id} {status}: {err_msg}")
            time.sleep(3.0)

        raise TimeoutError(f"Meshy task {task_id} timed out after {_timeout_sec():.0f}s")


def reconstruct_via_fal(
    image_paths: List[Path],
    raw_glb_path: Path,
) -> Tuple[Path, str, int]:
    """Call fal.ai hosted TRELLIS / Hunyuan3D-2 endpoints for single or multi-view 3D generation."""
    fal_key = os.getenv("FAL_KEY", "").strip()
    is_multi = len(image_paths) > 1
    model_slug = (
        os.getenv("FAL_MULTIVIEW_MODEL", "fal-ai/trellis/multi").strip()
        if is_multi
        else os.getenv("FAL_SINGLE_MODEL", "fal-ai/trellis").strip()
    )
    headers = {"Authorization": f"Key {fal_key}", "Content-Type": "application/json"}
    deadline = time.monotonic() + _timeout_sec()
    provider_name = f"fal.ai ({model_slug})"
    logger.info("Pipeline Stage 2 -> Calling provider: %s (%d input image(s))", provider_name, len(image_paths))

    uris = [_img_bytes_to_data_uri(p.read_bytes(), p.suffix.lstrip(".")) for p in image_paths[:4]]
    if is_multi:
        if "hunyuan" in model_slug.lower():
            payload: Dict[str, Any] = {
                "front_image_url": uris[0],
                "left_image_url": uris[1] if len(uris) > 1 else uris[0],
                "back_image_url": uris[2] if len(uris) > 2 else uris[0],
            }
        else:
            payload = {"image_urls": uris}
    else:
        payload = (
            {"input_image_url": uris[0]}
            if "hunyuan" in model_slug.lower()
            else {"image_url": uris[0]}
        )

    with httpx.Client(timeout=60.0) as client:
        submit = client.post(f"https://queue.fal.run/{model_slug}", headers=headers, json=payload)
        if submit.status_code >= 400:
            raise RuntimeError(f"fal.ai submit failed ({_extract_http_error(submit)})")
        q = submit.json()
        task_id = q.get("request_id") or "queued"
        status_url = q.get("status_url")
        response_url = q.get("response_url")
        if not status_url or not response_url:
            raise RuntimeError(f"fal.ai queue response missing status/response URLs: {q}")
        logger.info("[%s] Created request_id=%s", provider_name, task_id)

        last_status = ""
        while time.monotonic() < deadline:
            st = client.get(status_url, headers={"Authorization": f"Key {fal_key}"})
            if st.status_code >= 400:
                raise RuntimeError(f"fal.ai status poll failed ({_extract_http_error(st)})")
            s_data = st.json()
            status = str(s_data.get("status", "")).upper()
            if status != last_status:
                logger.info("[%s] request_id=%s status=%s", provider_name, task_id, status)
                last_status = status

            if status == "COMPLETED":
                res = client.get(response_url, headers={"Authorization": f"Key {fal_key}"})
                if res.status_code >= 400:
                    raise RuntimeError(f"fal.ai result fetch failed ({_extract_http_error(res)})")
                out = res.json()
                glb_url = (
                    (out.get("model_mesh") or {}).get("url")
                    or (out.get("glb") or {}).get("url")
                    or (out.get("mesh") or {}).get("url")
                )
                if not glb_url:
                    raise RuntimeError(f"fal.ai response did not contain a GLB URL: {out}")
                dl = client.get(glb_url, follow_redirects=True)
                if dl.status_code >= 400 or len(dl.content) < 128:
                    raise RuntimeError(f"fal.ai GLB download failed (HTTP {dl.status_code}, {len(dl.content)} bytes)")
                raw_glb_path.write_bytes(dl.content)
                logger.info("[%s] Downloaded raw .glb: %d bytes -> %s", provider_name, len(dl.content), raw_glb_path.name)
                return raw_glb_path, provider_name, len(dl.content)

            if status in ("FAILED", "ERROR"):
                raise RuntimeError(f"fal.ai request {task_id} failed: {s_data}")
            time.sleep(2.5)

        raise TimeoutError(f"fal.ai request {task_id} timed out after {_timeout_sec():.0f}s")


def reconstruct_via_custom_worker(
    image_paths: List[Path],
    raw_glb_path: Path,
) -> Tuple[Path, str, int]:
    """Call a self-hosted Colab / GPU FastAPI worker (CUSTOM_3D_WORKER_URL / TRIPOSR_API_URL)."""
    worker_url = (
        os.getenv("CUSTOM_3D_WORKER_URL", "").strip()
        or os.getenv("TRIPOSR_API_URL", "").strip()
    ).rstrip("/")
    is_multi = len(image_paths) > 1
    logger.info("Pipeline Stage 2 -> Calling Custom GPU Worker: %s (%d input image(s))", worker_url, len(image_paths))

    is_loopback = ("127.0.0.1" in worker_url) or ("localhost" in worker_url)
    with httpx.Client(timeout=max(45.0, _timeout_sec()), trust_env=(not is_loopback)) as client:
        if is_multi:
            files = [("files", (p.name, p.read_bytes(), "image/png")) for p in image_paths[:4]]
            resp = client.post(f"{worker_url}/reconstruct-multiview", files=files)
            if resp.status_code < 400 and len(resp.content) > 128:
                raw_glb_path.write_bytes(resp.content)
                logger.info("[GPU Worker Multi-View] Downloaded raw .glb: %d bytes", len(resp.content))
                return raw_glb_path, f"GPU Worker Multi-View ({len(image_paths)} angles)", len(resp.content)

        with open(image_paths[0], "rb") as fp:
            resp = client.post(
                f"{worker_url}/reconstruct",
                files={"file": (image_paths[0].name, fp, "image/png")},
            )
        if resp.status_code >= 400 or len(resp.content) <= 128:
            raise RuntimeError(f"Custom GPU Worker failed ({_extract_http_error(resp)})")
        raw_glb_path.write_bytes(resp.content)
        logger.info("[GPU Worker] Downloaded raw .glb: %d bytes", len(resp.content))
        return raw_glb_path, "Custom GPU 3D Worker", len(resp.content)


def get_provider_status() -> Dict[str, Any]:
    """Reload `.env` and summarize configured external hosted APIs / GPU workers."""
    load_dotenv(BASE_DIR / ".env", override=True)
    return {
        "tripo_configured": bool(os.getenv("TRIPO_API_KEY", "").strip()),
        "meshy_configured": bool(os.getenv("MESHY_API_KEY", "").strip()),
        "fal_configured": bool(os.getenv("FAL_KEY", "").strip()),
        "worker_configured": bool(
            os.getenv("CUSTOM_3D_WORKER_URL", "").strip()
            or os.getenv("TRIPOSR_API_URL", "").strip()
        ),
        "default_provider": os.getenv("DEFAULT_3D_PROVIDER", "auto").strip().lower(),
    }


def run_external_3d_reconstruction(
    image_paths: List[Path],
    raw_glb_path: Path,
) -> Tuple[Path, str, int]:
    """Execute hosted/worker 3D reconstruction cleanly; raises explicit RuntimeError if unconfigured or failed."""
    status = get_provider_status()
    pref = status["default_provider"]

    configured: List[Tuple[str, Any]] = []
    if status["tripo_configured"]:
        configured.append(("tripo", lambda: reconstruct_via_tripo3d(image_paths, raw_glb_path)))
    if status["meshy_configured"]:
        configured.append(("meshy", lambda: reconstruct_via_meshy(image_paths, raw_glb_path)))
    if status["fal_configured"]:
        configured.append(("fal", lambda: reconstruct_via_fal(image_paths, raw_glb_path)))
    if status["worker_configured"]:
        configured.append(("worker", lambda: reconstruct_via_custom_worker(image_paths, raw_glb_path)))

    if not configured:
        raise RuntimeError(
            "No 3D AI API key or GPU worker configured. "
            "Set TRIPO_API_KEY, MESHY_API_KEY, FAL_KEY, or CUSTOM_3D_WORKER_URL in backend/.env "
            "(see backend/.env.example) and retry."
        )

    if pref in ("tripo", "meshy", "fal", "worker"):
        preferred = [item for item in configured if item[0] == pref]
        if not preferred:
            raise RuntimeError(
                f"DEFAULT_3D_PROVIDER='{pref}' is selected, but its API key/URL is missing in backend/.env."
            )
        configured = preferred + [item for item in configured if item[0] != pref]

    errors: List[str] = []
    for name, fn in configured:
        try:
            return fn()
        except Exception as exc:
            err_text = f"[{name}] {exc}"
            logger.error("3D API provider failed: %s", err_text)
            errors.append(err_text)

    raise RuntimeError(" | ".join(errors))
