#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from upscale import REPO_ID, WEIGHTS_FILE, load_pipeline, upscale_image

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Kandinsky ImageSR 2.0 GGUF Demo")

_state_lock = threading.Lock()
_infer_lock = threading.Lock()
_pipe = None
_loading = False
_load_error: str | None = None
_load_seconds: float | None = None

# Keep recent PNG bytes in memory so 4K outputs load fast without base64 bloat.
_MAX_CACHE = 12
_image_cache: OrderedDict[str, bytes] = OrderedDict()


def _cache_put(data: bytes) -> str:
    img_id = uuid.uuid4().hex[:12]
    _image_cache[img_id] = data
    while len(_image_cache) > _MAX_CACHE:
        _image_cache.popitem(last=False)
    return img_id


def _ensure_loaded(device: str = "cuda"):
    global _pipe, _loading, _load_error, _load_seconds
    with _state_lock:
        if _pipe is not None:
            return _pipe
        if _loading:
            pass
        else:
            _loading = True
            _load_error = None
    # Load outside _state_lock so /api/status stays responsive.
    with _infer_lock:
        if _pipe is not None:
            return _pipe
        t0 = time.perf_counter()
        try:
            pipe = load_pipeline(device)
        except Exception as exc:
            with _state_lock:
                _loading = False
                _load_error = str(exc)
            raise
        with _state_lock:
            _pipe = pipe
            _loading = False
            _load_seconds = round(time.perf_counter() - t0, 2)
        return _pipe


def _preload_background(device: str = "cuda"):
    try:
        _ensure_loaded(device)
    except Exception:
        pass


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    gpu_name = None
    vram_free_mb = None
    vram_total_mb = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info()
        vram_free_mb = round(free_b / (1024 * 1024))
        vram_total_mb = round(total_b / (1024 * 1024))
    with _state_lock:
        return {
            "repo": REPO_ID,
            "weights": WEIGHTS_FILE,
            "loaded": _pipe is not None,
            "loading": _loading,
            "load_seconds": _load_seconds,
            "error": _load_error,
            "gpu": gpu_name,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
        }


@app.post("/api/upscale")
async def api_upscale(
    file: UploadFile = File(...),
    scale: int = Form(2),
    creativity: int = Form(4),
):
    if scale not in (1, 2, 4):
        raise HTTPException(status_code=400, detail="scale must be 1, 2, or 4")
    if not (0 <= creativity <= 8):
        raise HTTPException(status_code=400, detail="creativity must be 0..8")

    raw = await file.read()
    try:
        src = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}")

    try:
        pipe = _ensure_loaded("cuda")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"model load failed: {exc}")

    t0 = time.perf_counter()
    with _infer_lock:
        try:
            out = upscale_image(pipe, src, scale=scale, creativity=creativity)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}")
    elapsed = round(time.perf_counter() - t0, 2)

    before_buf = io.BytesIO()
    src.save(before_buf, format="PNG")
    before_id = _cache_put(before_buf.getvalue())

    after_buf = io.BytesIO()
    out.save(after_buf, format="PNG")
    after_id = _cache_put(after_buf.getvalue())

    return JSONResponse(
        {
            "before_url": f"/api/image/{before_id}",
            "after_url": f"/api/image/{after_id}",
            "before_width": src.width,
            "before_height": src.height,
            "after_width": out.width,
            "after_height": out.height,
            "scale": scale,
            "creativity": creativity,
            "elapsed_seconds": elapsed,
            "filename": Path(file.filename or "image.png").stem,
        }
    )


@app.get("/api/image/{img_id}")
def get_image(img_id: str):
    data = _image_cache.get(img_id)
    if data is None:
        raise HTTPException(status_code=404, detail="image not found")
    return Response(content=data, media_type="image/png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kandinsky ImageSR 2.0 Web Demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-preload", action="store_true")
    args = parser.parse_args()

    if not args.no_preload:
        threading.Thread(target=_preload_background, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
