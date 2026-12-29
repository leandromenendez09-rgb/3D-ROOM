"""
PanoPlan 3D — Servidor FastAPI local (100% gratis, sin API keys ni nube).
Ejecutar con: iniciar_ia.bat  (o: uvicorn backend.main:app --host 127.0.0.1 --port 8000)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal
from threading import Lock
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.exporters import build_blender_script, build_dxf_bytes
from backend.vision_ai import analyze_panorama, get_device_info
from backend.image_inspection import inspect_image
from backend.video_geometry import analyze_video_geometry

ROOT_DIR = Path(__file__).resolve().parent.parent
app = FastAPI(title="PanoPlan 3D — IA Local", version="2.0.0")
_inference_lock = Lock()
app.mount("/assets", StaticFiles(directory=ROOT_DIR / "assets"), name="assets")

# La API se sirve únicamente en loopback y acepta peticiones del mismo origen.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

@app.middleware("http")
async def same_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https"} or parsed.netloc != request.url.netloc:
            return Response(status_code=403, content="Origen no permitido.")
    return await call_next(request)


@app.on_event("startup")
def _warmup_device_info() -> None:
    # Precalienta la deteccion de GPU/CUDA para que /health responda en milisegundos
    get_device_info()


@app.get("/")
def serve_index() -> FileResponse:
    index_path = ROOT_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="No se encontró index.html")
    return FileResponse(str(index_path), media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "PanoPlan 3D IA Local",
        "device": get_device_info(),
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    detect_layout: bool = Form(True),
    detect_openings: bool = Form(True),
    detect_objects: bool = Form(True),
    detect_defects: bool = Form(True),
    use_depth: bool = Form(True),
    cam_height: float = Form(1.50),
    conf_thr: float = Form(0.30),
    projection: Literal["image", "360"] = Form("360"),
) -> Dict[str, Any]:
    if not 0.05 <= conf_thr <= 0.95 or not 0.5 <= cam_height <= 3.5:
        raise HTTPException(status_code=422, detail="Parámetros fuera de rango.")
    raw = await file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="La imagen supera 20 MB.")
    if not raw:
        raise HTTPException(status_code=400, detail="Imagen vacía.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")
    if min(img.shape[:2]) < 32:
        raise HTTPException(status_code=422, detail="La imagen debe medir al menos 32 píxeles por lado.")

    # Acotar ambos lados conserva la proporción y limita el uso de memoria.
    scale = min(1.0, 1600 / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * scale)),
                               max(1, round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)

    def process():
        # Una inferencia a la vez evita competir por la memoria de la GPU.
        with _inference_lock:
            if projection == "image":
                return inspect_image(img, detect_openings=detect_openings,
                                     detect_objects=detect_objects, detect_defects=detect_defects,
                                     conf_thr=conf_thr, cam_height=cam_height)
            return analyze_panorama(
                img, detect_layout=detect_layout, detect_openings=detect_openings,
                detect_objects=detect_objects, detect_defects=detect_defects,
                use_depth=use_depth, cam_height=cam_height, conf_thr=conf_thr,
            )
    return await run_in_threadpool(process)


@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...), cam_height: float = Form(1.5)) -> Dict[str, Any]:
    if not 0.5 <= cam_height <= 3.5:
        raise HTTPException(status_code=422, detail="Altura de cámara fuera de rango.")
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(status_code=400, detail="Formato de video no compatible.")
    path = None
    try:
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            path = Path(tmp.name)
            total = 0
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > 150 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="El video supera 150 MB.")
                tmp.write(chunk)
        if not total:
            raise HTTPException(status_code=400, detail="Video vacío.")

        def process_video():
            try:
                image, multi = analyze_video_geometry(path, cam_height)
            except (ValueError, cv2.error) as exc:
                raise ValueError(str(exc)) from exc
            with _inference_lock:
                analysis = inspect_image(image, cam_height=cam_height)
            room = analysis["room_estimate"]
            front = multi.get("frontM")
            if front and .65 <= front/room["frontM"] <= 1.5:
                # Combinar la estimación monocular y la multivista con límites conservadores.
                refined = .35*room["frontM"] + .65*front
                ratio = refined/room["frontM"]
                room["frontM"] = round(refined, 3)
                room["widthM"] = round(room["widthM"]*ratio, 3)
                room["backM"] = round(room["backM"]*ratio, 3)
                observed = multi.get("observedWidthM")
                if observed and .65 <= observed/room["widthM"] <= 1.3:
                    # La nube visible puede cubrir solo parte del ancho.
                    room["widthM"] = round(.7*room["widthM"] + .3*observed, 3)
                back = multi.get("backTravelM")
                if back and back < room["backM"]*1.5:
                    room["backM"] = round(max(room["backM"], back+.3), 3)
                room["method"] = "multiview"
            else:
                multi["method"] = "keyframe"
            preview = multi.pop("preview")
            analysis["video"] = multi
            analysis["notes"].append(
                "Video: escala multivista aproximada con cámara nivelada."
                if multi["method"] == "multiview" else
                "Video: movimiento o textura insuficientes para recuperar escala. Se usó un fotograma."
            )
            return {"preview": preview, "analysis": analysis}

        try:
            return await run_in_threadpool(process_video)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    finally:
        if path:
            path.unlink(missing_ok=True)
        await file.close()


@app.post("/export/dxf")
def export_dxf(model: Dict[str, Any]) -> Response:
    try:
        content = build_dxf_bytes(model)
        return Response(
            content=content,
            media_type="application/dxf",
            headers={"Content-Disposition": 'attachment; filename="panoplan-plano.dxf"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generando DXF: {exc}")


@app.post("/export/blender")
def export_blender(model: Dict[str, Any]) -> PlainTextResponse:
    script = build_blender_script(model)
    return PlainTextResponse(
        content=script,
        headers={"Content-Disposition": 'attachment; filename="panoplan_blender.py"'},
    )
