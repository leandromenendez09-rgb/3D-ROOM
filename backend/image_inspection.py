"""Análisis de imágenes planas y panoramas parciales en coordenadas de imagen."""
from __future__ import annotations

import base64
import time
from typing import Any

import cv2
import numpy as np

from backend import vision_ai as vision

FURNITURE_LABELS = {
    "bed": "Cama", "cabinet": "Gabinete", "table": "Mesa", "plant": "Planta",
    "curtain": "Cortina", "chair": "Silla", "sofa": "Sofá", "shelf": "Estante",
    "armchair": "Sillón", "desk": "Escritorio", "wardrobe": "Armario",
    "bookcase": "Librero", "coffee table": "Mesa de centro", "computer": "Computadora",
    "swivel chair": "Silla", "monitor": "Monitor",
}


def tile_ranges(width: int, height: int, size: int = 640, overlap: int = 160):
    """Ventanas solapadas que cubren también los bordes de la imagen."""
    def starts(length):
        if length <= size:
            return [0]
        return sorted(set(range(0, length - size + 1, size - overlap)) | {length - size})
    for y in starts(height):
        for x in starts(width):
            yield x, y, min(x + size, width), min(y + size, height)


def segment_image(image):
    processor, model = vision._load_segformer()
    if model is None:
        return None, None
    import torch
    height, width = image.shape[:2]
    labels = np.zeros((height, width), np.uint8)
    best = np.full((height, width), -1, np.float32)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for x1, y1, x2, y2 in tile_ranges(width, height):
            crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            inputs = processor(images=crop, return_tensors="pt").to(device)
            logits = model(**inputs).logits
            logits = torch.nn.functional.interpolate(
                logits, size=(y2-y1, x2-x1), mode="bilinear", align_corners=False
            )
            score, label = logits.softmax(dim=1).max(dim=1)
            score = score[0].cpu().numpy()
            label = label[0].cpu().numpy().astype(np.uint8)
            # Atenuar los bordes interiores para favorecer el centro de cada vista.
            yy, xx = np.indices(score.shape)
            edge = np.minimum.reduce([xx + 1, yy + 1, x2-x1-xx, y2-y1-yy])
            weighted = score * (0.65 + 0.35 * np.minimum(edge / 64, 1))
            take = weighted > best[y1:y2, x1:x2]
            labels[y1:y2, x1:x2][take] = label[take]
            best[y1:y2, x1:x2][take] = weighted[take]
    names = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    sets = vision._label_sets(names)
    sets["object_labels"] = {k: FURNITURE_LABELS[v] for k, v in names.items() if v in FURNITURE_LABELS}
    return labels, sets


def semantic_objects(labels, sets, existing):
    """Complementa YOLO con categorías arquitectónicas de ADE20K."""
    height, width = labels.shape
    found = list(existing)
    for class_id, title in sets.get("object_labels", {}).items():
        mask = (labels == class_id).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour) / (width * height)
            if not .0015 <= area <= .65:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            bounds = (x/width, y/height, (x+w)/width, (y+h)/height)
            duplicate = False
            for item in found:
                a = tuple(item[k] for k in ("u1", "v1", "u2", "v2"))
                inter = max(0, min(a[2], bounds[2])-max(a[0], bounds[0])) * max(0, min(a[3], bounds[3])-max(a[1], bounds[1]))
                smaller = min((a[2]-a[0])*(a[3]-a[1]), (bounds[2]-bounds[0])*(bounds[3]-bounds[1]))
                if vision._iou_uv(a, bounds) > .35 or (smaller > 0 and inter/smaller > .65 and item["label"] == title):
                    duplicate = True
                    break
            if not duplicate:
                found.append({"type": "furniture", "label": title, "source": "segformer_b2",
                              **dict(zip(("u1", "v1", "u2", "v2"), bounds))})
    return found


def consolidate_objects(objects):
    """Eliminar propuestas repetidas de la misma categoría antes de distribuirlas."""
    def family(label):
        label = label.lower()
        if label in {"armario", "gabinete", "librero", "estante"}:
            return "storage"
        return label
    kept = []
    for obj in sorted(objects, key=lambda o: o.get("confidence", .45), reverse=True):
        a = tuple(obj[k] for k in ("u1", "v1", "u2", "v2"))
        duplicate = False
        for other in kept:
            if family(obj["label"]) != family(other["label"]):
                continue
            b = tuple(other[k] for k in ("u1", "v1", "u2", "v2"))
            intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
            same_storage = family(obj["label"]) == "storage"
            if vision._iou_uv(a, b) > (.16 if same_storage else .25) or (smaller > 0 and intersection/smaller > .58):
                duplicate = True
                break
        if not duplicate:
            kept.append(obj)
    return kept


def detect_tiled_objects(image, threshold):
    model = vision._load_yolo()
    if model is None:
        return [], False
    height, width = image.shape[:2]
    found = []
    for x1, y1, x2, y2 in tile_ranges(width, height):
        results = model.predict(image[y1:y2, x1:x2], conf=threshold, verbose=False)
        for result in results:
            for box in result.boxes:
                name = result.names.get(int(box.cls[0].item()), "")
                if name not in vision.COCO_ES:
                    continue
                label, _ = vision.COCO_ES[name]
                a, b, c, d = box.xyxy[0].tolist()
                found.append({
                    "type": "furniture", "label": label, "raw_class": name,
                    "confidence": round(float(box.conf[0].item()), 3), "source": "yolo11s_tiles",
                    "u1": max(0, (x1+a)/width), "v1": max(0, (y1+b)/height),
                    "u2": min(1, (x1+c)/width), "v2": min(1, (y1+d)/height),
                })
    kept = []
    def bounds(item):
        return tuple(item[k] for k in ("u1", "v1", "u2", "v2"))
    for item in sorted(found, key=lambda d: d["confidence"], reverse=True):
        if all(item["raw_class"] != k["raw_class"] or
               vision._iou_uv(bounds(item), bounds(k)) < 0.35 for k in kept):
            kept.append(item)
    return kept, True


def semantic_overlay(labels, sets):
    """Mapa PNG transparente de superficies y elementos arquitectónicos."""
    rgba = np.zeros((*labels.shape, 4), np.uint8)
    colors = {"wall": (65, 151, 143, 85), "floor": (205, 151, 78, 90),
              "ceiling": (129, 119, 190, 75), "door": (239, 153, 55, 110),
              "window": (48, 154, 218, 110), "light": (240, 194, 65, 115)}
    for category, color in colors.items():
        rgba[np.isin(labels, list(sets[category]))] = color
    scale = min(1, 1200 / labels.shape[1])
    if scale < 1:
        rgba = cv2.resize(rgba, (round(labels.shape[1]*scale), round(labels.shape[0]*scale)),
                          interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii") if ok else None


def estimate_room(labels, sets, width, height, camera_height=1.5):
    """Modelo rectangular aproximado para una vista frontal con cámara nivelada."""
    # Supuesto de cámara rectilínea con campo vertical de 70 grados.
    focal = height / (2 * np.tan(np.deg2rad(70 / 2)))
    horizontal_fov = float(np.rad2deg(2 * np.arctan(width / (2 * focal))))
    distances = []
    if labels is not None and sets:
        wall = np.isin(labels, list(sets["wall"] | sets["door"]))
        floor = np.isin(labels, list(sets["floor"]))
        ceiling = np.isin(labels, list(sets["ceiling"]))
        for x in range(0, width, max(1, width // 100)):
            ys = np.where(floor[:, x] & (np.arange(height) > height * .52))[0]
            for y in ys:
                if y >= 4 and wall[y-4:y, x].any():
                    d = camera_height * focal / max(1, y - height / 2)
                    if .8 <= d <= 12:
                        distances.append(d)
                    break
        if len(distances) < 8:
            for x in range(0, width, max(1, width // 100)):
                ys = np.where(ceiling[:, x] & (np.arange(height) < height * .48))[0]
                if len(ys):
                    d = (2.7-camera_height) * focal / max(1, height / 2 - ys[-1])
                    if .8 <= d <= 12:
                        distances.append(d)
    front = float(np.clip(np.median(distances), 1.5, 8)) if distances else 3.0
    room_width = float(np.clip(front * 1.6, 2.4, 10))
    width_method = "assumed"
    if labels is not None and sets:
        # Buscar cambios de pendiente en el encuentro techo-pared.
        xs, ys = [], []
        for x in range(0, width, max(1, width // 70)):
            candidates = np.where(ceiling[:, x] & (np.arange(height) < height * .48))[0]
            if len(candidates):
                y = int(candidates[-1])
                if y+5 < height and wall[y+1:y+6, x].any():
                    xs.append(x)
                    ys.append(y)
        if len(xs) >= 24:
            xs, ys = np.asarray(xs, float), np.asarray(ys, float)
            def error(x, y):
                fit = np.polyfit(x, y, 1)
                return float(np.square(np.clip(y-np.polyval(fit, x), -height*.05, height*.05)).sum())
            baseline = error(xs, ys)
            best = None
            for i in range(5, len(xs)-12, 2):
                for j in range(i+8, len(xs)-4, 2):
                    if not xs[i] < width*.5 < xs[j]:
                        continue
                    loss = error(xs[:i], ys[:i]) + error(xs[i:j], ys[i:j]) + error(xs[j:], ys[j:])
                    if best is None or loss < best[0]:
                        best = (loss, xs[i], xs[j])
            if best and baseline > 0 and best[0] < baseline*.65:
                candidate = (best[2]-best[1]) * front / focal
                if 2.0 <= candidate <= 10 and .65*front <= candidate <= 2.8*front:
                    room_width = float(candidate)
                    width_method = "ceiling_breaks"
    back = float(np.clip(front * .55, 1.2, 4.5))
    return {"widthM": round(room_width, 3), "frontM": round(front, 3),
            "backM": round(back, 3), "heightM": 2.7,
            "horizontalFovDeg": round(horizontal_fov, 3), "widthMethod": width_method,
            "method": "floor_ceiling" if distances else "assumed"}


def inspect_image(image, detect_openings=True, detect_objects=True,
                  detect_defects=True, conf_thr=0.30, cam_height=1.5):
    start = time.time()
    height, width = image.shape[:2]
    notes, models = [], []
    labels = sets = None
    if detect_openings or detect_defects or detect_objects:
        try:
            labels, sets = segment_image(image)
        except Exception as exc:
            notes.append(f"Error de segmentación: {str(exc)[:160]}")
        if labels is not None:
            models.append("SegFormer-B2 ADE20K")
        elif vision._SEG_ERROR:
            notes.append(f"SegFormer no disponible: {vision._SEG_ERROR[:120]}")
    openings, lights, objects, defects = [], [], [], []
    if detect_openings and labels is not None:
        for category, title, minimum in (("door", "Puerta", .0015), ("window", "Ventana", .0015)):
            openings.extend(vision._boxes_from_mask(labels, sets[category], category, title, minimum, .65))
        lights = vision._boxes_from_mask(labels, sets["light"], "light", "Luminaria", .00025, .25)
    if detect_objects:
        try:
            objects, used = detect_tiled_objects(image, conf_thr)
            if used:
                models.append("YOLO11s")
            elif vision._YOLO_ERROR:
                notes.append(f"YOLO no disponible: {vision._YOLO_ERROR[:120]}")
        except Exception as exc:
            notes.append(f"Error de objetos: {str(exc)[:160]}")
        if labels is not None:
            objects = semantic_objects(labels, sets, objects)
        objects = consolidate_objects(objects)
    # Sin máscara de pared no se generan supuestas patologías.
    if detect_defects and labels is not None:
        defects = vision._detect_wall_defects(image, labels, sets["wall"])
    room = estimate_room(labels, sets, width, height, cam_height)
    notes.append("Planta rectangular estimada con cámara nivelada y campo vertical supuesto de 70°. "
                 "El ancho, la altura y la zona detrás de la cámara son supuestos. Verifica las medidas.")
    if detect_defects:
        notes.append("Las manchas son indicios de color y requieren revisión presencial.")
    return {
        "image_size": {"width": width, "height": height}, "device": vision.get_device_info(),
        "projection": "image", "models_used": models, "elapsed_s": round(time.time()-start, 2),
        "layout_method": "rectangular_estimate", "room_estimate": room, "floor_points": [], "ceil_point": None,
        "openings": openings, "lights": lights, "objects": objects, "defects": defects,
        "notes": notes, "overlay": semantic_overlay(labels, sets) if labels is not None else None,
    }
