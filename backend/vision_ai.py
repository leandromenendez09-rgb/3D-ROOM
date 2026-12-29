"""Análisis local de panoramas con segmentación, profundidad y detección."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

_YOLO_MODEL = None
_YOLO_ERROR: Optional[str] = None
_SEG_MODEL = None
_SEG_PROCESSOR = None
_SEG_ERROR: Optional[str] = None
_DEPTH_PIPE = None
_DEPTH_ERROR: Optional[str] = None
_DEVICE_INFO: Optional[Dict[str, Any]] = None


def get_device_info() -> Dict[str, Any]:
    global _DEVICE_INFO
    if _DEVICE_INFO is not None:
        return _DEVICE_INFO
    info = {
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": 0.0,
        "torch_installed": False,
        "ultralytics_installed": False,
        "transformers_installed": False,
    }
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        import ultralytics  # type: ignore  # noqa: F401

        info["ultralytics_installed"] = True
    except Exception:
        pass
    try:
        import transformers  # type: ignore  # noqa: F401

        info["transformers_installed"] = True
    except Exception:
        pass
    _DEVICE_INFO = info
    return info


def _load_segformer():
    global _SEG_MODEL, _SEG_PROCESSOR, _SEG_ERROR
    if _SEG_MODEL is not None and _SEG_PROCESSOR is not None:
        return _SEG_PROCESSOR, _SEG_MODEL
    if _SEG_ERROR is not None:
        return None, None
    try:
        import torch  # type: ignore
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation  # type: ignore

        # B2 es muchísimo más preciso que B0 para diferenciar puertas de madera vs muebles
        model_id = "nvidia/segformer-b2-finetuned-ade-512-512"
        # Preferir la caché local evita consultas de red en cada inicio.
        try:
            _SEG_PROCESSOR = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            _SEG_MODEL = AutoModelForSemanticSegmentation.from_pretrained(model_id, local_files_only=True)
        except OSError:
            _SEG_PROCESSOR = AutoImageProcessor.from_pretrained(model_id)
            _SEG_MODEL = AutoModelForSemanticSegmentation.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _SEG_MODEL.to(device).eval()
        return _SEG_PROCESSOR, _SEG_MODEL
    except Exception as exc:
        _SEG_ERROR = str(exc)
        return None, None


def _load_yolo(model_name: str = "yolo11s.pt"):
    global _YOLO_MODEL, _YOLO_ERROR
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    if _YOLO_ERROR is not None:
        return None
    try:
        from ultralytics import YOLO  # type: ignore

        _YOLO_MODEL = YOLO(model_name)
        return _YOLO_MODEL
    except Exception as exc:
        _YOLO_ERROR = str(exc)
        return None


def _load_depth_pipe():
    global _DEPTH_PIPE, _DEPTH_ERROR
    if _DEPTH_PIPE is not None:
        return _DEPTH_PIPE
    if _DEPTH_ERROR is not None:
        return None
    try:
        import torch  # type: ignore
        from transformers import pipeline  # type: ignore

        device_idx = 0 if torch.cuda.is_available() else -1
        _DEPTH_PIPE = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=device_idx,
        )
        return _DEPTH_PIPE
    except Exception as exc:
        _DEPTH_ERROR = str(exc)
        return None


# ============================================================
# 1. PROYECCIÓN CUBEMAP (Equirectangular 360° <-> vistas planas)
# ============================================================
def _equirect_to_perspective(
    eq_img: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    hfov_deg: float = 98.0,
    out_w: int = 512,
    out_h: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = eq_img.shape[:2]
    f = 0.5 * out_w / math.tan(math.radians(hfov_deg) * 0.5)

    xs = np.arange(out_w, dtype=np.float32) - (out_w * 0.5)
    ys = (out_h * 0.5) - np.arange(out_h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, f)

    norm = np.sqrt(xx * xx + yy * yy + zz * zz)
    rx, ry, rz = xx / norm, yy / norm, zz / norm

    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    ry1 = ry * cp - rz * sp
    rz1 = ry * sp + rz * cp
    rx1 = rx

    yw = math.radians(yaw_deg)
    cy, sy = math.cos(yw), math.sin(yw)
    dx = rx1 * cy + rz1 * sy
    dy = ry1
    dz = -(-rx1 * sy + rz1 * cy)

    theta = np.arctan2(dx, -dz)
    phi = np.arcsin(np.clip(dy, -0.99999, 0.99999))

    u = (theta / (2.0 * math.pi) + 0.5) % 1.0
    v = np.clip(0.5 - phi / math.pi, 0.0, 1.0)

    map_x = (u * (W - 1)).astype(np.float32)
    map_y = (v * (H - 1)).astype(np.float32)

    persp = cv2.remap(eq_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return persp, u, v


def _views_to_equirect_labels(
    eq_w: int,
    eq_h: int,
    views: List[Tuple[float, float, float, np.ndarray]],
) -> np.ndarray:
    """Funde vistas cubemap (yaw, pitch, hfov, label_map) al mapa equirectangular completo."""
    us = (np.arange(eq_w, dtype=np.float32) + 0.5) / eq_w
    vs = (np.arange(eq_h, dtype=np.float32) + 0.5) / eq_h
    uu, vv = np.meshgrid(us, vs)

    theta = (uu - 0.5) * (2.0 * math.pi)
    phi = (0.5 - vv) * math.pi
    dx = np.cos(phi) * np.sin(theta)
    dy = np.sin(phi)
    dz = -np.cos(phi) * np.cos(theta)

    out = np.full((eq_h, eq_w), 255, dtype=np.uint8)
    best_z = np.full((eq_h, eq_w), -1.0, dtype=np.float32)

    for yaw_deg, pitch_deg, hfov_deg, lbl in views:
        sh, sw = lbl.shape[:2]
        f = 0.5 * sw / math.tan(math.radians(hfov_deg) * 0.5)

        yw = math.radians(yaw_deg)
        cy, sy = math.cos(yw), math.sin(yw)
        # Inversa de yaw
        rx1 = dx * cy + dz * sy
        ry1 = dy
        rz1 = dx * sy - dz * cy

        # Inversa de pitch
        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        rx = rx1
        ry = ry1 * cp + rz1 * sp
        rz = -ry1 * sp + rz1 * cp

        better = (rz > 0.20) & (rz > best_z)
        if not np.any(better):
            continue

        px = np.round((rx[better] / rz[better]) * f + sw * 0.5).astype(np.int32)
        py = np.round(sh * 0.5 - (ry[better] / rz[better]) * f).astype(np.int32)
        in_b = (px >= 0) & (px < sw) & (py >= 0) & (py < sh)
        if not np.any(in_b):
            continue

        ys_i, xs_i = np.where(better)
        ys_i, xs_i = ys_i[in_b], xs_i[in_b]
        out[ys_i, xs_i] = lbl[py[in_b], px[in_b]].astype(np.uint8)
        best_z[ys_i, xs_i] = rz[ys_i, xs_i]

    return out


# ============================================================
# 2. SEGFORMER-B2 ADE20K (6 vistas cubemap: 4 horizontales + techo + piso!)
# ============================================================
def _label_sets(id2label: Dict[int, str]) -> Dict[str, Set[int]]:
    sets: Dict[str, Set[int]] = {
        "wall": set(),
        "floor": set(),
        "ceiling": set(),
        "door": set(),
        "window": set(),
        "light": set(),
        "furniture": set(),
    }
    for idx, raw_name in id2label.items():
        n = raw_name.lower()
        i = int(idx)
        if n == "wall":
            sets["wall"].add(i)
        if n in ("floor", "flooring", "rug", "carpet", "mat"):
            sets["floor"].add(i)
        if n == "ceiling":
            sets["ceiling"].add(i)
        if "door" in n and "knob" not in n:
            sets["door"].add(i)
        if "window" in n:
            sets["window"].add(i)
        if n in ("light", "lamp", "chandelier", "sconce", "spotlight", "fluorescent"):
            sets["light"].add(i)
        if n in ("bed", "sofa", "armchair", "chair", "table", "desk", "cabinet", "wardrobe", "chest of drawers", "bookcase", "shelf", "curtain"):
            sets["furniture"].add(i)
    return sets


def _run_segformer_equirect(eq_img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Set[int]]]]:
    proc, model = _load_segformer()
    if proc is None or model is None:
        return None, None

    import torch  # type: ignore

    device = next(model.parameters()).device
    # 6 caras cubemap completas (0, 90, 180, 270 con pitch=0 + techo pitch=90 + piso pitch=-90)
    # Garantiza cobertura 100% del piso, techo, lámpara central y paredes!
    cam_configs = [
        (0.0, 0.0, 98.0),
        (90.0, 0.0, 98.0),
        (180.0, 0.0, 98.0),
        (270.0, 0.0, 98.0),
        (0.0, 70.0, 110.0),
        (0.0, -70.0, 110.0),
    ]
    views: List[Tuple[float, float, float, np.ndarray]] = []
    for yaw, pitch, hfov in cam_configs:
        persp, _, _ = _equirect_to_perspective(eq_img, yaw_deg=yaw, pitch_deg=pitch, hfov_deg=hfov, out_w=512, out_h=512)
        rgb = cv2.cvtColor(persp, cv2.COLOR_BGR2RGB)
        inputs = proc(images=rgb, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = torch.nn.functional.interpolate(
                outputs.logits, size=(512, 512), mode="bilinear", align_corners=False
            )
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        views.append((yaw, pitch, hfov, pred))

    seg_eq = _views_to_equirect_labels(720, 360, views)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    return seg_eq, _label_sets(id2label)


# ============================================================
# 3. LAYOUT "TECHO-PRIMERO" + PISO (INMUNE A MUEBLES!)
# ============================================================
def _circular_smooth(arr: np.ndarray, win: int = 15) -> np.ndarray:
    if win % 2 == 0:
        win += 1
    pad = win // 2
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return np.convolve(padded, np.ones(win, dtype=np.float32) / win, mode="same")[pad:-pad]


def _interp_circular(vals: np.ndarray) -> Optional[np.ndarray]:
    W = len(vals)
    valid = np.isfinite(vals)
    if valid.sum() < W * 0.20:
        return None
    xs = np.arange(W, dtype=np.float32)
    idx = np.where(valid)[0].astype(np.float32)
    v = vals[valid]
    return np.interp(
        xs,
        np.concatenate([idx - W, idx, idx + W]),
        np.concatenate([v, v, v]),
    ).astype(np.float32)


def _rdp_open(pts: np.ndarray, eps: float) -> List[int]:
    if len(pts) <= 2:
        return list(range(len(pts)))
    a, b = pts[0], pts[-1]
    ab = b - a
    ab_len = float(np.hypot(ab[0], ab[1]))
    if ab_len < 1e-9:
        dists = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    else:
        dists = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / ab_len
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = _rdp_open(pts[: idx + 1], eps)
        right = _rdp_open(pts[idx:], eps)
        return left[:-1] + [idx + i for i in right]
    return [0, len(pts) - 1]


def _fit_corners_from_radii(
    r_arr: np.ndarray,
    v_floor: np.ndarray,
    v_ceil: np.ndarray,
    max_corners: int = 4,
) -> Tuple[List[Dict[str, float]], Optional[Dict[str, float]]]:
    W = len(r_arr)
    thetas = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5) * (2.0 * math.pi)
    pts = np.stack([r_arr * np.sin(thetas), -r_arr * np.cos(thetas)], axis=1)

    start = int(np.argmax(r_arr))
    rolled = np.roll(pts, -start, axis=0)
    closed = np.vstack([rolled, rolled[0]])

    scale = float(np.median(r_arr))
    chosen: List[int] = []
    # Buscar primero 4 esquinas limpias; permitir 5–6 solo si el cuarto es claramente en L
    for mult in (0.18, 0.22, 0.27, 0.33, 0.40, 0.48, 0.55):
        idxs = _rdp_open(closed, max(0.24, scale * mult))[:-1]
        if len(idxs) == 4:
            chosen = idxs
            break
        if 4 < len(idxs) <= max_corners and not chosen:
            chosen = idxs
        elif not chosen and len(idxs) >= 3:
            chosen = idxs

    orig = sorted(((start + i) % W) for i in chosen)
    min_sep = max(22, W // 10)
    filtered: List[int] = []
    for ix in orig:
        if all(min(abs(ix - fx), W - abs(ix - fx)) >= min_sep for fx in filtered):
            filtered.append(ix)

    # Si hay menos de 4, buscar los 4 picos locales de radio más altos y separados
    if len(filtered) < 4:
        order = np.argsort(-r_arr)
        filtered = []
        for ix in order:
            i = int(ix)
            if all(min(abs(i - fx), W - abs(i - fx)) >= min_sep for fx in filtered):
                filtered.append(i)
            if len(filtered) == 4:
                break
        filtered.sort()

    # Limitar a 4 esquinas más prominentes (evita ruido en cuartos rectangulares)
    if len(filtered) > max_corners:
        filtered = sorted(filtered, key=lambda i: float(r_arr[i]), reverse=True)[:max_corners]
        filtered.sort()

    floor_pts = [
        {"u": round(float((ix + 0.5) / W), 4), "v": round(float(np.clip(v_floor[ix], 0.56, 0.88)), 4)}
        for ix in filtered
    ]
    c_vals = [float(v_ceil[ix]) for ix in filtered]
    med_c = float(np.median(c_vals))
    best_ix = min(filtered, key=lambda ix: abs(float(v_ceil[ix]) - med_c))
    ceil_pt = {"u": round(float((best_ix + 0.5) / W), 4), "v": round(float(np.clip(med_c, 0.12, 0.40)), 4)}
    return floor_pts, ceil_pt


def _layout_from_segformer(
    seg_eq: np.ndarray,
    sets: Dict[str, Set[int]],
    cam_height: float = 1.50,
    depth_map: Optional[np.ndarray] = None,
) -> Optional[Tuple[List[Dict[str, float]], Optional[Dict[str, float]]]]:
    H, W = seg_eq.shape[:2]
    floor_mask = np.isin(seg_eq, list(sets["floor"]))
    ceil_mask = np.isin(seg_eq, list(sets["ceiling"]))
    wall_mask = np.isin(seg_eq, list(sets["wall"]))

    if ceil_mask.sum() < W * H * 0.03 and floor_mask.sum() < W * H * 0.03:
        return None

    mid_y = H // 2
    v_ceil_raw = np.full(W, np.nan, dtype=np.float32)
    v_floor_raw = np.full(W, np.nan, dtype=np.float32)
    v_floor_clean = np.full(W, np.nan, dtype=np.float32)  # SOLO donde se toca piso y pared/puerta directamente!

    wall_or_door = np.isin(seg_eq, list(sets["wall"] | sets["door"]))

    for x in range(W):
        # Techo-pared (MUCHO más limpio: casi nunca tapado por muebles)
        col_c = np.where(ceil_mask[:mid_y, x])[0]
        if len(col_c) >= 4:
            v_ceil_raw[x] = float(col_c[-1]) / H
        else:
            col_w = np.where(wall_mask[:mid_y, x])[0]
            if len(col_w) >= 4:
                v_ceil_raw[x] = float(col_w[0]) / H

        # Piso-pared
        col_f = np.where(floor_mask[mid_y:, x])[0]
        if len(col_f) >= 4:
            yf = mid_y + int(col_f[0])
            v_floor_raw[x] = yf / H
            # Confirmar que justo encima hay pared o puerta (no cama/mueble!)
            y_check = max(mid_y, yf - 10)
            if wall_or_door[y_check:yf, x].any():
                v_floor_clean[x] = yf / H

    v_ceil = _interp_circular(v_ceil_raw)
    if v_ceil is None:
        v_ceil = np.full(W, 0.27, dtype=np.float32)
    v_ceil = np.clip(_circular_smooth(v_ceil, 19), 0.14, 0.40)

    # Radio relativo exacto DESDE EL TECHO (asumiendo altura de techo típica 2.65 m para escala 2D)
    assume_h_above = 1.15
    phi_c = np.maximum(0.08, (0.5 - v_ceil) * math.pi)
    r_ceil = np.clip(assume_h_above / np.tan(phi_c), 0.8, 12.0)

    # Calibrar altura real usando los puntos LIMPIOS donde el piso toca pared/puerta directamente!
    valid_clean = np.isfinite(v_floor_clean)
    if valid_clean.sum() >= W * 0.08:
        vf_c = v_floor_clean[valid_clean]
        vc_c = v_ceil[valid_clean]
        ratios = np.tan(np.maximum(0.08, (0.5 - vc_c) * math.pi)) / np.tan(np.maximum(0.08, (vf_c - 0.5) * math.pi))
        h_ratio = float(np.clip(np.median(ratios), 0.45, 1.65))
        # Calcular v_floor sintético exacto proyectado desde el techo despejado (ignora camas/roperos!)
        tan_phi_f = np.tan(np.maximum(0.08, (0.5 - v_ceil) * math.pi)) / h_ratio
        v_floor_proj = 0.5 + np.arctan(tan_phi_f) / math.pi
        v_floor = np.clip(_circular_smooth(v_floor_proj, 17), 0.56, 0.88)
        r_room = np.clip(cam_height / np.maximum(0.08, tan_phi_f), 0.8, 12.0)
    else:
        v_f_interp = _interp_circular(v_floor_raw)
        if v_f_interp is not None:
            v_floor = np.clip(_circular_smooth(v_f_interp, 19), 0.56, 0.88)
        else:
            v_floor = np.full(W, 0.72, dtype=np.float32)
        r_room = r_ceil

    # Fusión suave con Depth Anything V2 para reforzar picos de esquina
    if depth_map is not None:
        dm = cv2.resize(depth_map, (W, H), interpolation=cv2.INTER_LINEAR)
        band = dm[int(H * 0.30) : int(H * 0.48), :]  # Franja superior de pared (menos ocluida!)
        inv_d = _circular_smooth(1.0 / np.maximum(1e-3, band.mean(axis=0)), 21)
        if np.std(inv_d) > 1e-4:
            inv_norm = inv_d * (np.median(r_room) / max(1e-4, np.median(inv_d)))
            r_room = 0.75 * r_room + 0.25 * np.clip(inv_norm, 0.8, 12.0)

    r_room = _circular_smooth(r_room, 15)
    return _fit_corners_from_radii(r_room, v_floor, v_ceil, max_corners=4)


# ============================================================
# 4. PUERTAS, VENTANAS Y LUCES DESDE SEGFORMER-B2 (CON WRAP CIRCULAR!)
# ============================================================
def _boxes_from_mask(
    seg_eq: np.ndarray,
    class_ids: Set[int],
    item_type: str,
    label: str,
    min_area_frac: float,
    max_area_frac: float,
    merge_wrap: bool = False,
) -> List[Dict[str, Any]]:
    if not class_ids:
        return []
    H, W = seg_eq.shape[:2]
    mask = np.isin(seg_eq, list(class_ids)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Dict[str, Any]] = []
    for c in cnts:
        area = cv2.contourArea(c)
        frac = area / (W * H)
        if frac < min_area_frac or frac > max_area_frac:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        out.append({
            "type": item_type,
            "label": label,
            "confidence": round(min(0.95, 0.68 + frac * 3.0), 2),
            "source": "segformer_b2",
            "u1": round(x / W, 4),
            "v1": round(y / H, 4),
            "u2": round((x + bw) / W, 4),
            "v2": round((y + bh) / H, 4),
        })
    # Si una puerta está partida por el borde 0/1 de la panorámica, conservar la mitad mayor como 1 puerta
    if merge_wrap and len(out) >= 2:
        left_edge = [b for b in out if b["u1"] <= 0.02]
        right_edge = [b for b in out if b["u2"] >= 0.98]
        if left_edge and right_edge:
            best_l = max(left_edge, key=lambda b: (b["u2"] - b["u1"]) * (b["v2"] - b["v1"]))
            best_r = max(right_edge, key=lambda b: (b["u2"] - b["u1"]) * (b["v2"] - b["v1"]))
            # Quitar el pedazo más pequeño para no contar 2 puertas donde hay 1 partida
            a_l = (best_l["u2"] - best_l["u1"]) * (best_l["v2"] - best_l["v1"])
            a_r = (best_r["u2"] - best_r["u1"]) * (best_r["v2"] - best_r["v1"])
            drop = best_r if a_l >= a_r else best_l
            out = [b for b in out if b is not drop]
    return out


def _estimate_depth_map(eq_img: np.ndarray) -> Optional[np.ndarray]:
    pipe = _load_depth_pipe()
    if pipe is None:
        return None
    try:
        from PIL import Image  # type: ignore

        small = cv2.resize(eq_img, (768, 384), interpolation=cv2.INTER_AREA) if eq_img.shape[1] > 768 else eq_img
        out = pipe(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        return np.array(out["depth"], dtype=np.float32)
    except Exception:
        return None


def _detect_wall_defects(eq_img: np.ndarray, seg_eq: Optional[np.ndarray], wall_ids: Optional[Set[int]]) -> List[Dict[str, Any]]:
    H, W = eq_img.shape[:2]
    y1, y2 = int(H * 0.24), int(H * 0.72)
    lab = cv2.cvtColor(eq_img[y1:y2, :], cv2.COLOR_BGR2LAB).astype(np.float32)
    L, B_ch = lab[:, :, 0], lab[:, :, 2]
    mask = ((cv2.GaussianBlur(L, (51, 51), 0) - L > 30) & (np.abs(B_ch - cv2.GaussianBlur(B_ch, (51, 51), 0)) > 5)).astype(np.uint8) * 255
    if seg_eq is not None and wall_ids:
        seg_r = cv2.resize(seg_eq, (W, H), interpolation=cv2.INTER_NEAREST)
        wmask = np.isin(seg_r[y1:y2, :], list(wall_ids)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, wmask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Dict[str, Any]] = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < (W * H) * 0.0022 or area > (W * H) * 0.045:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        out.append({
            "type": "defect", "label": "Posible humedad / resane",
            "confidence": round(float(min(0.86, 0.45 + area / (W * H * 0.03))), 2),
            "source": "cv_lab_wall_masked",
            "u1": round(x / W, 4), "v1": round((y + y1) / H, 4),
            "u2": round((x + bw) / W, 4), "v2": round((y + bh + y1) / H, 4),
        })
    return out[:5]


# ============================================================
# 5. YOLO11s EN CUBEMAP 360° (Cajas limpias por mueble!)
# ============================================================
COCO_ES = {
    "chair": ("Silla", "furniture"),
    "couch": ("Sofá", "furniture"),
    "potted plant": ("Planta", "furniture"),
    "bed": ("Cama", "furniture"),
    "dining table": ("Mesa", "furniture"),
    "toilet": ("Inodoro", "furniture"),
    "tv": ("Monitor / TV", "furniture"),
    "laptop": ("Laptop", "furniture"),
    "refrigerator": ("Refrigeradora", "furniture"),
    "oven": ("Horno / Cocina", "furniture"),
    "microwave": ("Microondas", "furniture"),
    "sink": ("Lavatorio", "furniture"),
    "clock": ("Reloj", "furniture"),
    "vase": ("Florero", "furniture"),
}


def _detect_objects_yolo(eq_img: np.ndarray, conf_thr: float = 0.35) -> Tuple[List[Dict[str, Any]], bool]:
    model = _load_yolo("yolo11s.pt")
    if model is None:
        return [], False
    detections: List[Dict[str, Any]] = []
    for yaw in (0.0, 90.0, 180.0, 270.0):
        persp, u_map, v_map = _equirect_to_perspective(eq_img, yaw_deg=yaw, pitch_deg=0.0, hfov_deg=98.0, out_w=640, out_h=640)
        for r in model.predict(persp, conf=conf_thr, verbose=False):
            for box in r.boxes:
                raw_name = r.names.get(int(box.cls[0].item()), "")
                if raw_name not in COCO_ES:
                    continue
                es_label, cat = COCO_ES[raw_name]
                x1, y1, x2, y2 = [max(0, min(639, int(round(v)))) for v in box.xyxy[0].tolist()]
                if x2 <= x1 + 6 or y2 <= y1 + 6:
                    continue
                us = [float(u_map[y1, x1]), float(u_map[y1, x2]), float(u_map[y2, x1]), float(u_map[y2, x2])]
                vs = [float(v_map[y1, x1]), float(v_map[y1, x2]), float(v_map[y2, x1]), float(v_map[y2, x2])]
                if max(us) - min(us) > 0.55:
                    continue
                detections.append({
                    "type": cat, "label": es_label, "raw_class": raw_name,
                    "confidence": round(float(box.conf[0].item()), 2), "source": "yolo11s",
                    "u1": round(min(us), 4), "v1": round(min(vs), 4),
                    "u2": round(max(us), 4), "v2": round(max(vs), 4),
                })
    return _nms_uv(detections, 0.30), True


def _iou_uv(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + bb - inter)


def _nms_uv(items: List[Dict[str, Any]], iou_thr: float = 0.35) -> List[Dict[str, Any]]:
    ordered = sorted(items, key=lambda d: d.get("confidence", 0.0), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        cb = (cand["u1"], cand["v1"], cand["u2"], cand["v2"])
        if all((cand["type"] != k["type"]) or _iou_uv(cb, (k["u1"], k["v1"], k["u2"], k["v2"])) < iou_thr for k in kept):
            kept.append(cand)
    return kept


def _nms_points(pts: List[Dict[str, Any]], dist_thr: float = 0.05) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for p in sorted(pts, key=lambda x: x.get("confidence", 0.0), reverse=True):
        if all(math.hypot(p["u1"] - k["u1"], p["v1"] - k["v1"]) >= dist_thr for k in kept):
            kept.append(p)
    return kept


# ============================================================
# 6. PIPELINE PRINCIPAL
# ============================================================
def analyze_panorama(
    eq_img: np.ndarray,
    detect_layout: bool = True,
    detect_openings: bool = True,
    detect_objects: bool = True,
    detect_defects: bool = True,
    use_depth: bool = True,
    cam_height: float = 1.50,
    conf_thr: float = 0.35,
) -> Dict[str, Any]:
    t0 = time.time()
    H, W = eq_img.shape[:2]
    notes: List[str] = []
    models_used: List[str] = []

    seg_eq: Optional[np.ndarray] = None
    sets: Optional[Dict[str, Set[int]]] = None
    depth_map: Optional[np.ndarray] = None

    if detect_layout or detect_openings or detect_defects:
        seg_eq, sets = _run_segformer_equirect(eq_img)
        if seg_eq is not None:
            models_used.append("SegFormer-B2 ADE20K")
        elif _SEG_ERROR:
            notes.append(f"SegFormer no disponible ({_SEG_ERROR[:80]}).")

    if use_depth and detect_layout:
        depth_map = _estimate_depth_map(eq_img)
        if depth_map is not None:
            models_used.append("Depth Anything V2")

    floor_points: List[Dict[str, float]] = []
    ceil_point: Optional[Dict[str, float]] = None
    layout_method = "insufficient_evidence" if detect_layout else "disabled"
    if detect_layout and seg_eq is not None and sets is not None:
        res = _layout_from_segformer(seg_eq, sets, cam_height=cam_height, depth_map=depth_map)
        if res is not None:
            floor_points, ceil_point = res
            layout_method = "segformer_b2_ceil_first"
    if detect_layout and layout_method == "insufficient_evidence":
        notes.append("No hay suficientes límites visibles para estimar la planta 360°. La maqueta inicial usa medidas supuestas.")

    openings: List[Dict[str, Any]] = []
    lights: List[Dict[str, Any]] = []
    if detect_openings and seg_eq is not None and sets is not None:
        openings.extend(_boxes_from_mask(seg_eq, sets["door"], "door", "Puerta", 0.008, 0.22, merge_wrap=True))
        openings.extend(_boxes_from_mask(seg_eq, sets["window"], "window", "Ventana", 0.004, 0.24))
        openings = _nms_uv(openings, 0.35)[:8]

        raw_lights = _boxes_from_mask(seg_eq, sets["light"], "light", "Luminaria", 0.0004, 0.06)
        for lm in raw_lights:
            cx, cy = (lm["u1"] + lm["u2"]) * 0.5, (lm["v1"] + lm["v2"]) * 0.5
            lights.append({
                "type": "light", "label": "Luminaria", "confidence": lm["confidence"], "source": lm["source"],
                "u1": round(cx, 4), "v1": round(cy, 4), "u2": round(cx, 4), "v2": round(cy, 4),
            })
        lights = _nms_points(lights, 0.05)[:8]

    objects: List[Dict[str, Any]] = []
    yolo_used = False
    if detect_objects:
        objects, yolo_used = _detect_objects_yolo(eq_img, conf_thr=conf_thr)
        if yolo_used:
            models_used.append("YOLO11s")
        # Filtrar cualquier luz que se haya confundido con un monitor/TV (solo si está justo encima del monitor!)
        objects = [o for o in objects if (o["u2"] - o["u1"]) < 0.45][:10]
        # Quitar falsas luminarias encima de monitores/TV
        tv_boxes = [(o["u1"], o["v1"], o["u2"], o["v2"]) for o in objects if o.get("raw_class") == "tv"]
        lights = [
            l for l in lights
            if not any(b[0] <= l["u1"] <= b[2] and b[1] <= l["v1"] <= b[3] for b in tv_boxes)
        ]

    defects: List[Dict[str, Any]] = []
    if detect_defects:
        defects = _detect_wall_defects(eq_img, seg_eq=seg_eq, wall_ids=sets["wall"] if sets else None)

    return {
        "image_size": {"width": W, "height": H},
        "device": get_device_info(),
        "models_used": models_used,
        "elapsed_s": round(time.time() - t0, 2),
        "layout_method": layout_method,
        "yolo_used": yolo_used,
        "floor_points": floor_points,
        "ceil_point": ceil_point,
        "openings": openings,
        "lights": lights,
        "objects": objects,
        "defects": defects,
        "notes": notes,
    }
