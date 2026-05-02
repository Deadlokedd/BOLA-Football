#!/usr/bin/env python3
"""
VAR Pipeline - Clasificación de jugadores en imágenes de fútbol.

Reemplaza a equipos.py + equipos_auto.py + equipos_auto_pantalon.py en un único
script autocontenido.

Modos disponibles:
  --mode auto_pantalon   (por defecto) clustering automático sobre camiseta+pantalón
                         hasta las rodillas. Usuario marca portero y árbitro.
  --mode auto            clustering automático sobre torso. Usuario marca portero
                         y árbitro.
  --mode manual          clasificación semi-automática guiada por colores que el
                         usuario introduce vía UI (defensor, portero, atacante,
                         árbitro).

Salidas (todas en --output-dir):
  resultado.jpg          imagen final con etiquetas
  nube.png               scatter a*b* del clustering
  debug/                 carpeta con debug_detecciones.jpg y debug_crops.png

Uso:
    python var_pipeline.py -i pruebas/madroa2.png --debug
    python var_pipeline.py -i pruebas/madroa2.png --mode auto -o salida_madroa2/
"""

import argparse
import os
import sys

import cv2
import matplotlib
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

DET_MODEL_PATH = "yolov8m-seg.pt"
DET_CONF       = 0.20
DET_IMGSZ      = 1280

BBOX_MARGIN    = 0.18
BBOX_MIN_SIDE  = 44

SR_MODE          = "auto"          # auto | lanczos | dnn
SR_SCALE         = 2
SR_MODEL_PATH    = "FSRCNN_x2.pb"
SR_MODEL_NAME    = "fsrcnn"
SR_TRIGGER_HEIGHT = 90

# ROI fija para modo "auto" / "manual" (solo torso, mitad superior)
TORSO_X_FRAC    = (0.15, 0.85)
TORSO_Y_FRAC    = (0.08, 0.52)
TORSO_MIN_PIXELS = 80

# ROI fija para modo "auto_pantalon" (camiseta + pantalón hasta rodillas)
BODY_X_FRAC    = (0.20, 0.80)
BODY_Y_FRAC    = (0.08, 0.64)
BODY_MIN_PIXELS = 140

DEDUP_IOU        = 0.30
DEDUP_DIST_RATIO = 0.22


# ═══════════════════════════════════════════════════════════════════════════════
# ESTILOS
# ═══════════════════════════════════════════════════════════════════════════════

# Manual (semiautomático): D=defensor, A=atacante, R=árbitro
MANUAL_GROUP_STYLES = {
    0: {"plot": "royalblue", "bgr": (230, 100,  20), "nombre": "Equipo defensor"},
    1: {"plot": "tomato",    "bgr": (  0,  30, 220), "nombre": "Equipo atacante"},
    2: {"plot": "limegreen", "bgr": ( 50, 205,  50), "nombre": "Otros"},
}

# Auto (con portero y árbitro manuales)
AUTO_GROUP_STYLES = {
    0: {"plot": "royalblue", "bgr": (255,  90,  40), "nombre": "Equipo A"},
    1: {"plot": "orangered", "bgr": (  0, 120, 255), "nombre": "Equipo B"},
    2: {"plot": "gold",      "bgr": (  0, 220, 255), "nombre": "Arbitro/Otros"},
    3: {"plot": "limegreen", "bgr": ( 40, 210,  70), "nombre": "Portero"},
}

CLOUD_GROUP_STYLES = {
    0: {"plot": "#1f77ff", "edge": "#081a33"},
    1: {"plot": "#ff5a36", "edge": "#3b0f06"},
    2: {"plot": "#22c55e", "edge": "#0b2e17"},
    3: {"plot": "#facc15", "edge": "#3b2a06"},
}


# ═══════════════════════════════════════════════════════════════════════════════
# UTILIDADES GEOMÉTRICAS
# ═══════════════════════════════════════════════════════════════════════════════

def clip_box(box, img_h, img_w):
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), img_w - 1))
    y1 = max(0, min(int(round(y1)), img_h - 1))
    x2 = max(x1 + 1, min(int(round(x2)), img_w))
    y2 = max(y1 + 1, min(int(round(y2)), img_h))
    return [x1, y1, x2, y2]


def expandir_box(box, img_h, img_w, margin=BBOX_MARGIN, min_side=BBOX_MIN_SIDE):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    target_w = max(w * (1 + 2 * margin), min_side)
    target_h = max(h * (1 + 2 * margin), min_side)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return clip_box(
        [cx - target_w / 2, cy - target_h / 2, cx + target_w / 2, cy + target_h / 2],
        img_h, img_w,
    )


def iou_boxes(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1)


def centroid_box(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def centroid_distance(b1, b2):
    c1, c2 = centroid_box(b1), centroid_box(b2)
    return np.hypot(c1[0] - c2[0], c1[1] - c2[1])


def box_height(box):
    return box[3] - box[1]


def box_area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def rect_to_mask(shape_hw, rect):
    h, w = shape_hw
    x1, y1, x2, y2 = rect
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    best_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == best_idx, 255, 0).astype(np.uint8)


def component_intersecting(mask, prefer_mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    mejor_idx, mejor_area = -1, -1
    for idx in range(1, n):
        comp = labels == idx
        if np.any(prefer_mask[comp] > 0):
            area = stats[idx, cv2.CC_STAT_AREA]
            if area > mejor_area:
                mejor_area, mejor_idx = area, idx
    if mejor_idx == -1:
        return largest_component(mask)
    return np.where(labels == mejor_idx, 255, 0).astype(np.uint8)


def es_box_valida(box, img_h, img_w):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 10 or h < 18:
        return False, "bbox pequena"
    if h < img_h * 0.03:
        return False, f"bbox baja h={h}px"
    if w / max(h, 1) > 1.6:
        return False, f"ratio w/h={w / h:.2f}"
    if box_area(box) < img_h * img_w * 0.00025:
        return False, "area relativa pequena"
    return True, "ok"


def deduplicar_detecciones(detecciones, iou_thresh=DEDUP_IOU,
                           dist_ratio=DEDUP_DIST_RATIO, debug=False):
    if not detecciones:
        return []
    detecciones = sorted(detecciones, key=lambda d: -d["conf"])
    keep = []
    for i, det in enumerate(detecciones):
        dominated = False
        for j, kept in enumerate(keep):
            iou = iou_boxes(det["box"], kept["box"])
            dist = centroid_distance(det["box"], kept["box"])
            h_avg = (box_height(det["box"]) + box_height(kept["box"])) / 2.0
            dist_rel = dist / max(h_avg, 1.0)
            if iou > iou_thresh or dist_rel < dist_ratio:
                dominated = True
                if debug:
                    print(f"  [DEDUP] idx={i} conf={det['conf']:.3f} dominado por kept={j}")
                break
        if not dominated:
            keep.append(det)
    if debug:
        print(f"  Deduplicacion: {len(detecciones)} -> {len(keep)}")
    return keep


# ═══════════════════════════════════════════════════════════════════════════════
# SUPER-RESOLUCIÓN
# ═══════════════════════════════════════════════════════════════════════════════

def cargar_superres():
    mode = SR_MODE.lower()
    if mode == "lanczos" or not hasattr(cv2, "dnn_superres"):
        return None, "lanczos"
    if mode in ("auto", "dnn") and os.path.exists(SR_MODEL_PATH):
        try:
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(SR_MODEL_PATH)
            sr.setModel(SR_MODEL_NAME, SR_SCALE)
            return sr, "dnn"
        except cv2.error:
            return None, "lanczos"
    return None, "lanczos"


def aplicar_superres(crop_bgr, sr_engine, sr_backend):
    h, w = crop_bgr.shape[:2]
    if min(h, w) <= 0:
        return crop_bgr.copy(), "none"
    if h >= SR_TRIGGER_HEIGHT:
        return crop_bgr.copy(), "none"
    if sr_backend == "dnn" and sr_engine is not None:
        try:
            return sr_engine.upsample(crop_bgr), "dnn"
        except cv2.error:
            pass
    out = cv2.resize(crop_bgr, (w * SR_SCALE, h * SR_SCALE),
                     interpolation=cv2.INTER_LANCZOS4)
    return out, "lanczos"


# ═══════════════════════════════════════════════════════════════════════════════
# MÁSCARA + ROI DE COLOR
# ═══════════════════════════════════════════════════════════════════════════════

def mascara_grabcut(crop_bgr):
    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 12:
        return np.full((h, w), 255, dtype=np.uint8), "rect"
    mx = max(2, int(w * 0.06))
    my = max(2, int(h * 0.04))
    rect = (mx, my, max(1, w - 2 * mx), max(1, h - 2 * my))
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(crop_bgr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                      255, 0).astype(np.uint8)
        return fg, "grabcut"
    except cv2.error:
        return np.full((h, w), 255, dtype=np.uint8), "rect"


def limpiar_mascara(mask, roi_rect):
    k_small = np.ones((3, 3), np.uint8)
    k_big   = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_big)
    prefer = rect_to_mask(mask.shape, roi_rect)
    return component_intersecting(mask, prefer)


def _extraer_box_roi(shape_hw, x_frac, y_frac):
    h, w = shape_hw
    return [int(w * x_frac[0]), int(h * y_frac[0]),
            int(w * x_frac[1]), int(h * y_frac[1])]


def extraer_pixels_roi(crop_sr_bgr, fg_mask_sr, x_frac, y_frac, min_pixels):
    """ROI fija (torso o cuerpo), intersección con foreground, fallback a rect."""
    rect = _extraer_box_roi(crop_sr_bgr.shape[:2], x_frac, y_frac)
    rect_mask = rect_to_mask(crop_sr_bgr.shape[:2], rect)
    fg_mask_sr = limpiar_mascara(fg_mask_sr, rect)
    body_mask = cv2.bitwise_and(fg_mask_sr, rect_mask)
    method = "grabcut"
    if int(np.sum(body_mask > 0)) < min_pixels:
        body_mask = rect_mask
        method = "rect"
    return rect, fg_mask_sr, body_mask, method


def color_stats(crop_sr_bgr, body_mask):
    """Color medio en Lab + feature compacto para clustering."""
    pixels_bgr = crop_sr_bgr[body_mask > 0]
    if len(pixels_bgr) < 20:
        return None, None, None
    lab = cv2.cvtColor(crop_sr_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    hsv = cv2.cvtColor(crop_sr_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    pix_lab = lab[body_mask > 0]
    pix_hsv = hsv[body_mask > 0]

    sat, val = pix_hsv[:, 1], pix_hsv[:, 2]
    sat_thr = max(40.0, float(np.percentile(sat, 55)))
    chroma = (sat >= sat_thr) & (val >= 35.0)
    mode = "all"
    if int(np.sum(chroma)) >= 20:
        pix_lab = pix_lab[chroma]
        pix_hsv = pix_hsv[chroma]
        mode = "chromatic"

    mean_lab = pix_lab.mean(axis=0)
    mean_hsv = pix_hsv.mean(axis=0)
    mean_rgb = cv2.cvtColor(np.uint8([[pixels_bgr.mean(axis=0)]]),
                            cv2.COLOR_BGR2RGB)[0, 0]
    hue = pix_hsv[:, 0] * (2.0 * np.pi / 180.0)
    color_ab = np.array([mean_lab[1], mean_lab[2]], dtype=np.float32)
    feat = np.array([mean_lab[1], mean_lab[2],
                     np.sin(hue).mean(), np.cos(hue).mean(),
                     mean_hsv[1] / 255.0, mean_hsv[2] / 255.0],
                    dtype=np.float32)
    return color_ab, feat, {"lab": mean_lab, "hsv": mean_hsv,
                            "rgb": mean_rgb, "color_mode": mode}


def procesar_bbox(frame_bgr, det, sr_engine, sr_backend, modo="auto_pantalon"):
    """
    Pipeline completo de un bbox:
      1. expandir bbox + crop
      2. super-res
      3. grabcut
      4. ROI (torso o camiseta+pantalón) ∩ foreground
      5. color stats

    modo:
      'auto_pantalon' -> ROI camiseta+pantalón (BODY_*)
      'auto' / 'manual' -> ROI solo torso (TORSO_*)
    """
    h_img, w_img = frame_bgr.shape[:2]
    crop_box = expandir_box(det["box"], h_img, w_img)
    x1, y1, x2, y2 = crop_box
    crop_bgr = frame_bgr[y1:y2, x1:x2].copy()
    crop_sr_bgr, sr_used = aplicar_superres(crop_bgr, sr_engine, sr_backend)
    fg_mask_sr, fg_method = mascara_grabcut(crop_sr_bgr)

    if modo == "auto_pantalon":
        x_frac, y_frac, min_px = BODY_X_FRAC, BODY_Y_FRAC, BODY_MIN_PIXELS
    else:
        x_frac, y_frac, min_px = TORSO_X_FRAC, TORSO_Y_FRAC, TORSO_MIN_PIXELS

    body_rect_sr, fg_mask_sr, body_mask_sr, body_method = extraer_pixels_roi(
        crop_sr_bgr, fg_mask_sr, x_frac, y_frac, min_px,
    )
    color_ab, cluster_feat, stats = color_stats(crop_sr_bgr, body_mask_sr)
    if color_ab is None:
        return None

    sx = crop_sr_bgr.shape[1] / max(crop_bgr.shape[1], 1)
    sy = crop_sr_bgr.shape[0] / max(crop_bgr.shape[0], 1)
    body_box_global = [
        x1 + body_rect_sr[0] / sx,
        y1 + body_rect_sr[1] / sy,
        x1 + body_rect_sr[2] / sx,
        y1 + body_rect_sr[3] / sy,
    ]

    det.update({
        "crop_box":         crop_box,
        "crop_bgr":         crop_bgr,
        "crop_sr_bgr":      crop_sr_bgr,
        "fg_mask_sr":       fg_mask_sr,
        "torso_mask_sr":    body_mask_sr,
        "torso_rect_sr":    body_rect_sr,
        "torso_box_global": clip_box(body_box_global, h_img, w_img),
        "color_ab":         color_ab,
        "cluster_feat":     cluster_feat,
        "color_stats":      stats,
        "sr_used":          sr_used,
        "fg_method":        fg_method,
        "torso_method":     body_method,
    })
    return det


# ═══════════════════════════════════════════════════════════════════════════════
# UI DE SELECCIÓN
# ═══════════════════════════════════════════════════════════════════════════════

def find_detection_at_point(detecciones, x, y):
    candidates = []
    for idx, det in enumerate(detecciones):
        x1, y1, x2, y2 = det["box"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            candidates.append((box_area(det["box"]), idx))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def _render_seleccion_auto(frame_bgr, detecciones, selections, current_mode):
    """Render para selección portero+árbitro (modos auto)."""
    img = frame_bgr.copy()
    mode_colors = {"goalkeeper": (0, 255, 0), "referee": (0, 0, 255)}

    for idx, det in enumerate(detecciones):
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (235, 235, 235), 1)
        cv2.putText(img, f"J{idx}", (x1, max(14, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(img, f"J{idx}", (x1, max(14, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)

    for mode, idx in selections.items():
        if idx is None or idx == "skip":
            continue
        x1, y1, x2, y2 = detecciones[idx]["box"]
        color = mode_colors[mode]
        short = "P" if mode == "goalkeeper" else "R"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
        cv2.putText(img, short, (x1+4, y1+18), cv2.FONT_HERSHEY_DUPLEX, 0.58, (255,255,255), 2)
        cv2.putText(img, short, (x1+4, y1+18), cv2.FONT_HERSHEY_DUPLEX, 0.58, color, 1)

    # barra de ayuda
    bar_x, bar_y = 12, 12
    bar_w = min(frame_bgr.shape[1] - 24, 360)
    bar_h = 70
    cv2.rectangle(img, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (14, 18, 24), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (220, 220, 220), 2)
    cv2.putText(img, "Click P=portero, R=arbitro | Enter=ok | S=sin R",
                (bar_x+12, bar_y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
    estado = (f"P:{'OK' if selections['goalkeeper'] is not None else '..'}  "
              f"R:{'OK' if selections['referee'] is not None and selections['referee'] != 'skip' else 'SK' if selections['referee']=='skip' else '..'}  "
              f"actual: {current_mode}")
    cv2.putText(img, estado, (bar_x+12, bar_y+50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def seleccionar_refs_auto_ui(frame_bgr, detecciones):
    """Selección manual de portero y árbitro (modos auto)."""
    selections = {"goalkeeper": None, "referee": None}
    order = ["goalkeeper", "referee"]
    current_mode = {"value": "goalkeeper"}
    window = "Seleccion: portero y arbitro"

    def next_unassigned():
        for m in order:
            if selections[m] is None:
                return m
        return current_mode["value"]

    def on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        idx = find_detection_at_point(detecciones, x, y)
        if idx is None:
            return
        selections[current_mode["value"]] = idx
        current_mode["value"] = next_unassigned()

    def previous_assigned():
        for m in reversed(order):
            if selections[m] is not None:
                return m
        return order[0]

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        canvas = _render_seleccion_auto(frame_bgr, detecciones, selections, current_mode["value"])
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        if key in (ord("c"), ord("C")):
            selections[current_mode["value"]] = None
        elif key in (ord("s"), ord("S")):
            if current_mode["value"] == "referee":
                selections["referee"] = "skip"
                current_mode["value"] = next_unassigned()
        elif key in (8, 127):
            mode = previous_assigned()
            selections[mode] = None
            current_mode["value"] = mode
        elif key in (13, 10, 32):
            if selections["goalkeeper"] is not None and selections["referee"] is not None:
                break
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window)
            raise RuntimeError("Seleccion cancelada por el usuario")
    cv2.destroyWindow(window)
    if selections["referee"] == "skip":
        selections["referee"] = None
    return selections


def _render_seleccion_manual(frame_bgr, detecciones, selections, current_mode):
    """Render para selección de 4 referencias (defensor/portero/atacante/árbitro)."""
    img = frame_bgr.copy()
    mode_colors = {"team1": (0, 255, 255), "goalkeeper": (0, 255, 0),
                   "team2": (255, 0, 0),   "referee": (0, 0, 255)}
    short_map = {"team1": "D", "goalkeeper": "P", "team2": "A", "referee": "R"}
    for idx, det in enumerate(detecciones):
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (230, 230, 230), 1)
        cv2.putText(img, f"J{idx}", (x1, max(14, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(img, f"J{idx}", (x1, max(14, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    for mode, idx in selections.items():
        if idx is None or idx == "skip":
            continue
        x1, y1, x2, y2 = detecciones[idx]["box"]
        color = mode_colors[mode]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
        cv2.putText(img, short_map[mode], (x1+4, y1+18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.58, (255,255,255), 2)
        cv2.putText(img, short_map[mode], (x1+4, y1+18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.58, color, 1)
    cv2.rectangle(img, (12, 12), (380, 60), (14, 18, 24), -1)
    cv2.putText(img, f"Click {current_mode} | Enter=ok | Bksp=atras",
                (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def seleccionar_refs_manual_ui(frame_bgr, detecciones):
    """Selección manual de 4 referencias (modo manual)."""
    selections = {"team1": None, "goalkeeper": None, "team2": None, "referee": None}
    order = ["team1", "goalkeeper", "team2", "referee"]
    current_mode = {"value": "team1"}
    window = "Seleccion manual"

    def next_unassigned():
        for m in order:
            if selections[m] is None:
                return m
        return current_mode["value"]

    def on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        idx = find_detection_at_point(detecciones, x, y)
        if idx is None:
            return
        selections[current_mode["value"]] = idx
        current_mode["value"] = next_unassigned()

    def previous_assigned():
        for m in reversed(order):
            if selections[m] is not None:
                return m
        return order[0]

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        canvas = _render_seleccion_manual(frame_bgr, detecciones, selections, current_mode["value"])
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        if key in (ord("s"), ord("S")) and current_mode["value"] == "referee":
            selections["referee"] = "skip"
            current_mode["value"] = next_unassigned()
        elif key in (8, 127):
            mode = previous_assigned()
            selections[mode] = None
            current_mode["value"] = mode
        elif key in (13, 10, 32):
            req = ["team1", "goalkeeper", "team2"]
            if all(selections[m] is not None for m in req) and selections["referee"] is not None:
                break
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window)
            raise RuntimeError("Seleccion cancelada por el usuario")
    cv2.destroyWindow(window)
    if selections["referee"] == "skip":
        selections["referee"] = None
    return selections


# ═══════════════════════════════════════════════════════════════════════════════
# CLASIFICACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

def auto_clasificar_equipos(detecciones, goalkeeper_idx, referee_idx, debug=False):
    """K-means sobre jugadores de campo. Portero=3, Árbitro=2."""
    field_idxs = [i for i in range(len(detecciones))
                  if i not in (goalkeeper_idx, referee_idx)]
    if len(field_idxs) < 2:
        raise ValueError("No hay suficientes jugadores de campo")

    feats = np.array([detecciones[i]["color_ab"] for i in field_idxs], dtype=np.float32)
    km = KMeans(n_clusters=2, n_init=30, random_state=42)
    raw = km.fit_predict(feats)

    counts = np.bincount(raw, minlength=2)
    if counts[1] > counts[0]:
        raw = 1 - raw
        km.cluster_centers_ = km.cluster_centers_[::-1]

    labels = np.full(len(detecciones), 2, dtype=int)
    semantic_counts = {"team_a": 0, "team_b": 0, "referee": 0, "goalkeeper": 0}

    for raw_label, idx in zip(raw, field_idxs):
        labels[idx] = int(raw_label)
        det = detecciones[idx]
        det["group_label"] = int(raw_label)
        det["semantic_label"] = "team_a" if raw_label == 0 else "team_b"
        det["assigned_name"] = AUTO_GROUP_STYLES[int(raw_label)]["nombre"]
        semantic_counts[det["semantic_label"]] += 1

    labels[goalkeeper_idx] = 3
    detecciones[goalkeeper_idx]["group_label"] = 3
    detecciones[goalkeeper_idx]["semantic_label"] = "goalkeeper"
    detecciones[goalkeeper_idx]["assigned_name"] = AUTO_GROUP_STYLES[3]["nombre"]
    semantic_counts["goalkeeper"] += 1

    if referee_idx is not None:
        labels[referee_idx] = 2
        detecciones[referee_idx]["group_label"] = 2
        detecciones[referee_idx]["semantic_label"] = "referee"
        detecciones[referee_idx]["assigned_name"] = AUTO_GROUP_STYLES[2]["nombre"]
        semantic_counts["referee"] += 1

    if debug:
        print("\n  KMeans auto:")
        print(f"    centers = {km.cluster_centers_.tolist()}")

    return labels, {"modo": "auto_kmeans", "semantic_counts": semantic_counts}


def manual_clasificar_equipos(detecciones, selections, debug=False):
    """
    Modo manual: cada jugador se asigna a la referencia más cercana en a*b*.
    selections = {team1, goalkeeper, team2, referee}
    """
    refs = {}
    for key in ["team1", "team2", "referee"]:
        if selections.get(key) is not None:
            refs[key] = detecciones[selections[key]]["color_ab"]

    label_map = {"team1": 0, "team2": 1, "referee": 2}
    n = len(detecciones)
    labels = np.full(n, 2, dtype=int)

    for idx, det in enumerate(detecciones):
        # portero -> mismo equipo que defensor (team1)
        if idx == selections.get("goalkeeper"):
            labels[idx] = 0
            det["group_label"] = 0
            det["semantic_label"] = "goalkeeper"
            det["assigned_name"] = MANUAL_GROUP_STYLES[0]["nombre"]
            continue
        ab = det["color_ab"]
        best_key, best_dist = None, float("inf")
        for k, ref_ab in refs.items():
            d = float(np.linalg.norm(ab - ref_ab))
            if d < best_dist:
                best_dist, best_key = d, k
        lbl = label_map[best_key]
        labels[idx] = lbl
        det["group_label"] = lbl
        det["semantic_label"] = best_key
        det["assigned_name"] = MANUAL_GROUP_STYLES.get(lbl, MANUAL_GROUP_STYLES[2])["nombre"]

    if debug:
        print(f"  Manual: refs={list(refs.keys())}")
        for k, ab in refs.items():
            print(f"    {k}: a*={ab[0]:.1f} b*={ab[1]:.1f}")

    return labels, {"modo": "manual_referencias"}


# ═══════════════════════════════════════════════════════════════════════════════
# RENDER FINAL
# ═══════════════════════════════════════════════════════════════════════════════

def _short_role(det, group_styles):
    lbl = det.get("group_label", 2)
    if det.get("semantic_label") == "goalkeeper":
        return "P"
    if group_styles is MANUAL_GROUP_STYLES:
        return "D" if lbl == 0 else "A" if lbl == 1 else "R"
    # auto
    return "A" if lbl == 0 else "B" if lbl == 1 else "R" if lbl == 2 else "P"


def render_resultado(frame_bgr, detecciones, group_styles):
    result = frame_bgr.copy()
    default = group_styles[max(group_styles.keys())]   # último (Otros)
    for det in detecciones:
        x1, y1, x2, y2 = det["box"]
        tx1, ty1, tx2, ty2 = det["torso_box_global"]
        cfg = group_styles.get(det.get("group_label"), default)
        fill = np.array(cfg["bgr"], dtype=np.uint8)
        region = result[y1:y2, x1:x2]
        if region.size > 0:
            tint = np.full_like(region, fill)
            result[y1:y2, x1:x2] = cv2.addWeighted(region, 0.72, tint, 0.28, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), cfg["bgr"], 4)
        cv2.rectangle(result, (tx1, ty1), (tx2, ty2), (255, 255, 255), 2)
        role = _short_role(det, group_styles)
        bg_x2 = min(result.shape[1] - 1, x1 + 24)
        bg_y2 = min(result.shape[0] - 1, y1 + 22)
        cv2.rectangle(result, (x1, y1), (bg_x2, bg_y2), cfg["bgr"], -1)
        cv2.putText(result, role, (x1+5, y1+17),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(result, role, (x1+5, y1+17),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (10, 10, 10), 1)
    return result


def mostrar_resultado_ui(result_img):
    window = "Resultado"
    panel = result_img.copy()
    cv2.rectangle(panel, (10, 10), (380, 58), (10, 14, 22), -1)
    panel = cv2.addWeighted(panel, 0.82, result_img, 0.18, 0)
    cv2.putText(panel, "Resultado  ENTER/ESC para cerrar", (22, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    while True:
        cv2.imshow(window, panel)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, 32, ord("q"), ord("Q"), 27):
            break
    cv2.destroyWindow(window)


# ═══════════════════════════════════════════════════════════════════════════════
# DEBUG VISUAL
# ═══════════════════════════════════════════════════════════════════════════════

def guardar_debug_detecciones(frame_bgr, detecciones, output_dir, group_styles,
                              prefix="debug"):
    """Imagen completa con bboxes y etiquetas."""
    os.makedirs(output_dir, exist_ok=True)
    img = frame_bgr.copy()
    default = group_styles[max(group_styles.keys())]
    for idx, det in enumerate(detecciones):
        x1, y1, x2, y2 = det["box"]
        cx1, cy1, cx2, cy2 = det["crop_box"]
        tx1, ty1, tx2, ty2 = det["torso_box_global"]
        cfg = group_styles.get(det.get("group_label", -1), default)
        cv2.rectangle(img, (x1,  y1),  (x2,  y2),  cfg["bgr"],     2)
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (0, 200, 255), 1)
        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (255, 0, 255), 1)
        role = _short_role(det, group_styles)
        text = f"J{idx:02d} {role}"
        cv2.putText(img, text, (x1, max(y1-6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, cfg["bgr"], 2)
    out = f"{output_dir}/{prefix}_detecciones.jpg"
    cv2.imwrite(out, img)
    print(f"  Debug detecciones -> {out}")


def _recortar_a_bbox(det, frame_bgr):
    """
    Recorta fg_mask_sr y body_mask_sr al área del bbox EXACTO de YOLO,
    devolviendo todo en el espacio de píxeles del bbox original.

    Retorna (bbox_crop, fg_mask_bbox, body_mask_bbox, body_rect_bbox).
    """
    bx1, by1, bx2, by2 = det["box"]
    cx1, cy1, cx2, cy2 = det["crop_box"]

    bbox_crop = frame_bgr[by1:by2, bx1:bx2].copy()
    bh, bw = bbox_crop.shape[:2]

    sr_h, sr_w = det["crop_sr_bgr"].shape[:2]
    crop_h, crop_w = cy2 - cy1, cx2 - cx1
    sy = sr_h / max(crop_h, 1)
    sx = sr_w / max(crop_w, 1)

    ox = max(0, int((bx1 - cx1) * sx))
    oy = max(0, int((by1 - cy1) * sy))
    ex = min(sr_w, ox + int(bw * sx))
    ey = min(sr_h, oy + int(bh * sy))

    def _crop(mask_sr):
        region = mask_sr[oy:ey, ox:ex]
        if region.size == 0:
            return np.zeros((bh, bw), dtype=np.uint8)
        return cv2.resize(region, (bw, bh), interpolation=cv2.INTER_NEAREST)

    fg_bbox   = _crop(det["fg_mask_sr"])
    body_bbox = _crop(det["torso_mask_sr"])

    tx1, ty1, tx2, ty2 = det["torso_rect_sr"]
    body_rect_bbox = [
        max(0,    int((tx1 - ox) / sx)),
        max(0,    int((ty1 - oy) / sy)),
        min(bw-1, int((tx2 - ox) / sx)),
        min(bh-1, int((ty2 - oy) / sy)),
    ]
    return bbox_crop, fg_bbox, body_bbox, body_rect_bbox


def guardar_debug_crops(detecciones, output_dir, frame_bgr, group_styles,
                        prefix="debug"):
    """
    Mosaico matplotlib (mismo estilo que la versión original) pero usando
    el bounding box EXACTO de YOLO en vez del crop expandido.

    4 columnas por fila:
      1. bbox exacto (sin píxeles extra de contexto)
      2. bbox exacto + rect ROI del torso (magenta)
      3. fg_mask grabcut recortada al bbox
      4. overlay rojo de la zona usada para color
    """
    os.makedirs(output_dir, exist_ok=True)
    if not detecciones:
        return

    n = len(detecciones)
    cols = 4
    fig, axes = plt.subplots(n, cols, figsize=(4 * cols, 2.9 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, det in enumerate(detecciones):
        bbox_crop, fg_bbox, body_bbox, body_rect = _recortar_a_bbox(det, frame_bgr)
        rx1, ry1, rx2, ry2 = body_rect

        ax0, ax1, ax2, ax3 = axes[idx]

        # Col 1: bbox exacto
        ax0.imshow(cv2.cvtColor(bbox_crop, cv2.COLOR_BGR2RGB))
        ax0.set_title(f"J{idx}", fontsize=9)
        ax0.axis("off")

        # Col 2: bbox exacto con rect ROI (magenta)
        bbox_rect = bbox_crop.copy()
        cv2.rectangle(bbox_rect, (rx1, ry1), (rx2, ry2), (255, 0, 255), 2)
        ax1.imshow(cv2.cvtColor(bbox_rect, cv2.COLOR_BGR2RGB))
        ax1.set_title(f"SR {det['sr_used']}", fontsize=9)
        ax1.axis("off")

        # Col 3: fg_mask recortada al bbox
        ax2.imshow(fg_bbox, cmap="gray")
        ax2.set_title(f"FG {det['fg_method']}", fontsize=9)
        ax2.axis("off")

        # Col 4: overlay rojo de zona usada para color
        overlay = bbox_crop.copy()
        red = np.full_like(overlay, (0, 0, 255))
        mb = body_bbox > 0
        if mb.any():
            overlay[mb] = cv2.addWeighted(bbox_crop, 0.45, red, 0.55, 0)[mb]
        a_val, b_val = det["color_ab"]
        role = _short_role(det, group_styles)
        ax3.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax3.set_title(
            f"{role}  {det['torso_method']}  {det['color_stats']['color_mode']}\n"
            f"a* {a_val:.1f}  b* {b_val:.1f}",
            fontsize=9,
        )
        ax3.axis("off")

    plt.tight_layout()
    out = f"{output_dir}/{prefix}_crops.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Debug crops -> {out}")


def graficar_nube(detecciones, labels, n_rechazadas, output_path, group_styles):
    """Scatter en a*b* con grupos finales."""
    arr = np.array([d["color_ab"] for d in detecciones], dtype=np.float32)
    a_vals, b_vals = arr[:, 0], arr[:, 1]

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.suptitle(f"Lab a*b*  n={len(labels)}  rej={n_rechazadas}", fontsize=11)

    default_cloud = CLOUD_GROUP_STYLES[2]
    default_grp   = group_styles[max(group_styles.keys())]

    for lbl in sorted(set(labels.tolist())):
        idxs = np.where(labels == lbl)[0]
        cfg       = group_styles.get(int(lbl), default_grp)
        cloud_cfg = CLOUD_GROUP_STYLES.get(int(lbl), default_cloud)
        for i in idxs:
            marker = "o" if detecciones[i]["torso_method"] == "grabcut" else "s"
            ax.scatter(a_vals[i], b_vals[i],
                       c=cloud_cfg["plot"], s=210,
                       edgecolors=cloud_cfg["edge"], linewidths=1.4,
                       marker=marker, alpha=0.96)
            ax.annotate(f"J{i}", (a_vals[i], b_vals[i]),
                        fontsize=7, ha="center", va="bottom",
                        xytext=(0, 5), textcoords="offset points")
        ax.scatter([], [], c=cloud_cfg["plot"], s=120,
                   edgecolors=cloud_cfg["edge"], linewidths=1.4,
                   label=f"{cfg['nombre']} (n={len(idxs)})")

    ax.scatter([], [], c="gray", marker="o", s=80, label="grabcut")
    ax.scatter([], [], c="gray", marker="s", s=80, label="rect")
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_title("Camisetas")
    ax.axhline(128, color="gray", lw=0.5, ls="--")
    ax.axvline(128, color="gray", lw=0.5, ls="--")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Nube -> {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

def procesar_imagen(img_in, output_dir, mode="auto_pantalon", debug=False):
    """
    Pipeline completo: detección -> color -> selección -> clustering -> output.

    Crea la siguiente estructura en output_dir:
        output_dir/
            resultado.jpg
            nube.png
            debug/                      (solo si debug=True)
                debug_detecciones.jpg
                debug_crops.png
    """
    print("=" * 72)
    if mode == "auto_pantalon":
        print("  VAR Pipeline | modo: AUTO (camiseta + pantalón)")
        group_styles = AUTO_GROUP_STYLES
    elif mode == "auto":
        print("  VAR Pipeline | modo: AUTO (solo torso)")
        group_styles = AUTO_GROUP_STYLES
    elif mode == "manual":
        print("  VAR Pipeline | modo: MANUAL (selección guiada)")
        group_styles = MANUAL_GROUP_STYLES
    else:
        raise ValueError(f"Modo desconocido: {mode}")
    print("=" * 72)

    os.makedirs(output_dir, exist_ok=True)
    debug_dir = os.path.join(output_dir, "debug")

    # ─── 1. Cargar modelos ─────────────────────────────────────────────────
    print("\n[1] Cargando detector y super-res...")
    detector = YOLO(DET_MODEL_PATH)
    sr_engine, sr_backend = cargar_superres()
    print(f"    Detector  : {DET_MODEL_PATH}")
    print(f"    SR backend: {sr_backend}")

    frame_bgr = cv2.imread(img_in)
    if frame_bgr is None:
        raise IOError(f"No se pudo abrir: {img_in}")
    h_img, w_img = frame_bgr.shape[:2]
    print(f"    Imagen    : {w_img}x{h_img}px")

    # ─── 2. Detectar ───────────────────────────────────────────────────────
    print("\n[2] Detectando jugadores...")
    res = detector.predict(frame_bgr, classes=[0], conf=DET_CONF,
                           imgsz=DET_IMGSZ, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        print("    Sin detecciones.")
        return

    detecciones = []
    n_rechazadas = 0
    for i in range(len(res.boxes)):
        box = list(map(int, res.boxes[i].xyxy[0]))
        conf = float(res.boxes[i].conf[0])
        valida, motivo = es_box_valida(box, h_img, w_img)
        if not valida:
            n_rechazadas += 1
            if debug:
                print(f"    [RECHAZADA] {i:02d}: {motivo}")
            continue
        detecciones.append({"box": box, "conf": conf, "yolo_idx": i})
    print(f"    Bboxes válidas: {len(detecciones)} (rechazadas:{n_rechazadas})")

    # ─── 3. Deduplicar ─────────────────────────────────────────────────────
    print("\n[3] Deduplicando...")
    n_antes = len(detecciones)
    detecciones = deduplicar_detecciones(detecciones, debug=debug)
    n_dedup = n_antes - len(detecciones)
    n_rechazadas += n_dedup
    print(f"    Tras deduplicación: {len(detecciones)} (removidas:{n_dedup})")

    # ─── 4. Procesar cada bbox ─────────────────────────────────────────────
    print("\n[4] Extrayendo región y color...")
    validas = []
    for idx, det in enumerate(detecciones):
        if debug:
            print(f"    J{idx} box={det['box']}")
        d = procesar_bbox(frame_bgr, det, sr_engine, sr_backend, modo=mode)
        if d is None:
            n_rechazadas += 1
            continue
        validas.append(d)
    detecciones = validas
    print(f"    Con color válido: {len(detecciones)}")

    if len(detecciones) < 4:
        print("    Insuficientes detecciones.")
        return

    # ─── 5. Selección manual ───────────────────────────────────────────────
    if mode in ("auto", "auto_pantalon"):
        print("\n[5] Seleccionando portero y árbitro...")
        sel = seleccionar_refs_auto_ui(frame_bgr, detecciones)
        ref_txt = f"J{sel['referee']}" if sel["referee"] is not None else "omitido"
        print(f"    Portero <- J{sel['goalkeeper']} | Árbitro <- {ref_txt}")

        print("\n[6] Clasificación automática...")
        labels, info = auto_clasificar_equipos(
            detecciones,
            goalkeeper_idx=sel["goalkeeper"],
            referee_idx=sel["referee"],
            debug=debug,
        )
    else:  # manual
        print("\n[5] Seleccionando referencias (defensor/portero/atacante/árbitro)...")
        sel = seleccionar_refs_manual_ui(frame_bgr, detecciones)
        print("    Selecciones:")
        for k, v in sel.items():
            print(f"      {k}: J{v}" if v is not None else f"      {k}: omitido")

        print("\n[6] Clasificación por referencias...")
        labels, info = manual_clasificar_equipos(detecciones, sel, debug=debug)

    print("    Resultado:")
    unique, counts = np.unique(labels, return_counts=True)
    for lbl, cnt in zip(unique, counts):
        nombre = group_styles.get(int(lbl), {"nombre": "?"})["nombre"]
        print(f"      {nombre}: {cnt}")

    # ─── 7. Render y mostrar ───────────────────────────────────────────────
    result = render_resultado(frame_bgr, detecciones, group_styles)
    print("\n[7] Mostrando resultado en la UI (Enter/ESC para cerrar)...")
    try:
        mostrar_resultado_ui(result)
    except Exception as e:
        print(f"    (UI no disponible: {e})")

    # ─── 8. Guardar archivos en output_dir ────────────────────────────────
    print(f"\n[8] Guardando resultados en {output_dir}/...")
    out_img = os.path.join(output_dir, "resultado.jpg")
    cv2.imwrite(out_img, result)
    print(f"  Resultado -> {out_img}")

    out_nube = os.path.join(output_dir, "nube.png")
    graficar_nube(detecciones, labels, n_rechazadas, out_nube, group_styles)

    if debug:
        print(f"\n[DEBUG] Guardando visualizaciones en {debug_dir}/...")
        guardar_debug_detecciones(frame_bgr, detecciones, debug_dir, group_styles)
        guardar_debug_crops(detecciones, debug_dir, frame_bgr, group_styles)

    print("\n" + "=" * 72)
    print("  Pipeline completado")
    print("=" * 72)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VAR Pipeline unificado: clasifica jugadores en imágenes de fútbol",
    )
    parser.add_argument("-i", "--input", required=True,
                        help="Imagen de entrada")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Carpeta de salida (default: salida_<nombre_imagen>/)")
    parser.add_argument("--mode", choices=["auto_pantalon", "auto", "manual"],
                        default="auto_pantalon",
                        help="Modo de procesamiento (default: auto_pantalon)")
    parser.add_argument("--debug", action="store_true",
                        help="Genera carpeta debug/ con visualizaciones")
    args = parser.parse_args()

    if args.output_dir is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        args.output_dir = f"salida_{base}"

    try:
        procesar_imagen(args.input, args.output_dir,
                        mode=args.mode, debug=args.debug)
    except Exception as exc:
        print(f"\nError: {exc}")
        raise


if __name__ == "__main__":
    main()