"""Motor del pipeline de visión de Sentinel SST.

Arquitectura asíncrona para que el video se vea fluido aunque el análisis
sea costoso (YOLO en CPU):

  - El hilo de captura lee frames y los publica de inmediato (~30 fps) con el
    overlay del último análisis: el video nunca se congela.
  - Un hilo worker consume frames de una cola (maxsize=1), ejecuta la
    detección EPP y actualiza el overlay y el reporte cuando termina.
  - Video: hilo dedicado reproduce frames a velocidad real (fluido);
    solo encola análisis cuando hay movimiento (MOG2) o si pasa demasiado
    tiempo desde el último análisis.
  - Alineación de cajas: cada frame publicado usa el análisis del frame que
    corresponde a ESE índice (retardo VIDEO_LAG_FRAMES). Para no dibujar
    "personas fantasma" tras cortes de montaje, el análisis SOLO se aplica a
    frames del MISMO plano (comparación de firmas de escena 16x12).
"""

import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.cv_engine.classifier import Classifier
from src.cv_engine.capture import Capture
from src.cv_engine.ppe import PPEDetector, ITEM_ABBR
from src.cv_engine.vehicles import VehicleDetector
from src.cv_engine.ffmpeg_reader import FFmpegReader
from src.backend.services.event_service import event_service
from config.settings import (
    CAMERA_SOURCE,
    DEFAULT_VIDEO_PATH,
    PPE_ITEMS,
    REQUIRED_PPE,
    SNAPSHOTS_DIR,
    SNAPSHOT_QUALITY,
    STREAM_WIDTH,
    VIDEO_EVENT_COOLDOWN_SECONDS,
    VIDEO_LAG_FRAMES,
    VIDEO_MOTION_SCALE,
    VIDEO_MOTION_THRESHOLD,
    VIDEO_REANALYZE_SECONDS,
    VIDEO_SCENE_MAD_THRESHOLD,
    VIDEO_SCENE_MATCH_WINDOW,
)

_OVERLAY_MAX_AGE = 10.0         # se dejan de dibujar cajas si el análisis es más viejo

# Suavizado temporal de cumplimiento de EPP por persona.
# Un análisis suelto (frame perdido, oclusión por la máquina, resolución baja)
# ya NO cambia la clasificación de golpe: se vota sobre las últimas N análisis
# y solo se confirma "falta" si hay evidencia recurrente y mayoritaria.
# Se usa histéresis (margen de votos) para evitar el parpadeo entre estados.
_TRACK_MATCH_RATIO = 0.28       # distancia máxima de match (fracción de la altura)
_TRACK_HISTORY = 20             # últimas N análisis para votar
_TRACK_MIN_HIST = 6             # mínimo de análisis antes de confirmar (anti parpadeo)
_TRACK_PRESENT_MIN = 0.60       # fracción para dar el EPP por presente
# El modelo EPP (SH17) no tiene clases negativas: "falta" se infiere de que el
# modelo NO detectó el EPP puesto (ver ANCHOR_CLASSES en ppe.py), no de una
# clase que confirme explícitamente la ausencia. Medido sobre video real de
# este proyecto (persona quieta, misma toma, sin moverse): el modelo solo
# detecta el chaleco puesto en 29-86% de los frames y el casco puesto en
# 16-82% según la escena — es decir, "no detectado en este frame" es RUIDO
# normal del modelo, no evidencia de ausencia. Con el umbral simétrico de
# antes (0.60, heredado del modelo viejo que sí tenía clase negativa) se
# generaban cientos de falsas alertas de "falta casco/chaleco/gafas" sobre
# personas que sí los llevaban puestos. Ahora "falta" exige que el EPP NO
# se detecte en la gran mayoría de los análisis: muy por encima del peor
# recall medido, para que solo dispare cuando de verdad no está.
_TRACK_MISSING_MIN = 0.85       # fracción de "no detectado" para confirmar que falta
_TRACK_MISSING_MARGIN = 3       # votos "falta" > votos "presente" + ventaja
_TRACK_TTL_SECONDS = 15.0   # cuánto se recuerda a una persona sin nuevas detecciones

_tracks = []


def _match_track(person, sig):
    """Encuentra el track más cercano a la persona (misma persona entre análisis).

    Un track solo es candidato si es del MISMO plano que el frame actual (misma
    firma de escena, ver _frame_signature/_scene_different). Sin este chequeo,
    un corte de montaje entre dos personas distintas encuadradas de forma
    parecida (p.ej. dos planos cerrados de entrevista) se fusiona en el mismo
    track por pura cercanía de posición: el historial de votos termina
    mezclando la evidencia de dos trabajadores distintos y el suavizado
    "parpadea" entre sus EPP reales en vez de filtrar ruido.
    """
    best, best_d2 = None, None
    px, py = person["center"]
    ph = person["bbox"][3] - person["bbox"][1]
    for tr in _tracks:
        if _scene_different(sig, tr.get("sig")):
            continue
        tx, ty = tr["center"]
        d2 = (px - tx) ** 2 + (py - ty) ** 2
        threshold = (_TRACK_MATCH_RATIO * max(ph, tr["height"])) ** 2
        if d2 <= threshold and (best_d2 is None or d2 < best_d2):
            best_d2, best = d2, tr
    return best


def _smooth_persons(persons, sig=None):
    """Agrega los análisis del mismo trabajador en el tiempo (voto mayoritario).

    Cada persona conserva un historial de evidencia por ítem (True/False/None).
    Se confirma:
      - presente   si la mayoría dice presente (>= _TRACK_PRESENT_MIN)
      - faltante   si hay NO-* recurrente (>= _TRACK_MISSING_MIN) y supera al presente
      - pendiente  si la evidencia es insuficiente (menos análisis que _TRACK_MIN_HIST)
    Devuelve personas con items/status ya suavizados.
    """
    now = time.time()
    out = []
    for raw in persons:
        tr = _match_track(raw, sig)
        if tr is None:
            tr = {
                "center": list(raw["center"]),
                "height": raw["bbox"][3] - raw["bbox"][1],
                "history": deque(maxlen=_TRACK_HISTORY),
                "sig": sig,
            }
            _tracks.append(tr)
        else:
            tr["center"] = [
                (tr["center"][0] + raw["center"][0]) / 2,
                (tr["center"][1] + raw["center"][1]) / 2,
            ]
            tr["height"] = 0.8 * tr["height"] + 0.2 * (raw["bbox"][3] - raw["bbox"][1])
            tr["sig"] = sig
        tr["history"].append(raw["items"])
        tr["last_ts"] = now

        items = {}
        for item in REQUIRED_PPE:
            votes = [h.get(item) for h in tr["history"]]
            n = len(votes)
            present_votes = sum(1 for v in votes if v is True)
            missing_votes = sum(1 for v in votes if v is False)
            need_missing = max(int(round(n * _TRACK_MISSING_MIN)), 1)
            if n >= _TRACK_MIN_HIST \
                    and missing_votes >= need_missing \
                    and missing_votes >= present_votes + _TRACK_MISSING_MARGIN:
                items[item] = False
            elif n >= _TRACK_MIN_HIST \
                    and present_votes / n >= _TRACK_PRESENT_MIN \
                    and present_votes > missing_votes + _TRACK_MISSING_MARGIN:
                items[item] = True
            else:
                items[item] = None

        person = dict(raw)
        person.update({
            "items": items,
            "present": [k for k, v in items.items() if v is True],
            "missing": [k for k, v in items.items() if v is False],
            "pending": [k for k, v in items.items() if v is None],
            "status": _ppe._status_for_items(items),
        })
        out.append(person)

    _tracks[:] = [t for t in _tracks if now - t.get("last_ts", 0) < _TRACK_TTL_SECONDS]
    return out


# ----------------------------------------------------------- análisis (lento)

_frame = None
_lock = threading.Lock()

_overlay_lock = threading.Lock()
_overlay = {"persons": [], "vehicles": [], "report": None, "ts": 0.0}
_analysis_queue = queue.Queue(maxsize=1)

# Resultado de análisis por índice de frame del video: {pos: (ts, persons, sig)}.
# sig = firma de escena del frame analizado (16x12 grayscale).
_frame_persons = {}

# Buffer de frames del video (hasta 2x el retardo): guarda (pos, frame, sig).
_frame_buffer = deque(maxlen=VIDEO_LAG_FRAMES * 2 + 8)

# Guard del reproductor: cada llamada a start_video_processing crea un token.
# Si llega otro video, el reproductor con token anterior termina solo.
_video_token = None
_video_token_lock = threading.Lock()

_ppe = None
_classifier = None
_vehicles = None
_autoloaded = False
_source = {"kind": "camera"}
_camera_error = False
_video = {
    "active": False,
    "kind": None,
    "pos": 0,
    "total": 0,
    "fps": 0.0,
    "done": False,
    "path": None,
}

# Dedup de eventos por celda de la imagen (evita llenar la BD de duplicados).
_event_cell_last = {}

# Nombre del archivo de la última foto analizada (para trazabilidad de eventos).
_photo_name = None


def _current_source_label():
    """Nombre legible del origen que está generando el análisis actual.

    Se guarda en cada evento para poder saber, desde el panel de "Eventos
    recientes", si vino de la cámara, de qué video, o de qué foto subida.
    """
    kind = _source.get("kind")
    if kind == "video":
        path = _video.get("path")
        return Path(path).name if path else "video"
    if kind == "photo":
        return _photo_name or "foto"
    if kind == "camera":
        return "cámara"
    return kind or "desconocido"


def _with_source(events, pos=None):
    """Agrega el origen y, si es un video, el segundo EXACTO donde ocurrió
    el evento (para poder relacionar evidencia + fila de la tabla + el
    instante real del video, no solo la hora de reloj del servidor).

    Usa `pos` (el índice del frame que se analizó, recibido de la cola de
    análisis) en vez de la posición de reproducción actual: el análisis es
    asíncrono, así que para cuando el evento se guarda el video ya avanzó.
    """
    if not events:
        return events
    label = _current_source_label()
    video_time = None
    if _source.get("kind") == "video" and pos is not None:
        fps = _video.get("fps") or 0
        if fps:
            video_time = round(pos / fps, 1)
    return [{**ev, "source": label, "video_time": video_time} for ev in events]


def _empty_report():
    return {
        "mode": "ppe",
        "total_persons": 0,
        "safe": 0,
        "partial": 0,
        "unsafe": 0,
        "unknown": 0,
        "items": {},
        "updated_at": 0,
    }


_overlay["report"] = _empty_report()


def init_engine():
    global _ppe, _classifier, _vehicles
    _ppe = PPEDetector()
    _classifier = Classifier()
    _vehicles = VehicleDetector()
    threading.Thread(target=_camera_loop, daemon=True).start()
    threading.Thread(target=_analysis_loop, daemon=True).start()


def autoload_video():
    """Carga el video por defecto al iniciar el servidor (si existe)."""
    global _autoloaded
    if _autoloaded:
        return
    _autoloaded = True
    if DEFAULT_VIDEO_PATH and DEFAULT_VIDEO_PATH.exists():
        print("autoload video:", DEFAULT_VIDEO_PATH.name)
        start_video_processing(DEFAULT_VIDEO_PATH)


def fit_width(frame, max_width=STREAM_WIDTH):
    """Reduce un frame para que no supere max_width de ancho (mantiene aspecto)."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(frame, (max_width, int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def _frame_signature(frame):
    """Firma de escena compacta: 16x12 gris. Permite saber si dos frames son el MISMO plano."""
    small = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA)


def _scene_different(sig_a, sig_b):
    """True si los frames pertenecen a planos distintos (corte de montaje)."""
    if sig_a is None or sig_b is None:
        return False
    return float(np.mean(np.abs(sig_a.astype(np.float32) - sig_b.astype(np.float32)))) \
        > VIDEO_SCENE_MAD_THRESHOLD


def _save_snapshot(frame):
    """Guarda el frame como imagen de evidencia y devuelve su nombre o None."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"event_{int(time.time() * 1000)}.jpg"
    path = SNAPSHOTS_DIR / name
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_QUALITY])
    if ok:
        path.write_bytes(buf.tobytes())
        return name
    return None


_EVIDENCE_COLORS = {
    "critical": (70, 70, 230),
    "high": (40, 200, 255),
    "moderate": (0, 200, 200),
    "low": (150, 150, 150),
}


_RISK_STATUS_WORD = {"critical": "SIN EPP", "high": "FALTA", "moderate": "AVISO", "low": "INFO"}


def _short_caption(ev):
    """Versión corta y con el MISMO vocabulario del overlay de video (palabra
    de estado + abreviaturas de EPP), para que la foto, el video en vivo y la
    tabla se lean como un solo sistema y no como tres formatos distintos.

    El detalle completo (nombres completos, qué sí tiene) vive en la columna
    "Descripción" de la tabla, que siempre acompaña a la foto.
    """
    word = _RISK_STATUS_WORD.get(ev.get("risk_level"), "")
    missing = ev.get("missing") or []
    abbrs = ",".join(ITEM_ABBR.get(m, m[:2].upper()) for m in missing)
    caption = f"{word}: {abbrs}" if abbrs else word
    if ev.get("video_time") is not None:
        m, s = divmod(int(ev["video_time"]), 60)
        caption += f"   video {m}:{s:02d}"
    return caption


def _pixelate_region(frame, x1, y1, x2, y2, blocks=9):
    """Pixela (no desenfoca) una región: se ve claramente "anonimizado a
    propósito", no un borrón de cámara. Se usa para la cara en la evidencia
    guardada -- "privacidad desde el diseño" (ver docs/01-requisitos-negocio.md,
    punto 4: "desidentificación antes de la decisión"). Solo afecta la FOTO
    archivada, nunca el video en vivo que sigue el responsable SST.
    """
    rw, rh = x2 - x1, y2 - y1
    if rw < 4 or rh < 4:
        return
    roi = frame[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(blocks, 1), max(int(blocks * rh / rw), 1)), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)


def _draw_event_evidence(frame, ev):
    """Resalta EN LA FOTO a la persona de este evento, con una referencia
    breve al motivo (el detalle completo va en la tabla, no aquí).

    El sistema debe ser auditable: la caja marca SIN AMBIGÜEDAD a quién
    corresponde el evento (person_bbox de ESA persona, no de todo el
    frame). El texto se reduce a una franja delgada y translúcida al pie
    de la imagen para no tapar la escena ni a la persona.
    """
    out = frame.copy()
    bbox = ev.get("person_bbox")
    color = _EVIDENCE_COLORS.get(ev.get("risk_level"), (40, 200, 255))
    h, w = out.shape[:2]
    if bbox and any(bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w - 1), min(y2, h - 1)

        head = ev.get("head_center")
        if head:
            # Punto real de cabeza/rostro detectado por el modelo (ver
            # head_center en ppe.py): se pixela un cuadro centrado ahí, del
            # tamaño de una cabeza real, no una proporción del bbox.
            hcx, hcy = int(head[0]), int(head[1])
            r = max(int((x2 - x1) * 0.22), 12)
            _pixelate_region(out, max(hcx - r, 0), max(hcy - r, 0),
                              min(hcx + r, w - 1), min(hcy + r, h - 1))
        else:
            # Sin ancla detectada: el bbox trae un estiramiento hacia arriba
            # (PPE_PERSON_TOP_EXPAND) para el casco, así que la cabeza real
            # queda más abajo que "el borde superior" -- se aproxima la
            # banda 15%-35% de la altura en vez de 0%-22% (eso tapaba cielo,
            # no cara, cuando se verificó visualmente).
            bh = y2 - y1
            fy1, fy2 = y1 + int(bh * 0.15), y1 + int(bh * 0.35)
            if fy2 - fy1 > 3:
                _pixelate_region(out, x1, fy1, x2, fy2)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)

    caption = _short_caption(ev)
    if caption:
        bar_h = 30
        overlay = out.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
        cv2.putText(out, caption, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _with_snapshots(events, frame):
    """Adjunta a CADA evento su propia imagen de evidencia.

    Antes se guardaba UNA foto cruda compartida entre todos los eventos del
    mismo frame: si dos personas incumplían a la vez, ambos eventos
    apuntaban a la misma imagen genérica y no se podía saber, mirando solo
    la evidencia, a quién ni por qué correspondía cada alerta. Ahora cada
    evento guarda su propio recorte con SU persona y motivo marcados.
    """
    if not events:
        return events
    out = []
    for ev in events:
        annotated = _draw_event_evidence(frame, ev)
        snap = _save_snapshot(annotated)
        out.append({**ev, "snapshot": snap} if snap else ev)
    return out


def _filter_event_spam(events):
    """Descarta eventos repetidos en la misma zona de la imagen (ventana de segundos)."""
    if not events:
        return events
    now = time.time()
    kept = []
    for ev in events:
        bbox = ev.get("person_bbox") or [0, 0, 0, 0]
        cell = (int(bbox[0]) // 80, int(bbox[1]) // 80, int(bbox[2]) // 80, int(bbox[3]) // 80,
                ev.get("type", ""))
        last = _event_cell_last.get(cell, 0.0)
        if now - last < VIDEO_EVENT_COOLDOWN_SECONDS:
            continue
        _event_cell_last[cell] = now
        kept.append(ev)
    return kept


# ----------------------------------------------------------- análisis (lento)

def _analysis_loop():
    global _overlay
    while True:
        item = _analysis_queue.get()
        if item is None:
            continue
        frame, pos, sig = item
        try:
            persons = _smooth_persons(_ppe.analyze(frame), sig)
            vehicles = _vehicles.analyze(frame)

            events = _classifier.classify(persons)
            events += _classifier.classify_ppe(persons)
            events = _filter_event_spam(events)
            events = _with_source(events, pos)
            events = _with_snapshots(events, frame)
            if events:
                event_service.process_events(events)

            report = _ppe.compliance_report(persons)
            with _overlay_lock:
                _overlay = {
                    "persons": persons,
                    "vehicles": vehicles,
                    "report": report,
                    "ts": time.time(),
                }
                if pos is not None:
                    _frame_persons[pos] = (time.time(), persons, sig, vehicles)
        except Exception as exc:
            print("error en análisis:", exc)


def _analyze_sync(frame):
    """Análisis + eventos + reporte, devuelve (persons, report)."""
    persons = _ppe.analyze(frame)
    vehicles = _vehicles.analyze(frame)
    events = _classifier.classify(persons)
    events += _classifier.classify_ppe(persons)
    events = _filter_event_spam(events)
    events = _with_source(events)
    events = _with_snapshots(events, frame)
    if events:
        event_service.process_events(events)
    report = _ppe.compliance_report(persons)
    with _overlay_lock:
        _overlay = {
            "persons": persons,
            "vehicles": vehicles,
            "report": report,
            "ts": time.time(),
        }
    return persons, vehicles, report


# --------------------------------------------------- captura fluida (rápida)

def _draw_overlay(frame):
    """Dibuja las detecciones si el análisis es reciente (< _OVERLAY_MAX_AGE)."""
    with _overlay_lock:
        persons = _overlay["persons"]
        vehicles = _overlay["vehicles"]
        ts = _overlay["ts"]
    if not ts or (time.time() - ts) > _OVERLAY_MAX_AGE:
        return frame
    frame = _ppe.draw(frame, persons)
    return _vehicles.draw(frame, vehicles)


def _try_enqueue(frame, pos=None, sig=None):
    try:
        _analysis_queue.put_nowait((frame, pos, sig))
    except queue.Full:
        pass


def _analysis_age():
    with _overlay_lock:
        ts = _overlay["ts"]
    return time.time() - ts if ts else 999.0


_CAMERA_FROZEN_TIMEOUT = 8.0  # segundos con el MISMO frame antes de forzar reconexión


def _camera_loop():
    """Lee la cámara y publica frames.

    Además de detectar lecturas que fallan (raw is None), detecta cámaras
    "pegadas": tras suspender el equipo (cerrar la tapa) algunos drivers de
    webcam en Windows siguen devolviendo `read() -> True` indefinidamente
    pero con el mismo frame congelado -- eso no dispara ningún error normal,
    así que se compara la firma de escena para notar si de verdad cambia.
    """
    global _frame, _camera_error
    cap = None
    last_sig = None
    last_change_ts = time.time()
    while True:
        if _source["kind"] != "camera":
            if cap is not None:
                cap.release()
                cap = None
            time.sleep(0.2)
            continue

        if cap is None or not cap.is_open():
            try:
                cap = Capture(source=CAMERA_SOURCE).open()
            except Exception:
                cap = None
            if cap is None:
                _camera_error = True
                time.sleep(1.5)
                continue
            _camera_error = False
            last_sig = None
            last_change_ts = time.time()

        try:
            raw = cap.read()
        except Exception:
            cap = None
            _camera_error = True
            continue

        if raw is None:
            cap = None
            _camera_error = True
            time.sleep(1.0)
            continue

        sig = _frame_signature(raw)
        now = time.time()
        if last_sig is None or _scene_different(sig, last_sig):
            last_sig = sig
            last_change_ts = now
        elif now - last_change_ts > _CAMERA_FROZEN_TIMEOUT:
            cap.release()
            cap = None
            _camera_error = True
            last_sig = None
            time.sleep(1.0)
            continue

        out = fit_width(raw)
        with _lock:
            _frame = _draw_overlay(out)

        _try_enqueue(out, sig=sig)
        time.sleep(0.01)


# --------------------------------------------------------------- video

def _token_valid(token):
    """¿Este token es todavía el reproductor activo?"""
    with _video_token_lock:
        return _video_token == token


def start_video_processing(path):
    """Reproduce el video fluido con las cajas alineadas al frame mostrado.

    - Lee frames a toda velocidad via ffmpeg pipe y los guarda en un buffer.
    - Publica en el stream el frame CON RETRASO (VIDEO_LAG_FRAMES) a velocidad
      real: el análisis de ese frame ya está terminado cuando sale en pantalla.
    - Las cajas del frame mostrado solo se dibujan si son del MISMO plano
      (mismo análisis cercano también del mismo plano).
    """
    global _video_token
    with _video_token_lock:
        _video_token = str(uuid.uuid4())
        token = _video_token

    def run_reader():
        global _frame
        bgs = cv2.createBackgroundSubtractorMOG2(
            history=100, varThreshold=30, detectShadows=False
        )
        motion_th = threading.Thread(
            target=_video_motion_loop, args=(bgs, token), daemon=True
        )
        motion_th.start()

        try:
            cap = FFmpegReader(path)
        except Exception as exc:
            print("error abriendo video:", exc)
            _video.update(active=False, done=True)
            with _video_token_lock:
                if _video_token == token:
                    _video_token = None
            return

        total = cap.total
        fps = cap.fps
        pos = 0
        _video.update(active=True, kind="video", pos=0, total=total, fps=fps,
                      done=False, path=str(path))
        _source["kind"] = "video"
        _camera_error = False

        frame_interval = 1.0 / fps
        play_start = time.time() + VIDEO_LAG_FRAMES * frame_interval

        while True:
            if not _token_valid(token) or _source["kind"] != "video":
                break
            ok, frame = cap.read()
            if not ok:
                break
            pos += 1
            _video["pos"] = pos
            sig = _frame_signature(frame)
            _store_buffered(pos, frame, sig)

            # Publica solo si el frame a mostrar ya tiene análisis disponible.
            pos_pub = pos - VIDEO_LAG_FRAMES
            if pos_pub >= 1:
                while time.time() < play_start + (pos - VIDEO_LAG_FRAMES) * frame_interval:
                    time.sleep(0.002)
                publish(token, pos_pub)

        # Catch-up: saca los frames restantes del buffer a ritmo real.
        while _frame_buffer and _token_valid(token):
            pos_pub, _f, _s = _frame_buffer[0]
            publish(token, pos_pub)
            if len(_frame_buffer) == 1:
                _frame_buffer.popleft()
                break
            _frame_buffer.popleft()
            while time.time() < play_start + pos_pub * frame_interval:
                time.sleep(0.002)

        cap.release()
        _frame_buffer.clear()
        with _overlay_lock:
            _frame_persons.clear()
        _video.update(active=False, done=True, pos=pos)
        _source["kind"] = "video"  # el último frame queda en pantalla

    threading.Thread(target=run_reader, daemon=True).start()


def publish(token, pos_pub):
    """Publica el frame de índice pos_pub con las cajas de SU análisis.

    Las cajas solo se dibujan si el frame mostrado es del mismo plano que el
    análisis (firma de escena similar): un corte de montaje borra las cajas
    fantasma inmediatamente.
    """
    global _frame
    with _video_token_lock:
        if _video_token != token:
            return
    item = _get_buffered(pos_pub)
    if item is None:
        return
    raw, sig = item
    persons, vehicles = _persons_for(pos_pub, sig)
    out = _ppe.draw(raw, persons) if persons else raw
    if vehicles:
        out = _vehicles.draw(out, vehicles)
    with _lock:
        _frame = out


def _store_buffered(pos, frame, sig):
    _frame_buffer.append((pos, frame, sig))


def _get_buffered(pos):
    for p, f, s in _frame_buffer:
        if p == pos:
            return (f, s)
    return None


def _persons_for(pos, sig):
    """Análisis para pos: exacto, o el mismo plano más cercano hacia atrás.

    Devuelve (persons, vehicles) -- ambos alineados al mismo frame/plano.
    """
    with _overlay_lock:
        # 1) análisis EXACTO del frame mostrado
        entry = _frame_persons.get(pos)
        if entry is not None:
            ts, persons, sig_a, vehicles = entry
            if time.time() - ts <= _OVERLAY_MAX_AGE:
                if not _scene_different(sig, sig_a):
                    return persons, vehicles
        # 2) más cercano hacia atrás, solo si es el MISMO plano
        best, best_vehicles = None, None
        best_dist = None
        for p, (ts, persons, sig_a, vehicles) in _frame_persons.items():
            if not (0 <= pos - p <= VIDEO_SCENE_MATCH_WINDOW):
                continue
            if time.time() - ts > _OVERLAY_MAX_AGE:
                continue
            if _scene_different(sig, sig_a):
                continue
            if best_dist is None or (pos - p) < best_dist:
                best_dist = pos - p
                best, best_vehicles = persons, vehicles
        return best, best_vehicles


def _video_motion_loop(bgs, token):
    """Decide cuándo encolar análisis: actividad (MOG2) o análisis muy viejo.

    MOG2 se aplica sobre la miniatura x0.2 del frame (192x108): mucho más
    barato que sobre el frame completo y suficiente para detectar actividad.
    """
    while _token_valid(token):
        if _source["kind"] != "video":
            time.sleep(0.05)
            continue
        if _frame_buffer:
            latest_pos, latest_frame, latest_sig = _frame_buffer[-1]
            small = cv2.resize(latest_frame, (0, 0),
                               fx=VIDEO_MOTION_SCALE, fy=VIDEO_MOTION_SCALE)
            fg = bgs.apply(small)
            motion_px = cv2.countNonZero(fg)
            has_motion = motion_px > VIDEO_MOTION_THRESHOLD
            is_stale = _analysis_age() > VIDEO_REANALYZE_SECONDS
            if has_motion or is_stale:
                _try_enqueue(latest_frame, latest_pos, latest_sig)
        time.sleep(0.03)


def process_photo(data: bytes, filename: str = None):
    """Decodifica una foto, la analiza y la deja en el stream."""
    global _frame, _photo_name
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "error": "Imagen no válida"}
    _source["kind"] = "photo"
    _photo_name = filename
    img = fit_width(img)
    persons, vehicles, _ = _analyze_sync(img)
    out = _ppe.draw(img, persons)
    out = _vehicles.draw(out, vehicles)
    with _lock:
        _frame = out
    return {"ok": True}


# -------------------------------------------------------------------- acceso

def set_source(kind):
    valid = {"camera", "video", "photo"}
    if kind not in valid:
        return {"ok": False, "error": f"Fuente no válida: {kind}"}
    _source["kind"] = kind
    return {"ok": True, "source": kind}


def restart_video():
    """Reinicia el video actual (para volver a empezar)."""
    path = _video.get("path")
    if path and Path(path).exists():
        start_video_processing(path)
        return {"ok": True}
    return {"ok": False, "error": "No hay video cargado"}


def get_frame():
    with _lock:
        return _frame


def get_report():
    with _overlay_lock:
        report = dict(_overlay["report"])
        persons = list(_overlay["persons"])
        vehicles = list(_overlay["vehicles"])
    report["persons"] = persons
    report["items_def"] = list(PPE_ITEMS)
    report["vehicles"] = vehicles
    return report


def reset_state():
    """Limpia el dedup de eventos en memoria (usado al reiniciar la demo)."""
    _event_cell_last.clear()


def get_processing():
    global _camera_error
    with _overlay_lock:
        analysis_ts = _overlay["ts"]
    return {
        "source": _source["kind"],
        "camera_error": _camera_error,
        "analysis_ts": analysis_ts,
        "video": dict(_video),
    }