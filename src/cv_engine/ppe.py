"""Detección de elementos de protección personal (EPP) sobre el video.

Pipeline:
    YOLO (modelo SH17: helmet, safety-vest, gloves, glasses, + partes del
    cuerpo como head/face/hands que sirven de "ancla" para inferir ausencia)
    -> se asocian los EPP y sus anclas a cada persona según su posición
    -> cada persona queda clasificada como safe / partial / unsafe
    -> overlay coloreado + etiqueta sobre el frame
"""

import time
import cv2
import numpy as np
import torch

from ultralytics import YOLO

from config.settings import (
    BODY_MODEL_NAME,
    CONFIDENCE_THRESHOLD,
    RISK_IOU_THRESHOLD,
    PPE_MODEL_PATH,
    PERSON_CONFIDENCE,
    REQUIRED_PPE,
    PPE_CONFIDENCE_THRESHOLD,
    PPE_BOX_SIDE_EXPAND,
    PPE_BOX_TOP_EXPAND,
    PPE_BOX_BOTTOM_EXPAND,
    PPE_INFER_SIZE,
    PPE_PERSON_TOP_EXPAND,
    PPE_ITEMS,
)

# Nombre amigable en español para las etiquetas sobre el video (los "items"
# internos usan el nombre de clase crudo del modelo, p.ej. "safety-vest").
FRIENDLY_LABELS = {item["key"]: item["label"] for item in PPE_ITEMS}

# Abreviatura de 2 letras -- se usa solo como respaldo si algún ítem no
# tiene ícono dibujado (ver _draw_item_icon), o en la foto de evidencia.
ITEM_ABBR = {
    "helmet": "Cs",
    "safety-vest": "Ch",
    "gloves": "Gu",
    "glasses": "Ga",
}


def _draw_item_icon(frame, key, x, y, size, color=(255, 255, 255)):
    """Silueta simple del EPP dentro del chip -- se reconoce de un vistazo,
    más rápido que leer una abreviatura de texto (dibujado con primitivas de
    OpenCV: no hay soporte de iconos/emoji reales sobre un frame de video)."""
    cx, cy = x + size // 2, y + size // 2
    pad = max(size // 6, 2)
    if key == "helmet":
        r = size // 2 - pad
        cv2.ellipse(frame, (cx, cy + 1), (r, r), 0, 180, 360, color, -1)
        cv2.line(frame, (x + pad, cy + 1), (x + size - pad, cy + 1), color, 2)
    elif key == "safety-vest":
        cv2.rectangle(frame, (x + pad, y + pad), (x + size - pad, y + size - pad), color, 1)
        cv2.line(frame, (x + pad, y + size - pad), (x + size - pad, y + pad), color, 2)
    elif key == "gloves":
        body_r = (size - 2 * pad) // 2
        cv2.ellipse(frame, (cx + 1, cy), (body_r, body_r), 0, 0, 360, color, -1)
        cv2.circle(frame, (x + pad, cy + 2), max(size // 7, 2), color, -1)
    elif key == "glasses":
        r = max((size - 2 * pad) // 4, 2)
        cv2.circle(frame, (x + pad + r, cy), r, color, 2)
        cv2.circle(frame, (x + size - pad - r, cy), r, color, 2)
        cv2.line(frame, (x + pad + 2 * r, cy), (x + size - pad - 2 * r, cy), color, 1)
    else:
        abbr = ITEM_ABBR.get(key, key[:2].upper())
        (aw, ah), _ = cv2.getTextSize(abbr, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(frame, abbr, (x + (size - aw) // 2, y + (size + ah) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

PPE_STATUS_SAFE = "safe"
PPE_STATUS_PARTIAL = "partial"
PPE_STATUS_UNSAFE = "unsafe"
PPE_STATUS_UNKNOWN = "unknown"

STATUS_COLORS = {
    PPE_STATUS_SAFE: (60, 220, 60),
    PPE_STATUS_PARTIAL: (40, 200, 255),
    PPE_STATUS_UNSAFE: (70, 70, 230),
    PPE_STATUS_UNKNOWN: (150, 150, 150),
}

# Parte del cuerpo que debe verse para poder afirmar "el EPP falta" (en vez de
# "no se ve esa zona"). safety-vest no tiene ancla propia porque el modelo no
# distingue una clase "torso": si la persona ya fue detectada, se asume visible.
ANCHOR_CLASSES = {
    "helmet": ["head", "face"],
    "gloves": ["hands"],
    "glasses": ["face"],
    "safety-vest": None,
}


class PPEDetector:
    def __init__(self, model_path=PPE_MODEL_PATH, required=REQUIRED_PPE):
        self.required = list(required)
        self.ppe_mode = model_path is not None and model_path.exists()
        self.model = YOLO(str(model_path) if self.ppe_mode else BODY_MODEL_NAME)
        # ultralytics no selecciona GPU sola: hay que pedirla explícito.
        self.device = 0 if torch.cuda.is_available() else "cpu"

    # ---------------------------------------------------------------- análisis

    # Fracción de gradiente local por debajo de la cual un pixel se considera
    # "plano" (fondo uniforme/degradado). Medido sobre video real de obra
    # (0.12-0.30) vs. intros/diapositivas de texto y logos del mismo video
    # (0.63-1.00): hay un margen amplio sin solape, 0.50 queda en el medio.
    _FLAT_PIXEL_GRAD = 4.0
    _NON_PHOTO_FLAT_FRACTION = 0.50

    @staticmethod
    def _looks_photographic(frame):
        """Filtra intros/diapositivas de texto y pantallas de logo.

        YOLO se entrena con fotos reales; sobre gráficos de diseño (fondos casi
        planos, tipografía) a veces "alucina" una persona con confianza alta
        (confirmado: 0.88 sobre un logo en el video de prueba de este proyecto).
        En vez de correr el modelo sobre esos frames, se descartan antes con
        una métrica barata: casi todo el frame es plano/degradado (típico de
        una diapositiva), algo que no ocurre en video real de planta/obra.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        flat_frac = float((mag < PPEDetector._FLAT_PIXEL_GRAD).mean())
        return flat_frac < PPEDetector._NON_PHOTO_FLAT_FRACTION

    def analyze(self, frame):
        """Devuelve lista de personas con su cumplimiento de EPP."""
        if not self._looks_photographic(frame):
            return []
        dets = self._infer(frame)
        if not self.ppe_mode:
            return [
                self._person_from_det(d)
                for d in dets
                if d["class_name"].lower() == "person"
            ]
        return self._assemble(dets)

    def _infer(self, frame):
        conf = PPE_CONFIDENCE_THRESHOLD if self.ppe_mode else CONFIDENCE_THRESHOLD
        results = self.model.predict(
            source=frame,
            conf=conf,
            iou=RISK_IOU_THRESHOLD,
            imgsz=PPE_INFER_SIZE,
            device=self.device,
            verbose=False,
        )
        dets = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append(
                    {
                        "class_id": cls_id,
                        "class_name": self.model.names[cls_id],
                        "confidence": conf,
                        "bbox": [x1, y1, x2, y2],
                        "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                    }
                )
        return dets

    def _assemble(self, dets):
        # SOLO personas reales: la clase person del modelo. Los equipos sueltos
        # (casco en la mesa, chaleco en la pared, etc.) NO se convierten en
        # "trabajadores inventados": el sistema marca personas donde no hay.
        items_pos = {item: [] for item in self.required}
        for d in dets:
            name = d["class_name"]
            if name in self.required:
                items_pos[name].append((d["center"], d["confidence"]))

        # El modelo SH17 no tiene clases negativas (NO-Hardhat, etc.): la
        # ausencia de un EPP se infiere viendo la parte del cuerpo "ancla"
        # (ver ANCHOR_CLASSES) SIN el equipo encima. Esto evita el bug del
        # modelo anterior (contradicción entre clase positiva/negativa sobre
        # la misma persona) de raíz, en vez de tener que arbitrarlo.
        anchors = {
            name: []
            for names in ANCHOR_CLASSES.values() if names
            for name in names
        }
        for d in dets:
            name = d["class_name"]
            if name in anchors:
                anchors[name].append((d["center"], d["confidence"]))

        persons_dets = [
            d for d in dets if d["class_name"] == "person"
            and d["confidence"] >= PERSON_CONFIDENCE
        ]
        entries = [
            (list(d["bbox"]), d["center"], d["confidence"]) for d in persons_dets
        ]

        result = []
        for i, (bbox, center, conf) in enumerate(entries):
            bbox = self._expand_top(list(bbox), PPE_PERSON_TOP_EXPAND)
            center = self._center_of(bbox)
            items = self._items_for_person(bbox, items_pos, anchors)
            status = self._status_for_items(items)
            present = [k for k, v in items.items() if v is True]
            missing = [k for k, v in items.items() if v is False]
            pending = [k for k, v in items.items() if v is None]
            result.append(
                {
                    "id": i,
                    "bbox": bbox,
                    "center": center,
                    "confidence": conf,
                    "status": status,
                    "present": present,
                    "missing": missing,
                    "pending": pending,
                    "items": items,
                    # Punto real de la cabeza/rostro (si el modelo lo vio), NO
                    # una proporción adivinada del bbox: el bbox ya viene
                    # estirado hacia arriba (PPE_PERSON_TOP_EXPAND) para el
                    # casco, así que "el 20% superior" cae en el aire sobre
                    # la cabeza real. Se usa para difuminar la cara en la
                    # evidencia guardada (ver _draw_event_evidence).
                    "head_center": self._head_point_for(bbox, anchors),
                }
            )
        return result

    @staticmethod
    def _head_point_for(expanded_bbox, anchors):
        """Punto (x, y) del ancla head/face más cercana al centro superior
        del bbox de la persona, o None si el modelo no vio ninguna."""
        candidates = list(anchors.get("head", [])) + list(anchors.get("face", []))
        best, best_d2 = None, None
        x1, y1, x2, y2 = expanded_bbox
        top_cx = (x1 + x2) / 2
        for c, _conf in candidates:
            if not PPEDetector._contains(expanded_bbox, c):
                continue
            d2 = (c[0] - top_cx) ** 2 + (c[1] - y1) ** 2
            if best_d2 is None or d2 < best_d2:
                best_d2, best = d2, c
        return best

    def _person_from_det(self, det):
        return {
            "id": 0,
            "bbox": det["bbox"],
            "center": det["center"],
            "confidence": det["confidence"],
            "status": PPE_STATUS_UNKNOWN,
            "present": [],
            "missing": [],
            "items": {},
        }

    # ------------------------------------------------------------- asociación

    def _items_for_person(self, bbox, items_pos, anchors):
        """Determina, por ítem requerido, la EVIDENCIA que hay sobre la persona.

        El modelo SH17 solo tiene clases positivas (helmet, gloves, glasses,
        safety-vest): no hay una clase "NO-Hardhat" que confirme la ausencia.
        Para poder distinguir "falta el EPP" de "no se ve esa parte del
        cuerpo" (persona de espaldas, mano fuera de cuadro, etc.) se usa una
        clase "ancla" por ítem — la parte del cuerpo donde iría ese EPP.
        Si el ancla es visible pero el EPP no, es evidencia real de ausencia;
        si ni el ancla se ve, no hay evidencia (no se alarma a ciegas).

        Devuelve por ítem uno de tres valores:
          True  -> el modelo detectó el EPP puesto
          False -> se ve la parte del cuerpo (ancla) pero SIN el EPP puesto
          None  -> ni el EPP ni su ancla son visibles: sin evidencia
        """
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        ex1 = x1 - w * PPE_BOX_SIDE_EXPAND
        ex2 = x2 + w * PPE_BOX_SIDE_EXPAND
        ey1 = y1 - h * PPE_BOX_TOP_EXPAND
        ey2 = y2 + h * PPE_BOX_BOTTOM_EXPAND
        expanded = (ex1, ey1, ex2, ey2)

        items = {}
        for item in self.required:
            best_pos = max(
                (conf for c, conf in items_pos[item] if self._contains(expanded, c)),
                default=None,
            )
            if best_pos is not None:
                items[item] = True
                continue

            anchor_classes = ANCHOR_CLASSES.get(item)
            if anchor_classes is None:
                # Sin ancla específica (p.ej. safety-vest: el torso no tiene
                # una clase propia en el modelo) -> el bbox de la persona ya
                # detectada ES el ancla: si no se ve el EPP, falta.
                items[item] = False
            else:
                anchor_seen = any(
                    self._contains(expanded, c)
                    for aclass in anchor_classes
                    for c, _conf in anchors.get(aclass, [])
                )
                items[item] = False if anchor_seen else None
        return items

    def _status_for_items(self, items):
        if not items:
            return PPE_STATUS_UNKNOWN
        confirmed = [v for v in items.values() if v is not None]
        if confirmed and all(v for v in confirmed):
            return PPE_STATUS_SAFE            # todos los requeridos confirmados
        if any(v is False for v in confirmed):
            # hay al menos un faltante confirmado
            if any(v is True for v in confirmed):
                return PPE_STATUS_PARTIAL
            return PPE_STATUS_UNSAFE
        return PPE_STATUS_UNKNOWN             # sin evidencia de faltante ni completo

    # ------------------------------------------------------------------ utils

    @staticmethod
    def _contains(expanded_box, point):
        x1, y1, x2, y2 = expanded_box
        px, py = point
        return x1 <= px <= x2 and y1 <= py <= y2

    @staticmethod
    def _center_of(bbox):
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    @staticmethod
    def _expand_top(bbox, frac):
        """Estira el bbox hacia arriba para incluir cabeza/casco."""
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        bbox[1] = y1 - h * frac
        return bbox

    # ----------------------------------------------------------------- reporte

    @staticmethod
    def compliance_report(persons):
        counts = {PPE_STATUS_SAFE: 0, PPE_STATUS_PARTIAL: 0,
                  PPE_STATUS_UNSAFE: 0, PPE_STATUS_UNKNOWN: 0}
        items = {}
        for p in persons:
            counts[p["status"]] = counts.get(p["status"], 0) + 1
            for item, ok in p["items"].items():
                entry = items.setdefault(
                    item, {"checked": 0, "missing": 0, "pending": 0}
                )
                if ok is True:
                    entry["checked"] += 1
                elif ok is False:
                    entry["missing"] += 1
                else:
                    entry["pending"] += 1

        for entry in items.values():
            total = entry["checked"] + entry["missing"]
            entry["percent"] = (
                round(entry["checked"] * 100 / total, 1) if total else 0.0
            )

        return {
            "mode": "ppe",
            "total_persons": len(persons),
            "safe": counts.get(PPE_STATUS_SAFE, 0),
            "partial": counts.get(PPE_STATUS_PARTIAL, 0),
            "unsafe": counts.get(PPE_STATUS_UNSAFE, 0),
            "unknown": counts.get(PPE_STATUS_UNKNOWN, 0),
            "items": items,
            "updated_at": time.time(),
        }

    # ------------------------------------------------------------------- overlay

    # Palabra corta por estado -- lo único que hace falta leer "al vuelo"
    # cuando el video se mueve rápido. El detalle (qué ítem exactamente) se
    # muestra aparte como chips de color, que se leen sin tener que leer texto.
    _STATUS_WORD = {
        PPE_STATUS_SAFE: "OK",
        PPE_STATUS_PARTIAL: "FALTA",
        PPE_STATUS_UNSAFE: "SIN EPP",
        PPE_STATUS_UNKNOWN: "...",
    }

    def draw(self, frame, persons):
        frame_h, frame_w = frame.shape[:2]
        for p in persons:
            color = STATUS_COLORS.get(p["status"], STATUS_COLORS[PPE_STATUS_UNKNOWN])
            x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
            thickness = 4 if p["status"] == PPE_STATUS_UNSAFE else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            self._draw_badge(frame, p, color, x1, y1, frame_w)

        unsafe = [p for p in persons if p["status"] == PPE_STATUS_UNSAFE]
        if unsafe:
            msg = f"{len(unsafe)} trabajador(es) SIN EPP"
            cv2.putText(
                frame,
                msg,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                STATUS_COLORS[PPE_STATUS_UNSAFE],
                3,
                cv2.LINE_AA,
            )
        return frame

    def _draw_badge(self, frame, p, color, x1, y1, frame_w):
        """Insignia de lectura instantánea: palabra de estado + chips de EPP.

        Antes se dibujaba una sola línea de texto tipo "No se detectó ningún
        EPP — falta: Casco de seguridad, Chaleco reflectivo, Guantes de
        protección!" -- imposible de leer si el video no está detenido. Ahora
        es una palabra corta (grande) más una fila fija de cuadros de color
        (uno por EPP requerido, siempre en el mismo orden): verde = puesto,
        rojo = confirmado que falta, gris = sin evidencia todavía. El patrón
        de colores se reconoce de un vistazo sin necesidad de leer nada.
        """
        frame_h = frame.shape[0]
        word = self._STATUS_WORD.get(p["status"], "...")
        chip = 22
        gap = 3
        items = p.get("items") or {}
        chips = list(items.items())  # respeta el orden de REQUIRED_PPE

        (ww, wh), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        chips_w = len(chips) * chip + max(len(chips) - 1, 0) * gap
        badge_w = max(ww, chips_w) + 14
        badge_h = wh + (chip + 10 if chips else 0) + 14

        visible_y1 = max(y1, 0)
        by = visible_y1 - badge_h - 6
        if by < 0:
            by = visible_y1 + 4
        bx = max(0, min(x1, frame_w - badge_w - 4))
        by = min(by, frame_h - badge_h - 2)

        cv2.rectangle(frame, (bx, by), (bx + badge_w, by + badge_h), color, -1)
        cv2.putText(frame, word, (bx + 7, by + wh + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)

        cy = by + wh + 14
        cx = bx + 7
        for key, val in chips:
            chip_color = (60, 200, 60) if val is True else (60, 60, 220) if val is False else (150, 150, 150)
            cv2.rectangle(frame, (cx, cy), (cx + chip, cy + chip), chip_color, -1)
            cv2.rectangle(frame, (cx, cy), (cx + chip, cy + chip), (255, 255, 255), 1)
            _draw_item_icon(frame, key, cx, cy, chip)
            cx += chip + gap