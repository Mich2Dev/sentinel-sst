"""Detección de vehículos (montacargas) sobre el video.

Modelo aparte del de EPP a propósito: es una clase nueva para el proyecto,
sin relación con las 17 clases de SH17, y afinar un modelo dedicado desde el
checkpoint COCO genérico (que ya "sabe" reconocer vehículos grandes) dio
mejores resultados que agregarla como clase 18 del modelo de EPP.

Por ahora solo detecta y dibuja el recuadro -- sin lógica de seguridad
(zonas de exclusión, alertas de cercanía) todavía.
"""

import cv2

from ultralytics import YOLO

from config.settings import (
    VEHICLE_MODEL_PATH,
    VEHICLE_CONFIDENCE_THRESHOLD,
    VEHICLE_CLASSES,
)

FRIENDLY_LABELS = {item["key"]: item["label"] for item in VEHICLE_CLASSES}
BOX_COLOR = (0, 140, 255)  # naranja, distinto de los colores de estado de EPP


class VehicleDetector:
    def __init__(self, model_path=VEHICLE_MODEL_PATH):
        self.enabled = model_path is not None and model_path.exists()
        self.model = YOLO(str(model_path)) if self.enabled else None

    def analyze(self, frame):
        """Devuelve lista de vehículos detectados: [{class_name, confidence, bbox}]."""
        if not self.enabled:
            return []
        results = self.model.predict(
            source=frame,
            conf=VEHICLE_CONFIDENCE_THRESHOLD,
            verbose=False,
        )
        vehicles = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                vehicles.append({
                    "class_name": self.model.names[cls_id],
                    "confidence": float(box.conf[0]),
                    "bbox": [x1, y1, x2, y2],
                })
        return vehicles

    def draw(self, frame, vehicles):
        for v in vehicles:
            x1, y1, x2, y2 = [int(c) for c in v["bbox"]]
            label = FRIENDLY_LABELS.get(v["class_name"], v["class_name"])
            text = f"{label} {v['confidence']*100:.0f}%"
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 3)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(y1 - 8, th + 6)
            cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), BOX_COLOR, -1)
            cv2.putText(frame, text, (x1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
        return frame
