from ultralytics import YOLO
from config.settings import CONFIDENCE_THRESHOLD, RISK_IOU_THRESHOLD


class Detector:
    def __init__(self, model_name="yolov8n.pt"):
        self.model = YOLO(model_name)
        self.person_class_id = 0

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=RISK_IOU_THRESHOLD,
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "class_id": cls_id,
                    "class_name": self.model.names[cls_id],
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                })
        return detections

    def detect_persons(self, frame):
        all_dets = self.detect(frame)
        return [d for d in all_dets if d["class_id"] == self.person_class_id]
