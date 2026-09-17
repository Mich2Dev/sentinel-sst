from src.shared.schemas import RiskLevel, EventType
from src.cv_engine.zones import ZoneManager
from src.cv_engine.ppe import FRIENDLY_LABELS


class Classifier:
    def __init__(self, zone_manager=None):
        self.zone_manager = zone_manager or ZoneManager()

    def classify(self, detections):
        events = []
        for det in detections:
            cx, cy = det["center"]
            zones_hit = self.zone_manager.point_in_zone(cx, cy)

            for zone in zones_hit:
                risk = self._risk_for_zone(zone["type"])
                events.append({
                    "type": EventType.ZONE_INTRUSION,
                    "risk_level": risk,
                    "zone": zone["id"],
                    "zone_label": zone.get("label", ""),
                    "person_bbox": det["bbox"],
                    "confidence": det["confidence"],
                })
        return events

    def classify_ppe(self, persons):
        """Convierte personas sin EPP en eventos de tipo NO_PPE.

        Sin equipo alguno -> riesgo crítico (escalamiento inmediato).
        Equipo incompleto -> riesgo alto (escalamiento a profesional SST).
        """
        events = []
        for p in persons:
            if p.get("status") not in ("unsafe", "partial"):
                continue
            missing_es = ", ".join(FRIENDLY_LABELS.get(m, m) for m in p["missing"])
            if p["status"] == "unsafe":
                # "No se detectó" en vez de "no tiene": el chaleco no tiene
                # ancla de verificación (ver ANCHOR_CLASSES en ppe.py), así
                # que esto puede ser una persona sin EPP real O una que la
                # cámara no captó bien (ángulo, luz, tapada). No se afirma
                # más certeza de la que hay evidencia real.
                risk = RiskLevel.CRITICAL
                label = "No se detectó ningún EPP. Falta: " + missing_es
            else:
                risk = RiskLevel.HIGH
                present_es = ", ".join(FRIENDLY_LABELS.get(m, m) for m in p["present"]) or "nada más"
                label = f"EPP incompleto (sí tiene: {present_es}). Falta: {missing_es}"

            events.append({
                "type": EventType.NO_PPE,
                "risk_level": risk,
                "zone": "ppe",
                "zone_label": label,
                "missing": p["missing"],
                "present": p["present"],
                "head_center": p.get("head_center"),
                "person_bbox": p["bbox"],
                "confidence": p.get("confidence", 0.0),
            })
        return events

    @staticmethod
    def _risk_for_zone(zone_type):
        mapping = {
            "exclusion": RiskLevel.CRITICAL,
            "restricted": RiskLevel.HIGH,
            "monitored": RiskLevel.MODERATE,
        }
        return mapping.get(zone_type, RiskLevel.LOW)
