import time
from src.shared.schemas import RiskLevel, AlertType
from src.backend.models.db import insert_event, insert_alert, update_event_status, reset_events
from config.settings import ALERT_COOLDOWN_SECONDS


class EventService:
    def __init__(self):
        self._last_alert_time = {}

    def process_events(self, events):
        created = []
        for ev in events:
            event_id = insert_event(ev)
            alert = self._decide_alert(ev, event_id)
            if alert:
                insert_alert(event_id, alert["type"], alert["message"])
            created.append({"id": event_id, **ev})
        return created

    def _decide_alert(self, event, event_id):
        risk = event["risk_level"]
        zone = event.get("zone", "")
        key = f"{zone}:{risk}"

        now = time.time()
        last = self._last_alert_time.get(key, 0)
        if now - last < ALERT_COOLDOWN_SECONDS:
            return None
        self._last_alert_time[key] = now

        if risk == RiskLevel.CRITICAL:
            return {
                "type": AlertType.ESCALATE_IMMEDIATE,
                "message": f"Escalamiento inmediato: zona de exclusión {zone}",
            }
        if risk == RiskLevel.HIGH:
            return {
                "type": AlertType.ESCALATE_SST,
                "message": f"Escalar a profesional SST: zona restringida {zone}",
            }
        if risk == RiskLevel.MODERATE:
            return {
                "type": AlertType.PRIVATE_SIGNAL,
                "message": f"Señal privada al trabajador: zona {zone}",
            }
        return None

    def resolve_event(self, event_id):
        update_event_status(event_id, "resolved")

    def escalate_event(self, event_id):
        update_event_status(event_id, "escalated")

    def reset_all(self):
        """Reinicia la demo: borra eventos/alertas y el cooldown de alertas en memoria."""
        reset_events()
        self._last_alert_time = {}


event_service = EventService()
