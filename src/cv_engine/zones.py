import json
from pathlib import Path
from config.settings import ZONES_FILE


class ZoneManager:
    def __init__(self, zones_file=ZONES_FILE):
        self.zones = []
        self.zones_file = zones_file
        self._load()

    def _load(self):
        if self.zones_file.exists():
            with open(self.zones_file, "r", encoding="utf-8") as f:
                self.zones = json.load(f)

    def save(self):
        self.zones_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.zones_file, "w", encoding="utf-8") as f:
            json.dump(self.zones, f, indent=2, ensure_ascii=False)

    def add_zone(self, zone_id, zone_type, points, label=""):
        self.zones.append({
            "id": zone_id,
            "type": zone_type,
            "points": points,
            "label": label,
        })
        self.save()

    def get_zones(self):
        return self.zones

    def point_in_zone(self, x, y):
        hits = []
        for zone in self.zones:
            pts = zone["points"]
            if self._polygon_contains(x, y, pts):
                hits.append(zone)
        return hits

    @staticmethod
    def _polygon_contains(x, y, points):
        n = len(points)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = points[i]
            xj, yj = points[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside
