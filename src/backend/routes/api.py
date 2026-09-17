import time
from pathlib import Path

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from src.backend.models.db import get_events, get_alerts, update_event_status
from src.backend.services.event_service import event_service
from src.backend.services.video_library import (
    download_status,
    download_video,
    library_path,
    list_videos,
)
from src.backend import engine
from config.settings import UPLOADS_DIR, SNAPSHOTS_DIR

api = Blueprint("api", __name__)

ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
ALLOWED_PHOTO = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@api.route("/api/events", methods=["GET"])
def list_events():
    limit = request.args.get("limit", 50, type=int)
    events = get_events(limit)
    return jsonify(events)


@api.route("/api/events/<int:event_id>/resolve", methods=["POST"])
def resolve_event(event_id):
    event_service.resolve_event(event_id)
    return jsonify({"ok": True})


@api.route("/api/events/<int:event_id>/escalate", methods=["POST"])
def escalate_event(event_id):
    event_service.escalate_event(event_id)
    return jsonify({"ok": True})


@api.route("/api/alerts", methods=["GET"])
def list_alerts():
    limit = request.args.get("limit", 50, type=int)
    alerts = get_alerts(limit)
    return jsonify(alerts)


@api.route("/api/events/reset", methods=["POST"])
def reset_events():
    """Borra el historial de eventos/alertas y sus snapshots (reinicio de demo)."""
    event_service.reset_all()
    engine.reset_state()
    if SNAPSHOTS_DIR.exists():
        for f in SNAPSHOTS_DIR.glob("event_*.jpg"):
            f.unlink(missing_ok=True)
    return jsonify({"ok": True})


@api.route("/api/stats", methods=["GET"])
def stats():
    from src.backend.models.db import get_db
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    open_count = conn.execute("SELECT COUNT(*) FROM events WHERE status='open'").fetchone()[0]
    escalated = conn.execute("SELECT COUNT(*) FROM events WHERE status='escalated'").fetchone()[0]
    conn.close()
    return jsonify({
        "total_events": total,
        "open_events": open_count,
        "escalated_events": escalated,
    })


# ---------------------------------------------------------------------- EPP

@api.route("/api/ppe/report", methods=["GET"])
def ppe_report():
    return jsonify(engine.get_report())


@api.route("/api/source", methods=["POST"])
def set_source():
    body = request.get_json(silent=True) or {}
    kind = body.get("source", "camera")
    return jsonify(engine.set_source(kind))


@api.route("/api/processing", methods=["GET"])
def processing():
    return jsonify(engine.get_processing())


@api.route("/api/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    kind = request.form.get("kind", "photo")
    if file is None or not file.filename:
        return jsonify({"ok": False, "error": "No se recibió archivo"}), 400

    ext = Path(file.filename).suffix.lower()
    allowed = ALLOWED_VIDEO if kind == "video" else ALLOWED_PHOTO
    if ext not in allowed:
        return jsonify({"ok": False, "error": f"Extensión no permitida para {kind}: {ext}"}), 400

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe = secure_filename(file.filename) or f"upload{ext}"
    dest = UPLOADS_DIR / f"{int(time.time())}_{safe}"
    file.save(dest)

    if kind == "video":
        engine.start_video_processing(dest)
        return jsonify({"ok": True, "kind": "video", "path": str(dest)})
    return jsonify(engine.process_photo(dest.read_bytes(), file.filename))


@api.route("/api/video/restart", methods=["POST"])
def video_restart():
    return jsonify(engine.restart_video())


# ----------------------------------------------------------------- biblioteca

@api.route("/api/videos", methods=["GET"])
def videos_list():
    return jsonify({"ok": True, "videos": list_videos()})


@api.route("/api/videos/play", methods=["POST"])
def videos_play():
    body = request.get_json(silent=True) or {}
    name = body.get("name")
    path = library_path(name) if name else None
    if path is None:
        return jsonify({"ok": False, "error": "Video no encontrado"}), 404
    engine.start_video_processing(path)
    return jsonify({"ok": True})


@api.route("/api/videos/download", methods=["POST"])
def videos_download():
    body = request.get_json(silent=True) or {}
    url = (body.get("url") or "").strip()
    if not url:
        return jsonify({"ok": False, "error": "Falta la URL"}), 400
    return jsonify(download_video(url))


@api.route("/api/videos/download/status", methods=["GET"])
def videos_download_status():
    url = request.args.get("url", "")
    return jsonify({"ok": True, "status": download_status(url)})