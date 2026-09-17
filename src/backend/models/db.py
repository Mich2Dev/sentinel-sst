import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "sentinel.db"


def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            zone TEXT NOT NULL,
            zone_label TEXT DEFAULT '',
            person_bbox TEXT DEFAULT '[]',
            confidence REAL DEFAULT 0.0,
            snapshot TEXT DEFAULT '',
            source TEXT DEFAULT '',
            video_time REAL,
            status TEXT DEFAULT 'open',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT DEFAULT '',
            acknowledged INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (event_id) REFERENCES events(id)
        );
    """)
    # Migración: BD antiguas no tienen las columnas snapshot/source.
    cols = [r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()]
    if "snapshot" not in cols:
        conn.execute("ALTER TABLE events ADD COLUMN snapshot TEXT DEFAULT ''")
    if "source" not in cols:
        conn.execute("ALTER TABLE events ADD COLUMN source TEXT DEFAULT ''")
    if "video_time" not in cols:
        conn.execute("ALTER TABLE events ADD COLUMN video_time REAL")
    conn.commit()
    conn.close()


def insert_event(event_dict):
    conn = get_db()
    # "Z" al final: sin esto, el navegador interpreta la hora UTC como si ya
    # fuera hora local y la tabla de eventos muestra la hora corrida (ej.
    # +5h en Colombia respecto a la hora real).
    now = datetime.utcnow().isoformat() + "Z"
    cur = conn.execute(
        """INSERT INTO events (type, risk_level, zone, zone_label, person_bbox, confidence, snapshot, source, video_time, status, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)""",
        (
            event_dict["type"],
            event_dict["risk_level"],
            event_dict["zone"],
            event_dict.get("zone_label", ""),
            str(event_dict.get("person_bbox", [])),
            event_dict.get("confidence", 0.0),
            event_dict.get("snapshot", ""),
            event_dict.get("source", ""),
            event_dict.get("video_time"),
            now,
            now,
        ),
    )
    conn.commit()
    event_id = cur.lastrowid
    conn.close()
    return event_id


def reset_events():
    """Borra todo el historial de eventos y alertas (reinicio de demo)."""
    conn = get_db()
    conn.execute("DELETE FROM alerts")
    conn.execute("DELETE FROM events")
    conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('events', 'alerts')")
    conn.commit()
    conn.close()


def get_events(limit=50):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM events ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_event_status(event_id, status):
    conn = get_db()
    # "Z" al final: sin esto, el navegador interpreta la hora UTC como si ya
    # fuera hora local y la tabla de eventos muestra la hora corrida (ej.
    # +5h en Colombia respecto a la hora real).
    now = datetime.utcnow().isoformat() + "Z"
    conn.execute(
        "UPDATE events SET status = ?, updated_at = ? WHERE id = ?",
        (status, now, event_id),
    )
    conn.commit()
    conn.close()


def insert_alert(event_id, alert_type, message=""):
    conn = get_db()
    # "Z" al final: sin esto, el navegador interpreta la hora UTC como si ya
    # fuera hora local y la tabla de eventos muestra la hora corrida (ej.
    # +5h en Colombia respecto a la hora real).
    now = datetime.utcnow().isoformat() + "Z"
    conn.execute(
        "INSERT INTO alerts (event_id, alert_type, message, created_at) VALUES (?, ?, ?, ?)",
        (event_id, alert_type, message, now),
    )
    conn.commit()
    conn.close()


def get_alerts(limit=50):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
