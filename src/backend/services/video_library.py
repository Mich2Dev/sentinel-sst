"""Biblioteca de videos locales (carpeta data/videos).

- Lista los .mp4 de la carpeta con su miniatura y duración (probe económico
  con cv2, sin decodificar todo el video).
- Descarga videos de YouTube con yt-dlp en un hilo en segundo plano, para no
  bloquear el servidor mientras descarga.
"""

import threading
import time
from pathlib import Path

import cv2

from config.settings import THUMBS_DIR, VIDEOS_DIR

THUMB_SIZE = (400, 225)   # 16:9
THUMB_QUALITY = 80

# Todos los videos descargados están en una sola carpeta = única biblioteca.
_library_cache = {}
_library_cache_lock = threading.Lock()

# Estado de descargas en curso/terminadas: {url: {state, progress, title, error, file}}
_downloads = {}
_downloads_lock = threading.Lock()


def _probe(video_path):
    """Duración y resolución del video sin decodificarlo entero (solo metadatos)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = (frames / fps) if fps else 0
    return round(duration), w, h


def _thumbnail(video_path, thumb_path):
    """Extrae el primer frame del video como miniatura 16:9."""
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return False
    h, w = frame.shape[:2]
    target = THUMB_SIZE[0] / THUMB_SIZE[1]
    if w / h > target:                      # más ancho que 16:9: recorta a los costados
        nw = int(h * target)
        x0 = (w - nw) // 2
        frame = frame[:, x0:x0 + nw]
    elif w / h < target:                    # más alto: recorta arriba/abajo
        nh = int(w / target)
        y0 = (h - nh) // 2
        frame = frame[y0:y0 + nh, :]
    resized = cv2.resize(frame, THUMB_SIZE, interpolation=cv2.INTER_AREA)
    ok = cv2.imwrite(str(thumb_path), resized,
                     [cv2.IMWRITE_JPEG_QUALITY, THUMB_QUALITY])
    return ok


def list_videos():
    """Lista los videos de la biblioteca con duración, tamaño y miniatura.

    El probe/thumbnail se cachea por (mtime, size): al volver a listar ya
    descargado el video no se re-procesa.
    """
    import os

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)

    out = []
    for path in sorted(VIDEOS_DIR.glob("*.mp4")):
        if not path.is_file():
            continue
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        with _library_cache_lock:
            cached = _library_cache.get(path.name)
        if cached and cached[0] == key:
            dur, thumb_name = cached[1], cached[2]
        else:
            try:
                dur, _w, _h = _probe(path)
            except Exception:
                dur = 0
            # miniatura: data/thumbs/<nombre>.jpg (una por video)
            thumb_name = path.name.rsplit(".", 1)[0] + ".jpg"
            thumb_path = THUMBS_DIR / thumb_name
            if not thumb_path.exists():
                try:
                    if not _thumbnail(path, thumb_path):
                        thumb_name = None
                except Exception:
                    thumb_name = None
            with _library_cache_lock:
                _library_cache[path.name] = (key, dur, thumb_name)
        out.append({
            "name": path.name,
            "size": stat.st_size,
            "duration": dur,
            "thumb": thumb_name,
        })
    # Limpia el caché de archivos que ya no existen (borrado manual).
    with _library_cache_lock:
        known = {p.name for p in VIDEOS_DIR.glob("*.mp4")}
        for name in list(_library_cache):
            if name not in known:
                _library_cache.pop(name, None)
    return out


def library_path(name: str):
    """Resuelve un nombre de video de la biblioteca a su ruta o None."""
    path = (VIDEOS_DIR / name).resolve()
    if path.parent != VIDEOS_DIR.resolve():
        return None                      # evita path traversal
    return path if path.is_file() else None


# ------------------------------------------------------------------ descarga

_DL_OPTS = {
    "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/best[ext=mp4]",
    "merge_output_format": "mp4",
    "outtmpl": str(VIDEOS_DIR / "%(title)s.%(ext)s"),
    "noplaylist": True,
    "quiet": True,
    "no_warnings": True,
}


def _ffmpeg_location():
    try:
        import imageio_ffmpeg
        return {"ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe()}
    except Exception:
        return {}


def _download_worker(url):
    import yt_dlp

    with _downloads_lock:
        _downloads[url] = {"state": "downloading", "progress": 0.0,
                           "title": None, "error": None, "file": None}
    opts = {**_DL_OPTS, **_ffmpeg_location()}

    def hook(d):
        if d.get("status") == "downloading" and d.get("downloaded_bytes"):
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            pct = d["downloaded_bytes"] / total * 100 if total else 0
            with _downloads_lock:
                _downloads[url]["progress"] = pct
        elif d.get("status") == "finished":
            with _downloads_lock:
                _downloads[url]["progress"] = 100.0

    opts["progress_hooks"] = [hook]
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            dest = ydl.prepare_filename(info)
            dest = Path(dest)
            if dest.suffix != ".mp4":
                dest = dest.with_suffix(".mp4")
            with _downloads_lock:
                _downloads[url].update(
                    state="done", title=info.get("title"),
                    file=dest.name,
                )
    except Exception as exc:
        print("error descargando:", url, exc)
        with _downloads_lock:
            st = _downloads.get(url, {})
            st.update(state="error", error=str(exc))
    finally:
        with _downloads_lock:
            _downloads[url]["finished_at"] = time.time()


def download_video(url: str):
    """Arranca la descarga de un video de YouTube en segundo plano."""
    if not url or "youtu" not in url and "youtube" not in url:
        return {"ok": False, "error": "URL de YouTube no válida"}
    with _downloads_lock:
        st = _downloads.get(url)
        if st and st.get("state") in ("downloading", "done"):
            return {"ok": True, "already": True}
    t = threading.Thread(target=_download_worker, args=(url,), daemon=True)
    t.start()
    return {"ok": True}


def download_status(url: str):
    with _downloads_lock:
        st = dict(_downloads.get(url, {}))
    return st