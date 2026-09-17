"""Decodificador de video por pipe de ffmpeg.

OpenCV (backend MSMF) decodifica H.264/1080p a ~5 fps en esta máquina.
ffmpeg por pipe llega a ~29 fps (tiempo real), escalando a STREAM_WIDTH.
Usa cv2.VideoCapture solo para leer dimensiones/fps del video (sin decodificar).
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from config.settings import FFMPEG_BIN, STREAM_WIDTH


def _find_ffmpeg():
    if FFMPEG_BIN and Path(FFMPEG_BIN).exists():
        return str(FFMPEG_BIN)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class FFmpegReader:
    """Lee frames de un video vía ffmpeg como subproceso (BGR, ancho STREAM_WIDTH)."""

    def __init__(self, path, max_width=STREAM_WIDTH):
        self._proc = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.total = 0
        self._frame_bytes = 0
        self._open(path, max_width)

    @property
    def is_open(self):
        return self._proc is not None and self._proc.poll() is None

    def _open(self, path, max_width):
        # Lee dimensiones y fps sin decodificar (cv2 solo hace read de metadatos)
        probe = cv2.VideoCapture(str(path))
        src_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        probe.release()

        if src_w <= 0 or src_h <= 0:
            raise ValueError(f"No se pudieron leer dimensiones de {path}")

        # Calcula dimensiones de salida manteniendo aspecto (alto par)
        self.width = min(max_width, src_w)
        self.height = (round(src_h * self.width / src_w) // 2) * 2
        self._frame_bytes = self.width * self.height * 3

        ff = _find_ffmpeg()
        self._proc = subprocess.Popen(
            [
                ff, "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-vf", f"scale={self.width}:{self.height}",
                "-an", "-pix_fmt", "bgr24",
                "-f", "rawvideo",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def read(self):
        """Devuelve (ok, frame). frame es numpy uint8 (H, W, 3)."""
        if not self.is_open or self._frame_bytes <= 0:
            return False, None
        buf = self._proc.stdout.read(self._frame_bytes)
        if len(buf) < self._frame_bytes:
            return False, None
        frame = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
        return True, frame

    def release(self):
        if self._proc is not None:
            try:
                self._proc.stdout.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None