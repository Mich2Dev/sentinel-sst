import os

import cv2
from config.settings import CAMERA_SOURCE, DISPLAY_WIDTH, DISPLAY_HEIGHT


class Capture:
    def __init__(self, source=CAMERA_SOURCE):
        self.source = source
        self.cap = None

    def open(self):
        """Abre la fuente; devuelve self o None si no se pudo abrir."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if os.name == "nt":
            for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
                cap = cv2.VideoCapture(self.source, backend)
                if cap.isOpened():
                    self.cap = cap
                    break
                cap.release()
        else:
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                self.cap = cap

        if self.cap is None:
            return None

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
        return self

    def is_open(self):
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        if self.cap is None:
            return None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        return frame

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.release()