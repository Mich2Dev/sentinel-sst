from pathlib import Path

from flask import Flask, render_template, Response, send_from_directory
from flask_cors import CORS
from src.backend.routes.api import api
from src.backend.models.db import init_db
from src.backend import engine
from config.settings import SNAPSHOTS_DIR, THUMBS_DIR, STREAM_JPEG_QUALITY, STREAM_WIDTH
import cv2
import time

_SRC_DIR = Path(__file__).resolve().parent.parent


def create_app():
    app = Flask(
        __name__,
        template_folder=str(_SRC_DIR / "frontend" / "templates"),
        static_folder=str(_SRC_DIR / "frontend" / "static"),
    )
    CORS(app)
    app.register_blueprint(api)

    init_db()
    engine.init_engine()
    engine.autoload_video()

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/snapshots/<path:filename>")
    def snapshots(filename):
        return send_from_directory(str(SNAPSHOTS_DIR), filename)

    @app.route("/thumbs/<path:filename>")
    def thumbs(filename):
        return send_from_directory(str(THUMBS_DIR), filename)

    @app.route("/video_feed")
    def video_feed():
        return Response(
            _stream_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    return app


def _stream_frames():
    while True:
        frame = engine.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        frame = engine.fit_width(frame, STREAM_WIDTH)
        ret, buf = cv2.imencode(".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if not ret:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buf.tobytes()
            + b"\r\n"
        )