"""Descarga y verifica los modelos necesarios para Sentinel SST.

Uso:
    python scripts/setup_models.py

Descarga el modelo YOLOv8 de detección de EPP (elementos de protección
personal) desde Hugging Face si todavía no está presente en model-weights/.
El modelo base de personas (yolov8n.pt) lo descarga ultralytics en el
primer uso automáticamente.
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MODELS_DIR, PPE_MODEL_PATH, PPE_MODEL_URL  # noqa: E402


def download_model(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[ok] Ya existe: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    print(f"[..] Descargando {url}")
    print(f"     destino: {dest}")

    def progress(block_num: int, block_size: int, total_size: int) -> None:
        read = block_num * block_size
        if total_size > 0:
            pct = min(read * 100 // total_size, 100)
            sys.stdout.write(f"\r     progreso: {pct:3d}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, str(tmp), reporthook=progress)
    print("")
    tmp.replace(dest)
    print(f"[ok] Modelo listo: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    download_model(PPE_MODEL_URL, PPE_MODEL_PATH)
    print(f"[ok] Carpeta de modelos: {MODELS_DIR}")


if __name__ == "__main__":
    main()