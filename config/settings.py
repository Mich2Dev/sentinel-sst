from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

CAMERA_SOURCE = 0
CONFIDENCE_THRESHOLD = 0.5
RISK_IOU_THRESHOLD = 0.45

ZONES_FILE = BASE_DIR / "config" / "zones.json"

ALERT_COOLDOWN_SECONDS = 30

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# --- Modelo base de personas (YOLO COCO) ---
BODY_MODEL_NAME = "yolov8n.pt"

# --- Detección de EPP ---
# Modelo entrenado sobre el dataset SH17 (17 clases de seguridad industrial):
# a diferencia del modelo anterior (best.pt, Hardhat/Vest únicamente, con
# clases NO-* explícitas), este detecta también Guantes y Gafas en un solo
# paso de inferencia, y NO tiene clases negativas: la ausencia de un EPP se
# infiere viendo la parte del cuerpo correspondiente (cabeza/mano/rostro)
# SIN el equipo puesto encima (ver ANCHOR_CLASSES en ppe.py).
MODELS_DIR = BASE_DIR / "model-weights"
# Fine-tuning propio sobre el yolo8n.pt de SH17, con frames reales de "Cargue
# palanquilla en Puerto Pimsa" + "Campaña prevención de riesgos" + un frame de
# "Video ayudante de construcción", etiquetados a mano para corregir:
#   v1 (2026-09-16): cascos (amarillos/blancos a media distancia) que el
#       checkpoint original de SH17 no detectaba en NINGÚN nivel de confianza.
#   v2 (2026-09-16): además, chalecos reflectivos no tradicionales (chaqueta
#       de uniforme con franja reflectiva, no un chaleco suelto) que tampoco
#       se detectaban.
# Ambos validados contra frames fuera del set de entrenamiento.
# Para volver al checkpoint original de SH17: usar "yolo8n.pt" en vez de esto.
PPE_MODEL_PATH = MODELS_DIR / "sh17" / "yolo8n_ft_pimsa_campana_v2.pt"
PPE_MODEL_URL = "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8n.pt"

# Clases reales del modelo EPP (yolo8n.pt de SH17), verificadas contra el checkpoint.
PPE_CLASSES = [
    "person", "ear", "ear-mufs", "face", "face-guard", "face-mask", "foot",
    "tool", "glasses", "gloves", "helmet", "hands", "head", "medical-suit",
    "shoes", "safety-suit", "safety-vest",
]

# Umbral mínimo de confianza para la clase Person (el de EPP es más bajo)
PERSON_CONFIDENCE = 0.25  # más bajito: se retienen personas lejanas/parciales
                          # (el tracker descarta ruido con la continuidad temporal)

# Análisis de escena: solo dibuja cajas si el frame es del mismo plano
# que cuando se analizó. Resuelve "personas fantasma" tras cortes de video.
VIDEO_SCENE_MAD_THRESHOLD = 40.0   # Mean Absolute Difference (0-255) entre signatures 16x12 grayscale
VIDEO_SCENE_MATCH_WINDOW = 30      # máximo ~1s de tolerancia entre análisis y frame mostrado

# Evento dedup por posición (evita flood de eventos en BD durante video)
VIDEO_EVENT_COOLDOWN_SECONDS = 8.0

# Video de prueba que se carga automáticamente al iniciar el servidor.
# Se puede sobreescribir con la variable de entorno SENTINEL_VIDEO.
DEFAULT_VIDEO_PATH = None
_env_video = os.environ.get("SENTINEL_VIDEO")
if _env_video and Path(_env_video).exists():
    DEFAULT_VIDEO_PATH = Path(_env_video)
else:
    _desktop = Path(os.environ.get("USERPROFILE", "")) / "OneDrive" / "Escritorio"
    if _desktop.exists():
        for _p in _desktop.glob("Prevenci\u00f3n sector Industria*.mp4"):
            DEFAULT_VIDEO_PATH = _p
            break
        if DEFAULT_VIDEO_PATH is None:
            for _p in _desktop.glob("*.mp4"):
                DEFAULT_VIDEO_PATH = _p
                break

# Elementos de protección requeridos para considerar a un trabajador "seguro".
# Pedido del negocio (2026-09-16): Casco + Guantes + Gafas, más Chaleco que ya
# era EPP universal de obra/planta (ver docs/01-requisitos-negocio.md). "Mask"
# (tapabocas) se excluye a propósito: el modelo la detecta bien, pero en video
# real de exteriores casi nadie usa tapabocas y exigirla generaba ~96% de los
# eventos "no_ppe" de la base de datos por mascarilla, ahogando las alertas
# reales de casco/chaleco/guantes/gafas.
# Se puede sobreescribir con la variable de entorno SENTINEL_REQUIRED_PPE
# (lista separada por comas, usando los nombres de clase del modelo SH17), p. ej.:
#   SENTINEL_REQUIRED_PPE="helmet,safety-vest"   -> vuelve a solo casco+chaleco.
REQUIRED_PPE = ["helmet", "safety-vest", "gloves", "glasses"]
_env_required = os.environ.get("SENTINEL_REQUIRED_PPE")
if _env_required:
    REQUIRED_PPE = [it.strip() for it in _env_required.split(",") if it.strip()]

# Lista amplia que se muestra en el dashboard: nombre amigable + si el modelo
# puede evaluarlo. El modelo SH17 (yolo8n.pt) sí distingue Guantes y Gafas,
# a diferencia del anterior (best.pt) que no las conocía.
PPE_ITEMS = [
    {"key": "helmet", "label": "Casco de seguridad", "detectable": True},
    {"key": "safety-vest", "label": "Chaleco reflectivo", "detectable": True},
    {"key": "gloves", "label": "Guantes de protección", "detectable": True},
    {"key": "glasses", "label": "Gafas de seguridad", "detectable": True},
]

# --- Detección de vehículos (montacargas) ---
# Modelo aparte, NO integrado al de EPP: es una clase completamente nueva
# (a diferencia de casco/chaleco, que ya eran conceptos parciales dentro del
# modelo SH17). Partir del checkpoint COCO genérico (que ya reconoce "truck"
# razonablemente sobre un montacargas) y afinarlo aparte convergió mucho mejor
# que agregar la clase al modelo de EPP de 17 clases (esto último no aprendió
# nada incluso sobre sus propios ejemplos de entrenamiento).
# v1 (2026-09-16): 10 frames de "Cargue palanquilla en Puerto Pimsa" únicamente:
#   generalizaba bien en ESE video, pero con montacargas de otra marca/color
#   la confianza bajaba mucho (dataset chico, un solo vehículo).
# v3 (2026-09-16): dataset ampliado a 58 imágenes (Pimsa + Campaña + videos
#   nuevos con montacargas Toyota/Crown/reach-truck) + 33 negativos duros
#   (frames de estanterías, cajas, botas, chalecos en primer plano que v1
#   confundía con montacargas). Reduce falsos positivos de ~47% a ~1.3% en
#   videos sin montacargas (verificado frame a frame, con zoom, contra 6
#   videos ajenos al tema). Único límite conocido: montacargas pequeños/muy
#   al fondo de la escena (no en primer plano) a veces no se detectan.
VEHICLE_MODEL_PATH = MODELS_DIR / "vehicles" / "forklift_v3.pt"
VEHICLE_CONFIDENCE_THRESHOLD = 0.25
VEHICLE_CLASSES = [{"key": "forklift", "label": "Montacargas"}]

# Umbral de confianza para el modelo de EPP (sus puntuaciones suelen ser más
# bajas que las de los modelos COCO; el consenso temporal en engine.py filtra
# el ruido de detecciones sueltas de baja confianza).
PPE_CONFIDENCE_THRESHOLD = 0.25
# Resolución de inferencia (CPU). Medido en este equipo sobre foto/video real
# de obra: 384px perdía personas lejanas/pequeñas frente a 480/640px, con fps
# casi idéntico a 480. 480 es el mejor punto: más recall real, mismo costo.
PPE_INFER_SIZE = 480

# --- Optimización de análisis de video: solo analiza cuando hay actividad ---
# El video se reproduce siempre fluido; el análisis EPP se encola únicamente si
# el detector de movimiento (MOG2, ~1 ms) ve cambios, o si pasó demasiado tiempo
# desde el último análisis (para no perder a alguien quieto).
VIDEO_MOTION_SCALE = 0.2        # se reduce el frame x0.2 para contar píxeles de movimiento
VIDEO_MOTION_THRESHOLD = 40     # píxeles de movimiento (a escala 0.2) para considerar "actividad"
VIDEO_REANALYZE_SECONDS = 4.0   # re-analizar aunque no haya movimiento (persona estática)

# Las cajas se dibujan solo sobre EL MISMO frame que fue analizado. El reproductor
# publica el video con este retardo (en frames) para que el frame mostrado ya
# tenga su análisis completo y las cajas coincidan exactamente con lo que se ve.
# Con GPU (CUDA) el análisis mide ~55ms/frame (antes 0.5-0.7s en CPU, de ahí
# el valor viejo de 22). Menos retardo = las cajas siguen más de cerca el
# movimiento real (menos "corrimiento" en escenas con movimiento rápido).
VIDEO_LAG_FRAMES = 8

# Videos y fotos grandes se reducen a este ancho máximo antes de analizar,
# dibujar y transmitir: multiplica la velocidad (también del YOLO) ~4x en 1080p.
STREAM_WIDTH = 960
STREAM_JPEG_QUALITY = 75

# Expansión del bbox de la persona al asociar EPP: el casco queda por encima de la cabeza,
# el chaleco/guantes/mascarilla dentro del torso.
PPE_BOX_TOP_EXPAND = 0.45
PPE_BOX_SIDE_EXPAND = 0.10
PPE_BOX_BOTTOM_EXPAND = 0.10

# El modelo EPP a veces recorta a la persona desde el cuello hacia abajo;
# se estira el bbox hacia arriba para incluir la cabeza y el casco.
PPE_PERSON_TOP_EXPAND = 0.35

# --- Subidas (foto/video) ---
UPLOADS_DIR = BASE_DIR / "data" / "uploads"

# --- Biblioteca de videos (descargados o generados) ---
VIDEOS_DIR = BASE_DIR / "data" / "videos"
THUMBS_DIR = BASE_DIR / "data" / "thumbs"

# --- Snapshots de eventos ---
# Cada evento (persona sin EPP, etc.) guarda una imagen del frame donde se
# detectó, para evidencia/revisión posterior.
SNAPSHOTS_DIR = BASE_DIR / "data" / "snapshots"
SNAPSHOT_QUALITY = 85

# --- Decodificador de video ---
# OpenCV (MSMF) decodifica H.264/1080p a ~5 fps en CPU; ffmpeg por pipe llega
# a ~29 fps (tiempo real). Ruta del binario de ffmpeg (o vacío para usar la
# de imageio_ffmpeg). imageio-ffmpeg incluye binarios para Windows.
FFMPEG_BIN = ""