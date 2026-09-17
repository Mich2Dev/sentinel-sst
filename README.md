# Sentinel SST — Demo funcional

Demo con Flask + OpenCV + YOLO para prevención de accidentes laborales.

## Requisitos

- Python 3.10+ (Windows: usa el instalador oficial de python.org o `py -3 --version`)
- Webcam o archivo de video para las pruebas

## Instalación

```bash
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```bash
python run.py
```

Abre `http://localhost:5000` en el navegador.

## Demo

La demo muestra:

1. Detección YOLO en tiempo real (webcam o archivo MP4).
2. Detección de personas en zonas predefinidas / sin EPI.
3. Registro de eventos y alertas en la interfaz web.
4. Simulación del circuito: evento → señal privada → re-observación → cierre.

## Estructura

```
src/cv-engine/      # Detección YOLO, análisis de frames, zonas de riesgo
src/backend/        # Flask: API de eventos, alertas, registro
src/frontend/       # Página web con video en vivo y tabla de eventos
```