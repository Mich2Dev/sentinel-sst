# Requisitos de Negocio — Sentinel SST

> Basado en la propuesta presentada el 10 de septiembre de 2026 (Serviconi × JBD).

## 1. Problema

- 534.444 accidentes de trabajo en Colombia en 2025 (CCS / Fasecolda).
- Aproximadamente 1 muerte laboral por día.
- Las cámaras CCTV hoy se consultan *después* del accidente (documentación), no para prevenirlo.

## 2. La Oportunidad

- TAM global: US$12.46B (IA en videovigilancia, proyección 2030).
- Competidores globales: Protex AI, viAct, Voxel AI, SafetyMind (Seguros Bolívar ARL).
- Competidores locales ya hablan del tema (ej. Atlas).
- Diferencial: **cerrar el círculo** — que el evento se resuelva, quede probado y la ARL vea qué cambió.

## 3. Solución Propuesta

### 3.1 Circuito de prevención
1. **Evento** → detección de riesgo en video
2. **Triage** → clasificación automática de gravedad
3. **Señal privada** → aviso discreto al trabajador (autocorrección)
4. **Re-observación** → el sistema verifica si el riesgo se corrigió
5. **Cierre verificado** → si persistió, escala al profesional SST

### 3.2 Reglas de negocio
- Riesgo grave → escalamiento humano inmediato.
- Riesgo persistente o incierto → revisión del profesional SST.
- Sin control de maquinaria, sin decisiones automáticas, sin sanciones.
- Sin reconocimiento facial.
- Señal preautorizada por el responsable SST.

## 4. Diferenciación frente a competidores

1. Corrección privada antes de escalar (sin marcar al trabajador).
2. Circuito multiactor gobernado: ARL, SST, empresa, Serviconi.
3. Evidencia normalizada por exposición ("qué cambió", no una galería de trabajadores).
4. Privacidad desde el diseño (desidentificación antes de la decisión).
5. Canal dual local (ARL + SST) — objeto-caso colombiano.

## 5. Métricas del Piloto (90 días)

| Métrica | Umbral |
|---|---|
| Precisión en revisión | ≥ 85% |
| Autocorrección | ≥ 40% |
| Tiempo de revisión | ≤ 10 min/cámara/día |
| Tiempo hasta estado seguro | Reducir |
| Recurrencia del patrón de riesgo | Reducir |
| Carga humana por alerta útil | Reducir |

## 6. Modelo de Piloto

- **Diseño**: stepped-wedge (línea base silenciosa → señal privada → coaching y cierre → evaluación).
- **Participantes**: 3 empleadores, 2 proveedores SST, 1 ARL.
- **Cobertura**: 12–24 cámaras.
- **Verticales objetivo**: industrial, logística, portuario.

## 7. Fases

1. Elegir cliente piloto con cámaras actuales.
2. Línea base de 30 días (medir sin intervenir).
3. Piloto de 90 días con corrección privada.
4. Abrir primer canal: ARL o proveedor SST.

## 8. Límites (qué NO hacer)

- No prometer reducción de accidentes en X% ni "cero accidentes".
- No reemplazar al responsable SST.
- No automatizar primas de la ARL.
- No vigilar productividad ni control laboral.
- Sin reconocimiento facial, sin uso disciplinario automático.
- Humano al mando.