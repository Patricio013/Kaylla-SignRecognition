# Preparación de datos de desarrollo

Videos preparados y auditados: 2560.
Archivos reutilizados en la última ejecución: 32.
Tiempo de extracción medido: 15381.5 segundos.
Extracciones originales: 153.28 MiB.
Secuencias preparadas: 40.83 MiB.

## Formato

- 64 pasos temporales, 2 trayectorias, 21 puntos, 3 coordenadas.
- Coordenadas normalizadas respecto de la imagen por MediaPipe; aún sin normalización adicional de posición o tamaño.
- Máscara de presencia independiente: los ceros en manos ausentes son marcadores numéricos, no mediciones.
- Muestreo de la observación más cercana en el tiempo, sin interpolar manos ausentes.
- Se conservan índices originales, timestamps, duración, clase (0 a 63) y participante.
- Los videos completamente sin detecciones se conservan y se identifican para revisión.

Secuencias sin ninguna mano entre los pasos muestreados: 49.

## Medición de entrenamiento y validación completos

| Grupo | Videos | Horas de extracción medidas | Datos generados (MiB) |
|---|---:|---:|---:|
| Entrenamiento | 2240 | 3.77 | 173.7 |
| Validación | 320 | 0.50 | 20.5 |

La extracción y la auditoría del conjunto de desarrollo están completas.
Los tiempos suman las mediciones por video, incluida la tanda piloto reutilizada.
No incluyen entrenamiento del modelo ni procesamiento del conjunto de prueba.
Las secuencias vacías están identificadas para revisión y no se quitaron de validación.
