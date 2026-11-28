# Prueba inicial de extracción — 17/10/2026

Se procesaron 128 videos, dos por cada clase de LSA64, con 24 fotogramas por
video: 3.072 fotogramas. No hubo errores de apertura o procesamiento. No se
utilizaron los participantes reservados para prueba (9 y 10).

| Medida | Entrenamiento (64 videos) | Validación (64 videos) |
|---|---:|---:|
| Fotogramas con al menos una mano detectada | 80,21 % | 67,19 % |
| Cobertura media de la cantidad esperada de manos | 61,39 % | 49,67 % |
| Videos sin ninguna mano detectada | 1 | 5 |

La cantidad esperada se aproxima con la tabla de señas de una o dos manos del
dataset. No indica que las manos detectadas sean las activas ni mide la precisión
de los puntos. No interpretar estos porcentajes como precisión de reconocimiento.

La validación de archivos comprobó dimensiones, coordenadas presentes y ausentes,
orden temporal y selección de clases. En 36 fotogramas se detectaron dos manos
con la misma etiqueta Left/Right: el archivo conserva la de mayor confianza en
ese slot. Este comportamiento deberá resolverse antes de usar esos archivos para
entrenamiento; no representan dos trayectorias completas y estables.

La vista `preview_difficult.png` muestra ejemplos con ausencia de detecciones o
una sola mano localizada cuando ambas están visibles, así como manos que se
superponen. La inspección es cualitativa y no permite atribuir todos los fallos
a los guantes, la postura o la superposición por separado.

## Decisión

No lanzar todavía una extracción completa ni entrenar un clasificador sobre
estos puntos como si estuvieran completos. Comparar primero configuraciones de
extracción sobre entrenamiento y validación: resolución, muestreo temporal y
umbrales. También hace falta probar manos sin guantes y revisar la asignación
estable de ambas manos. Mantener el conjunto de prueba reservado hasta fijar
el procedimiento. Si la cobertura sigue siendo insuficiente, evaluar otra
representación del video en lugar de depender exclusivamente de estos puntos.

La configuración y las métricas detalladas están en `coverage.json`; los scripts
y sus comandos están documentados en el README del módulo. No se modificaron
los videos originales ni se integró aún reconocimiento en la aplicación.
