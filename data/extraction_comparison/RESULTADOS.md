# Comparación de extracción de manos

Se compararon tres alternativas en 24 videos de desarrollo. La más prometedora
se verificó sobre los 128 videos originales. No se usó el conjunto de prueba.

## Comparación inicial: slots guardados para la cantidad esperada de manos

| Configuración | Entrenamiento | Validación |
|---|---:|---:|
| baseline | 41.32% | 44.44% |
| resolution_1280 | 43.06% | 43.75% |
| confidence_030 | 41.67% | 45.83% |
| tracking_48 | 45.49% | 49.31% |

Opción seleccionada para comprobación: `tracking_48`.

## Comprobación en los 128 videos

| Medida | Entrenamiento inicial | Entrenamiento nuevo | Validación inicial | Validación nueva |
|---|---:|---:|---:|---:|
| Al menos una mano | 80.21% | 88.61% | 67.19% | 74.93% |
| Slots para manos esperadas | 60.81% | 69.79% | 49.48% | 58.40% |
| Dos manos en clases de dos manos | 29.36% | 37.69% | 17.23% | 27.65% |

**Estos porcentajes no miden reconocimiento de señas ni precisión de los puntos.**

La cantidad esperada de manos es una aproximación basada en el vocabulario del dataset.
La selección usó validación; sus resultados no son una evaluación final independiente.
Se evaluaron exactamente los mismos 24 instantes por video en todas las variantes.
El seguimiento denso procesa fotogramas adicionales y requiere más trabajo total.
Las latencias de ejecuciones separadas no constituyen una comparación controlada.

Auditoría: 200 archivos de coordenadas verificados (incluye comparación y comprobación).
Se comprobó orden temporal, correspondencia con fotogramas originales, ausencia de participantes
de prueba, valores finitos para manos presentes y NaN para manos ausentes.

## Interpretación y siguiente paso

La opción comprobada conserva 5 videos de validación sin detecciones.
Procesó 8013 fotogramas para evaluar los mismos 3.072 instantes de referencia.
La cobertura de ambas manos sigue siendo limitada. No se adopta todavía esta
extracción como procedimiento definitivo para todo el dataset.

En ejemplos revisados permanecen manos visibles sin puntos, en algunas posturas
y superposiciones. Los guantes son una posible dificultad, pero esta prueba no
aísla su efecto. El siguiente paso recomendado es comparar la extracción en
videos sin guantes y evaluar otra representación si persiste la pérdida de
información. No conviene rellenar trayectorias como si fueran mediciones reales
y entrenar sin evaluar esa limitación.

También quedan conflictos de etiqueta izquierda/derecha, que deben resolverse
antes de usar los slots como trayectorias estables. No se integró todavía un
clasificador en la aplicación ni se modificaron los videos originales.

Ejemplos revisados: `preview_tracking.png` y `preview_validation.png`.
