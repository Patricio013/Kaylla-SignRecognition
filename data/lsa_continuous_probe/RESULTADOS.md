# Extracción continua sobre la muestra de LSA64

Se procesaron 128 videos de desarrollo: las 64 clases en entrenamiento y en
validación. Se comparan los mismos 24 instantes por video (3.072 en total).
No se usaron participantes de prueba ni se modificaron los videos originales.

| Grupo y medida | Inicial: 24 fotogramas | Seguimiento denso | Continuo con asociación |
|---|---:|---:|---:|
| Entrenamiento: Alguna mano | 80.21% | 88.61% | 88.93% |
| Entrenamiento: Manos esperadas conservadas | 60.81% | 69.79% | 69.73% |
| Entrenamiento: Dos manos en clases de dos manos | 29.36% | 37.69% | 35.80% |
| Validación: Alguna mano | 67.19% | 74.93% | 78.06% |
| Validación: Manos esperadas conservadas | 49.48% | 58.40% | 62.89% |
| Validación: Dos manos en clases de dos manos | 17.23% | 27.65% | 34.66% |

La cantidad esperada de manos usa el vocabulario de LSA64 como aproximación.
No son anotaciones por fotograma: una mano en reposo puede contarse, y una mano
activa puede estar oculta. Los porcentajes no miden precisión de articulaciones
ni reconocimiento de señas.

Fotogramas procesados: 15672.
La auditoría verifica cada observación contra las detecciones originales, sin
interpolar ausencias ni duplicar o descartar manos por compartir etiqueta.

## Límites

- Los slots representan trayectorias aproximadas, no identidad anatómica garantizada.
- La asociación puede cambiar tras oclusiones, cruces o reinicios.
- Se empleó validación para comparar alternativas; falta una evaluación final independiente.
- Procesar los videos en computadora no demuestra rendimiento en Android.
- No se entrenó ni se integró un clasificador en esta etapa.

Las imágenes de diagnóstico usan coordenadas de los mismos instantes de referencia.

## Interpretación y revisión visual

La extracción continua mejora los indicadores de validación, pero no todos los
de entrenamiento: la detección de ambas manos baja de 37,69 % a 35,80 % en ese
grupo. No hay una mejora uniforme ni evidencia de exactitud de reconocimiento.

La auditoría independiente verificó 128 archivos y sus 15.672 fotogramas, además
de recalcular las métricas en los 3.072 instantes de referencia. No se perdieron
detecciones por la asignación. Esto no garantiza que los slots mantengan siempre
la identidad física de cada mano.

Hay cinco videos de validación sin detecciones en los instantes de referencia.
Cuatro no tienen detecciones en todo el video: 014_008_001, 029_008_001,
044_008_001 y 062_008_001. El detalle está en audit.json. Sus trayectorias quedan
ausentes, sin inventar coordenadas para completarlas.

La imagen de validación muestra ejemplos de las clases 29 y 44 con manos visibles
sin puntos. También hay ejemplos de las clases 34 y 19 con detecciones sobre
manos abiertas, cerradas y en distintas posiciones. Se revisaron 12 imágenes;
no se anotó la posición correcta de cada articulación ni cada identidad física.

Esta versión es una candidata para un entrenamiento experimental, con máscaras
de presencia y análisis por clase. No se considera resuelta la extracción: hace
falta tratar explícitamente los videos sin información y medir reconocimiento
antes de adoptar un modelo. Los resultados sobre estos videos con guantes no
demuestran funcionamiento sobre señas reales sin guantes.
