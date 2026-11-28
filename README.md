# Reconocimiento de señas aisladas — Kaylla

Este módulo incluye un primer modelo temporal entrenado para las 64 clases de
LSA64 y un servicio de predicción integrado con la pantalla auditiva de Kaylla.

## Inspección del dataset

Desde la raíz de Kaylla, usando el entorno existente que dispone de OpenCV:

```powershell
& ./NavegacionAI/venv/Scripts/python.exe ./SignRecognition/inspect_dataset.py --dataset ./signdataset/lsa64_raw/all
```

Los manifiestos se guardan en `data/manifests/`, sin mover ni modificar los videos.
Cada ruta es relativa a la carpeta de videos. Identificadores de clases: 1 a 64;
la conversión a índices del modelo y a etiquetas en español se definirá después.

Separación inicial por identificador de persona:

- Entrenamiento: 1–7.
- Validación: 8.
- Prueba: 9–10.

No usar prueba para elegir arquitectura, hiperparámetros o umbral. Esta división
es un punto de partida reproducible, no un resultado de precisión ni un protocolo
de validación cruzada. La documentación del dataset advierte que el participante
10 cambia entre las dos sesiones de grabación.

Antes de elegir MediaPipe se debe medir su cobertura sobre los videos, grabados
con guantes de colores, y probar extracción sobre manos sin guantes. Un resultado
con LSA64 no demuestra rendimiento con videos de usuarios reales. Las señas son
secuencias de movimiento; una foto aislada no sustituye el video.

Fuente: https://facundoq.github.io/datasets/lsa64/

La licencia publicada es CC BY-NC-SA 4.0. Mantener atribución; el uso comercial
del dataset no está autorizado por esa licencia. Para comercializar el módulo,
resolver las condiciones con los autores o utilizar datos con autorización adecuada.

## Prueba de extracción con MediaPipe

El módulo utiliza su propio entorno `.venv`, separado del servicio de navegación.
Para recrearlo con Python compatible y las dependencias fijadas:

```powershell
python -m venv SignRecognition/.venv
& ./SignRecognition/.venv/Scripts/python.exe -m pip install -r SignRecognition/requirements.txt
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/download_hand_model.py
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/probe_landmarks.py --dataset ./signdataset/lsa64_raw/all
```

La prueba selecciona 128 videos: uno por clase de los participantes de entrenamiento
(rotando entre 1 y 7) y uno por clase del participante 8 de validación. No utiliza
prueba. En cada video toma 24 fotogramas distribuidos en su duración, manteniendo
el orden y timestamps; limita el ancho a 960 píxeles y solicita hasta dos manos
con umbrales de detección, presencia y seguimiento de 0,5. Reinicia el detector
por video para no arrastrar seguimiento entre personas.

Salidas en `data/landmark_probe/`:

- `coverage.json`: configuración, hash del modelo, métricas, fallos y detalle.
- `coverage.csv`: métricas por video para revisar casos débiles.
- `landmarks/*.npz`: coordenadas normalizadas, máscara de presencia, índices
  de fotograma y timestamps. Dimensiones: fotogramas × 2 manos × 21 puntos × 3.
  Los puntos ausentes se guardan como NaN; no son coordenadas cero.

Los slots de manos se basan en Left/Right informado por MediaPipe; no garantizan
identidad anatómica o estabilidad durante cruces de manos. El material no se refleja
horizontalmente. Los porcentajes miden presencia de detecciones, no exactitud de
dedos ni reconocimiento de señas. La cobertura de manos activas usa la tabla H
de LSA64 como aproximación y puede contar una mano en reposo. La ventana central
del video no equivale a una anotación de inicio y fin de la seña.

El tiempo reportado corresponde solamente a inferencia en esta computadora,
excluyendo carga del modelo y decodificación; no predice latencia en Android.
La elección del clasificador debe esperar la revisión de cobertura y de ejemplos.

API utilizada: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python

Para comprobar los archivos producidos y generar una vista de diagnóstico:

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/validate_probe.py
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/preview_landmarks.py --dataset ./signdataset/lsa64_raw/all
```

## Comparación de configuraciones

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/compare_extraction.py --dataset ./signdataset/lsa64_raw/all
```

Reutiliza la prueba inicial como referencia. Primero compara 24 videos de 12
clases preseleccionadas (seis de una mano y seis de dos manos), pertenecientes a
entrenamiento y validación. Cambia un factor por vez: ancho de 1280 en lugar de
960; los tres umbrales a 0,3 en lugar de 0,5; o seguimiento con 48 fotogramas
uniformes adicionales a los 24 originales. En esta última opción la unión puede
superar 48 fotogramas procesados, pero las métricas siempre se calculan sobre los
mismos 24 fotogramas originales. Esto permite comparar cobertura sin cambiar
los instantes evaluados.

Selecciona de forma exploratoria la configuración con mayor cobertura de slots
guardados para la cantidad esperada de manos y la comprueba en los 128 videos.
Guarda resultados y coordenadas en `data/extraction_comparison/`, conservando
la referencia original. La selección utiliza validación y no constituye una
evaluación final independiente. El script se detiene ante errores de procesamiento.

Una mejora de cobertura puede incluir detecciones falsas y no justifica por sí
sola entrenar o adoptar la configuración. Revisar ejemplos visuales. Los tiempos
de ejecuciones distintas tampoco son un benchmark controlado de velocidad.

Una vez terminada la comparación, ejecutar la auditoría y generar el informe:

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/report_comparison.py
```

Resultados de la ejecución inicial: `data/extraction_comparison/RESULTADOS.md`.

## Videos personales sin guantes

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/probe_personal.py --dataset ./signdataset/pruebas_sin_guantes
```

Compara la extracción inicial y el seguimiento denso en los mismos 24 instantes
de cada video MP4. Guarda metadatos, hashes, coordenadas, cobertura y vistas de
diagnóstico en `data/personal_probe/`. No asigna clases de LSA64 a movimientos sin
etiquetar, ni incorpora estas grabaciones a entrenamiento, validación o prueba.
Verifica coordenadas, orden temporal y que los originales no hayan cambiado.
Las salidas personales están excluidas de Git por contener imágenes del usuario.

Estos videos permiten revisar el seguimiento sin guantes, pero no medir precisión
de reconocimiento ni aislar el efecto de los guantes respecto de las otras
diferencias con LSA64. La proporción de dos manos detectadas no es una tasa de
acierto sin anotar primero cuántas manos están visibles.

## Extracción continua y seguimiento de ambas manos

```powershell
& ./SignRecognition/.venv/Scripts/python.exe -m unittest discover -s SignRecognition -p test_hand_tracking.py
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/probe_continuous.py --dataset ./signdataset/pruebas_sin_guantes
```

La extracción continua decodifica y procesa todos los fotogramas en orden, sin
buscar posiciones aisladas del video. Utiliza el mismo modelo y umbrales que las
pruebas anteriores y compara los mismos 24 instantes originales por video.
No demuestra rendimiento en tiempo real en Android: se ejecuta sin límite de
tiempo en la computadora. Los timestamps se calculan con el FPS nominal del MP4;
para captura en vivo habrá que utilizar timestamps reales de la cámara.

`hand_tracking.py` asigna como máximo dos detecciones a dos slots mediante distancia
entre centros de palma y una predicción breve de movimiento. Left/Right tiene un
peso secundario: dos etiquetas iguales no provocan que se descarte una mano.
La asociación caduca tras 500 ms sin observaciones y reinicia ante saltos grandes.
Estos parámetros son iniciales, no calibrados con anotaciones de identidad.

Los slots ahora son **trayectorias temporales**, no manos anatómicas garantizadas.
Pueden intercambiarse en cruces o después de una oclusión. La ambigüedad del costo
se guarda como diagnóstico y no detecta necesariamente todos los intercambios.
No se interpola, suaviza ni repite la última observación para llenar ausencias.

En `data/continuous_probe/landmarks/` se guardan todos los fotogramas: coordenadas,
presencia, timestamps, detecciones originales, etiquetas y confianza de MediaPipe,
índice de detección asignada a cada slot y bandera de asociación ambigua. Esto
permite revisar la asignación sin ejecutar de nuevo el modelo. La auditoría
comprueba que cada observación guardada coincide exactamente con una detección
y que ninguna detección se pierde o duplica por la asignación.

Las salidas personales están excluidas de Git. `coverage.json` y `RESULTADOS.md`
contienen la comparación; las imágenes muestran ejemplos para inspección visual.

## Extracción continua sobre la muestra de LSA64

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/probe_lsa_continuous.py --dataset ./signdataset/lsa64_raw/all
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/validate_lsa_continuous.py
```

Repite la extracción continua en los 128 videos de desarrollo ya utilizados,
sin acceder a participantes 9 o 10. Procesa todos los fotogramas, pero compara
solo los mismos 24 instantes por video con las dos extracciones anteriores.
Los resultados se guardan en `data/lsa_continuous_probe/`, por separado de los
videos personales y de las salidas anteriores. `coverage.json` marca `complete`
como falso mientras la ejecución no haya terminado. Un error detiene el proceso.

La auditoría comprueba cantidad de fotogramas contra los manifiestos, clases,
participantes, coordenadas, correspondencia con detecciones originales y métricas
recalculadas a partir de los archivos. Las imágenes de diagnóstico se generan
con un subconjunto de los instantes de referencia para facilitar la revisión.

## Preparación reanudable de entrenamiento y validación

```powershell
# Tanda piloto: 32 videos nuevos de la repetición 2, en 16 clases.
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/prepare_dataset.py --dataset ./signdataset/lsa64_raw/all
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/audit_preparation.py
```

La salida se guarda en `data/prepared_development/`. Cada video tiene extracción
completa, secuencia de 64 pasos y metadatos con hashes del original, modelo,
código y salidas. Si se interrumpe, repetir el mismo comando reutiliza los
archivos íntegros compatibles. Cambiar código, modelo o configuración invalida
esa compatibilidad. No reutiliza automáticamente las extracciones de pruebas
anteriores, que no tienen todos estos metadatos de procedencia.

Para procesar los 2.240 videos de entrenamiento y 320 de validación, conservando
la tanda piloto compatible:

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/prepare_dataset.py --dataset ./signdataset/lsa64_raw/all --full
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/audit_preparation.py
```

No selecciona videos de prueba. El estado `preparation.json` indica si terminó;
cada archivo de metadatos se publica tras completar su extracción. Los resultados
de una ejecución incompleta no deben tratarse como un dataset completo.

Las secuencias guardan `coordinates` (64 × 2 × 21 × 3), `present` (64 × 2), índices
y tiempos originales, duración, ambigüedad de asociación, índice de clase (0–63)
y participante. El participante se conserva para auditar las divisiones, no como
entrada del futuro clasificador. Los pasos temporales seleccionan la observación
más cercana a tiempos uniformes; pueden repetir un fotograma en clips cortos.
No interpolan ausencias. Solo la representación numérica utiliza cero donde la
máscara indica ausencia; la extracción original conserva NaN.

Las coordenadas siguen normalizadas respecto de la imagen por MediaPipe; esta
etapa no agrega normalización de posición/tamaño ni entrena un modelo. Conserva
las secuencias sin detecciones y las señala para revisión, sin quitarlas de
validación ni inventar información. `class_indices.json` establece índices de
clase; no incluye todavía una traducción verificada de cada clase a español.

`audit_preparation.py` contrasta las secuencias con los datos originales y estima
tiempo y espacio para el conjunto de desarrollo. La estimación usa la tanda fija
y puede variar; no incluye videos originales, entorno, modelo ni entrenamiento.

Para ejecutar la preparación completa y luego su auditoría de forma secuencial:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./SignRecognition/run_full_preparation.ps1
```

El script guarda `extraction.log`, `extraction-errors.log`, `audit.log` y
`audit-errors.log` en la carpeta de salida. `job_status.json` indica `extracting`,
`auditing`, `complete` o un fallo. `complete` solo se escribe si ambas etapas
terminaron correctamente. Ejecutar una sola preparación por carpeta de salida.

## Normalización y primer clasificador experimental

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/build_training_inputs.py
& ./SignRecognition/.venv/Scripts/python.exe -m unittest discover -s SignRecognition -p test_sign_features.py
```

`sign_features.py` crea 137 características por paso: forma de cada mano respecto
de su muñeca, trayectoria de muñecas centrada en el clip, posición original de
muñecas, máscaras de presencia y ambigüedad de asociación. Corrige la relación
de aspecto y escala con la longitud mediana entre muñeca y articulación central
de la palma. Conserva la posición original de muñecas para no perder por completo
la ubicación de la seña. No equivale a normalizar respecto del cuerpo o la cara.
La normalización es por clip, sin estadísticas aprendidas de validación.
Las manos ausentes siguen en cero con máscara; no se agregan observaciones.

Los archivos `data/training_inputs/train.npz` y `validation.npz` contienen
características, máscaras temporales, clases y nombres de origen. `inputs.json`
y `quality.csv` documentan procedencia y calidad. Se verifica integridad contra
las secuencias auditadas. Los IDs de participante no se usan como entrada.

Para entrenar se requiere PyTorch. En esta computadora ya está instalado en el
entorno de navegación; se utiliza sin modificar ese servicio ni sus dependencias:

```powershell
& ./NavegacionAI/venv/Scripts/python.exe -m unittest discover -s SignRecognition -p test_sign_model.py
& ./NavegacionAI/venv/Scripts/python.exe SignRecognition/train_baseline.py
```

Para un entorno independiente reproducible puede instalarse
`requirements-training.txt` en un entorno nuevo. La ejecución inicial usó
PyTorch 2.13.0+cpu y NumPy 2.2.6 del entorno existente; cada ejecución guarda
sus versiones exactas. Las pruebas de extracción usaron las versiones de su
propio entorno, indicadas en sus informes.

El modelo es una GRU bidireccional pequeña, con agregación media/máxima sobre
pasos observados. Consume un clip completo de una seña aislada; no implementa
traducción continua. Usa semilla 42, máximo 35 épocas y parada tras siete épocas
sin mejora de macro F1 en validación. Los pesos de clases se calculan solo sobre
entrenamiento. La única ampliación aleatoria intercambia ambos slots durante
todo el clip; no refleja espacialmente las señas.

Se excluyen del aprendizaje 35 clips de entrenamiento sin ninguna mano, pero se
conservan para los informes y no se elimina ningún clip de validación. Los 14
clips de validación sin manos producen abstención y cuentan como fallos en la
métrica principal sobre los 320 videos. La matriz incluye una columna adicional
de abstenciones. No hay umbral de rechazo para otros movimientos o señas ajenas
al vocabulario; las probabilidades no están calibradas.

Resultados, historial, configuración, pesos y predicciones por video se guardan
en `data/training_runs/gru_baseline_v1/`. El modelo se selecciona por validación,
por lo que estos resultados no son una evaluación final independiente. Los
participantes de prueba 9 y 10 no se cargan. Falta verificar la correspondencia
de IDs con palabras y probar señas correctas sin guantes antes de integrar.

Para contrastar las métricas finales con las predicciones guardadas:

```powershell
& ./SignRecognition/.venv/Scripts/python.exe SignRecognition/audit_baseline.py
```

Genera `audit.json`, `missing_clips.csv` y `per_class.csv` en la carpeta de la
ejecución válida `gru_baseline_v1/`. La carpeta anterior `gru_baseline/` conserva
una ejecución que falló al recargar el checkpoint y no debe utilizarse.
