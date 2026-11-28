# Primer clasificador experimental de LSA64

Época seleccionada: 17 de 24 ejecutadas.
Videos usados para aprender: 2205; vacíos excluidos: 35.
Se evaluaron los 320 videos de validación, sin excluir las 14 secuencias vacías.

- Acierto en validación completa: 77.81%.
- Macro F1: 0.7598.
- Clase correcta entre las cinco primeras: 91.25%.
- Acierto solo en clips con detecciones (métrica complementaria): 81.37%.
- Acierto en entrenamiento completo: 95.80%.

Los clips sin manos producen abstención, no una seña inventada. No se definió
todavía un umbral de rechazo para otras entradas. El conjunto de prueba no se
procesó ni se utilizó para seleccionar el modelo. Validación sí se usó para
seleccionar la época, por lo que no es una evaluación final independiente.

No demuestra reconocimiento de señas sin guantes ni funcionamiento en el celular.
Las clases siguen identificadas por número; falta verificar su correspondencia
con palabras antes de mostrarlas en la aplicación.
