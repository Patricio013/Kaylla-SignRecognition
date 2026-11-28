import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
FOLDER = BASE / 'data/extraction_comparison'


def report():
    comparison = json.loads((FOLDER / 'comparison.json').read_text(encoding='utf-8'))
    assert 'confirmation' in comparison, 'Comparison is still running'
    reference = json.loads((BASE / 'data/landmark_probe/coverage.json').read_text(encoding='utf-8'))
    old = {r['path']: r for r in reference['videos']}
    checked = 0
    for folder in FOLDER.iterdir():
        if not folder.is_dir():
            continue
        data = json.loads((folder / 'coverage.json').read_text(encoding='utf-8'))
        for row in data['videos']:
            assert row['signer_id'] <= 8 and row['split'] in ('train', 'validation')
            with np.load(folder / 'landmarks' / (Path(row['path']).stem + '.npz')) as saved:
                assert saved['landmarks'].shape == (24, 2, 21, 3)
                assert np.isfinite(saved['landmarks'][saved['present']]).all()
                assert np.isnan(saved['landmarks'][~saved['present']]).all()
                assert np.all(np.diff(saved['timestamps_ms']) > 0)
                assert saved['present'].sum(axis=1).tolist() == [s['slots_present'] for s in row['samples']]
                assert saved['frame_indices'].tolist() == [s['frame_index'] for s in old[row['path']]['samples']]
            checked += 1
    lines = ['# Comparación de extracción de manos', '',
             'Se compararon tres alternativas en 24 videos de desarrollo. La más prometedora',
             'se verificó sobre los 128 videos originales. No se usó el conjunto de prueba.', '',
             '## Comparación inicial: slots guardados para la cantidad esperada de manos', '',
             '| Configuración | Entrenamiento | Validación |', '|---|---:|---:|']
    for name, metrics in comparison['screen'].items():
        lines.append(f'| {name} | {metrics["train"]["expected_stored_slots"]:.2%} | {metrics["validation"]["expected_stored_slots"]:.2%} |')
    lines += ['', f'Opción seleccionada para comprobación: `{comparison["winner"]}`.', '',
              '## Comprobación en los 128 videos', '',
              '| Medida | Entrenamiento inicial | Entrenamiento nuevo | Validación inicial | Validación nueva |',
              '|---|---:|---:|---:|---:|']
    for key, label in [('any_hand', 'Al menos una mano'), ('expected_stored_slots', 'Slots para manos esperadas'),
                       ('two_hands_in_bilateral_classes', 'Dos manos en clases de dos manos')]:
        b, n = comparison['baseline_full'], comparison['confirmation']
        lines.append(f'| {label} | {b["train"][key]:.2%} | {n["train"][key]:.2%} | {b["validation"][key]:.2%} | {n["validation"][key]:.2%} |')
    lines += ['', '**Estos porcentajes no miden reconocimiento de señas ni precisión de los puntos.**', '',
              'La cantidad esperada de manos es una aproximación basada en el vocabulario del dataset.',
              'La selección usó validación; sus resultados no son una evaluación final independiente.',
              'Se evaluaron exactamente los mismos 24 instantes por video en todas las variantes.',
              'El seguimiento denso procesa fotogramas adicionales y requiere más trabajo total.',
              'Las latencias de ejecuciones separadas no constituyen una comparación controlada.', '',
              f'Auditoría: {checked} archivos de coordenadas verificados (incluye comparación y comprobación).',
              'Se comprobó orden temporal, correspondencia con fotogramas originales, ausencia de participantes',
              'de prueba, valores finitos para manos presentes y NaN para manos ausentes.', '',
              '## Interpretación y siguiente paso', '',
              f'La opción comprobada conserva {comparison["confirmation"]["validation"]["no_hand_videos"]} videos de validación sin detecciones.',
              f'Procesó {sum(m["processed_frames"] for m in comparison["confirmation"].values())} fotogramas para evaluar los mismos 3.072 instantes de referencia.',
              'La cobertura de ambas manos sigue siendo limitada. No se adopta todavía esta',
              'extracción como procedimiento definitivo para todo el dataset.', '',
              'En ejemplos revisados permanecen manos visibles sin puntos, en algunas posturas',
              'y superposiciones. Los guantes son una posible dificultad, pero esta prueba no',
              'aísla su efecto. El siguiente paso recomendado es comparar la extracción en',
              'videos sin guantes y evaluar otra representación si persiste la pérdida de',
              'información. No conviene rellenar trayectorias como si fueran mediciones reales',
              'y entrenar sin evaluar esa limitación.', '',
              'También quedan conflictos de etiqueta izquierda/derecha, que deben resolverse',
              'antes de usar los slots como trayectorias estables. No se integró todavía un',
              'clasificador en la aplicación ni se modificaron los videos originales.', '',
              'Ejemplos revisados: `preview_tracking.png` y `preview_validation.png`.', '']
    (FOLDER / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Audited {checked} coordinate files. Report: {FOLDER / "RESULTADOS.md"}')


if __name__ == '__main__':
    report()
