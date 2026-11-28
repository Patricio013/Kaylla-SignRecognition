import argparse
import hashlib
import json
from pathlib import Path

import mediapipe as mp
import numpy as np

from probe_continuous import extract
from probe_landmarks import select_sample
from preview_landmarks import preview

BASE = Path(__file__).resolve().parent


def summarize(rows):
    result = {}
    for split in ('train', 'validation'):
        subset = [r for r in rows if r['split'] == split]
        frames = [(s, r['expected_active_hands']) for r in subset for s in r['samples']]
        bilateral = [s for r in subset if r['expected_active_hands'] == 2 for s in r['samples']]
        result[split] = {
            'videos': len(subset), 'measured_frames': len(frames),
            'any_hand': float(np.mean([s['hands_detected'] >= 1 for s, _ in frames])),
            'expected_stored_slots': float(np.mean([s['slots_present'] >= n for s, n in frames])),
            'two_hands_in_bilateral_classes': float(np.mean([s['hands_detected'] >= 2 for s in bilateral])),
            'videos_without_detection_at_reference': sum(not any(s['hands_detected'] for s in r['samples']) for r in subset),
            'discarded_detections_at_reference': sum(s['hands_detected'] - s['slots_present'] for s, _ in frames),
            'processed_frames': sum(r['processed_frames'] for r in subset),
        }
    return result


def write_report(report, output):
    lines = ['# Extracción continua sobre la muestra de LSA64', '',
             'Se procesaron 128 videos de desarrollo: las 64 clases en entrenamiento y en',
             'validación. Se comparan los mismos 24 instantes por video (3.072 en total).',
             'No se usaron participantes de prueba ni se modificaron los videos originales.', '',
             '| Grupo y medida | Inicial: 24 fotogramas | Seguimiento denso | Continuo con asociación |',
             '|---|---:|---:|---:|']
    for split, label in [('train', 'Entrenamiento'), ('validation', 'Validación')]:
        for key, title in [('any_hand', 'Alguna mano'), ('expected_stored_slots', 'Manos esperadas conservadas'),
                           ('two_hands_in_bilateral_classes', 'Dos manos en clases de dos manos')]:
            numbers = [report[name][split][key] for name in ('baseline_summary', 'previous_summary', 'summary')]
            lines.append(f'| {label}: {title} | {numbers[0]:.2%} | {numbers[1]:.2%} | {numbers[2]:.2%} |')
    lines += ['', 'La cantidad esperada de manos usa el vocabulario de LSA64 como aproximación.',
              'No son anotaciones por fotograma: una mano en reposo puede contarse, y una mano',
              'activa puede estar oculta. Los porcentajes no miden precisión de articulaciones',
              'ni reconocimiento de señas.', '',
              f'Fotogramas procesados: {sum(m["processed_frames"] for m in report["summary"].values())}.',
              'La auditoría verifica cada observación contra las detecciones originales, sin',
              'interpolar ausencias ni duplicar o descartar manos por compartir etiqueta.', '',
              '## Límites', '',
              '- Los slots representan trayectorias aproximadas, no identidad anatómica garantizada.',
              '- La asociación puede cambiar tras oclusiones, cruces o reinicios.',
              '- Se empleó validación para comparar alternativas; falta una evaluación final independiente.',
              '- Procesar los videos en computadora no demuestra rendimiento en Android.',
              '- No se entrenó ni se integró un clasificador en esta etapa.', '',
              'Las imágenes de diagnóstico usan coordenadas de los mismos instantes de referencia.', '']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')


def run(dataset, output):
    baseline = json.loads((BASE / 'data/landmark_probe/coverage.json').read_text(encoding='utf-8'))
    previous = json.loads((BASE / 'data/extraction_comparison/confirmation_tracking_48/coverage.json').read_text(encoding='utf-8'))
    comparison = json.loads((BASE / 'data/extraction_comparison/comparison.json').read_text(encoding='utf-8'))
    selected = select_sample(BASE / 'data/manifests')
    assert len(selected) == len(previous['videos']) == 128
    for selected_row, old in zip(selected, previous['videos']):
        assert selected_row['path'] == old['path']
        assert int(selected_row['signer_id']) == old['signer_id'] <= 8
        assert selected_row['split'] == old['split'] in ('train', 'validation')
    model = BASE / 'models/hand_landmarker.task'
    assert hashlib.sha256(model.read_bytes()).hexdigest() == baseline['config']['model_sha256']
    assert mp.__version__ == baseline['config']['mediapipe']
    output.mkdir(parents=True, exist_ok=True)
    report = {'config': {'model_sha256': baseline['config']['model_sha256'], 'mediapipe': mp.__version__,
                         'max_width': 960, 'confidence': 0.5, 'processing': 'Every frame sequentially',
                         'tracker_max_gap_ms': 500, 'tracker_max_distance': 0.35,
                         'timestamps': 'Frame index / nominal FPS'},
              'baseline_summary': comparison['baseline_full'], 'previous_summary': comparison['confirmation'],
              'videos': [], 'complete': False}
    for i, old in enumerate(previous['videos'], 1):
        row = extract(dataset / old['path'], model, output, old)
        assert [s['timestamp_ms'] for s in row['samples']] == [s['timestamp_ms'] for s in old['samples']]
        row.update({k: old[k] for k in ('split', 'class_id', 'signer_id', 'expected_active_hands')})
        report['videos'].append(row)
        if i % 8 == 0:
            (output / 'coverage.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(f'Continuous LSA64: {i}/128', flush=True)
    for split in ('train', 'validation'):
        assert sorted(r['class_id'] for r in report['videos'] if r['split'] == split) == list(range(1, 65))
    report['summary'] = summarize(report['videos'])
    report['complete'] = True
    (output / 'coverage.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_report(report, output)
    validation = [r for r in report['videos'] if r['split'] == 'validation']
    old_by_path = {r['path']: r for r in previous['videos']}
    def coverage(r):
        return np.mean([s['slots_present'] >= r['expected_active_hands'] for s in r['samples']])
    difficult = sorted([r for r in validation if r['expected_active_hands'] == 2], key=coverage)[:2]
    gains = sorted(validation, key=lambda r: coverage(r) - old_by_path[r['path']]['coverage_expected_count'], reverse=True)
    chosen = difficult + [r for r in gains if r['path'] not in {v['path'] for v in difficult}][:2]
    anchor_folder = output / 'preview_reference/landmarks'
    anchor_folder.mkdir(parents=True, exist_ok=True)
    for row in chosen:
        name = Path(row['path']).stem
        indices = np.array([s['frame_index'] for s in row['samples']])
        with np.load(output / 'landmarks' / (name + '.npz')) as data:
            np.savez_compressed(anchor_folder / (name + '.npz'), landmarks=data['landmarks'][indices],
                                present=data['present'][indices], frame_indices=indices,
                                timestamps_ms=data['timestamps_ms'][indices])
    preview(dataset, output / 'preview_reference', output / 'preview_validation.png',
            [Path(r['path']).stem for r in chosen])
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=BASE / 'data/lsa_continuous_probe')
    args = parser.parse_args()
    run(args.dataset, args.output)
