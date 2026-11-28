import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from probe_landmarks import probe
from preview_landmarks import preview

BASE = Path(__file__).resolve().parent


def run(dataset, output):
    videos = sorted(dataset.glob('*.mp4'))
    if not videos:
        raise ValueError('No MP4 videos found')
    output.mkdir(parents=True, exist_ok=True)
    model = BASE / 'models/hand_landmarker.task'
    report = {
        'config': {'measured_frames': 24, 'max_width': 960, 'confidence': 0.5,
                   'mediapipe': mp.__version__, 'opencv': cv2.__version__,
                   'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest()},
        'metadata': [], 'runs': {},
        'limitations': ['Unlabelled recordings: no ground truth hand-count or landmark annotations.',
                        'Detection coverage is not accuracy or sign recognition.',
                        'Different people, gestures, framing and lighting prevent causal glove comparisons.',
                        'These recordings are kept separate from LSA64 training, validation and test.'],
    }
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        try:
            fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, image = cap.read()
            if not ok or fps <= 0 or frames < 2:
                raise ValueError(f'Invalid recording: {path.name}')
            report['metadata'].append({'path': path.name, 'fps': fps, 'frames': frames,
                                       'duration_s': frames / fps, 'decoded_width': image.shape[1],
                                       'decoded_height': image.shape[0],
                                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        finally:
            cap.release()
    for name, tracking_frames in [('baseline', 0), ('tracking_48', 48)]:
        rows = []
        for i, path in enumerate(videos, 1):
            row = probe({'path': path.name, 'split': 'personal'}, dataset, model,
                        output / name, 24, 960, 0.5, tracking_frames)
            with np.load(output / name / 'landmarks' / (path.stem + '.npz')) as saved:
                assert saved['landmarks'].shape == (24, 2, 21, 3)
                assert np.isfinite(saved['landmarks'][saved['present']]).all()
                assert np.isnan(saved['landmarks'][~saved['present']]).all()
                assert np.all(np.diff(saved['timestamps_ms']) > 0)
                assert saved['present'].sum(axis=1).tolist() == [s['slots_present'] for s in row['samples']]
            rows.append(row)
            print(f'{name}: {i}/{len(videos)}', flush=True)
        samples = [s for row in rows for s in row['samples']]
        report['runs'][name] = {'videos': rows, 'summary': {
            'videos': len(rows), 'measured_frames': len(samples),
            'any_hand': sum(s['hands_detected'] >= 1 for s in samples) / len(samples),
            'two_hands': sum(s['hands_detected'] >= 2 for s in samples) / len(samples),
            'two_stored_slots': sum(s['slots_present'] == 2 for s in samples) / len(samples),
            'slot_collisions': sum(s['hands_detected'] > s['slots_present'] for s in samples),
            'no_hand_videos': sum(r['frames_any_hand'] == 0 for r in rows),
            'processed_frames': sum(r['processed_frames'] for r in rows)}}
        (output / 'coverage.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for a, b in zip(report['runs']['baseline']['videos'], report['runs']['tracking_48']['videos']):
        assert a['path'] == b['path']
        assert [s['frame_index'] for s in a['samples']] == [s['frame_index'] for s in b['samples']]
    for meta in report['metadata']:
        assert hashlib.sha256((dataset / meta['path']).read_bytes()).hexdigest() == meta['sha256']
    for start in range(0, len(videos), 3):
        preview(dataset, output / 'tracking_48', output / f'preview_{start // 3 + 1}.png',
                [p.stem for p in videos[start:start + 3]])
    lines = ['# Prueba con videos sin guantes', '',
             'Videos personales sin etiquetas de señas ni anotaciones de manos visibles.', '',
             '| Video | Duración | Mano detectada: inicial | Mano detectada: seguimiento denso | Dos manos: seguimiento denso |',
             '|---|---:|---:|---:|---:|']
    for meta, a, b in zip(report['metadata'], report['runs']['baseline']['videos'], report['runs']['tracking_48']['videos']):
        lines.append(f'| {meta["path"]} | {meta["duration_s"]:.1f} s | {a["coverage_any"]:.1%} | {b["coverage_any"]:.1%} | {b["frames_two_hands"] / b["sampled_frames"]:.1%} |')
    lines += ['', 'Los porcentajes cuentan detecciones sobre 24 instantes por video, no su exactitud.',
              'No se conoce aún cuántas manos deberían estar visibles en cada instante.',
              'Por eso, detectar dos manos con menos frecuencia no es necesariamente un fallo.',
              'La revisión visual de ejemplos se documenta por separado en REVISION_VISUAL.md.',
              'No se entrenó un clasificador ni se modificaron los videos originales.',
              'Esta prueba no aísla el efecto de los guantes frente a iluminación, persona, encuadre o movimiento.', '']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({name: value['summary'] for name, value in report['runs'].items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=BASE / 'data/personal_probe')
    args = parser.parse_args()
    run(args.dataset, args.output)
