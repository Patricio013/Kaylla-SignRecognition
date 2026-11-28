import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_tracking import HandTracker
from preview_landmarks import preview

BASE = Path(__file__).resolve().parent


def extract(path, model, output, reference):
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    cap = cv2.VideoCapture(str(path))
    stored, raw, sources, times, counts, labels_all, scores_all, ambiguities = [], [], [], [], [], [], [], []
    resets = 0
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open {path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError('Invalid frame rate')
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        tracker = HandTracker()
        with vision.HandLandmarker.create_from_options(options) as detector:
            index = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if image.shape[1] > 960:
                    image = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])))
                timestamp = int(round(index * 1000 / fps))
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                result = detector.detect_for_video(rgb, timestamp)
                hands = [np.array([(p.x, p.y, p.z) for p in h], dtype=np.float32) for h in result.hand_landmarks]
                labels = [c[0].category_name if c else 'Unknown' for c in result.handedness]
                scores = [c[0].score if c else 0.0 for c in result.handedness]
                points, assignment, ambiguous, restarted = tracker.update(hands, labels, timestamp)
                raw_points = np.full((2, 21, 3), np.nan, dtype=np.float32)
                raw_labels = np.full(2, -1, dtype=np.int8)
                raw_scores = np.full(2, np.nan, dtype=np.float32)
                for j, hand in enumerate(hands):
                    raw_points[j] = hand
                    raw_labels[j] = {'Left': 0, 'Right': 1}.get(labels[j], -1)
                    raw_scores[j] = scores[j]
                stored.append(points)
                raw.append(raw_points)
                sources.append(assignment)
                times.append(timestamp)
                counts.append(len(hands))
                labels_all.append(raw_labels)
                scores_all.append(raw_scores)
                ambiguities.append(ambiguous)
                resets += restarted
                index += 1
    finally:
        cap.release()
    points, source, raw_points = np.array(stored), np.array(sources), np.array(raw)
    present = source >= 0
    indices = np.array([s['frame_index'] for s in reference['samples']])
    assert len(points) > indices.max()
    assert np.all(np.diff(times) > 0)
    assert np.isfinite(points[present]).all() and np.isnan(points[~present]).all()
    assert np.array_equal(present.sum(axis=1), counts), 'An observed hand was lost during assignment'
    for i, assignment in enumerate(source):
        used = assignment[assignment >= 0]
        assert len(set(used.tolist())) == len(used)
        for slot, detection in enumerate(assignment):
            if detection >= 0:
                np.testing.assert_array_equal(points[i, slot], raw_points[i, detection])
    assert before_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    folder = output / 'landmarks'
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / (path.stem + '.npz'), landmarks=points, present=present,
                        frame_indices=np.arange(len(points)), timestamps_ms=np.array(times),
                        detection_index=source, raw_landmarks=raw_points,
                        raw_handedness=np.array(labels_all), raw_handedness_score=np.array(scores_all),
                        association_ambiguous=np.array(ambiguities))
    labels_array = np.array(labels_all)
    legacy_slots = [len(set(labels_array[i, :count].tolist())) for i, count in enumerate(counts)]
    samples = [{'frame_index': int(i), 'timestamp_ms': times[i], 'hands_detected': counts[i],
                'slots_present': int(present[i].sum()), 'label_only_slots': legacy_slots[i],
                'association_ambiguous': bool(ambiguities[i])} for i in indices]
    return {'path': path.name, 'sha256': before_hash, 'fps': fps, 'processed_frames': len(points),
            'measured_frames': len(samples), 'association_ambiguous_frames': sum(ambiguities),
            'association_distance_resets': resets, 'samples': samples}


def summarize(rows):
    samples = [s for r in rows for s in r['samples']]
    return {'videos': len(rows), 'measured_frames': len(samples),
            'any_hand': float(np.mean([s['hands_detected'] >= 1 for s in samples])),
            'two_hands': float(np.mean([s['hands_detected'] == 2 for s in samples])),
            'two_stored_slots': float(np.mean([s['slots_present'] == 2 for s in samples])),
            'two_label_only_slots': float(np.mean([s['label_only_slots'] == 2 for s in samples])),
            'discarded_detections': sum(s['hands_detected'] - s['slots_present'] for s in samples),
            'label_conflict_frames': sum(s['hands_detected'] > s['label_only_slots'] for s in samples),
            'ambiguous_measured_frames': sum(s['association_ambiguous'] for s in samples),
            'processed_frames': sum(r['processed_frames'] for r in rows)}


def run(dataset, output):
    reference = json.loads((BASE / 'data/personal_probe/coverage.json').read_text(encoding='utf-8'))
    model = BASE / 'models/hand_landmarker.task'
    assert hashlib.sha256(model.read_bytes()).hexdigest() == reference['config']['model_sha256']
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    metadata = {r['path']: r for r in reference['metadata']}
    previous = reference['runs']['tracking_48']['videos']
    for i, old in enumerate(previous, 1):
        path = dataset / old['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata[path.name]['sha256']
        row = extract(path, model, output, old)
        assert [s['timestamp_ms'] for s in row['samples']] == [s['timestamp_ms'] for s in old['samples']]
        rows.append(row)
        print(f'Continuous: {i}/{len(previous)} ({row["processed_frames"]} frames)', flush=True)
    report = {'config': {'frame_processing': 'Every decoded frame, sequentially; nominal FPS timestamps',
                         'max_width': 960, 'confidence': 0.5, 'model_sha256': reference['config']['model_sha256'],
                         'mediapipe': mp.__version__, 'opencv': cv2.__version__,
                         'tracker_max_gap_ms': 500, 'tracker_max_distance': 0.35},
              'summary': summarize(rows), 'previous_summary': reference['runs']['tracking_48']['summary'],
              'videos': rows,
              'limitations': ['Los slots son trayectorias temporales, no manos anatómicas izquierda/derecha garantizadas.',
                              'La asociación es aproximada y puede intercambiar identidades en cruces u oclusiones.',
                              'Las coordenadas ausentes no se interpolan ni se copian desde observaciones anteriores.',
                              'La cobertura usa los mismos 24 instantes de referencia, no todos los fotogramas procesados.',
                              'No hay anotaciones de manos visibles o articulaciones; no se mide reconocimiento.',
                              'La extracción en computadora no demuestra rendimiento en tiempo real en el celular.']}
    (output / 'coverage.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], indent=2), flush=True)
    for start in range(0, len(rows), 3):
        preview(dataset, output, output / f'preview_{start // 3 + 1}.png',
                [Path(r['path']).stem for r in rows[start:start + 3]])
    lines = ['# Extracción continua y asociación temporal', '',
             'Se procesaron todos los fotogramas en orden. La comparación utiliza los mismos',
             '24 instantes por video de la prueba previa (216 instantes en nueve videos).', '',
             '| Medida | Seguimiento de 48 fotogramas más referencia | Extracción continua |',
             '|---|---:|---:|']
    for key, label in [('any_hand', 'Alguna mano detectada'), ('two_hands', 'Dos manos detectadas'),
                       ('two_stored_slots', 'Dos manos conservadas')]:
        lines.append(f'| {label} | {report["previous_summary"][key]:.2%} | {report["summary"][key]:.2%} |')
    lines += ['', '## Límites', '', *[f'- {s}' for s in report['limitations']], '',
              'La asignación conserva cada detección exactamente una vez. No agrega detecciones',
              'ni garantiza que cada slot siga la misma mano física durante todo el video.',
              'Las coincidencias ambiguas se guardan para revisión; no son una tasa de error.',
              'Las métricas no indican precisión de reconocimiento de señas.', '']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=BASE / 'data/continuous_probe')
    args = parser.parse_args()
    run(args.dataset, args.output)
