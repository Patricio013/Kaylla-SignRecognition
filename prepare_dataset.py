import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import mediapipe as mp
import numpy as np

from probe_continuous import extract

BASE = Path(__file__).resolve().parent
PILOT_CLASSES = {1, 9, 17, 25, 33, 40, 52, 64, 29, 31, 35, 43, 48, 55, 60, 63}
STEPS = 64


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def development_rows(pilot):
    rows = []
    for split in ('train', 'validation'):
        with (BASE / 'data/manifests' / f'{split}.csv').open(encoding='utf-8', newline='') as f:
            part = list(csv.DictReader(f))
        for row in part:
            assert row['split'] == split
            assert int(row['signer_id']) in (range(1, 8) if split == 'train' else [8])
        if pilot:
            part = [r for r in part if int(r['class_id']) in PILOT_CLASSES and int(r['repetition']) == 2
                    and int(r['signer_id']) == (1 + (int(r['class_id']) - 1) % 7 if split == 'train' else 8)]
        rows.extend(part)
    assert len(rows) == (32 if pilot else 2560)
    assert len({r['path'] for r in rows}) == len(rows)
    return rows


def make_sequence(points, present, timestamps):
    if len(points) < 2 or points.shape[1:] != (2, 21, 3) or present.shape != points.shape[:2]:
        raise ValueError('Invalid extraction shapes')
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError('Timestamps must increase')
    if not np.isfinite(points[present]).all() or not np.isnan(points[~present]).all():
        raise ValueError('Invalid presence mask or coordinates')
    targets = np.linspace(timestamps[0], timestamps[-1], STEPS)
    right = np.clip(np.searchsorted(timestamps, targets), 0, len(points) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(targets - timestamps[left] <= timestamps[right] - targets, left, right)
    mask = present[indices].copy()
    values = np.where(mask[..., None, None], points[indices], 0).astype(np.float32)
    assert np.isfinite(values).all() and (values[~mask] == 0).all()
    return values, mask, indices


def run(dataset, output, pilot):
    rows = development_rows(pilot)
    model = BASE / 'models/hand_landmarker.task'
    config = {'version': 1, 'model_sha256': digest(model), 'mediapipe': mp.__version__,
              'max_width': 960, 'confidence': 0.5, 'steps': STEPS,
              'sampling': 'nearest frame at uniform timestamps, no interpolation',
              'coordinates': 'MediaPipe image-normalized xyz; no additional centering/scaling',
              'slots': 'temporal tracks, not guaranteed anatomical identity',
              'source_code': {name: digest(BASE / name) for name in
                              ('prepare_dataset.py', 'probe_continuous.py', 'hand_tracking.py')}}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    for directory in ('metadata', 'sequences'):
        (output / directory).mkdir(exist_ok=True)
    report = {'complete': False, 'mode': 'pilot' if pilot else 'full_development',
              'config': config, 'fingerprint': fingerprint, 'videos': [], 'failures': []}
    started = time.perf_counter()
    for i, row in enumerate(rows, 1):
        name = Path(row['path']).stem
        source = dataset / row['path']
        meta_path = output / 'metadata' / (name + '.json')
        sequence_path = output / 'sequences' / (name + '.npz')
        raw_path = output / 'landmarks' / (name + '.npz')
        source_hash = digest(source)
        cached = None
        if meta_path.exists() and raw_path.exists() and sequence_path.exists():
            candidate = json.loads(meta_path.read_text(encoding='utf-8'))
            if (candidate['fingerprint'] == fingerprint and candidate['source_sha256'] == source_hash
                    and candidate['sequence_sha256'] == digest(sequence_path)
                    and candidate['raw_sha256'] == digest(raw_path)):
                cached = candidate
        if cached is not None:
            result = dict(cached, reused=True)
        else:
            before = time.perf_counter()
            try:
                anchors = np.unique(np.linspace(0, int(row['frames']) - 1, 24, dtype=int))
                reference = {'samples': [{'frame_index': int(index)} for index in anchors]}
                extraction = extract(source, model, output, reference)
                assert extraction['processed_frames'] == int(row['frames'])
                with np.load(raw_path) as data:
                    values, mask, indices = make_sequence(data['landmarks'], data['present'], data['timestamps_ms'])
                    timestamps = data['timestamps_ms'][indices]
                    ambiguous = data['association_ambiguous'][indices]
                    total_presence = float(data['present'].any(axis=1).mean())
                np.savez_compressed(sequence_path, coordinates=values, present=mask,
                                    source_frame_indices=indices, timestamps_ms=timestamps,
                                    association_ambiguous=ambiguous,
                                    class_index=np.int64(int(row['class_id']) - 1),
                                    signer_id=np.int64(row['signer_id']),
                                    duration_ms=np.int64(extraction['processed_frames'] * 1000 / extraction['fps']))
                result = {'path': row['path'], 'split': row['split'], 'class_id': int(row['class_id']),
                          'class_index': int(row['class_id']) - 1, 'signer_id': int(row['signer_id']),
                          'frames': extraction['processed_frames'], 'source_sha256': source_hash,
                          'fingerprint': fingerprint, 'sequence_sha256': digest(sequence_path),
                          'raw_sha256': digest(raw_path),
                          'elapsed_seconds': time.perf_counter() - before,
                          'raw_bytes': raw_path.stat().st_size, 'sequence_bytes': sequence_path.stat().st_size,
                          'any_hand_fraction_full': total_presence,
                          'all_missing_sequence': bool(not mask.any()), 'reused': False}
                temporary = meta_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
                temporary.replace(meta_path)
            except Exception as exc:
                report['failures'].append({'path': row['path'], 'error': str(exc)})
                (output / 'preparation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                raise
        report['videos'].append(result)
        (output / 'preparation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'{report["mode"]}: {i}/{len(rows)}; reused={result["reused"]}', flush=True)
    report['complete'] = True
    report['wall_seconds_this_run'] = time.perf_counter() - started
    report['total_raw_bytes'] = sum(r['raw_bytes'] for r in report['videos'])
    report['total_sequence_bytes'] = sum(r['sequence_bytes'] for r in report['videos'])
    report['all_missing_sequences'] = [r['path'] for r in report['videos'] if r['all_missing_sequence']]
    (output / 'preparation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    labels = [{'class_id': c, 'class_index': c - 1} for c in range(1, 65)]
    (output / 'class_indices.json').write_text(json.dumps(labels, indent=2), encoding='utf-8')
    print(f'Complete. Raw bytes: {report["total_raw_bytes"]}; sequences: {report["total_sequence_bytes"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=BASE / 'data/prepared_development')
    parser.add_argument('--full', action='store_true', help='All 2240 train + 320 validation videos; never test')
    args = parser.parse_args()
    run(args.dataset, args.output, not args.full)
