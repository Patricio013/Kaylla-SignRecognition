import json
from pathlib import Path

import numpy as np


def validate():
    folder = Path(__file__).resolve().parent / 'data/landmark_probe'
    report = json.loads((folder / 'coverage.json').read_text(encoding='utf-8'))
    assert not report['failures'], report['failures']
    assert len(report['videos']) == 128
    collisions = 0
    for split in ('train', 'validation'):
        rows = [r for r in report['videos'] if r['split'] == split]
        assert sorted(r['class_id'] for r in rows) == list(range(1, 65))
        frames = sum(r['sampled_frames'] for r in rows)
        detected = sum(s['hands_detected'] >= 1 for r in rows for s in r['samples'])
        assert np.isclose(detected / frames, report['summary'][split]['coverage_any_hand'])
    for row in report['videos']:
        assert row['split'] in ('train', 'validation') and row['signer_id'] <= 8
        with np.load(folder / 'landmarks' / (Path(row['path']).stem + '.npz')) as data:
            points, present = data['landmarks'], data['present']
            assert points.shape == (row['sampled_frames'], 2, 21, 3)
            assert present.shape == points.shape[:2]
            assert np.isfinite(points[present]).all()
            assert np.isnan(points[~present]).all()
            assert np.all(np.diff(data['timestamps_ms']) > 0)
            assert np.all(np.diff(data['frame_indices']) > 0)
            assert present.sum(axis=1).tolist() == [s['slots_present'] for s in row['samples']]
        collisions += sum(s['hands_detected'] > s['slots_present'] for s in row['samples'])
    print(f'Validated 128 videos; frames with handedness slot collisions: {collisions}')


if __name__ == '__main__':
    validate()
