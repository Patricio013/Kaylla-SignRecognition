import json
from pathlib import Path

import numpy as np

from probe_landmarks import select_sample

BASE = Path(__file__).resolve().parent


def validate():
    folder = BASE / 'data/lsa_continuous_probe'
    report = json.loads((folder / 'coverage.json').read_text(encoding='utf-8'))
    assert report['complete'] and len(report['videos']) == 128
    selected = {r['path']: r for r in select_sample(BASE / 'data/manifests')}
    assert set(selected) == {r['path'] for r in report['videos']}
    totals = {split: {'any': 0, 'expected': 0, 'two_bilateral': 0, 'bilateral': 0, 'frames': 0} for split in ('train', 'validation')}
    processed = 0
    no_detection_full = []
    for row in report['videos']:
        manifest = selected[row['path']]
        assert row['split'] == manifest['split']
        assert row['signer_id'] == int(manifest['signer_id']) <= 8
        with np.load(folder / 'landmarks' / (Path(row['path']).stem + '.npz')) as data:
            points, present, raw = data['landmarks'], data['present'], data['raw_landmarks']
            source = data['detection_index']
            n = int(manifest['frames'])
            assert len(points) == n == row['processed_frames']
            assert points.shape == raw.shape == (n, 2, 21, 3)
            assert present.shape == source.shape == (n, 2)
            assert np.array_equal(data['frame_indices'], np.arange(n))
            assert np.all(np.diff(data['timestamps_ms']) > 0)
            assert np.isfinite(points[present]).all() and np.isnan(points[~present]).all()
            raw_present = np.isfinite(raw).all(axis=(2, 3))
            if not raw_present.any():
                no_detection_full.append({'path': row['path'], 'split': row['split'], 'class_id': row['class_id']})
            assert np.isnan(raw[~raw_present]).all()
            assert np.array_equal(present, source >= 0)
            assert np.array_equal(present.sum(axis=1), raw_present.sum(axis=1))
            both = present.all(axis=1)
            assert np.all(source[both, 0] != source[both, 1])
            for slot in range(2):
                frames = np.flatnonzero(present[:, slot])
                np.testing.assert_array_equal(points[frames, slot], raw[frames, source[frames, slot]])
            for sample in row['samples']:
                index = sample['frame_index']
                assert int(raw_present[index].sum()) == sample['hands_detected']
                assert int(present[index].sum()) == sample['slots_present']
                assert int(data['timestamps_ms'][index]) == sample['timestamp_ms']
            anchors = [s['frame_index'] for s in row['samples']]
            counts = present[anchors].sum(axis=1)
            t = totals[row['split']]
            t['any'] += int((counts >= 1).sum())
            t['expected'] += int((counts >= row['expected_active_hands']).sum())
            t['frames'] += len(anchors)
            if row['expected_active_hands'] == 2:
                t['two_bilateral'] += int((counts == 2).sum())
                t['bilateral'] += len(anchors)
            processed += n
    for split, t in totals.items():
        summary = report['summary'][split]
        assert np.isclose(t['any'] / t['frames'], summary['any_hand'])
        assert np.isclose(t['expected'] / t['frames'], summary['expected_stored_slots'])
        assert np.isclose(t['two_bilateral'] / t['bilateral'], summary['two_hands_in_bilateral_classes'])
    print(f'Audited 128 videos, {processed} processed frames and 3072 reference frames. No test participants.')
    audit = {'verified_videos': 128, 'processed_frames': processed, 'reference_frames': 3072,
             'videos_without_detection_in_entire_video': no_detection_full}
    (folder / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(no_detection_full, indent=2))


if __name__ == '__main__':
    validate()
